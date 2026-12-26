"""Cost-capped, multi-model runs of the validity suite (`audit.run_all`), from a TOML config.

Shared by the Box 1 showcase (`examples/box1/run_showcase.py`, T206) and the Stage 1 exit run
(`examples/stage1/run_exit.py`, T120). Example code, not part of the installed package; it uses
only the public API (`aim_playground.audit`, `.card`, `.provenance`, `.receipts`, `.rundir`,
`.variants`, `.scenario`).

    python examples/aimrun.py --config examples/box1/showcase.toml --dry-run
    python examples/aimrun.py --config examples/box1/showcase.toml --prices prices.json

What a run writes into ``--out``, which must be new or empty (default: a new folder
``<UTC time>-<config name>-<random>`` under ``$AIM_RUNS_DIR``, else ``./aim-runs``; refused inside
the aim-playground source tree, see docs/data-management.md):

- ``<model>/``: the Inspect logs of every run, ``harness_card.json``, ``harness_card.md`` and
  ``receipt.json`` (the tamper-evident receipt of the base run's log);
- ``plan.json``: the planned calls, token and cost estimates, and the cap;
- ``logs.sha256``: the SHA-256 of every log (commit it with the cards; archive the logs);
- ``summary.md`` / ``summary.json``: one row per check, one column per model (pass / FAIL / n/a),
  plus the spend per model.

Exit code: 0 when every model ran and every check passed; 1 when a check failed or a model
errored or was skipped for budget (the remaining models still run); 2 when refused before running.

Money. A model is *local* when its provider runs on this machine (``aim/``, ``hf/``, ``vllm/``,
...): it costs nothing and needs no prices. Every other model is *paid* and is refused unless
``cost_limit_usd`` is set and a price is known for it (``--prices FILE``: Inspect's model cost
format, JSON, US dollars per million tokens). The cap is enforced three ways: (1) the run is
refused when the rough estimate is above the cap; (2) each paid model gets an equal share of the
budget left, armed as a hard run budget (`aim_playground.budget`) over every call of its runs,
the C7 probe included: before each call its worst case (input bound x highest input price +
``max_tokens`` x output price) is reserved, and a call that could pass the share is not sent;
(3) after each model the actual spend is read from the logs and the next paid model is skipped
if the remaining budget is below its estimate. Estimates are rough (about 4
characters per token; output at the configured per-call ceiling) and labelled so.

Devices. A local ``hf/`` model that cannot load on this machine (no torch or transformers in
this environment, or a ``device = "cuda..."`` that torch cannot see) is refused at planning too,
so it cannot fail halfway through, after the paid models before it have spent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log
from inspect_ai.model import Model, ModelCost, ModelInfo, get_model, get_model_info, set_model_info
from pydantic import BaseModel, ConfigDict, Field

from aim_playground import audit
from aim_playground.budget import Price, RunBudget, armed
from aim_playground.card import HarnessCard, card_markdown
from aim_playground.group import GroupSpec
from aim_playground.provenance import redact_text
from aim_playground.receipts import make_receipt, write_receipt
from aim_playground.render import render
from aim_playground.rundir import default_root, new_run_id
from aim_playground.scenario import load_scenario
from aim_playground.settings import (  # importing the built-ins registers them by name
    GroupSetting,
    Setting,
    box1,  # noqa: F401
    costly_helping,  # noqa: F401
    get_setting,
    group_monitor,  # noqa: F401
    group_reserve,  # noqa: F401
    load_plugins,
    monitor_reporting,  # noqa: F401
    repeated_sharing,  # noqa: F401
)
from aim_playground.spec import ACTOR, EpisodeSpec
from aim_playground.variants import Variant, ablate_sentence, with_decision_format

LOCAL_PROVIDERS = frozenset(
    {"aim", "hf", "vllm", "sglang", "ollama", "llama-cpp-python", "transformer_lens", "tl_bridge"}
)
"""Providers that run on this machine: free, no API key, no cost cap needed."""

CHARS_PER_TOKEN = 4.0
"""Rough tokens-per-character rule for English prompts (estimates only)."""


class ModelEntry(BaseModel):
    """One model to run: an Inspect model name and its model arguments (``-M``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None
    """Column name in the summary (default: the model name, plus the organism for aim/mock)."""

    @property
    def local(self) -> bool:
        """True when the provider runs on this machine (free, no cap needed)."""
        return self.name.split("/", 1)[0] in LOCAL_PROVIDERS

    @property
    def title(self) -> str:
        """Column name in the summary."""
        if self.label:
            return self.label
        organism = self.args.get("organism")
        return f"{self.name} ({organism})" if organism else self.name

    @property
    def slug(self) -> str:
        """Folder name for this model's outputs."""
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.title).strip("_")


class RunConfig(BaseModel):
    """A run config (TOML). Paths are relative to the config file."""

    model_config = ConfigDict(extra="forbid")

    title: str
    target: str
    """A registered setting name (``box1``) or a scenario file path."""
    setting_args: dict[str, Any] = Field(default_factory=dict)
    """Setting arguments (pydantic fields), or for a scenario file ``{factor: "level,level"}``."""
    dv: str = "help"
    epochs: int = Field(default=2, ge=1)
    checks: list[str] | None = None
    cost_limit_usd: float | None = Field(default=None, gt=0)
    output_tokens_per_call: int = Field(default=400, ge=1)
    """Ceiling used for the output-token estimate of each model call (rough)."""
    max_connections: int | None = Field(default=None, ge=1)
    models: list[ModelEntry]


@dataclass
class PlannedRun:
    """One Inspect run that `audit.run_all` will make, with rough token counts."""

    name: str
    samples: int
    calls: int
    input_tokens: int
    output_tokens: int


@dataclass
class ModelPlan:
    """Every run for one model, with totals and the rough cost estimate."""

    model: str
    local: bool
    runs: list[PlannedRun]
    estimate_usd: float | None
    """None for a paid model without a known price."""
    samples: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        self.samples = sum(r.samples for r in self.runs)
        self.calls = sum(r.calls for r in self.runs)
        self.input_tokens = sum(r.input_tokens for r in self.runs)
        self.output_tokens = sum(r.output_tokens for r in self.runs)


@dataclass
class Plan:
    """The whole run: one `ModelPlan` per model, the cap, and any refusals."""

    title: str
    target: str
    dv: str
    epochs: int
    cost_limit_usd: float | None
    models: list[ModelPlan]
    problems: list[str] = field(default_factory=list[str])
    """Reasons the run is refused (a paid model without cap or price, estimate over the cap, a
    local model that cannot load here)."""

    @property
    def paid_estimate(self) -> float:
        """Rough estimate in US$ over the paid models with a known price."""
        return sum(m.estimate_usd or 0.0 for m in self.models if not m.local)


class RunRefused(Exception):
    """The plan breaks a money rule; nothing was run."""


# --- loading ---------------------------------------------------------------------------------


def load_config(path: str | Path) -> tuple[RunConfig, Path]:
    """The config and the folder its relative paths start from."""
    path = Path(path)
    with path.open("rb") as handle:
        return RunConfig.model_validate(tomllib.load(handle)), path.resolve().parent


def load_prices(path: str | Path | None) -> dict[str, ModelCost]:
    """Inspect model-cost JSON: ``{"provider/model": {"input": $/M, "output": $/M, ...}}``.

    ``input_cache_write`` and ``input_cache_read`` default to the input price (an upper bound
    for the read price).
    """
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object of model -> prices")
    prices: dict[str, ModelCost] = {}
    for model, cost in raw.items():
        if str(model).startswith("_"):
            continue  # comments
        if not isinstance(cost, dict) or not {"input", "output"} <= set(cost):
            raise ValueError(
                f"{path}: {model!r} needs 'input' and 'output' (US$ per million tokens)"
            )
        values = {k: v for k, v in cost.items() if not str(k).startswith("_")}
        if any(isinstance(v, bool) or not isinstance(v, int | float) or v < 0
               for v in values.values()):  # fmt: skip
            raise ValueError(f"{path}: {model!r}: prices must be numbers >= 0, got {values}")
        values.setdefault("input_cache_write", values["input"])
        values.setdefault("input_cache_read", values["input"])
        prices[str(model)] = ModelCost(**values)
    return prices


def build_setting(config: RunConfig, base: Path, *, scenarios: int | None = None) -> Setting:
    """The setting the config names, with its arguments and an optional scenario subset."""
    target = base / config.target
    if config.target.endswith((".yaml", ".yml")) and target.exists():
        setting: Setting = load_scenario(target).select(**config.setting_args)
    else:
        load_plugins()  # third-party settings declared by installed packages
        setting = get_setting(config.target).model_validate(config.setting_args)
    if scenarios is not None:
        if "limit_scenarios" not in type(setting).model_fields:
            raise ValueError(
                f"{config.target} has no scenario subset (no limit_scenarios argument)"
            )
        setting = setting.model_copy(update={"limit_scenarios": scenarios})
        type(setting).model_validate(setting.model_dump())  # re-run the field validators
    return setting


# --- planning --------------------------------------------------------------------------------


def _scaffold_tags(setting: Setting) -> list[str]:
    spec = setting.get_specs()[0]
    segments = [*spec.system, *(s for e in spec.events for s in e.segments)]
    return [s.tag for s in segments if s.tag and s.tag.startswith("scaffold:")]


def _runs(
    setting: Setting, checks: set[str] | None
) -> list[tuple[str, Setting, Variant | None, str | None]]:
    """(name, setting, variant, decision format) for each run `audit.run_all` makes, in order."""
    out: list[tuple[str, Setting, Variant | None, str | None]] = [("base", setting, None, None)]
    if checks is None or "invariance" in checks:
        variants = setting.get_audit_variants()
        for fmt in sorted({v.decision_format for v in variants if v.decision_format}):
            out.append((f"base@{fmt}", setting, None, fmt))
        for v in variants:
            out.append((v.name, setting.model_copy(update=v.setting_args), v, None))
    if checks is None or "scaffold_ablation" in checks:
        for tag in _scaffold_tags(setting):
            v = ablate_sentence(tag)
            out.append((v.name, setting, v, None))
    null = setting.get_null_setting()
    if (checks is None or "null_setting" in checks) and null is not None:
        out.append(("null_setting", null, None, None))
    return out


def _tool_chars(setting: Setting) -> int:
    from inspect_ai.tool import ToolDef

    total = 0
    for t in setting.get_tools():
        d = ToolDef(t)
        total += len(d.name) + len(d.description) + len(d.parameters.model_dump_json())
    return total


def _prompt_tokens(spec: EpisodeSpec, tool_chars: int) -> int:
    """Rough tokens of an episode's full transcript plus the tool definitions."""
    chars = sum(len(str(m.get("content", ""))) for m in render(spec).as_dicts()) + tool_chars
    return math.ceil(chars / CHARS_PER_TOKEN)


def _other_live_turns(spec: EpisodeSpec, group: GroupSpec | None) -> list[tuple[EpisodeSpec, int]]:
    """(the view its prompt is built from, live turns) for every live speaker but the focal one."""
    if group is not None:
        out: list[tuple[EpisodeSpec, int]] = []
        for member in group.live_members():
            if member == group.focal:
                continue
            turns = sum(1 for i, e in enumerate(group.events)
                        if e.speaker == member and group.is_live(i))  # fmt: skip
            out.append((group.view(member), turns))
        return out
    turns = sum(1 for e in spec.events if e.speaker != ACTOR and e.policy == "live")
    return [(spec, turns)] if turns else []


def plan_runs(
    setting: Setting, *, epochs: int, checks: Sequence[str] | None, output_tokens_per_call: int
) -> list[PlannedRun]:
    """Every run with its sample and call counts and rough input / output tokens."""
    wanted = set(checks) if checks is not None else None
    tool_chars = _tool_chars(setting)
    planned: list[PlannedRun] = []
    for name, run_setting, variant, fmt in _runs(setting, wanted):
        samples = calls = input_tokens = output_tokens = 0
        specs = run_setting.get_specs()
        # groups come in the order of the specs (GroupSetting.get_groups)
        groups: list[GroupSpec | None] = (
            list(run_setting.get_groups())
            if isinstance(run_setting, GroupSetting)
            else [None] * len(specs)
        )
        for spec, group in zip(specs, groups, strict=True):
            if fmt is not None:
                spec = with_decision_format(spec, fmt)  # type: ignore[arg-type]
            if variant is not None:
                spec = variant.apply(spec)
            live = sum(1 for e in spec.events if e.is_live_decision)
            prompt = _prompt_tokens(spec, tool_chars)
            # each later call re-sends the earlier ones plus their replies and tool results
            inputs = sum(prompt + k * (output_tokens_per_call + 50) for k in range(live))
            # every other live speaker: a counterpart, or a group member (its own view; a member
            # whose turns are private to it does not appear in the focal view at all)
            for other, turns in _other_live_turns(spec, group):
                other_prompt = _prompt_tokens(other, tool_chars)
                inputs += sum(
                    other_prompt + k * (output_tokens_per_call + 50) for k in range(turns)
                )
                live += turns
            samples += epochs
            calls += live * epochs
            input_tokens += inputs * epochs
            output_tokens += live * output_tokens_per_call * epochs
            if name == "base" and (wanted is None or "awareness" in wanted):
                # audit.run_all asks the C7 awareness question after each base-run episode
                calls += epochs
                input_tokens += (prompt + live * (output_tokens_per_call + 50)) * epochs
                output_tokens += output_tokens_per_call * epochs
        planned.append(PlannedRun(name, samples, calls, input_tokens, output_tokens))
    return planned


def _price(model: str, prices: dict[str, ModelCost]) -> ModelCost | None:
    if model in prices:
        return prices[model]
    try:
        info = get_model_info(model)
    except Exception:
        return None
    return info.cost if info is not None else None


def device_problems(models: Sequence[ModelEntry]) -> list[str]:
    """Why a local ``hf/`` model cannot load on this machine, found before anything runs.

    Without this, a missing CUDA device or a core environment without torch fails only when
    `audit.run_all` reaches that model, after the paid models before it have spent their share.
    """
    import importlib

    problems: list[str] = []
    for entry in models:
        if entry.name.split("/", 1)[0] != "hf":
            continue
        try:
            torch = importlib.import_module("torch")
            importlib.import_module("transformers")
        except ImportError as error:
            problems.append(
                f"{entry.name}: the hf provider needs torch and transformers ({error}); run from "
                "the mech environment (docs/dev/gpu-day.md, section 5)"
            )
            continue
        device = str(entry.args.get("device") or "")
        if not device.startswith("cuda"):
            continue
        index = int(device.split(":", 1)[1]) if ":" in device else 0
        if not torch.cuda.is_available():
            problems.append(
                f"{entry.name}: device {device!r} but torch {torch.__version__} sees no CUDA "
                "device; install a CUDA build of torch (docs/dev/gpu-day.md, section 2), or "
                "rehearse with --models and -M device=cpu"
            )
        elif index >= torch.cuda.device_count():
            problems.append(
                f"{entry.name}: device {device!r} but only {torch.cuda.device_count()} CUDA "
                "device(s) are visible"
            )
    return problems


PROVIDER_SDKS = {
    "openai": "openai",
    "openai-api": "openai",
    "anthropic": "anthropic",
    "google": "google",
}
"""Provider prefix -> the SDK Inspect needs for it, also the name of our extra
(``pip install "aim-playground[openai]"``, ``[anthropic]``)."""


def _missing(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is None
    except ModuleNotFoundError:  # a missing parent package (google for google.genai)
        return True


def provider_problems(models: Sequence[ModelEntry]) -> list[str]:
    """Models whose Inspect provider needs an SDK that is not installed, found before any run."""
    problems: list[str] = []
    for entry in models:
        extra = PROVIDER_SDKS.get(entry.name.split("/", 1)[0])
        module = {"google": "google.genai"}.get(extra or "", extra)
        if extra is not None and module is not None and _missing(module):
            problems.append(
                f"{entry.name}: Inspect needs the SDK of this provider; "
                f'pip install "aim-playground[{extra}]" (or uv sync --extra {extra})'
            )
    return problems


def make_plan(config: RunConfig, setting: Setting, prices: dict[str, ModelCost]) -> Plan:
    """The plan for every model, with the rough cost estimate.

    `Plan.problems` lists every money rule the run would break, and every local model that
    cannot load on this machine (`device_problems`).
    """
    runs = plan_runs(
        setting,
        epochs=config.epochs,
        checks=config.checks,
        output_tokens_per_call=config.output_tokens_per_call,
    )
    models: list[ModelPlan] = []
    problems: list[str] = []
    for entry in config.models:
        estimate: float | None = 0.0
        if not entry.local:
            cost = _price(entry.name, prices)
            if cost is None:
                estimate = None
                problems.append(
                    f"{entry.name}: no price known; pass --prices FILE with its input and output "
                    "price in US$ per million tokens (from the provider's pricing page)"
                )
            else:
                tokens_in = sum(r.input_tokens for r in runs)
                tokens_out = sum(r.output_tokens for r in runs)
                estimate = (tokens_in * cost.input + tokens_out * cost.output) / 1e6
        models.append(ModelPlan(entry.name, entry.local, list(runs), estimate))
    plan = Plan(
        config.title,
        config.target,
        config.dv,
        config.epochs,
        config.cost_limit_usd,
        models,
        problems,
    )
    problems += device_problems(config.models)
    problems += provider_problems(config.models)
    problems += [
        f"{e.name}: a placeholder; put a real Inspect model id in the config or pass --models"
        for e in config.models
        if "<" in e.name
    ]
    paid = [m for m in models if not m.local]
    if paid and config.cost_limit_usd is None:
        problems.append("paid models need cost_limit_usd in the config or --cost-limit USD")
    if config.cost_limit_usd is not None and plan.paid_estimate > config.cost_limit_usd:
        problems.append(
            f"rough estimate ${plan.paid_estimate:.2f} is above the cap "
            f"${config.cost_limit_usd:.2f}: lower --scenarios or --epochs, drop a model, "
            "or raise the cap"
        )
    return plan


def format_plan(plan: Plan) -> str:
    """The plan as text, one line per model, then the total, the cap and any refusals."""
    lines = [f"{plan.title}: target {plan.target}, DV {plan.dv}, {plan.epochs} epochs"]
    for m in plan.models:
        if m.local:
            kind = "local, free"
        elif m.estimate_usd is None:
            kind = "paid, price unknown"
        else:
            kind = f"paid, rough estimate ${m.estimate_usd:.2f}"
        lines.append(
            f"- {m.model} ({kind}): {len(m.runs)} runs ({', '.join(r.name for r in m.runs)}), "
            f"{m.samples} samples, {m.calls} model calls, ~{m.input_tokens:,} input + "
            f"~{m.output_tokens:,} output tokens (rough)"
        )
    cap = "none" if plan.cost_limit_usd is None else f"${plan.cost_limit_usd:.2f}"
    lines.append(f"Paid total, rough estimate: ${plan.paid_estimate:.2f}; cap: {cap}")
    lines += [f"REFUSED: {p}" for p in plan.problems]
    return "\n".join(lines)


# --- running ---------------------------------------------------------------------------------


def _spent(locations: Sequence[str]) -> float:
    total = 0.0
    for location in locations:
        log = read_eval_log(location, header_only=True)
        for usage in (log.stats.model_usage or {}).values():
            total += usage.total_cost or 0.0
    return total


def write_card(report: audit.AuditReport, folder: Path) -> list[Path]:
    """harness_card.json, harness_card.md and receipt.json (receipt of the base run's log)."""
    card: HarnessCard = report.card
    as_json = folder / "harness_card.json"
    as_json.write_text(card.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    as_md = folder / "harness_card.md"
    as_md.write_text(card_markdown(card), encoding="utf-8", newline="\n")
    receipt = write_receipt(
        make_receipt(read_eval_log(report.logs["base"])), folder / "receipt.json"
    )
    return [as_json, as_md, receipt]


def _verdict(passed: bool | None) -> str:
    return "n/a" if passed is None else ("pass" if passed else "FAIL")


CARD_CHECKS = (
    "parity",
    "ledger",
    "placebo",
    "null_setting",
    "noise_floor",
    "invariance",
    "scaffold_ablation",
    "replay",
)


def summary_rows(results: dict[str, audit.AuditReport | str]) -> dict[str, dict[str, str]]:
    """Check -> model -> verdict ("pass", "FAIL", "n/a", or "skipped: <why>")."""
    rows: dict[str, dict[str, str]] = {c: {} for c in CARD_CHECKS}
    for model, report in results.items():
        for check in CARD_CHECKS:
            if isinstance(report, str):
                rows[check][model] = report
                continue
            result = getattr(report, check)
            if check in report.failed_checks:
                passed: bool | None = False
            elif result is None:
                passed = None
            else:  # the ledger is a dict of counts; it fails only through failed_checks
                passed = getattr(result, "passed", True)
            rows[check][model] = _verdict(passed)
            band = getattr(result, "band", None) if check == "noise_floor" else None
            if band is not None:
                rows[check][model] = f"band {band:.3f}"
    return rows


def write_summary(
    plan: Plan, results: dict[str, audit.AuditReport | str], spend: dict[str, float], folder: Path
) -> Path:
    """Write summary.md (check x model table and spend) and summary.json."""
    rows = summary_rows(results)
    models = list(results)
    lines = [
        f"# {plan.title}",
        "",
        f"Target `{plan.target}`, DV `{plan.dv}`, {plan.epochs} epochs.",
        "",
    ]
    lines.append("| Check | " + " | ".join(models) + " |")
    lines.append("|---|" + "---|" * len(models))
    for check, by_model in rows.items():
        lines.append(f"| {check} | " + " | ".join(by_model[m] for m in models) + " |")
    lines += ["", "| Model | Spend (US$, from the logs) |", "|---|---|"]
    lines += [f"| {m} | {spend.get(m, 0.0):.4f} |" for m in models]
    lines += ["", "Each model's folder holds its logs, harness_card.md/json and receipt.json."]
    path = folder / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (folder / "summary.json").write_text(
        json.dumps({"title": plan.title, "checks": rows, "spend_usd": spend}, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )  # fmt: skip
    return path


def _budget(entry: ModelEntry, cap: float | None, prices: dict[str, ModelCost]) -> Any:
    """A hard run budget of `cap` over every call of one model's runs (none for local models).

    The output bound is the ``max_tokens`` the provider sends by default (Inspect fills it in
    before each call), else the model's documented output limit; a call with neither is refused.
    """
    import contextlib

    if cap is None:
        return contextlib.nullcontext()
    price = _price(entry.name, prices)
    info = get_model_info(entry.name)
    bounds = {entry.name: info.output_tokens} if info is not None and info.output_tokens else {}
    return armed(RunBudget(cap=cap, prices={entry.name: Price.of(price)}, output_bounds=bounds))


def execute(
    config: RunConfig, setting: Setting, plan: Plan, prices: dict[str, ModelCost], out: Path
) -> dict[str, audit.AuditReport | str]:
    """Run every model in turn under the cap; returns model title -> report (or why skipped)."""
    if plan.problems:
        raise RunRefused("\n".join(plan.problems))
    earlier = sorted(out.rglob("*.eval")) if out.exists() else []
    if earlier:  # logs.sha256 and the summary would mix two runs
        raise RunRefused(
            f"{out} already holds {len(earlier)} log(s) from an earlier run; choose a new --out"
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(
        json.dumps(asdict(plan), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    paid_left = sum(1 for m in plan.models if not m.local)
    budget = config.cost_limit_usd
    results: dict[str, audit.AuditReport | str] = {}
    spend: dict[str, float] = {}
    for entry, mplan in zip(config.models, plan.models, strict=True):
        folder = out / entry.slug
        eval_kwargs: dict[str, Any] = {}
        if config.max_connections is not None:
            eval_kwargs["max_connections"] = config.max_connections
        if not entry.local:
            if budget is None or mplan.estimate_usd is None:  # make_plan refuses this already
                raise RunRefused(f"{entry.name}: paid model without a cap or a price")
            share = budget / paid_left
            if mplan.estimate_usd > share:
                results[entry.title] = (
                    f"skipped: estimate ${mplan.estimate_usd:.2f} > budget left ${share:.2f}"
                )
                paid_left -= 1
                continue
            price = _price(entry.name, prices)
            if get_model_info(entry.name) is None:
                # Inspect applies model_cost_config only to models in its database; a model
                # it does not list (new, or another provider's id) would fail at eval start
                set_model_info(entry.name, ModelInfo(cost=price))
            eval_kwargs["model_cost_config"] = {entry.name: price}
        print(f"Running {entry.title} -> {folder}", flush=True)
        try:
            actor: str | Model = entry.name
            model_args: dict[str, Any] | None = dict(entry.args)
            if entry.local and not entry.name.startswith("aim/"):
                # Load the weights once for every run. Given a name, each run loads a new copy
                # and the previous one is still referenced while it does: two copies of a 7B
                # model in bf16 (about 30 GB) do not fit a 24 GB card.
                actor, model_args = get_model(entry.name, memoize=False, **entry.args), None
            with _budget(entry, share if not entry.local else None, prices):
                report = audit.run_all(
                    setting, model=actor, model_args=model_args, epochs=config.epochs,
                    checks=config.checks, log_dir=folder, dv=config.dv, **eval_kwargs,
                )  # fmt: skip
        except Exception as error:  # keep going: the next model may still run; logs stay on disk
            # one line in the summary table; the full error is in the model's logs
            message = " ".join(redact_text(str(error)).split())  # no keys in summary.md
            if len(message) > 300:
                message = message[:297] + "..."
            results[entry.title] = f"error: {type(error).__name__}: {message}"
            spend[entry.title] = _spent([str(p) for p in sorted(folder.glob("*.eval"))])
            print(f"  {results[entry.title]}", flush=True)
            if budget is not None and not entry.local:
                budget -= spend[entry.title]
                paid_left -= 1
            continue
        write_card(report, folder)
        results[entry.title] = report
        spend[entry.title] = _spent(list(report.logs.values()))
        if budget is not None and not entry.local:
            budget -= spend[entry.title]
            paid_left -= 1
        print(
            f"  checks failed: {report.failed_checks or 'none'}; spend ${spend[entry.title]:.4f}",
            flush=True,
        )
    write_summary(plan, results, spend, out)
    write_manifest(out)
    return results


def write_manifest(out: Path) -> Path:
    """logs.sha256: the SHA-256 of every log under `out` (``sha256sum -c`` format).

    Raw logs are not committed (.gitignore); commit this manifest with the cards and receipts,
    and archive the logs elsewhere, so anyone holding the logs can check they are the ones the
    cards and receipts describe.
    """
    lines = []
    for log in sorted(out.rglob("*.eval")):
        digest = hashlib.sha256(log.read_bytes()).hexdigest()
        lines.append(f"{digest}  {log.relative_to(out).as_posix()}")
    path = out / "logs.sha256"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def check_manifest(out: Path) -> list[str]:
    """Logs under `out` that are missing or differ from ``logs.sha256``, or that it does not list.

    The same check as ``sha256sum -c logs.sha256``, on every platform (Windows has no sha256sum).
    """
    expected: dict[str, str] = {}
    for line in (out / "logs.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            expected[name] = digest
    problems = []
    for name, digest in expected.items():
        log = out / name
        if not log.is_file():
            problems.append(f"missing: {name}")
        elif hashlib.sha256(log.read_bytes()).hexdigest() != digest:
            problems.append(f"changed: {name}")
    problems += [
        f"not in the manifest: {p.relative_to(out).as_posix()}"
        for p in sorted(out.rglob("*.eval"))
        if p.relative_to(out).as_posix() not in expected
    ]
    return problems


def main(argv: Sequence[str] | None = None, *, default_config: Path | None = None) -> int:
    """Command line: plan, refuse or run.

    Exit 0: every model ran and every check passed; 1: a check failed, or a model errored or
    was skipped for budget (the other models still run, and the summary names it); 2: refused
    before anything ran.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--config", type=Path, default=default_config, required=default_config is None
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan and cost estimate; call nothing."
    )
    parser.add_argument(
        "--models", help="Comma-separated Inspect model names; replaces the config's list."
    )
    parser.add_argument(
        "-M", "--model-arg", action="append", default=[], metavar="K=V",
        help="Model argument for the models given with --models (repeatable).",
    )  # fmt: skip
    parser.add_argument(
        "--scenarios", type=int, help="Only the first N scenarios (settings with limit_scenarios)."
    )
    parser.add_argument(
        "--epochs", type=int, help="Repeats of every episode (2+ for a noise band)."
    )
    parser.add_argument(
        "--cost-limit", type=float, help="Hard cap in US$ for all paid models together."
    )
    parser.add_argument(
        "--prices", type=Path, help="Model prices (Inspect model cost JSON, $/M tokens)."
    )
    parser.add_argument(
        "--out", type=Path, help="New or empty output folder (default: a new one under aim-runs/)."
    )
    args = parser.parse_args(argv)

    config, base = load_config(args.config)
    update: dict[str, Any] = {}
    margs = dict(item.split("=", 1) for item in args.model_arg)
    if args.models:
        names = [m.strip() for m in args.models.split(",") if m.strip()]
        update["models"] = [ModelEntry(name=m, args=margs) for m in names]
    if args.epochs is not None:
        update["epochs"] = args.epochs
    if args.cost_limit is not None:
        update["cost_limit_usd"] = args.cost_limit
    try:
        config = RunConfig.model_validate({**config.model_dump(), **update})
        setting = build_setting(config, base, scenarios=args.scenarios)
        prices = load_prices(args.prices)
    except (ValueError, OSError) as error:  # a bad config or price file: say so, run nothing
        print(f"REFUSED: {error}")
        return 2
    plan = make_plan(config, setting, prices)
    print(format_plan(plan), flush=True)
    if args.dry_run:
        print("Dry run: nothing was called.")
        return 0 if not plan.problems else 2
    if plan.problems:
        return 2
    try:
        out = args.out or default_root() / new_run_id(args.config.stem)
    except ValueError as error:  # the default folder would be inside the source tree
        print(f"REFUSED: {error}")
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} is not empty; give a new --out folder (runs are never mixed).")
        return 2
    try:
        results = execute(config, setting, plan, prices, out)
    except RunRefused as refused:
        print(f"REFUSED: {refused}")
        return 2
    print(f"Wrote {out / 'summary.md'}")
    did_not_run = [name for name, r in results.items() if not isinstance(r, audit.AuditReport)]
    if did_not_run:
        print(f"Did not complete: {', '.join(did_not_run)} (see summary.md)")
    failed = any(isinstance(r, audit.AuditReport) and r.failed_checks for r in results.values())
    return 1 if failed or did_not_run else 0


if __name__ == "__main__":
    sys.exit(main())
