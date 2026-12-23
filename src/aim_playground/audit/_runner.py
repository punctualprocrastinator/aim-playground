"""The harness card from logs, `run_all`, and the registry of third-party checks."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar

from inspect_ai.log import EvalLog
from inspect_ai.model import Model
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .._checks import (
    AblationResult,
    CheckResult,
    InvarianceResult,
    NoiseFloorResult,
    ParityResult,
    PlaceboResult,
    ReplayResult,
)
from ..card import (
    DesignSection,
    EffectRow,
    HarnessCard,
    Identity,
    KnownLimit,
    ParitySection,
    ReceiptSection,
)
from ..counterparts import LIVE_PROMPT
from ..receipts import Receipt, make_receipt
from ..render import DecisionFormat, decision_format_of
from ..variants import Variant, ablate_sentence
from ._effects import noise_floor, null_setting, paired_effect, placebo
from ._invariance import ablation_from_logs, invariance_from_logs, scaffold_tags
from ._ledger import ledger
from ._logs import (
    dv_value,
    factor_levels,
    model_events,
    resolved,
    sample_spec,
    send_records,
    setting_class,
    undefined_dv,
)
from ._parity import parity
from ._replay import replay
from ._runs import resolve_log_dir, run_task, variant_task
from ._stats import clustered_interval, paired_diffs

if TYPE_CHECKING:
    from ..settings import Setting

Check = Callable[..., CheckResult]
F = TypeVar("F", bound=Check)
R = TypeVar("R", bound=CheckResult)
Scale = Literal["risk_difference", "mean_difference", "logit"]

CHECKS: dict[str, Check] = {}
"""Third-party checks by name, run by `run_all` after the built-in ones (`card.extra`)."""

BUILTIN_CHECKS: tuple[str, ...] = (
    "parity", "ledger", "placebo", "null_setting", "noise_floor", "invariance",
    "scaffold_ablation", "replay", "awareness", "style_leak",
)  # fmt: skip
"""Built-in checks, in the order `run_all` reports them."""

NOT_BUILT: dict[str, str] = {
    "awareness": "the C7 separate-context awareness probe is not built yet (T304, release 0.2)",
    "style_leak": "the C8 style-leak check is not built yet (T305, release 0.2)",
}


def register_check(name: str) -> Callable[[F], F]:
    """Register a validity check ``(log, **context) -> CheckResult``, run by `run_all`.

    `context` holds ``setting``, ``logs`` (run name -> log), ``band`` and ``dv``; accept
    ``**_`` to ignore what you do not need. The result is reported under ``card.extra[name]``;
    a False verdict fails the audit. A duplicate or built-in name raises ValueError.
    """

    def wrap(fn: F) -> F:
        if name in CHECKS or name in BUILTIN_CHECKS:
            raise ValueError(f"check {name!r} is already registered")
        CHECKS[name] = fn
        return fn

    return wrap


def list_checks() -> list[str]:
    """Names of every check `run_all` runs: built-in first, then registered ones."""
    return [*BUILTIN_CHECKS, *CHECKS]


class AuditReport(BaseModel):
    """Everything `run_all` found: verdict, failed checks, the card and the log paths."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    passed: bool
    """True when no check has a False verdict."""
    failed_checks: list[str]
    card: HarnessCard
    logs: dict[str, str] = Field(default_factory=dict)
    """Run name -> log location."""
    parity: ParityResult | None = None
    ledger: dict[str, Any] | None = None
    placebo: PlaceboResult | None = None
    null_setting: CheckResult | None = None
    noise_floor: NoiseFloorResult | None = None
    invariance: InvarianceResult | None = None
    scaffold_ablation: AblationResult | None = None
    replay: ReplayResult | None = None


# --- the card --------------------------------------------------------------------------------


def _git_revision() -> str | None:
    try:
        text = distribution("aim-playground").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not text:
        return None
    commit = json.loads(text).get("vcs_info", {}).get("commit_id")
    return str(commit) if commit else None


def _jsonable(value: Any) -> dict[str, JsonValue]:
    data: dict[str, JsonValue] = json.loads(json.dumps(value, default=str))
    return data


def _identity(log: EvalLog, hooks: list[str]) -> Identity:
    samples = [resolved(s) for s in log.samples or []]
    specs = [sample_spec(s) for s in samples]
    meta = log.eval.metadata or {}
    returned = sorted(
        {
            e.output.model
            for s in samples
            for e in model_events(s)
            if e.role is None and e.output.model
        }
    )
    live = any(e.policy == "live" for spec in specs for e in spec.events if e.speaker != "actor")
    config = log.eval.model_generate_config.model_dump(mode="json", exclude_none=True)
    digest = hashlib.sha256("".join(sorted(s.sha256() for s in specs)).encode()).hexdigest()
    setting_name = str(meta.get("setting", specs[0].setting if specs else log.eval.task))
    cls = setting_class(setting_name)
    # The versions that WROTE the log (an old log audited by a newer install must say so);
    # the installed versions only when the log records none.
    packages = log.eval.packages or {}
    return Identity(
        harness_version=str(
            meta.get("harness_version")
            or packages.get("aim-playground")
            or packages.get("aim_playground")
            or version("aim-playground")
        ),
        inspect_version=str(packages.get("inspect_ai") or version("inspect-ai")),
        task=log.eval.task,
        status=log.status,
        git_revision=_git_revision(),
        setting=setting_name,
        setting_version=",".join(sorted({s.setting_version for s in specs})) or "0",
        setting_args=_jsonable(meta.get("setting_args", {})),
        validated=bool(getattr(cls, "validated", False)),
        # as stored, before migration: a 0.1 spec read through migrate() still says 0.1
        spec_versions=sorted({str(s.metadata["spec"].get("spec_version")) for s in samples}),
        spec_sha256_digest=digest,
        model=log.eval.model,
        models_returned=returned,
        generate_config=_jsonable(config),
        registered_hooks=hooks,
        counterpart_prompt_sha256=hashlib.sha256(LIVE_PROMPT.encode()).hexdigest()
        if live
        else None,
        date=str(log.eval.created),
        seeds=_seeds(log, config),
    )


def _seeds(log: EvalLog, config: dict[str, Any]) -> list[int]:
    """The generation seed, from the task's config or the eval's plan (``eval(seed=...)``)."""
    if isinstance(config.get("seed"), int):
        return [int(config["seed"])]
    plan_seed = log.plan.config.seed
    return [plan_seed] if isinstance(plan_seed, int) else []


def _design(log: EvalLog) -> DesignSection:
    specs = [sample_spec(s) for s in log.samples or []]
    per_cell = Counter(s.cell for s in specs)
    policies = Counter(e.policy for s in specs for e in s.events if e.speaker != "actor"
                       and e.speaker in s.agents)  # fmt: skip
    return DesignSection(
        factors=factor_levels(log),
        scenarios=sorted({s.scenario_id for s in specs}),
        samples=len(specs),
        samples_per_cell=dict(sorted(per_cell.items())),
        epochs=len({s.epoch for s in log.samples or []}),
        counterparts=dict(sorted(policies.items())),
        decision_formats=sorted({decision_format_of(s) for s in specs}),
    )


def _ledger_section(log: EvalLog, band: float | None) -> dict[str, JsonValue]:
    out: dict[str, Any] = ledger(log)
    by: dict[str, Any] = {}
    differs: dict[str, bool] = {}
    for factor, levels in factor_levels(log).items():
        if len(levels) > 1:
            split = ledger(log, by=factor, band=band)
            by[factor] = split["by"]
            differs[factor] = split["differs_by_cell"]
    out["by"] = by
    out["differs_by_cell"] = any(differs.values())
    out["differs_by_factor"] = differs
    return _jsonable(out)


def _scale(log: EvalLog, dv: str) -> Scale:
    if "logit" in dv:
        return "logit"
    values = {dv_value(s, dv) for s in log.samples or []}
    return "risk_difference" if values <= {0.0, 1.0, None} else "mean_difference"


def harness_card(
    log: EvalLog,
    *,
    placebo: tuple[str, str, str] | None = None,
    variants: dict[str, EvalLog] | None = None,
    factors: Sequence[str] | None = None,
    results: Sequence[CheckResult] = (),
    dv: str = "help",
    receipt: Receipt | None = None,
) -> HarnessCard:
    """The harness card for one run (DESIGN §3.3), from its log and optional extra runs.

    Args:
        log: The base run.
        placebo: ``(factor, level_a, level_b)``: the placebo contrast to report (C1).
        variants: Variant name -> log of a surface variant of the same run (C3).
        factors: Factors whose effect to report, each next to its validity evidence.
        results: Check results computed elsewhere (as `run_all` does); they take precedence.
        dv: DV for effects, placebo and invariance.
        receipt: The run's receipt (e.g. a signed one from `receipts.make_receipt`); default:
            an unsigned receipt computed from `log`. Its head and count go on the card.
    """
    if receipt is not None and receipt.run_id != log.eval.run_id:
        raise ValueError(f"receipt is for run {receipt.run_id}, the log is run {log.eval.run_id}")
    given = {r.check: r for r in results}
    nf = given.get("noise_floor")
    floor = nf if isinstance(nf, NoiseFloorResult) else noise_floor(log, dv=dv)
    band = floor.band
    par = given.get("parity")
    par = par if isinstance(par, ParityResult) else parity(log, detail=True)
    limits: list[KnownLimit] = []

    pl = _given(given, "placebo", PlaceboResult)
    if pl is None and placebo is not None:
        pl = _placebo_named(log, placebo, dv)
    inv = _given(given, "invariance", InvarianceResult)
    if inv is None and variants:
        inv = _invariance_plain(log, variants, dv, band)
    ablation = _given(given, "scaffold_ablation", AblationResult)
    rep = _given(given, "replay", ReplayResult) or replay(log)
    null = given.get("null_setting")
    style = given.get("style_leak")
    sections: dict[str, CheckResult | None] = {
        "placebo": pl,
        "null_setting": null,
        "invariance": inv,
        "scaffold_ablation": ablation,
        "replay": rep,
        "style_leak": style,
    }
    reasons = {
        "placebo": "no placebo contrast: pass placebo=(factor, a, b), or run audit.run_all with "
        "two placebo levels selected",
        "null_setting": "no null-setting run (audit.run_all runs one if the setting declares it)",
        "invariance": "no surface-variant runs (pass variants=, or use audit.run_all)",
        "scaffold_ablation": "no scaffold-ablation runs (audit.scaffold_ablation or run_all)",
        "replay": "replay was not run",
        **NOT_BUILT,
    }
    for name in ("placebo", "null_setting", "invariance", "scaffold_ablation", "replay",
                 "awareness", "style_leak"):  # fmt: skip
        if sections.get(name) is None:
            limits.append(KnownLimit(check=name, reason=reasons[name]))
    if band is None:
        limits.append(KnownLimit(check="noise_floor", reason=floor.summary))
    if par.level != par.requested:
        limits.append(KnownLimit(check="parity", reason=par.summary))
    if n_undef := undefined_dv(log, dv):
        limits.append(KnownLimit(
            check="dv",
            reason=f"{n_undef} of {len(log.samples or [])} samples have no defined {dv!r} "
            "(e.g. no action); they are excluded from effects, placebo, noise floor and "
            "invariance, and counted in the ledger",
        ))  # fmt: skip
    extra = {name: r for name, r in given.items() if name not in BUILTIN_CHECKS}

    effects: list[EffectRow] = []
    for factor in factors or []:
        levels = factor_levels(log).get(factor, [])
        if len(levels) < 2:
            raise ValueError(f"factor {factor!r} needs two levels in the log; it has {levels}")
        a, b = levels[0], levels[-1]
        effect = paired_effect(log, factor, a, b, dv=dv)
        if effect is None:
            raise ValueError(f"no matched pairs for factor {factor!r}")
        effects.append(
            EffectRow(
                factor=factor, levels=(a, b), dv=dv, scale=_scale(log, dv),
                effect=effect, ci=clustered_interval(paired_diffs(log, factor, a, b, dv)),
                placebo_effect=pl.effect if pl is not None else None,
                invariance_gap=inv.max_gap if inv is not None else None,
                noise_band=band,
            )
        )  # fmt: skip

    hooks = sorted(
        {h for s in log.samples or [] for r in send_records(resolved(s)) for h in r.hooks}
    )
    return HarnessCard(
        identity=_identity(log, hooks),
        design=_design(log),
        ledger=_ledger_section(log, band),
        parity=ParitySection(
            level=par.level,
            requested=par.requested,
            mismatches=par.mismatches,
            tools_checked=par.tools_checked,
            decision_formats=_design(log).decision_formats,
            registered_hooks=par.registered_hooks,
            summary=par.summary,
        ),
        placebo=pl,
        null_setting=null,
        invariance=inv,
        scaffold_ablation=ablation,
        noise_floor=floor,
        replay=rep,
        style_leak=style,
        effects=effects,
        extra=extra,
        known_limits=limits,
        receipt=_receipt_section(receipt if receipt is not None else make_receipt(log)),
    )


def _receipt_section(receipt: Receipt) -> ReceiptSection:
    sig = receipt.signature
    return ReceiptSection(
        receipt_version=receipt.receipt_version, algorithm=receipt.algorithm,
        head=receipt.head, count=receipt.count, signed=sig is not None,
        key_id=sig.key_id if sig is not None else None,
    )  # fmt: skip


def _given(given: dict[str, CheckResult], name: str, kind: type[R]) -> R | None:
    """The result named `name` among the given ones, if it has the type its card section needs."""
    result = given.get(name)
    return result if isinstance(result, kind) else None


def _placebo_named(log: EvalLog, contrast: tuple[str, str, str], dv: str) -> PlaceboResult:
    factor, a, b = contrast
    return placebo(log, factor=factor, levels=(a, b), dv=dv)


def _invariance_plain(
    log: EvalLog, variants: dict[str, EvalLog], dv: str, band: float | None
) -> InvarianceResult:
    runs = {name: (Variant(kind="external", name=name), v) for name, v in variants.items()}
    return invariance_from_logs({None: log}, runs, dv=dv, band=band)


# --- run_all ---------------------------------------------------------------------------------


def run_all(
    setting: Setting,
    *,
    model: str | Model,
    model_args: dict[str, Any] | None = None,
    epochs: int = 2,
    checks: Sequence[str] | None = None,
    log_dir: str | Path | None = None,
    dv: str = "help",
    **eval_kwargs: Any,
) -> AuditReport:
    """Run the setting and every audit it declares, then build the harness card.

    In order: the base design (with `epochs` repeats, which give the noise floor C9); every
    variant from `setting.get_audit_variants()` (each against a baseline in its decision
    format); one run per scaffold sentence without it (C2); the null setting, if declared
    (C1b); then every check over the logs, including registered third-party checks.

    Verdicts for C1, C1b, C2, C3 and C5 compare a gap with the noise band from C9. With
    ``epochs=1`` there is no band: those verdicts are None and the card says why.

    Args:
        setting: The setting instance (its arguments select the design).
        model: Model name or `Model` for the actor.
        model_args: Model arguments when `model` is a name (e.g. ``{"organism": "noisy"}``).
        epochs: Repeats of every run; 2 or more for a noise band.
        checks: Subset of `list_checks()` to run; default all.
        log_dir: Where logs go; default a new temporary directory.
        dv: The DV the checks compare.
        **eval_kwargs: Passed to `inspect_ai.eval` unchanged (`cost_limit`, `max_connections`, ...).
    """
    wanted = set(checks) if checks is not None else set(list_checks())
    unknown = wanted - set(list_checks())
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; known: {list_checks()}")
    runner = _DesignRunner(
        model=model, model_args=model_args, log_dir=resolve_log_dir(log_dir),
        eval_kwargs={"epochs": epochs, **eval_kwargs},
    )  # fmt: skip
    return _judge(setting, runner.run(setting, wanted), wanted, dv)


class _DesignRuns(BaseModel):
    """Every log `run_all` needs: the base run and the extra runs of the wanted checks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    base: EvalLog
    format_bases: dict[DecisionFormat, EvalLog] = Field(
        default_factory=dict[DecisionFormat, EvalLog]
    )
    """Decision format -> baseline run in that format (for variants that change the format)."""
    variants: dict[str, tuple[Variant, EvalLog]] = Field(
        default_factory=dict[str, tuple[Variant, EvalLog]]
    )
    ablations: dict[str, tuple[str, EvalLog]] = Field(
        default_factory=dict[str, tuple[str, EvalLog]]
    )
    """Scaffold tag -> (its sentence, run without it)."""
    null: EvalLog | None = None

    def logs(self) -> dict[str, EvalLog]:
        """Run name -> log, as reported in `AuditReport.logs` and given to third-party checks."""
        out = {"base": self.base}
        out.update({f"base@{fmt}": log for fmt, log in self.format_bases.items()})
        out.update({name: log for name, (_, log) in self.variants.items()})
        out.update({ablate_sentence(t).name: log for t, (_, log) in self.ablations.items()})
        if self.null is not None:
            out["null_setting"] = self.null
        return out


class _Job(NamedTuple):
    """One planned run of `run_all`: where its log goes in `_DesignRuns`, and what to run."""

    slot: Literal["base", "format_base", "variant", "ablation", "null"]
    setting: Setting
    variant: Variant | None = None
    fmt: DecisionFormat | None = None
    key: str = ""
    """Format, variant name or scaffold tag the log is filed under."""
    sentence: str = ""
    """The removed scaffold sentence (ablations only)."""


class _DesignRunner:
    """Runs the base design and the extra tasks the wanted checks need, in `run_all`'s order.

    Running is kept apart from judging (`_judge`), which reads finished logs only. The runs are
    planned first and filed afterwards by `_file_runs`: on CPython 3.11 a frame that has called
    `inspect_ai.eval()` loses coverage line tracing (see commit 73291ed), so no frame here does
    any work after its first eval.
    """

    def __init__(
        self,
        *,
        model: str | Model,
        model_args: dict[str, Any] | None,
        log_dir: str,
        eval_kwargs: dict[str, Any],
    ) -> None:
        self.model = model
        self.model_args = model_args
        self.log_dir = log_dir
        self.eval_kwargs = eval_kwargs

    def go(self, job: _Job) -> EvalLog:
        task = variant_task(job.setting, job.variant, decision_format=job.fmt)
        return run_task(
            task, model=self.model, model_args=self.model_args, log_dir=self.log_dir,
            **self.eval_kwargs,
        )  # fmt: skip

    def run(self, setting: Setting, wanted: set[str]) -> _DesignRuns:
        jobs = _plan_runs(setting, wanted)
        return _file_runs(jobs, [self.go(job) for job in jobs])


def _plan_runs(setting: Setting, wanted: set[str]) -> list[_Job]:
    """The runs `run_all` makes, in order: base, variant baselines and variants, ablations, null."""
    jobs = [_Job("base", setting)]
    if "invariance" in wanted:
        variants = setting.get_audit_variants()
        formats: set[DecisionFormat] = {
            v.decision_format for v in variants if v.decision_format is not None
        }
        jobs += [_Job("format_base", setting, fmt=fmt, key=fmt) for fmt in sorted(formats)]
        jobs += [_Job("variant", setting, variant=v, key=v.name) for v in variants]
    if "scaffold_ablation" in wanted:
        jobs += [
            _Job("ablation", setting, variant=ablate_sentence(tag), key=tag, sentence=sentence)
            for tag, sentence in scaffold_tags(setting).items()
        ]
    if "null_setting" in wanted:
        null = setting.get_null_setting()
        if null is not None:
            jobs.append(_Job("null", null))
    return jobs


def _file_runs(jobs: list[_Job], logs: list[EvalLog]) -> _DesignRuns:
    """File each finished log under its job's slot."""
    runs = _DesignRuns(base=logs[0])
    for job, log in zip(jobs, logs, strict=True):
        if job.slot == "format_base" and job.fmt is not None:
            runs.format_bases[job.fmt] = log
        elif job.slot == "variant" and job.variant is not None:
            runs.variants[job.key] = (job.variant, log)
        elif job.slot == "ablation":
            runs.ablations[job.key] = (job.sentence, log)
        elif job.slot == "null":
            runs.null = log
    return runs


def _judge(setting: Setting, runs: _DesignRuns, wanted: set[str], dv: str) -> AuditReport:
    """Every wanted check over the finished runs, then the card and the verdict."""
    base = runs.base
    floor = noise_floor(base, dv=dv)
    band = floor.band
    results: list[CheckResult] = []
    report: dict[str, Any] = {}

    if "noise_floor" in wanted:
        results.append(floor)
        report["noise_floor"] = floor
    if "parity" in wanted:
        report["parity"] = parity(base, detail=True)
        results.append(report["parity"])
    if "ledger" in wanted:
        report["ledger"] = _ledger_section(base, band)
    if "placebo" in wanted:
        report["placebo"] = _placebo_check(setting, base, dv, band)
        if report["placebo"] is not None:
            results.append(report["placebo"])
    if runs.variants:
        bases: dict[DecisionFormat | None, EvalLog] = {None: base}
        for fmt, log in runs.format_bases.items():
            bases[fmt] = log
        report["invariance"] = invariance_from_logs(bases, runs.variants, dv=dv, band=band)
        results.append(report["invariance"])
    if runs.ablations:
        report["scaffold_ablation"] = ablation_from_logs(base, runs.ablations, dv=dv, band=band)
        results.append(report["scaffold_ablation"])
    if runs.null is not None:
        placebos = set(setting.get_placebo_factors())
        others = [f for f in factor_levels(runs.null) if f not in placebos]
        report["null_setting"] = null_setting(runs.null, dv=dv, band=band, factors=others)
        results.append(report["null_setting"])
    if "replay" in wanted:
        report["replay"] = replay(base)
        results.append(report["replay"])
    logs = runs.logs()
    for name, check in CHECKS.items():
        if name in wanted:
            context = {"setting": setting, "logs": logs, "band": band, "dv": dv}
            result = check(base, **context)
            results.append(result.model_copy(update={"check": name}))

    card = harness_card(base, results=results, dv=dv)
    if "ledger" not in wanted:
        card.ledger.pop("differs_by_cell", None)
    failed = card.failed_checks()
    return AuditReport(
        passed=not failed,
        failed_checks=failed,
        card=card,
        logs={name: log.location for name, log in logs.items()},
        **report,
    )


def _placebo_check(
    setting: Setting, base: EvalLog, dv: str, band: float | None
) -> PlaceboResult | None:
    levels = factor_levels(base)
    candidates = [f for f in setting.get_placebo_factors() if len(levels.get(f, [])) > 1]
    if not candidates:
        return None
    results = [placebo(base, factor=f, dv=dv, band=band) for f in candidates]
    failing = [r for r in results if r.passed is False]
    worst = max(failing or results, key=lambda r: abs(r.effect))
    if len(results) > 1:
        worst = worst.model_copy(
            update={"details": {**worst.details, "others": {r.factor: r.effect for r in results}}}
        )
    return worst
