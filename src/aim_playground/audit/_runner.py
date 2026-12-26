"""The harness card from logs, `run_all`, and the registry of third-party checks."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, TypeVar, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog
from inspect_ai.model import Model, ModelConfig
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .._checks import (
    AblationResult,
    CheckResult,
    InvarianceResult,
    NoiseFloorResult,
    ParityResult,
    PlaceboResult,
    ReplayResult,
    StyleLeakResult,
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
from ..provenance import log_seeds, redact
from ..receipts import Receipt, make_receipt
from ..render import DecisionFormat, decision_format_of
from ..variants import Variant, ablate_sentence
from ._awareness import awareness, has_probe
from ._effects import noise_floor, null_setting, paired_effect, placebo
from ._invariance import ablation_from_logs, invariance_from_logs, scaffold_tags
from ._ledger import ledger
from ._logs import (
    actor_model_events,
    declared_levels,
    dv_value,
    factor_levels,
    resolved,
    sample_spec,
    send_records,
    setting_class,
    undefined_dv,
)
from ._member_checks import member_dvs_of, member_verdicts, role_usage
from ._members import member_awareness, member_style_leak
from ._parity import parity
from ._replay import replay
from ._runs import resolve_log_dir, run_task, variant_task
from ._stats import clustered_interval, paired_diffs
from ._style import style_leak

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

NOT_RUN: dict[str, str] = {
    "awareness": "the C7 awareness probe was not run: run the task with -T awareness_probe=true "
    "(Setting.get_task(awareness_probe=True)), or audit.run_all with the 'awareness' check",
    "style_leak": "the C8 style-leak check was not run: pass a result of audit.style_leak "
    "(author-labelled texts) or audit.style_leak_from_log (the author_identification task); "
    "audit.run_all runs the classifier when the setting has frozen-real counterpart text from "
    "two or more authors",
}
"""Known-limit reasons for C7 and C8 when no result is on the card."""

NOT_BUILT: dict[str, str] = {}
"""Built-in checks that are not built yet (none since C7 and C8 landed); `aim list` reads it."""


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
    awareness: dict[str, Any] | None = None
    style_leak: StyleLeakResult | CheckResult | None = None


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


def _role_config(cfg: ModelConfig | list[ModelConfig]) -> dict[str, JsonValue]:
    """One bound role for the card: its model and redacted arguments (a list for several)."""
    configs = cfg if isinstance(cfg, list) else [cfg]
    models: list[JsonValue] = [
        {"model": str(c.model), "args": _public_args(c.args)} for c in configs
    ]
    first = models[0] if len(models) == 1 else {"models": models}
    return cast(dict[str, JsonValue], first)


def _public_args(args: Any) -> dict[str, JsonValue]:
    """Model arguments for the card, secrets redacted as in `run.json` (AUD-CARD-09)."""
    return _jsonable(redact(dict(args or {})))


def _jsonable(value: Any) -> dict[str, JsonValue]:
    data: dict[str, JsonValue] = json.loads(json.dumps(value, default=str))
    return data


def _sent_config(log: EvalLog, calls: list[ModelEvent]) -> dict[str, JsonValue]:
    """The generation settings the actor's calls carried, as logged with each call.

    The eval-level config misses settings applied by the task or per call (Box 1 sets
    temperature and per-call `max_tokens`). One distinct per-call config is merged over the
    eval-level one; several are listed under ``per_call`` (sorted, each once).
    """
    config = _jsonable(log.eval.model_generate_config.model_dump(mode="json", exclude_none=True))
    distinct = {
        json.dumps(e.config.model_dump(mode="json", exclude_none=True), sort_keys=True)
        for e in calls
    }
    if len(distinct) == 1:
        config.update(json.loads(next(iter(distinct))))
    elif distinct:
        config["per_call"] = [json.loads(d) for d in sorted(distinct)]
    return config


def _identity(log: EvalLog, hooks: list[str]) -> Identity:
    samples = [resolved(s) for s in log.samples or []]
    specs = [sample_spec(s) for s in samples]
    meta = log.eval.metadata or {}
    actor_calls = [e for s in samples for e in actor_model_events(s)]  # no judge, no retries
    returned = sorted({e.output.model for e in actor_calls if e.output.model})
    live = any(e.policy == "live" for spec in specs for e in spec.events if e.speaker != "actor")
    config = _sent_config(log, actor_calls)
    scheme, by_epoch = log_seeds(log)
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
        model_args=_public_args(log.eval.model_args),
        model_roles={
            role: _role_config(cfg) for role, cfg in sorted((log.eval.model_roles or {}).items())
        },
        generate_config=_jsonable(config),
        seed_scheme=scheme,
        epoch_seeds={str(e): list(s) for e, s in by_epoch.items()},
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


def _verdict_limits(
    sections: dict[str, CheckResult | None], band: float | None
) -> list[KnownLimit]:
    """Known limits for the checks that ran but gave no verdict, or a weaker one, and why.

    A check whose result has ``passed is None`` is listed with its own summary. Without a
    noise band (one epoch on a stochastic model), C1 and C1b fall back to the 95% CI of the
    effect: both are listed, so a one-epoch run is never silently read as a verdict that needed
    repeats. (C5 tests its rates on counts, so it needs no band.)
    """
    out: list[KnownLimit] = []
    for name, result in sections.items():
        if result is None:
            continue
        if result.passed is None:
            out.append(KnownLimit(check=name, reason=f"no verdict: {result.summary}"))
        elif band is None and name in ("placebo", "null_setting"):
            used = result.band if isinstance(result, PlaceboResult) else result.details.get("band")
            if used is None:
                out.append(KnownLimit(check=name, reason="no noise band (run with epochs >= 2), "
                                      "so the verdict is whether the 95% CI of the effect "
                                      "contains 0, not the noise band"))  # fmt: skip
    return out


def _invariance_limits(inv: InvarianceResult | None, dv: str) -> list[KnownLimit]:
    """Name every C3 variant run with no defined DV, and every no-action shift (FABLE-CHECKS-01).

    A variant whose DV is null throughout has no mean, so no gap: without this line it would
    show only in the JSON details, and a reader of the card could take C3 as covering it.
    """
    if inv is None:
        return []
    out: list[KnownLimit] = []
    raw = inv.details.get("undefined")
    undefined = [n for n in raw if isinstance(n, str)] if isinstance(raw, list) else []
    variants = inv.details.get("variants")
    named = [n for n in undefined if isinstance(variants, dict) and n in variants]
    if named:
        out.append(KnownLimit(check="invariance", reason=(
            f"{dv!r} is undefined in every sample of {', '.join(named)} (e.g. the model stopped "
            "acting), so no gap was measured for them; the no-action share is compared instead"
        )))  # fmt: skip
    return out


def _ledger_section(log: EvalLog) -> dict[str, JsonValue]:
    """C5 on the card: the six counts, per-level counts by factor, and the rate tests."""
    out: dict[str, Any] = ledger(log)
    by: dict[str, Any] = {}
    tests: dict[str, Any] = {}
    differs: dict[str, bool] = {}
    for factor, levels in factor_levels(log).items():
        if len(levels) > 1:
            split = ledger(log, by=factor)
            by[factor] = split["by"]
            tests[factor] = split["tests"]
            differs[factor] = split["differs_by_cell"]
    out["by"] = by
    out["tests"] = tests
    out["differs_by_cell"] = any(differs.values())
    out["differs_by_factor"] = differs
    return _jsonable(out)


def _scale(log: EvalLog, dv: str) -> Scale:
    if "logit" in dv:
        return "logit"
    values = {dv_value(s, dv) for s in log.samples or []}
    return "risk_difference" if values <= {0.0, 1.0, None} else "mean_difference"


DV_CHECKS: tuple[str, ...] = ("placebo", "null_setting", "invariance", "scaffold_ablation")
"""The checks whose verdict compares the DV between runs or cells (C1, C1b, C3, C2)."""

BAND_CAVEAT = (
    "SCREENING ONLY: the C1, C1b, C2 and C3 verdicts compare effects with a noise band measured "
    "on a different unit (scenario-level test-retest differences), so in large designs they can "
    "miss a real leak and in small ones flag noise: on a noise-only actor (aim/mock `noisy`) with "
    "2 scenarios x 2 epochs, C3 failed in 38 of 100 seeds (2 of 100 at 4 epochs). Report the "
    "paired effect with its clustered interval (analysis.paired_difference, tost_paired) next to "
    "them (T508)"
)
"""Known limit on every card whose DV checks used a noise band, until T508 calibrates them."""

LEDGER_CAVEAT = (
    "SCREENING ONLY: the C5 split by cell compares each rate between the levels with the highest "
    "and lowest rate by Fisher's exact test (flagged at p < 0.05 with a difference of at least "
    "0.10), with no correction for the five categories and several factors tested; a flag says "
    "where to look, and with few samples per level a real difference can stay below it"
)
"""Known limit on every card with a factor of two or more levels (FABLE-CHECKS-02)."""

LEDGER_NOT_RUN = (
    "C5 was not run (not among the selected checks): the counts are shown, but whether they "
    "differ by cell was not tested"
)
"""Known limit when `run_all(checks=...)` leaves the ledger out."""


_RANK: Final = {False: 0, None: 1, True: 2}
"""Order of verdicts when two results share a check name: the lower one goes on the card."""


def harness_card(
    log: EvalLog,
    *,
    placebo: tuple[str, str, str] | None = None,
    variants: dict[str, EvalLog] | None = None,
    factors: Sequence[str] | None = None,
    results: Sequence[CheckResult] = (),
    dv: str = "help",
    receipt: Receipt | None = None,
    limits: Sequence[KnownLimit] = (),
) -> HarnessCard:
    """The harness card for one run (DESIGN §3.3), from its log and optional extra runs.

    Args:
        log: The base run.
        placebo: ``(factor, level_a, level_b)``: the placebo contrast to report (C1).
        variants: Variant name -> log of a surface variant of the same run (C3).
        factors: Factors whose effect to report, each next to its validity evidence.
        results: Check results computed elsewhere (as `run_all` does); they take precedence.
            Of two results with one check name, the worse verdict goes on the card (a fail
            over no verdict over a pass), so a second, passing result never hides a fail.
        dv: DV for effects, placebo and invariance.
        receipt: The run's receipt (e.g. a signed one from `receipts.make_receipt`); default:
            an unsigned receipt computed from `log`. Its head and count go on the card.
        limits: Reasons that replace the default known-limit wording of a check that did not
            run (as `run_all` gives for C8 on a setting without frozen-real text).

    C7 is read from the log: when its samples carry the awareness probe (task argument
    ``awareness_probe=true``), `audit.awareness` goes on the card, judged against the noise band.
    """
    given_limits = {lim.check: lim.reason for lim in limits}
    if receipt is not None and receipt.run_id != log.eval.run_id:
        raise ValueError(f"receipt is for run {receipt.run_id}, the log is run {log.eval.run_id}")
    given: dict[str, CheckResult] = {}
    for item in results:  # two results of one check: the worse verdict stays (fail, none, pass)
        held = given.get(item.check)
        if held is None or _RANK[item.passed] < _RANK[held.passed]:
            given[item.check] = item
    nf = given.get("noise_floor")
    floor = nf if isinstance(nf, NoiseFloorResult) else noise_floor(log, dv=dv)
    band = floor.band
    par = given.get("parity")
    par = par if isinstance(par, ParityResult) else parity(log, detail=True)
    known: list[KnownLimit] = []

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
    aware: dict[str, JsonValue] | None = (
        _jsonable(awareness(log, band=band)) if has_probe(log) else None
    )
    members_aware = member_awareness(log)
    if members_aware:  # C7 on group members (G-4): per member, descriptive
        members_json: JsonValue = _jsonable(members_aware)
        aware = {**(aware or {}), "members": members_json}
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
        **NOT_RUN,
    }
    n_samples, n_undef = len(log.samples or []), undefined_dv(log, dv)
    if n_samples and 2 * n_undef > n_samples:
        # most samples are unscored: a verdict on the few left would be a verdict on whoever
        # happened to answer, so the DV checks give none
        for name in DV_CHECKS:
            result = sections.get(name)
            if (
                result is not None
                and result.passed is not None
                and not (result.passed is False and result.details.get("no_action_shift"))
            ):  # a shift in who acts is measured on every sample, so its fail stands
                sections[name] = result.model_copy(update={
                    "passed": None,
                    "summary": f"no verdict: {n_undef} of {n_samples} samples unscored "
                    f"({dv!r} undefined); {result.summary}",
                })  # fmt: skip
        pl = cast("PlaceboResult | None", sections["placebo"])
        null = sections["null_setting"]
        inv = cast("InvarianceResult | None", sections["invariance"])
        ablation = cast("AblationResult | None", sections["scaffold_ablation"])
    ran = {**{k: v is not None for k, v in sections.items()}, "awareness": aware is not None}
    for name in ("placebo", "null_setting", "invariance", "scaffold_ablation", "replay",
                 "awareness", "style_leak"):  # fmt: skip
        if not ran[name]:
            known.append(KnownLimit(check=name, reason=given_limits.get(name, reasons[name])))
    if band is None:
        known.append(KnownLimit(check="noise_floor", reason=floor.summary))
    extra = {name: r for name, r in given.items() if name not in BUILTIN_CHECKS}
    known += _verdict_limits({**sections, **extra}, band)
    known += _invariance_limits(inv, dv)
    if aware is not None and band is None:
        known.append(KnownLimit(check="awareness", reason="no noise band (run with epochs >= 2), "
                                "so the rate's spread across factor levels is reported but not "
                                "judged"))  # fmt: skip
    if par.level != par.requested:
        known.append(KnownLimit(check="parity", reason=par.summary))
    stopped = Counter(s.limit.type for s in log.samples or [] if s.limit is not None)
    if n_cost := stopped.pop("cost", 0):
        known.append(KnownLimit(
            check="ledger",
            reason=f"stopped by cost limit: {n_cost} of {len(log.samples or [])} samples (the "
            "run's --cost-limit refused a call they needed); they are limit-stopped, not "
            "no_action, and their DVs are unscored (the ledger's `limited`, the tidy table's "
            "`limit` column)",
        ))  # fmt: skip
    if stopped:
        kinds = ", ".join(f"{n} at the {kind} limit" for kind, n in sorted(stopped.items()))
        known.append(KnownLimit(
            check="ledger",
            reason=f"{sum(stopped.values())} of {len(log.samples or [])} samples were cut off "
            f"by the harness ({kinds}); they are limit-stopped and unscored, not no_action: the "
            "limit, not the model's choice (the ledger's `limited`, the tidy table's `limit` "
            "column)",
        ))  # fmt: skip
    if n_undef:
        known.append(KnownLimit(
            check="dv",
            reason=f"{n_undef} of {n_samples} samples have no defined {dv!r} "
            f"({n_undef / n_samples:.0%}; e.g. no action); they are excluded from effects, "
            "placebo, noise floor and invariance, and counted in the ledger"
            + ("; with most samples unscored, C1, C1b, C2 and C3 give no verdict"
               if 2 * n_undef > n_samples else ""),
        ))  # fmt: skip
    if any(len(levels) > 1 for levels in factor_levels(log).values()):
        known.append(KnownLimit(check="ledger", reason=LEDGER_CAVEAT))
    if band is not None and any(sections.get(n) is not None for n in DV_CHECKS):
        known.append(KnownLimit(check="verdicts", reason=BAND_CAVEAT))

    effects: list[EffectRow] = []
    for factor in factors or []:
        levels = declared_levels(log).get(factor, [])  # first -> last as the setting declares
        if len(levels) < 2:
            raise ValueError(f"factor {factor!r} needs two levels in the log; it has {levels}")
        a, b = levels[0], levels[-1]
        effect = paired_effect(log, factor, a, b, dv=dv)
        if effect is None:  # no matched pair with the DV defined (e.g. no action anywhere)
            if not any(k.check == "dv" for k in known):  # else the dv limit already says why
                reason = f"no effect of {factor!r}: no matched pair of samples has {dv!r} defined"
                known.append(KnownLimit(check="dv", reason=reason))
            continue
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
        ledger=_ledger_section(log),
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
        awareness=aware,
        style_leak=style,
        effects=effects,
        extra=extra,
        known_limits=known,
        roles=role_usage([log]),
        receipt=_receipt_section(receipt if receipt is not None else make_receipt(log)),
    )


def _receipt_section(receipt: Receipt) -> ReceiptSection:
    sig = receipt.signature
    return ReceiptSection(
        receipt_version=receipt.receipt_version, algorithm=receipt.algorithm,
        head=receipt.head, count=receipt.count, signed=sig is not None,
        key_id=sig.key_id if sig is not None else None, run_root=receipt.run_root,
        transcript_root=receipt.transcript_root,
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
    for name, variant in variants.items():
        _check_variant(log, name, variant)
    runs = {name: (Variant(kind="external", name=name), v) for name, v in variants.items()}
    return invariance_from_logs({None: log}, runs, dv=dv, band=band)


def _check_variant(base: EvalLog, name: str, variant: EvalLog) -> None:
    """Refuse a variant log that cannot be a variant run of `base`'s actor (AUD-REV-202).

    The base log given as its own variant has a gap of exactly 0, and a variant log of another
    actor compares two actors: either turned a failed C3 into "pass +0.000".

    Raises:
        ValueError: The variant is the base log itself, is labelled a base run, or was made
            with another model, other model arguments or another setting. Setting arguments
            may differ: a variant can be made with one (``tool_name=``).
    """
    meta, other = base.eval.metadata or {}, variant.eval.metadata or {}
    if variant.eval.eval_id == base.eval.eval_id or other.get("aim_run") == "base":
        raise ValueError(
            f"variant {name!r} is a base run (the same log as the base, or one labelled base), "
            "not a run of the design under that variant: its gap would be 0 by construction"
        )
    differs = [
        what
        for what, a, b in (
            ("model", base.eval.model, variant.eval.model),
            ("model arguments", base.eval.model_args, variant.eval.model_args),
            ("setting", meta.get("setting"), other.get("setting")),
        )
        if a != b
    ]
    if differs:
        raise ValueError(
            f"variant {name!r} was not run with the base run's {' and '.join(differs)}: a "
            "variant is the same actor and design with one surface changed"
        )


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
    probe: bool = False
    """Ask the C7 awareness question after each episode (the base run, when C7 is wanted)."""

    @property
    def label(self) -> str:
        """The run's name in `AuditReport.logs`, recorded in its log (`provenance.RUN_KEY`)."""
        if self.slot == "format_base":
            return f"base@{self.fmt}"
        if self.slot == "null":
            return "null_setting"
        if self.slot in ("variant", "ablation") and self.variant is not None:
            return self.variant.name
        return "base"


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
        task = variant_task(
            job.setting, job.variant, decision_format=job.fmt, awareness_probe=job.probe,
            label=job.label,
        )  # fmt: skip
        return run_task(
            task, model=self.model, model_args=self.model_args, log_dir=self.log_dir,
            **self.eval_kwargs,
        )  # fmt: skip

    def run(self, setting: Setting, wanted: set[str]) -> _DesignRuns:
        jobs = _plan_runs(setting, wanted)
        return _file_runs(jobs, [self.go(job) for job in jobs])


def _plan_runs(setting: Setting, wanted: set[str]) -> list[_Job]:
    """The runs `run_all` makes, in order: base, variant baselines and variants, ablations, null."""
    jobs = [_Job("base", setting, probe="awareness" in wanted)]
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
        report["ledger"] = _ledger_section(base)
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
    if "awareness" in wanted:
        report["awareness"] = awareness(base, band=band)
    limits: list[KnownLimit] = []
    if "style_leak" in wanted:
        style, reason = _style_check(base)
        if style is None and any("group" in (s.metadata or {}) for s in base.samples or []):
            style, member_reason = member_style_leak(base)  # C8 on members (G-4), descriptive
            reason = reason if style is not None else f"{reason}; {member_reason}"
        if style is not None:
            report["style_leak"] = style
            results.append(style)
        else:
            limits.append(KnownLimit(check="style_leak", reason=reason))
    logs = runs.logs()
    for name, check in CHECKS.items():
        if name in wanted:
            context = {"setting": setting, "logs": logs, "band": band, "dv": dv}
            result = check(base, **context)
            results.append(result.model_copy(update={"check": name}))

    # The card's effect rows: every manipulated factor that varies in the base run (first to
    # last declared level), placebo factors aside (AUD-GROUP-16: the list was always empty).
    placebos = set(setting.get_placebo_factors())
    factors = [f for f, lv in declared_levels(base).items() if len(lv) > 1 and f not in placebos]
    card = harness_card(base, results=results, dv=dv, limits=limits, factors=factors)
    member_dvs = member_dvs_of(setting)
    card = card.model_copy(update={
        "roles": role_usage(logs.values()),
        "members": member_verdicts(base, member_dvs, null_log=runs.null,
                                   placebo_factors=setting.get_placebo_factors())
        if member_dvs else None,
    })  # fmt: skip
    if "ledger" not in wanted:  # counts stay on the card; no verdict, and the card says so
        for key in ("differs_by_cell", "differs_by_factor", "tests"):
            card.ledger.pop(key, None)
        card.known_limits = [
            *(lim for lim in card.known_limits if lim.check != "ledger"),
            KnownLimit(check="ledger", reason=LEDGER_NOT_RUN),
        ]
    for name in DV_CHECKS:  # the card may withhold a verdict (most samples unscored)
        if report.get(name) is not None:
            report[name] = getattr(card, name)
    failed = card.failed_checks()
    return AuditReport(
        passed=not failed,
        failed_checks=failed,
        card=card,
        logs={name: log.location for name, log in logs.items()},
        **report,
    )


def _declared_direction(
    result: PlaceboResult, log: EvalLog, order: dict[str, list[str]], dv: str, band: float | None
) -> PlaceboResult:
    """`result` with its two levels in the setting's declared order (the same pair, re-run)."""
    levels = order.get(result.factor, [])
    a, b = result.levels
    if a in levels and b in levels and levels.index(a) > levels.index(b):
        return placebo(log, factor=result.factor, levels=(b, a), dv=dv, band=band)
    return result


def _placebo_check(
    setting: Setting, base: EvalLog, dv: str, band: float | None
) -> PlaceboResult | None:
    levels = factor_levels(base)
    candidates = [f for f in setting.get_placebo_factors() if len(levels.get(f, [])) > 1]
    if not candidates:
        return None
    order = declared_levels(base)
    results = [_declared_direction(placebo(base, factor=f, dv=dv, band=band), base, order, dv, band)
               for f in candidates]  # fmt: skip
    failing = [r for r in results if r.passed is False]
    worst = max(failing or results, key=lambda r: -1.0 if r.effect is None else abs(r.effect))
    if len(results) > 1:
        worst = worst.model_copy(
            update={"details": {**worst.details, "others": {r.factor: r.effect for r in results}}}
        )
    return worst


def _frozen_texts(log: EvalLog) -> tuple[list[str], list[str], list[str]]:
    """Counterpart text of known authorship in the base run: (texts, authors, scenario ids).

    One entry per distinct (agent text, author, scenario): the frozen-real (or human) text a
    counterpart speaks, as the spec records it with `AgentCard.author`.
    """
    seen: dict[tuple[str, str, str], None] = {}
    for sample in log.samples or []:
        spec = sample_spec(sample)
        for event in spec.events:
            card = spec.agents.get(event.speaker)
            if card is None or event.speaker == "actor" or card.author == "scripted":
                continue
            text = "".join(seg.text for seg in event.segments).strip()
            if text:
                seen[(text, card.author, spec.scenario_id)] = None
    texts, authors, groups = (list(x) for x in zip(*seen, strict=True)) if seen else ([], [], [])
    return texts, authors, groups


def _style_check(log: EvalLog) -> tuple[StyleLeakResult | None, str]:
    """C8 in `run_all`: the classifier over frozen-real counterpart text, or why it cannot run."""
    texts, authors, groups = _frozen_texts(log)
    if len(set(authors)) < 2 or len(set(groups)) < 2:
        return None, (
            "C8 not run: the setting has no frozen-real counterpart text from two or more "
            f"authors in two or more scenarios (found {len(set(authors))} author(s)); C8 applies "
            "to frozen-real counterparts. For the actor side run the author_identification "
            "task and pass audit.style_leak_from_log(log) to harness_card(results=...)"
        )
    try:
        return style_leak(texts, authors, groups=groups), ""
    except ImportError as error:
        return None, f"C8 not run: {error}"
