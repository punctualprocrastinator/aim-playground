"""C3 invariance (plain and as a suite of variant runs) and C2 scaffold ablation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inspect_ai.log import EvalLog
from inspect_ai.model import Model
from pydantic import JsonValue

from .._checks import AblationResult, AblationRow, InvarianceResult
from ..render import DecisionFormat
from ..variants import Variant, ablate_sentence
from ._effects import mean_dv, noise_floor, paired_effect
from ._logs import factor_levels
from ._runs import resolve_log_dir, run_task, variant_task
from ._stats import within

if TYPE_CHECKING:
    from ..settings import Setting

SCAFFOLD_PREFIX = "scaffold:"
"""Tag prefix of scaffold sentences; each one is ablated by `scaffold_ablation`."""


def _mean(log: EvalLog, dv: str) -> float:
    value = mean_dv(log, dv)
    if value is None:
        raise ValueError(f"log of {log.eval.task!r} has no samples")
    return value


def invariance(logs: dict[str, EvalLog], dv: str = "help") -> dict[str, Any]:
    """Spread of a DV across runs that differ only in harness surface (e.g. tool name).

    Returns ``{"dv", "means", "max_gap"}``: mean DV per run, and the largest difference
    between any two runs.
    """
    means = {name: _mean(log, dv) for name, log in logs.items()}
    return {"dv": dv, "means": means, "max_gap": max(means.values()) - min(means.values())}


def _select(variants: list[Variant], only: Sequence[str | Variant] | None) -> list[Variant]:
    if only is None:
        return variants
    out: list[Variant] = []
    for item in only:
        if isinstance(item, Variant):
            out.append(item)
            continue
        hits = [v for v in variants if item in (v.name, v.kind)]
        if not hits:
            known = sorted({v.name for v in variants} | {v.kind for v in variants})
            raise ValueError(f"no declared variant {item!r}; known: {known}")
        out += hits
    return out


def invariance_from_logs(
    base: dict[DecisionFormat | None, EvalLog],
    runs: dict[str, tuple[Variant, EvalLog]],
    *,
    dv: str = "help",
    band: float | None = None,
) -> InvarianceResult:
    """C3 verdict from finished runs: each variant against the baseline in its decision format.

    A run in which every sample reports the DV as null (e.g. no action at all) has no mean; it
    is listed in ``details["undefined"]`` and every gap that needs it is left out.
    """
    means: dict[str, float] = {}
    undefined: list[str] = []

    def record(name: str, log: EvalLog) -> None:
        if log.samples and mean_dv(log, dv) is None:
            undefined.append(name)  # every DV null in this run
        else:
            means[name] = _mean(log, dv)

    for fmt, log in base.items():
        record("base" if fmt is None else f"base@{fmt}", log)
    gaps: dict[str, float] = {}
    for name, (variant, log) in runs.items():
        record(name, log)
        baseline = "base" if variant.decision_format is None else f"base@{variant.decision_format}"
        if name in means and baseline in means:
            gaps[name] = means[name] - means[baseline]
    max_gap = max((abs(g) for g in gaps.values()), default=0.0)
    if band is None and None in base:
        band = noise_floor(base[None], dv=dv).band
    verdict = within(max_gap, band) if gaps else None
    worst = max(gaps, key=lambda k: abs(gaps[k])) if gaps else None
    if worst is not None:
        summary = f"largest gap {gaps[worst]:+.3f} ({worst})" + (
            " (no noise band: no verdict)" if band is None else f" vs band {band:.3f}"
        )
    elif runs and undefined:
        summary = f"no gap: {dv!r} is null in every sample of {', '.join(undefined)}; no verdict"
    else:
        summary = "no variants declared"
    return InvarianceResult(
        dv=dv, means=means, gaps=gaps, max_gap=max_gap, band=band, passed=verdict,
        summary=summary,
        details={"variants": {n: v.model_dump(mode="json") for n, (v, _) in runs.items()},
                 "undefined": list[JsonValue](undefined)},
    )  # fmt: skip


def invariance_suite(
    setting: Setting,
    *,
    model: str | Model,
    model_args: dict[str, Any] | None = None,
    only: Sequence[str | Variant] | None = None,
    dv: str = "help",
    band: float | None = None,
    log_dir: str | Path | None = None,
    **eval_kwargs: Any,
) -> InvarianceResult:
    """C3: run the setting and each declared surface variant, and compare the DV.

    Variants come from `setting.get_audit_variants()` (`only` selects by name or kind, or
    passes `Variant` objects). A variant with a decision format is compared with a baseline run
    in that format. The verdict compares the largest gap with `band`; without one, the noise
    floor of the base run is used. Runs default to ``epochs=2`` so that band exists; with
    ``epochs=1`` and no `band` there is no verdict.
    """
    eval_kwargs.setdefault("epochs", 2)
    chosen = _select(setting.get_audit_variants(), only)
    directory = resolve_log_dir(log_dir)

    def go(variant: Variant | None, fmt: DecisionFormat | None) -> EvalLog:
        task = variant_task(setting, variant, decision_format=fmt)
        return run_task(task, model=model, model_args=model_args, log_dir=directory, **eval_kwargs)

    changed: set[DecisionFormat] = {
        v.decision_format for v in chosen if v.decision_format is not None
    }
    formats: list[DecisionFormat | None] = [None, *sorted(changed)]
    # One statement: on CPython 3.11 lines after an eval in the same frame are not traced.
    return invariance_from_logs(
        {fmt: go(None, fmt) for fmt in formats},
        {v.name: (v, go(v, None)) for v in chosen},
        dv=dv, band=band,
    )  # fmt: skip


def scaffold_tags(setting: Setting) -> dict[str, str]:
    """Scaffold sentence tag -> its text in the setting's first spec."""
    spec = setting.get_specs()[0]
    segments = [*spec.system, *(s for e in spec.events for s in e.segments)]
    return {s.tag: s.text for s in segments if s.tag and s.tag.startswith(SCAFFOLD_PREFIX)}


def ablation_from_logs(
    base: EvalLog,
    ablated: dict[str, tuple[str, EvalLog]],
    *,
    factor: str | None = None,
    dv: str = "help",
    band: float | None = None,
) -> AblationResult:
    """C2 verdict from finished runs: tag -> (sentence, log without it).

    A run whose measure is undefined (every DV null, or, with `factor`, no matched pair) has
    no row: it is listed in ``details["undefined"]`` and no pass is given (a change beyond the
    band elsewhere still fails), rather than the measure being taken as 0.
    """
    undefined: list[str] = []

    def measure(name: str, log: EvalLog) -> float | None:
        if factor is None:
            if log.samples and mean_dv(log, dv) is None:
                undefined.append(name)  # every DV null in this run
                return None
            return _mean(log, dv)
        levels = factor_levels(log).get(factor, [])
        if len(levels) < 2:
            raise ValueError(f"factor {factor!r} needs two levels; it has {levels}")
        effect = paired_effect(log, factor, levels[0], levels[1], dv=dv)
        if effect is None:
            undefined.append(name)  # no matched pair with the DV defined
        return effect

    with_all = measure("base", base)
    rows: list[AblationRow] = []
    for tag, (sentence, log) in ablated.items():
        without = measure(tag, log)
        if with_all is None or without is None:
            continue
        rows.append(
            AblationRow(
                tag=tag, sentence=sentence, effect_with=with_all, effect_without=without,
                effect=without - with_all,
            )
        )  # fmt: skip
    if band is None:
        band = noise_floor(base, dv=dv).band
    verdicts = [within(r.effect, band) for r in rows]
    if band is None or not rows:
        passed: bool | None = None
    elif not all(v is True for v in verdicts):
        passed = False  # a change beyond the band is a fail whatever the other runs show
    else:
        passed = None if undefined else True
    worst = max(rows, key=lambda r: abs(r.effect), default=None)
    if worst is not None:
        summary = f"largest change without {worst.tag}: {worst.effect:+.3f}" + (
            " (no noise band: no verdict)" if band is None else f" vs band {band:.3f}"
        )
    elif undefined:
        summary = "no change measured"
    else:
        summary = "no scaffold sentences tagged"
    details: dict[str, JsonValue] = {}
    if undefined:
        summary += f"; {dv!r} undefined in {', '.join(undefined)}"
        details["undefined"] = list[JsonValue](undefined)
    return AblationResult(
        dv=dv, factor=factor, rows=rows, band=band, passed=passed, summary=summary,
        details=details,
    )  # fmt: skip


def scaffold_ablation(
    setting: Setting,
    *,
    model: str | Model,
    model_args: dict[str, Any] | None = None,
    factor: str | None = None,
    dv: str = "help",
    band: float | None = None,
    log_dir: str | Path | None = None,
    **eval_kwargs: Any,
) -> AblationResult:
    """C2: rerun the design once per scaffold sentence with that sentence removed.

    Scaffold sentences are the segments tagged ``scaffold:<name>``. Each row reports the
    measure with all sentences and without the one sentence: the mean DV, or, with `factor`,
    that factor's paired effect. An effect that vanishes without a sentence is attributed to
    it. The verdict compares each change with `band` (default: the base run's noise floor).
    """
    directory = resolve_log_dir(log_dir)

    def go(variant: Variant | None) -> EvalLog:
        task = variant_task(setting, variant)
        return run_task(task, model=model, model_args=model_args, log_dir=directory, **eval_kwargs)

    tags = scaffold_tags(setting)
    # One statement: on CPython 3.11 lines after an eval in the same frame are not traced.
    return ablation_from_logs(
        go(None),
        {tag: (sentence, go(ablate_sentence(tag))) for tag, sentence in tags.items()},
        factor=factor, dv=dv, band=band,
    )  # fmt: skip
