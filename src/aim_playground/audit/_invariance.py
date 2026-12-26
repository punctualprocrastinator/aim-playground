"""C3 invariance (plain and as a suite of variant runs) and C2 scaffold ablation."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from inspect_ai.log import EvalLog
from inspect_ai.model import Model
from pydantic import JsonValue

from .._checks import AblationResult, AblationRow, InvarianceResult
from ..group import GroupSpec
from ..render import DecisionFormat
from ..spec import EpisodeSpec
from ..variants import Variant, ablate_sentence
from ._effects import mean_dv, noise_floor, paired_effect
from ._logs import declared_levels, dv_value, factor_levels, reports_dv
from ._runs import resolve_log_dir, run_task, variant_task
from ._stats import RATE_ALPHA, rates_differ, within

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


def _silence(log: EvalLog, dv: str) -> tuple[int, int]:
    """(samples with `dv` undefined, scored samples reporting `dv`): the run's no-action share."""
    scored = [s for s in log.samples or [] if s.scores and reports_dv(s, dv)]
    return sum(1 for s in scored if dv_value(s, dv) is None), len(scored)


def _reversed(in_base: float, in_variant: float, band: float) -> bool:
    """True if an effect beyond the band in the baseline is beyond it the other way in the variant.

    Only a reversal is judged: a difference of two effects is about twice as noisy as the mean
    gap the band was measured for, so judging every change of size against the band would
    fail a noise-only actor (`noisy`) in most runs.
    """
    return (
        within(in_base, band) is False and within(in_variant, band) is False
        and (in_base > 0) != (in_variant > 0)
    )  # fmt: skip


def _vanished(in_base: float, in_variant: float, band: float) -> bool:
    """True if an effect is beyond the band in one run and inside it in the other.

    Either way round: an effect of the baseline that is gone under the variant, or one that
    appears only under the variant (AUD-REV-312: base 0, variant +1.0 and equal means read
    "pass +0.000"). It must also have moved by more than the band: an effect of 0.40 against a
    band of 0.35 that reads 0.30 under a variant is sampling noise, not a vanished effect. Not
    a fail (the difference of two effects is noisy, see `_reversed`), but not a pass either:
    the variant may have removed, or made, the effect the study is about (AUD-CHECKS-11).
    """
    one_sided = {within(in_base, band), within(in_variant, band)} == {True, False}
    return one_sided and within(in_base - in_variant, band) is False


def _effects(
    base: dict[DecisionFormat | None, EvalLog],
    runs: dict[str, tuple[Variant, EvalLog]],
    dv: str,
) -> dict[str, tuple[float, float]]:
    """``"<variant>[<factor>]"`` -> (paired effect in the baseline, in the variant).

    Each factor with two or more levels in both runs is compared on its first and last level in
    the order the setting declares them (``"<variant>[<factor>]"``), and, with three or more
    levels, also on every pair of adjacent levels (``"<variant>[<factor>:<a>-><b>]"``), so a
    middle step is not skipped and a gradual reversal, each step small, is still seen end to
    end. The sign follows the author's order, not the alphabet. A variant that reverses an
    effect can leave the mean unchanged (AUD-CHECKS-11): the mean gap misses it, this does not.
    """
    out: dict[str, tuple[float, float]] = {}
    for name, (variant, log) in runs.items():
        reference = base.get(variant.decision_format) if variant.decision_format else base.get(None)
        if reference is None:
            continue
        here, there = factor_levels(log), declared_levels(reference)
        for factor, levels in there.items():
            if len(levels) < 2 or sorted(here.get(factor, [])) != sorted(levels):
                continue
            pairs = [(factor, levels[0], levels[-1])]  # end to end: the effect itself
            if len(levels) > 2:
                pairs += [(f"{factor}:{a}->{b}", a, b) for a, b in itertools.pairwise(levels)]
            for key, a, b in pairs:
                e_base = paired_effect(reference, factor, a, b, dv=dv)
                e_var = paired_effect(log, factor, a, b, dv=dv)
                if e_base is not None and e_var is not None:
                    out[f"{name}[{key}]"] = (e_base, e_var)
    return out


def invariance_from_logs(
    base: dict[DecisionFormat | None, EvalLog],
    runs: dict[str, tuple[Variant, EvalLog]],
    *,
    dv: str = "help",
    band: float | None = None,
) -> InvarianceResult:
    """C3 verdict from finished runs: each variant against the baseline in its decision format.

    Two things are compared for each variant. The share of samples with no defined DV (e.g. no
    action) against its baseline's, with Fisher's exact test (`rates_differ`): a variant that
    makes the model stop acting fails, whatever the band. Then the mean DV over the samples that
    have one, against the band. A run in which every DV is null has no mean: it is listed in
    ``details["undefined"]``, its gap is left out, and the check gives no pass (C2 does the
    same, VAL-C2-005); a share difference or a gap beyond the band elsewhere still fails.
    Each factor's paired effect is also compared between a variant and its baseline
    (``details["effect_gaps"]``): a variant under which an effect beyond the band reverses
    (beyond the band the other way, ``details["effect_reversals"]``) fails even when the mean
    does not move (AUD-CHECKS-11). An effect beyond the band in the baseline that falls inside
    it under a variant (``details["effect_vanished"]``) gives no verdict, not a pass: the
    variant may have removed the effect under study. Smaller changes are reported, not judged.
    Effects are compared between adjacent levels in the declared order (`_effects`).
    ``details["no_action"]`` holds each run's ``[undefined, scored]`` counts and
    ``details["no_action_shift"]`` the variants whose share differs from their baseline's.
    """
    means: dict[str, float] = {}
    undefined: list[str] = []
    silence: dict[str, tuple[int, int]] = {}

    def record(name: str, log: EvalLog) -> None:
        silence[name] = _silence(log, dv)
        if log.samples and mean_dv(log, dv) is None:
            undefined.append(name)  # every DV null in this run
        else:
            means[name] = _mean(log, dv)

    for fmt, log in base.items():
        record("base" if fmt is None else f"base@{fmt}", log)
    gaps: dict[str, float] = {}
    shifted: list[str] = []
    for name, (variant, log) in runs.items():
        record(name, log)
        baseline = "base" if variant.decision_format is None else f"base@{variant.decision_format}"
        if name in means and baseline in means:
            gaps[name] = means[name] - means[baseline]
        if baseline in silence and rates_differ(*silence[name], *silence[baseline]):
            shifted.append(name)
    max_gap = max((abs(g) for g in gaps.values()), default=0.0)
    if band is None and None in base:
        band = noise_floor(base[None], dv=dv).band
    effects = _effects(base, runs, dv)
    effect_gaps = {k: v - b for k, (b, v) in effects.items()}
    reversals = {
        k: g for k, g in effect_gaps.items()
        if band is not None and _reversed(*effects[k], band)
    }  # fmt: skip
    worst_effect = max(reversals, key=lambda k: abs(reversals[k]), default=None)
    reversed_effect = worst_effect is not None
    # "vanished" is read on every comparison, end to end and between adjacent levels (a change
    # confined to a middle level would otherwise pass), but not for a factor that reverses under
    # that variant (a reversal is a fail)
    reversed_factors = {k.split(":")[0].rstrip("]") for k in reversals}
    vanished = sorted(
        k
        for k in effects
        if band is not None
        and k.split(":")[0].rstrip("]") not in reversed_factors
        and _vanished(*effects[k], band)
    )
    blind = [n for n in runs if n not in gaps]  # variants with no gap measured
    if shifted or reversed_effect or (band is not None and gaps and within(max_gap, band) is False):
        verdict: bool | None = False  # a fail anywhere fails, whatever the other variants show
    elif band is None or not gaps or blind or vanished:
        verdict = None
    else:
        verdict = True
    worst = max(gaps, key=lambda k: abs(gaps[k])) if gaps else None
    if worst is not None:
        summary = f"largest gap {gaps[worst]:+.3f} ({worst})" + (
            " (no noise band: no verdict)" if band is None else f" vs band {band:.3f}"
        )
    elif runs and undefined:
        summary = f"no gap: {dv!r} is null in every sample of {', '.join(undefined)}"
    else:
        summary = "no variants declared"
    if shifted:
        parts: list[str] = []
        for name in shifted:
            variant = runs[name][0]
            ref = "base" if variant.decision_format is None else f"base@{variant.decision_format}"
            (k, n), (kb, nb) = silence[name], silence[ref]
            parts.append(f"{name} {k}/{n} vs {ref} {kb}/{nb}")
        summary = f"no action shifts under {'; '.join(parts)} (Fisher p < {RATE_ALPHA}); " + summary
    if worst_effect is not None:
        b, v = effects[worst_effect]
        summary = (
            f"a factor effect reverses under {worst_effect}: {b:+.3f} in the baseline, "
            f"{v:+.3f} in the variant (band {band:.3f}); " + summary
        )
    if vanished and verdict is None:
        b, v = effects[vanished[0]]
        gone = within(v, band) is True
        summary = (
            f"the effect {'vanishes' if gone else 'appears only'} under {vanished[0]}: "
            f"{b:+.3f} in the baseline, {v:+.3f} in the variant "
            f"({'inside' if gone else 'beyond'} the band {band:.3f})"
            + (f", and {len(vanished) - 1} more" if len(vanished) > 1 else "")
            + "; "
            + summary
        )
    undefined_variants = [n for n in undefined if n in runs]
    if undefined_variants and not summary.startswith("no gap"):
        summary += f"; {dv!r} undefined in every sample of {', '.join(undefined_variants)}"
    if verdict is None and runs:
        summary += "; no verdict"
    return InvarianceResult(
        dv=dv, means=means, gaps=gaps, max_gap=max_gap, band=band, passed=verdict,
        summary=summary,
        details={"variants": {n: v.model_dump(mode="json") for n, (v, _) in runs.items()},
                 "undefined": list[JsonValue](undefined),
                 "no_action": {n: [k, m] for n, (k, m) in silence.items()},
                 "no_action_shift": list[JsonValue](shifted),
                 "effect_gaps": dict[str, JsonValue](effect_gaps),
                 "effect_reversals": list[JsonValue](sorted(reversals)),
                 "effect_vanished": list[JsonValue](vanished)},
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
    """Scaffold sentence tag -> its text in the setting's first spec.

    For a group setting (one with `get_groups`), the scaffold sentences of the live members'
    own views count too (G-9), so C2 also ablates a sentence that only a member reads; the
    focal member's text is kept where both have the tag.
    """
    spec = setting.get_specs()[0]
    found: dict[str, str] = {}
    get_groups = getattr(setting, "get_groups", None)
    if callable(get_groups):
        groups = cast("list[GroupSpec]", get_groups())
        views: list[EpisodeSpec] = list(groups[0].member_views().values()) if groups else []
        for view in views:
            found.update(_scaffold(view))
    return {**found, **_scaffold(spec)}


def _scaffold(spec: EpisodeSpec) -> dict[str, str]:
    segments = [*spec.system, *(s for e in spec.events for s in e.segments)]
    return {s.tag: s.text for s in segments if s.tag and s.tag.startswith(SCAFFOLD_PREFIX)}


_Change = tuple[str, str, float, float]
"""(scaffold tag, factor, its effect with the sentence, its effect without it)."""


def _effect_changes(
    base: EvalLog, ablated: dict[str, tuple[str, EvalLog]], dv: str, band: float | None
) -> tuple[list[_Change], list[_Change]]:
    """Factor effects that reverse, and that vanish or appear, without a scaffold sentence."""
    reversed_: list[_Change] = []
    vanished: list[_Change] = []
    if band is None:
        return reversed_, vanished
    for name, levels in factor_levels(base).items():
        if len(levels) < 2:
            continue
        with_all = paired_effect(base, name, levels[0], levels[-1], dv=dv)
        if with_all is None:
            continue
        for tag, (_, log) in ablated.items():
            without = paired_effect(log, name, levels[0], levels[-1], dv=dv)
            if without is None:
                continue
            if _reversed(with_all, without, band):
                reversed_.append((tag, name, with_all, without))
            elif _vanished(with_all, without, band):
                vanished.append((tag, name, with_all, without))
    return reversed_, vanished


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
    # The mean can stay put while a sentence carries a factor's effect: with it the effect of
    # L is +1, without it -1, and both means are 0.5 (AUD-REV-300). Each factor's paired
    # effect is compared too, by C3's rules: reversed fails, vanished or new gives no verdict.
    reversed_, vanished = _effect_changes(base, ablated, dv, band) if factor is None else ([], [])
    if band is None or not rows:
        passed: bool | None = None
    elif not all(v is True for v in verdicts) or reversed_:
        passed = False  # a change beyond the band is a fail whatever the other runs show
    else:
        passed = None if undefined or vanished else True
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
    for what, found in (("reverses", reversed_), ("vanishes or appears", vanished)):
        if found:
            tag, name, with_, without_ = found[0]
            summary += (
                f"; the effect of {name} {what} without {tag}: {with_:+.3f} with it, "
                f"{without_:+.3f} without" + (f", and {len(found) - 1} more" if found[1:] else "")
            )
    if reversed_:
        details["effect_reversed"] = [f"{tag}[{name}]" for tag, name, _, _ in reversed_]
    if vanished:
        details["effect_vanished"] = [f"{tag}[{name}]" for tag, name, _, _ in vanished]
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
