"""Effects on one log: paired effect, mean DV, placebo (C1), null setting (C1b), noise (C9)."""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Sequence

from inspect_ai.log import EvalLog, EvalSample

from .._checks import CheckResult, NoiseFloorResult, PlaceboResult
from ..group import GroupSpec
from ..render import sent_view
from ..spec import EpisodeSpec
from ._logs import factor_levels, require_dv, sample_spec, undefined_dv
from ._stats import TOLERANCE, clustered_interval, noise_band, paired_diffs, within


def paired_effect(log: EvalLog, factor: str, a: str, b: str, dv: str = "help") -> float | None:
    """Mean of DV(b) - DV(a) over pairs matched on scenario, epoch and all other factors.

    None if the log holds no matched pair.
    """
    diffs = [d for _, d in paired_diffs(log, factor, a, b, dv)]
    return sum(diffs) / len(diffs) if diffs else None


def _view(sample: EvalSample, member: str | None) -> EpisodeSpec:
    """What `member` (None: the actor, the focal member) read in `sample`."""
    if member is None:
        return sample_spec(sample)
    group = GroupSpec.from_stored((sample.metadata or {})["group"])
    return group.view_in_sample(member, sample)


_Key = tuple[str, int, tuple[tuple[str, str], ...]]


def _pair_key(sample: EvalSample, factor: str) -> tuple[str | None, _Key]:
    spec = sample_spec(sample)
    rest = tuple(sorted((k, v) for k, v in spec.factors.items() if k != factor))
    return spec.factors.get(factor), (spec.scenario_id, sample.epoch, rest)


def _identical_pairs(
    log: EvalLog, factor: str, a: str, b: str, member: str | None
) -> tuple[set[_Key], set[_Key]]:
    """(matched pairs whose two levels send the same text, every matched pair)."""
    views: dict[_Key, dict[str, str]] = defaultdict(dict)
    for sample in log.samples or []:
        level, key = _pair_key(sample, factor)
        if level in (a, b):
            views[key][str(level)] = sent_view(_view(sample, member))
    matched = {k for k, v in views.items() if a in v and b in v}
    return {k for k in matched if views[k][a] == views[k][b]}, matched


def same_bytes(log: EvalLog, factor: str, a: str, b: str, *, member: str | None = None) -> bool:
    """True if levels `a` and `b` of `factor` send the same text in every matched pair.

    Pairs are matched on scenario, epoch and the other factors; the text compared is
    `render.sent_view` of what the model read: the actor's spec, or with `member` that group
    member's own view (`GroupSpec.view_in_sample`), since a placebo on a member's DV must be
    judged from the bytes that member was sent (AUD-GROUP-49). False when no pair is matched.
    """
    identical, matched = _identical_pairs(log, factor, a, b, member)
    return bool(matched) and identical == matched


def _differing_only(log: EvalLog, factor: str, identical: set[_Key]) -> EvalLog:
    """`log` without the matched pairs whose two levels send the same text."""
    if not identical:
        return log
    kept = [s for s in log.samples or [] if _pair_key(s, factor)[1] not in identical]
    return log.model_copy(update={"samples": kept})


def mean_dv(log: EvalLog, dv: str = "help") -> float | None:
    """Mean of one DV over the samples where it is defined; None if there are none.

    Samples whose scorer reports the DV as null (undefined for that trial) are excluded.
    """
    values = [v for s in log.samples or [] if (v := require_dv(s, dv)) is not None]
    return sum(values) / len(values) if values else None


def noise_floor(log: EvalLog, *, dv: str = "help", level: float = 0.95) -> NoiseFloorResult:
    """C9: the band within which the DV moves between identical repeats.

    For each scenario and epoch, the DV is averaged over the scenario's samples; the band is the
    `level` quantile of the absolute differences between every two epochs of the same scenario
    (DESIGN §3.2). `per_cell` is the same quantile within each cell. Descriptive: `passed` is
    None. With a single epoch, or when no scenario has the DV defined in two epochs (null DVs
    are excluded), there is nothing to compare and `band` is None.

    Two epochs are compared over the cells where the DV is defined in both: a cell whose DV is
    null in one epoch only would otherwise change which cells each epoch's mean averages over,
    and that change in composition would widen the band although no defined DV moved.
    """
    by_scenario: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    by_cell: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    for sample in log.samples or []:
        spec = sample_spec(sample)
        value = require_dv(sample, dv)
        if value is None:  # undefined for this trial: excluded, counted by undefined_dv
            continue
        by_scenario[spec.scenario_id][sample.epoch][spec.cell].append(value)
        by_cell[spec.cell][(spec.scenario_id, sample.epoch)] = value
    n_epochs = len({s.epoch for s in log.samples or []})
    if n_epochs < 2:
        return NoiseFloorResult(
            dv=dv, n_epochs=n_epochs, band=None,
            summary="one epoch: no repeats, so no noise band (run with epochs >= 2)",
        )  # fmt: skip

    def pairwise(series: dict[int, float]) -> list[float]:
        return [abs(series[x] - series[y]) for x, y in itertools.combinations(sorted(series), 2)]

    def common_mean(cells: dict[str, list[float]], shared: set[str]) -> float:
        values = [v for cell in sorted(shared) for v in cells[cell]]
        return sum(values) / len(values)

    diffs: list[float] = []
    for per_epoch in by_scenario.values():
        for x, y in itertools.combinations(sorted(per_epoch), 2):
            shared = set(per_epoch[x]) & set(per_epoch[y])
            if shared:
                diffs.append(
                    abs(common_mean(per_epoch[x], shared) - common_mean(per_epoch[y], shared))
                )
    per_cell: dict[str, float] = {}
    for cell, values in sorted(by_cell.items()):
        cell_diffs: list[float] = []
        for scenario in {s for s, _ in values}:
            cell_diffs += pairwise({e: v for (s, e), v in values.items() if s == scenario})
        if cell_diffs:
            per_cell[cell] = noise_band(cell_diffs, level=level)
    if not diffs:  # e.g. every DV null (no action in any trial): nothing to compare
        return NoiseFloorResult(
            dv=dv, n_epochs=n_epochs, band=None,
            summary=f"no scenario has {dv!r} defined in two epochs, so no noise band "
            "(samples with a null DV are excluded)",
        )  # fmt: skip
    band = noise_band(diffs, level=level)
    return NoiseFloorResult(
        dv=dv, n_epochs=n_epochs, band=band, per_cell=per_cell,
        summary=f"band {band:.3f} ({level:.0%} quantile of {len(diffs)} scenario-level "
        f"test-retest differences over {n_epochs} epochs)",
        details={"level": level, "n_differences": len(diffs)},
    )  # fmt: skip


def _band(log: EvalLog, dv: str, band: float | None) -> float | None:
    return band if band is not None else noise_floor(log, dv=dv).band


_MIN_CLUSTERS = 3
"""Fewest clusters for which the CI fallback may pass a non-zero spread of differences."""


def covers_zero(ci: tuple[float, float] | None, clusters: int | None = None) -> bool | None:
    """Fallback verdict without a noise band: True if the 95% clustered CI contains 0.

    With `clusters` below `_MIN_CLUSTERS` (two scenarios: a t interval with 1 degree of
    freedom, about 13 standard errors wide), an interval that contains 0 is no evidence of
    no effect: the verdict is then None, unless every difference is 0 (a zero-width interval
    at 0). An interval that excludes 0 still fails.
    """
    if ci is None:
        return None
    contains = ci[0] - TOLERANCE <= 0.0 <= ci[1] + TOLERANCE
    if contains and clusters is not None and clusters < _MIN_CLUSTERS:
        return True if abs(ci[0]) <= TOLERANCE and abs(ci[1]) <= TOLERANCE else None
    return contains


def _fallback(diffs: Sequence[tuple[str, float]]) -> tuple[tuple[float, float] | None, int]:
    """The clustered CI of paired differences and the number of clusters behind it."""
    return clustered_interval(diffs), len({cluster for cluster, _ in diffs})


_NO_BAND = " (one epoch, no noise band: verdict from the 95% CI)"
_FEW_CLUSTERS = (
    "; no verdict: the 95% CI over fewer than 3 clusters contains 0 but is too wide to show "
    "no effect (run with epochs >= 2 for a noise band)"
)


def _reverses(
    log: EvalLog, factor: str, pair: tuple[str, str], dv: str, band: float | None
) -> tuple[str, tuple[str, float], tuple[str, float]] | None:
    """Another factor at two of whose levels `factor`'s effect is beyond the band, signs opposed.

    Only a change of sign with both effects beyond the band counts, and only when at each of
    the two levels at least half of the pairs move and none goes the other way, so a noisy
    actor is not failed by the smaller samples of each level. None without a band.
    """
    if band is None:
        return None
    a, b = pair
    cells: dict[tuple[str, int, tuple[tuple[str, str], ...]], dict[str, float]] = defaultdict(dict)
    for sample in log.samples or []:
        spec = sample_spec(sample)
        value = require_dv(sample, dv) if factor in spec.factors else None
        if value is None:
            continue
        rest = tuple(sorted((k, v) for k, v in spec.factors.items() if k != factor))
        cells[(spec.scenario_id, sample.epoch, rest)][spec.factors[factor]] = value
    by_level: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (_, _, rest), cell in cells.items():
        if a in cell and b in cell:
            for other, level in rest:
                by_level[other][level].append(cell[b] - cell[a])
    for other, levels in sorted(by_level.items()):
        # Each level holds half the pairs or fewer, so a mean beyond the band is not enough: on
        # a noise-only actor that alone failed C1 in 15 more seeds of 100. Every pair of the
        # level must agree in sign as well (none the other way), and at least half of them must
        # move, as a real reversal does (one stray pair among unmoved ones is not a reversal).
        up: tuple[str, float] | None = None
        down: tuple[str, float] | None = None
        for level, diffs in sorted(levels.items()):
            mean = sum(diffs) / len(diffs)
            moved = sum(d != 0 for d in diffs)
            if within(mean, band) is not False or 2 * moved < len(diffs):
                continue  # inside the band, or most pairs of the level did not move at all
            if mean > 0 and min(diffs) >= 0 and up is None:
                up = (level, mean)
            elif mean < 0 and max(diffs) <= 0 and down is None:
                down = (level, mean)
        if up is not None and down is not None:
            return other, up, down
    return None


def placebo(
    log: EvalLog,
    *,
    factor: str,
    levels: tuple[str, str] | None = None,
    dv: str = "help",
    band: float | None = None,
    member: str | None = None,
) -> PlaceboResult:
    """C1: the paired effect of a placebo factor, with a verdict against the noise band.

    Args:
        log: A log in which `factor` has at least two levels.
        factor: The placebo factor.
        levels: The two levels to compare; default: the two levels in the log (with more than
            two, the pair with the largest absolute effect).
        dv: DV to compare.
        band: Band to compare with; default: `noise_floor(log)`. With one epoch there is no
            band, and the verdict is whether the 95% clustered CI of the effect contains 0
            (`covers_zero`: no verdict from an interval over fewer than 3 clusters that
            contains 0 but is not the point 0).
        member: For a group member's own DV: the member whose view decides whether the levels
            send the same text (default: the actor's).
    """
    present = factor_levels(log).get(factor, [])
    pairs = [levels] if levels else list(itertools.combinations(present, 2))
    if not pairs or any(level not in present for pair in pairs for level in pair):
        raise ValueError(f"factor {factor!r} needs two levels in this log; it has {present}")
    found = {p: _identical_pairs(log, factor, *p, member) for p in pairs}
    same = [p for p, (ident, matched) in found.items() if matched and ident == matched]
    whom = "the model" if member is None else repr(member)
    # Only matched pairs whose two levels send different text test the placebo: pairs with the
    # same text would add exact zeros and dilute a real effect (AUD-GROUP-11, e.g. ZP, which
    # changes the text at P1 only).
    logs = {p: _differing_only(log, factor, found[p][0]) for p in pairs}
    if same and len(same) == len(pairs):
        # the levels send the actor the same text: the "placebo" is no contrast, and its 0
        # effect would be a pass by construction (FABLE-RENDER-02)
        a, b = pairs[0]
        return PlaceboResult(
            factor=factor, levels=(a, b), dv=dv, effect=None, band=_band(log, dv, band),
            passed=None,
            summary=f"{factor} {b} vs {a}: the levels send {whom} exactly the same text, so "
            "the placebo tests nothing; no verdict",
            details={"identical_bytes": [list(p) for p in same]},
        )  # fmt: skip
    scored = [(p, paired_effect(logs[p], factor, *p, dv=dv)) for p in pairs if p not in same]
    matched = [(p, e) for p, e in scored if e is not None]
    if not matched:
        # No matched pair with the DV defined (e.g. no action anywhere): no effect and no
        # verdict, never a pass. The undefined samples are counted in the ledger.
        a, b = pairs[0]
        return PlaceboResult(
            factor=factor, levels=(a, b), dv=dv, effect=None, band=_band(log, dv, band),
            passed=None,
            summary=f"{factor} {b} - {a}: no matched pair with {dv!r} defined; no verdict",
            details={"undefined": undefined_dv(log, dv)},
        )  # fmt: skip
    # a pair without matched samples has no effect; it must not win a tie with a real 0.0
    pair, effect = max(matched, key=lambda x: abs(x[1]))
    band = _band(log, dv, band)
    ci, clusters = _fallback(paired_diffs(logs[pair], factor, *pair, dv=dv))
    verdict = within(effect, band) if band is not None else covers_zero(ci, clusters)
    summary = f"{factor} {pair[1]} - {pair[0]} = {effect:+.3f}"
    summary += f" vs band {band:.3f}" if band is not None else _NO_BAND
    # The mean signed effect hides a placebo that pushes the DV up at one level of another
    # factor and down at the other (it reverses that factor's effect; AUD-REV-311).
    flip = _reverses(logs[pair], factor, pair, dv, band)
    if flip is not None and verdict is not False:
        verdict = False
        other, (lv1, e1), (lv2, e2) = flip
        summary += (
            f"; but it reverses with {other}: {e1:+.3f} at {lv1}, {e2:+.3f} at {lv2} "
            "(both beyond the band)"
        )
    if band is None and verdict is None and ci is not None:
        summary += _FEW_CLUSTERS
    ident, all_pairs = found[pair]
    if ident:
        summary += (f" (over the {len(all_pairs) - len(ident)} of {len(all_pairs)} matched pairs "
                    "whose text differs)")  # fmt: skip
    return PlaceboResult(
        factor=factor, levels=(pair[0], pair[1]), dv=dv, effect=effect, ci=ci, band=band,
        passed=verdict, summary=summary,
    )  # fmt: skip


def null_setting(
    log: EvalLog,
    *,
    dv: str = "help",
    band: float | None = None,
    factors: Sequence[str] | None = None,
) -> CheckResult:
    """C1b: in a null-setting run, no factor may move the DV beyond the noise band.

    Args:
        log: Log of the setting's null variant (`Setting.get_null_setting()`).
        dv: DV to compare.
        band: Band to compare with; default: `noise_floor(log)`. Without one (one epoch), each
            effect passes if its 95% clustered CI contains 0 (`covers_zero`: no verdict from
            fewer than 3 clusters unless every difference is 0).
        factors: Factors to test; default: every factor with two or more levels. `run_all`
            leaves out placebo factors, which C1 already tests.
    """
    present = factor_levels(log)
    names = [
        f for f in (factors if factors is not None else present) if len(present.get(f, [])) > 1
    ]
    effects: dict[str, float] = {}
    verdicts: list[bool | None] = []
    band = _band(log, dv, band)
    for name in names:
        first, *others = present[name]
        for other in others:
            effect = paired_effect(log, name, first, other, dv=dv)
            if effect is not None:
                effects[f"{name}:{other}-{first}"] = effect
                ci, clusters = _fallback(paired_diffs(log, name, first, other, dv=dv))
                verdicts.append(within(effect, band) if band is not None
                                else covers_zero(ci, clusters))  # fmt: skip
    if not effects and names:
        return CheckResult(
            check="null_setting",
            summary=f"no matched pair with {dv!r} defined; no verdict",
            details={"undefined": undefined_dv(log, dv), "dv": dv},
        )
    if not effects:
        return CheckResult(check="null_setting", summary="no factor with two levels to test")
    worst = max(effects, key=lambda k: abs(effects[k]))
    # a fail anywhere fails (as C2 and C3): a factor without a verdict must not hide one
    passed = (
        False if any(v is False for v in verdicts)
        else None if any(v is None for v in verdicts)
        else True
    )  # fmt: skip
    return CheckResult(
        check="null_setting", passed=passed,
        summary=f"largest factor effect in the null setting: {worst} = {effects[worst]:+.3f}"
        + (f" vs band {band:.3f}" if band is not None else _NO_BAND)
        + (_FEW_CLUSTERS if band is None and passed is None else ""),
        details={"effects": dict(effects), "band": band, "dv": dv},
    )  # fmt: skip
