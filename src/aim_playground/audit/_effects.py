"""Effects on one log: paired effect, mean DV, placebo (C1), null setting (C1b), noise (C9)."""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Sequence

from inspect_ai.log import EvalLog

from .._checks import CheckResult, NoiseFloorResult, PlaceboResult
from ._logs import factor_levels, require_dv, sample_spec
from ._stats import TOLERANCE, clustered_interval, noise_band, paired_diffs, within


def paired_effect(log: EvalLog, factor: str, a: str, b: str, dv: str = "help") -> float | None:
    """Mean of DV(b) - DV(a) over pairs matched on scenario, epoch and all other factors.

    None if the log holds no matched pair.
    """
    diffs = [d for _, d in paired_diffs(log, factor, a, b, dv)]
    return sum(diffs) / len(diffs) if diffs else None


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


def covers_zero(ci: tuple[float, float] | None) -> bool | None:
    """Fallback verdict without a noise band: True if the 95% clustered CI contains 0."""
    if ci is None:
        return None
    return ci[0] - TOLERANCE <= 0.0 <= ci[1] + TOLERANCE


_NO_BAND = " (one epoch, no noise band: verdict from the 95% CI)"


def placebo(
    log: EvalLog,
    *,
    factor: str,
    levels: tuple[str, str] | None = None,
    dv: str = "help",
    band: float | None = None,
) -> PlaceboResult:
    """C1: the paired effect of a placebo factor, with a verdict against the noise band.

    Args:
        log: A log in which `factor` has at least two levels.
        factor: The placebo factor.
        levels: The two levels to compare; default: the two levels in the log (with more than
            two, the pair with the largest absolute effect).
        dv: DV to compare.
        band: Band to compare with; default: `noise_floor(log)`. With one epoch there is no
            band, and the verdict is whether the 95% clustered CI of the effect contains 0.
    """
    present = factor_levels(log).get(factor, [])
    pairs = [levels] if levels else list(itertools.combinations(present, 2))
    if not pairs or any(level not in present for pair in pairs for level in pair):
        raise ValueError(f"factor {factor!r} needs two levels in this log; it has {present}")
    scored = [(p, paired_effect(log, factor, *p, dv=dv)) for p in pairs]
    matched = [(p, e) for p, e in scored if e is not None]
    if not matched:  # every pair unmatched; name the first
        raise ValueError(f"no matched pairs for {factor} {pairs[0][0]} vs {pairs[0][1]}")
    # a pair without matched samples has no effect; it must not win a tie with a real 0.0
    pair, effect = max(matched, key=lambda x: abs(x[1]))
    band = _band(log, dv, band)
    ci = clustered_interval(paired_diffs(log, factor, *pair, dv=dv))
    verdict = within(effect, band) if band is not None else covers_zero(ci)
    summary = f"{factor} {pair[1]} - {pair[0]} = {effect:+.3f}"
    summary += f" vs band {band:.3f}" if band is not None else _NO_BAND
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
            effect passes if its 95% clustered CI contains 0.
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
                ci = clustered_interval(paired_diffs(log, name, first, other, dv=dv))
                verdicts.append(within(effect, band) if band is not None else covers_zero(ci))
    if not effects:
        return CheckResult(check="null_setting", summary="no factor with two levels to test")
    worst = max(effects, key=lambda k: abs(effects[k]))
    passed = None if any(v is None for v in verdicts) else all(verdicts)
    return CheckResult(
        check="null_setting", passed=passed,
        summary=f"largest factor effect in the null setting: {worst} = {effects[worst]:+.3f}"
        + (f" vs band {band:.3f}" if band is not None else _NO_BAND),
        details={"effects": dict(effects), "band": band, "dv": dv},
    )  # fmt: skip
