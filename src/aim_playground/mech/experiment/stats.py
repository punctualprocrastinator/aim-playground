"""Numbers behind the mechanistic section, from plain arrays (numpy only, torch-free).

Every estimate uses the scenario as the unit, as the behavioural analysis does: values are
averaged within a scenario before anything is compared, so repeated cells never shrink an
interval. The steering slope's interval is a t-interval over per-scenario slopes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .._stats import compare_to_random

__all__ = [
    "FEW_SCENARIOS",
    "MIN_RANDOM_FOR_VERDICT",
    "MIN_SCENARIOS_FOR_CI",
    "bootstrap_ci",
    "factor_effect",
    "recovery",
    "slope",
    "steering_summary",
    "t975",
    "t_interval",
]

Floats = NDArray[np.float64]


def slope(x: Sequence[float], y: Sequence[float] | NDArray[Any]) -> float:
    """Least-squares slope of `y` on `x`.

    Examples:
        >>> slope([0, 1, 2], [1, 3, 5])
        2.0
    """
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    centred = xs - xs.mean()
    return float((centred * (ys - ys.mean())).sum() / (centred**2).sum())


def bootstrap_ci(
    draws: Sequence[float] | NDArray[Any], level: float = 0.95
) -> tuple[float, float] | None:
    """Percentile interval of bootstrap draws (None if there are none)."""
    values = np.asarray(draws, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])  # pyright: ignore[reportUnknownMemberType]
    return float(low), float(high)


def _clusters(ids: Sequence[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, cluster in enumerate(ids):
        out.setdefault(cluster, []).append(i)
    return out


def factor_effect(
    values: Sequence[float] | NDArray[Any],
    factors: Sequence[Mapping[str, str]],
    clusters: Sequence[str],
    *,
    factor: str,
    levels: tuple[str, str],
) -> float | None:
    """Mean over clusters of (mean value at ``levels[1]`` - mean value at ``levels[0]``).

    Clusters without both levels are skipped; None if no cluster has both.

    Examples:
        >>> factor_effect([1, 3, 2, 6], [{"s": "a"}, {"s": "b"}] * 2, ["x", "x", "y", "y"],
        ...               factor="s", levels=("a", "b"))
        3.0
    """
    vals = np.asarray(values, dtype=float)
    diffs: list[float] = []
    for members in _clusters(clusters).values():
        a = [vals[i] for i in members if factors[i].get(factor) == levels[0]]
        b = [vals[i] for i in members if factors[i].get(factor) == levels[1]]
        if a and b:
            diffs.append(float(np.mean(b) - np.mean(a)))
    return float(np.mean(diffs)) if diffs else None


# Two-sided 97.5% quantiles of Student's t, df = 1..30 (beyond 30 the interpolation in 1/df to
# the normal 1.960 is within 0.002).
_T975: tuple[float, ...] = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip
MIN_SCENARIOS_FOR_CI = 2
"""Below this many scenarios the slope has no interval (one scenario has no spread)."""
FEW_SCENARIOS = 10
"""Below this many scenarios the t-interval rests on normality of the per-scenario slopes."""
MIN_RANDOM_FOR_VERDICT = 19
"""Random directions needed before the rank p-value can reach 0.05 (1 / (19 + 1))."""


def t975(df: int) -> float:
    """97.5% quantile of Student's t with `df` degrees of freedom (95% two-sided).

    Examples:
        >>> t975(1), t975(10), round(t975(1000), 3)
        (12.706, 2.228, 1.962)
    """
    if df < 1:
        raise ValueError("df must be at least 1")
    if df <= len(_T975):
        return _T975[df - 1]
    return 1.960 + (_T975[-1] - 1.960) * len(_T975) / df


def t_interval(values: Sequence[float] | NDArray[Any]) -> tuple[float, float] | None:
    """95% t-interval of the mean of `values` (one per cluster); None below two values.

    Examples:
        >>> t_interval([1.0, 3.0])
        (-10.706, 14.706)
        >>> t_interval([2.0]) is None
        True
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < MIN_SCENARIOS_FOR_CI:
        return None
    half = t975(v.size - 1) * float(v.std(ddof=1)) / float(np.sqrt(v.size))
    mean = float(v.mean())
    return round(mean - half, 12), round(mean + half, 12)


def steering_summary(
    alphas: Sequence[float],
    diffs: NDArray[Any],
    random: NDArray[Any],
    clusters: Sequence[str],
    *,
    seed: int,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Slope of the mean dose-response, its interval over scenarios, and the random control.

    The slope is fitted per scenario (scenario means over its exports first, so a scenario with
    more exports does not weigh more); the reported slope is their mean, which equals the slope
    of the mean dose-response, and its interval is a 95% t-interval over the per-scenario slopes
    (clusters = scenarios). There is no interval below two scenarios. A percentile bootstrap
    over two scenarios covered the truth about half the time (FABLE-MECH-02); below
    `FEW_SCENARIOS` the t-interval is wide and rests on normality, and the command records a
    known limit.

    ``exceeds_random`` is a verdict only with at least `MIN_RANDOM_FOR_VERDICT` random
    directions: True when the rank p-value is at most 0.05 *and* the slope's interval excludes
    0; None (no verdict) with fewer random directions or no interval.

    Args:
        alphas: Steering strengths.
        diffs: Logit differences, shape ``(n_exports, n_alphas)``.
        random: Same for each random direction, shape ``(n_random, n_exports, n_alphas)``.
        clusters: Scenario id of each export (the unit of the interval).
        seed: Kept for the call signature (the interval is no longer a bootstrap).
        n_boot: 0 for no interval; any other value gives the t-interval.
    """
    del seed
    d = np.asarray(diffs, dtype=float)
    groups = list(_clusters(clusters).values())

    def by_scenario(values: NDArray[Any]) -> Floats:
        return np.stack([values[g].mean(axis=0) for g in groups])  # pyright: ignore[reportUnknownMemberType]

    per_cluster = by_scenario(d)
    mean = per_cluster.mean(axis=0)
    observed = slope(alphas, mean)
    per_scenario = [slope(alphas, row) for row in per_cluster]
    ci = t_interval(per_scenario) if n_boot else None
    r = np.asarray(random, dtype=float)
    random_slopes = [slope(alphas, by_scenario(r[k]).mean(axis=0)) for k in range(r.shape[0])]
    abs_random = np.abs(np.asarray(random_slopes))
    # rank p-value (1 + #{|random| >= |observed|}) / (1 + n): never exactly 0 with few directions
    p_random = compare_to_random(observed, random_slopes).p_value if random_slopes else None
    exceeds: bool | None = None
    if random_slopes and len(random_slopes) >= MIN_RANDOM_FOR_VERDICT and ci is not None:
        excludes_zero = ci[0] > 0 or ci[1] < 0
        exceeds = bool(p_random is not None and p_random <= 0.05 and excludes_zero)
    return {
        "mean_logit_diff": [float(v) for v in mean],
        "slope": observed,
        "ci": ci,
        "n_scenarios": len(groups),
        "scenario_slopes": per_scenario,
        "random_slopes": random_slopes,
        "n_random": len(random_slopes),
        "random_slope_mean_abs": float(abs_random.mean()) if random_slopes else None,
        "random_slope_max_abs": float(abs_random.max()) if random_slopes else None,
        "p_random": p_random,
        "exceeds_random": exceeds,
    }


def recovery(clean: float, corrupted: float, patched: float, *, min_gap: float) -> float | None:
    """``(patched - corrupted) / (clean - corrupted)``; None when the gap is below `min_gap`.

    Examples:
        >>> recovery(2.0, 0.0, 1.5, min_gap=0.05), recovery(1.0, 0.99, 1.0, min_gap=0.05)
        (0.75, None)
    """
    gap = clean - corrupted
    if abs(gap) < min_gap:
        return None
    return (patched - corrupted) / gap
