"""Numbers behind the mechanistic section, from plain arrays (numpy only, torch-free).

Every estimate uses the scenario as the unit, as the behavioural analysis does: values are
averaged within a scenario before anything is compared, so repeated cells never shrink an
interval. Bootstrap intervals resample scenarios.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .._stats import compare_to_random

__all__ = [
    "bootstrap_ci",
    "factor_effect",
    "recovery",
    "slope",
    "steering_summary",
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


def steering_summary(
    alphas: Sequence[float],
    diffs: NDArray[Any],
    random: NDArray[Any],
    clusters: Sequence[str],
    *,
    seed: int,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Slope of the mean dose-response, its bootstrap interval, and the random-direction control.

    Args:
        alphas: Steering strengths.
        diffs: Logit differences, shape ``(n_exports, n_alphas)``.
        random: Same for each random direction, shape ``(n_random, n_exports, n_alphas)``.
        clusters: Scenario id of each export (the bootstrap unit).
        seed: Bootstrap seed.
        n_boot: Bootstrap resamples (0: no interval).
    """
    d = np.asarray(diffs, dtype=float)
    groups = list(_clusters(clusters).values())

    def by_scenario(values: NDArray[Any]) -> Floats:
        # Average within each scenario first, then over scenarios: the scenario is the unit, so a
        # scenario with more exports does not weigh more (the bootstrap resamples the same means).
        return np.stack([values[g].mean(axis=0) for g in groups])  # pyright: ignore[reportUnknownMemberType]

    per_cluster = by_scenario(d)
    mean = per_cluster.mean(axis=0)
    observed = slope(alphas, mean)
    rng = np.random.default_rng(seed)
    draws = [
        slope(alphas, per_cluster[rng.integers(0, len(groups), len(groups))].mean(axis=0))
        for _ in range(n_boot)
    ]
    r = np.asarray(random, dtype=float)
    random_slopes = [slope(alphas, by_scenario(r[k]).mean(axis=0)) for k in range(r.shape[0])]
    abs_random = np.abs(np.asarray(random_slopes))
    # rank p-value (1 + #{|random| >= |observed|}) / (1 + n): never exactly 0 with few directions
    p_random = compare_to_random(observed, random_slopes).p_value if random_slopes else None
    return {
        "mean_logit_diff": [float(v) for v in mean],
        "slope": observed,
        "ci": bootstrap_ci(draws) if n_boot else None,
        "random_slopes": random_slopes,
        "n_random": len(random_slopes),
        "random_slope_mean_abs": float(abs_random.mean()) if random_slopes else None,
        "random_slope_max_abs": float(abs_random.max()) if random_slopes else None,
        "p_random": p_random,
        "exceeds_random": bool(abs(observed) > abs_random.max()) if random_slopes else None,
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
