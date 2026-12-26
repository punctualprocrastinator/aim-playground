"""Statistics of the mech readouts (numpy only): slopes, cluster bootstrap, factor effects.

Used by `aim_playground.mech.steering` and `patching`; torch-free so it is tested in the fast
tier. Every interval is a percentile bootstrap over clusters (scenarios): samples of one
scenario share their wording and numbers, so they are not independent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FactorEffect",
    "RandomComparison",
    "cluster_bootstrap",
    "compare_to_random",
    "factor_effects",
    "ols_slope",
]


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of `ys` on `xs`.

    Examples:
        >>> ols_slope([0, 1, 2], [1, 3, 5])
        2.0

    Raises:
        ValueError: Fewer than two distinct `xs`, or lengths differ.
    """
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if x.shape != y.shape or len(set(x.tolist())) < 2:
        raise ValueError(f"a slope needs >= 2 distinct x values and equal lengths, got {xs}")
    dx = x - x.mean()
    return float((dx * (y - y.mean())).sum() / (dx * dx).sum())


def cluster_bootstrap(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, tuple[float, float] | None, float | None]:
    """Mean of per-cluster means, with a percentile bootstrap interval over clusters.

    Args:
        values: One value per sample.
        clusters: Cluster (scenario) of each sample.
        n_boot: Bootstrap resamples.
        level: Interval level.
        seed: Seed of the resampling.

    Returns:
        ``(estimate, (low, high), se)``; the interval and the standard error are None with
        fewer than two clusters (no between-cluster variation to resample) or fewer than two
        resamples.

    Examples:
        >>> est, ci, se = cluster_bootstrap([1.0, 1.0, 3.0, 3.0], ["a", "a", "b", "b"])
        >>> est, ci[0] >= 1.0, ci[1] <= 3.0
        (2.0, True, True)
    """
    if len(values) != len(clusters) or not values:
        raise ValueError(f"{len(values)} values for {len(clusters)} clusters")
    order = list(dict.fromkeys(clusters))
    means = np.array(
        [np.mean([v for v, c in zip(values, clusters, strict=True) if c == k]) for k in order]
    )
    estimate = float(means.mean())
    if len(means) < 2 or n_boot < 2:
        return estimate, None, None
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(0, len(means), size=(n_boot, len(means)))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])  # pyright: ignore[reportUnknownMemberType]
    return estimate, (float(low), float(high)), float(draws.std(ddof=1))


@dataclass(frozen=True)
class RandomComparison:
    """How a direction's effect compares with matched-norm random directions."""

    n_random: int
    """Random directions with a finite effect (the others are left out)."""
    p_value: float | None
    """``(1 + #{|random| >= |observed|}) / (1 + n_random)``: a rank p-value, exact when the
    direction is exchangeable with the random ones under the null (1.0 without random
    directions). None when the observed effect is not finite (STATS-08: a NaN used to get the
    smallest p); non-finite random effects are left out."""
    z: float | None
    """``(|observed| - mean |random|) / sd |random|`` (None with fewer than two randoms)."""
    ratio: float | None
    """``|observed| / median |random|`` (None without randoms or with a zero median)."""


def compare_to_random(observed: float, randoms: Sequence[float]) -> RandomComparison:
    """Compare an effect with the same effect along random directions (absolute values).

    Examples:
        >>> compare_to_random(5.0, [0.1, -0.2, 0.3]).p_value
        0.25
        >>> compare_to_random(float("nan"), [0.1, 0.2]).p_value is None
        True
    """
    r = np.abs(np.asarray(randoms, dtype=float))
    r = r[np.isfinite(r)]
    o = abs(observed)
    if not math.isfinite(o):
        return RandomComparison(n_random=len(r), p_value=None, z=None, ratio=None)
    p = float((1 + int((r >= o).sum())) / (1 + len(r)))
    z = float((o - r.mean()) / r.std(ddof=1)) if len(r) >= 2 and r.std(ddof=1) > 0 else None
    median = float(np.median(r)) if len(r) else 0.0
    return RandomComparison(
        n_random=len(r), p_value=p, z=z, ratio=o / median if median > 0 else None
    )


@dataclass(frozen=True)
class FactorEffect:
    """A factor's effect on a readout, estimated within scenarios and averaged over them."""

    term: str
    """The factor (``"S"``) or an interaction (``"L:S"``)."""
    levels: tuple[str, str]
    """``(low, high)``: the effect is high minus low."""
    estimate: float
    ci: tuple[float, float] | None
    se: float | None
    n_clusters: int
    level: float


def _contrast(
    values: Sequence[float],
    rows: Sequence[Mapping[str, str]],
    factor: str,
    levels: tuple[str, str],
) -> float | None:
    low = [v for v, r in zip(values, rows, strict=True) if r.get(factor) == levels[0]]
    high = [v for v, r in zip(values, rows, strict=True) if r.get(factor) == levels[1]]
    if not low or not high:
        return None
    return float(np.mean(high) - np.mean(low))


def _levels(rows: Sequence[Mapping[str, str]], factor: str) -> tuple[str, str]:
    found = sorted({r[factor] for r in rows if factor in r})
    if len(found) != 2:
        raise ValueError(
            f"factor {factor!r} needs exactly two levels for an effect, found {found}; pass "
            "levels= to pick two"
        )
    return found[0], found[1]


def _per_cluster(
    values: Sequence[float],
    rows: Sequence[Mapping[str, str]],
    clusters: Sequence[str],
    term: str,
    levels: Mapping[str, tuple[str, str]],
) -> dict[str, float]:
    """Within-cluster contrast of `term` for every cluster that has all the cells it needs."""
    out: dict[str, float] = {}
    for cluster in dict.fromkeys(clusters):
        idx = [i for i, c in enumerate(clusters) if c == cluster]
        vals, sub = [values[i] for i in idx], [rows[i] for i in idx]
        if ":" in term:
            a, b = term.split(":", 1)
            low_a = [(v, r) for v, r in zip(vals, sub, strict=True) if r.get(a) == levels[a][0]]
            high_a = [(v, r) for v, r in zip(vals, sub, strict=True) if r.get(a) == levels[a][1]]
            lo = _contrast([v for v, _ in low_a], [r for _, r in low_a], b, levels[b])
            hi = _contrast([v for v, _ in high_a], [r for _, r in high_a], b, levels[b])
            if lo is not None and hi is not None:
                out[cluster] = hi - lo
        else:
            contrast = _contrast(vals, sub, term, levels[term])
            if contrast is not None:
                out[cluster] = contrast
    return out


def factor_effects(
    values: Sequence[float],
    rows: Sequence[Mapping[str, str]],
    clusters: Sequence[str],
    terms: Sequence[str],
    *,
    levels: Mapping[str, tuple[str, str]] | None = None,
    baseline: Sequence[float] | None = None,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, FactorEffect]:
    """Main effects and two-way interactions of two-level factors, within scenarios.

    For a factor ``F`` with levels ``(low, high)``, each scenario contributes
    ``mean(values | F=high) - mean(values | F=low)`` over its samples (other factors averaged
    as they occur, so a balanced design gives the usual main effect); an interaction ``"A:B"``
    contributes the difference of B's contrast between A's levels. The estimate is the mean over
    scenarios, with a bootstrap interval over scenarios. With `baseline`, the per-scenario
    contrasts of `baseline` are subtracted first, which estimates the *change* in the effect
    (e.g. after an ablation) with a paired interval.

    Args:
        values: One readout per sample (e.g. the option logit difference).
        rows: The factor levels of each sample (``TokenExport.factors``).
        clusters: The scenario of each sample.
        terms: Factors (``"S"``) and interactions (``"L:S"``).
        levels: ``factor -> (low, high)``; default the two levels found, sorted.
        baseline: Readouts of the same samples under another condition.
        n_boot: Bootstrap resamples.
        level: Interval level.
        seed: Seed of the resampling.

    Raises:
        ValueError: Lengths differ; a factor does not have exactly two levels (without
            `levels`); no scenario has the cells a term needs.

    Examples:
        >>> rows = [{"S": "S0"}, {"S": "S1"}, {"S": "S0"}, {"S": "S1"}]
        >>> effects = factor_effects([0, 2, 1, 3], rows, ["a", "a", "b", "b"], ["S"])
        >>> effects["S"].estimate, effects["S"].levels
        (2.0, ('S0', 'S1'))
    """
    if not len(values) == len(rows) == len(clusters):
        raise ValueError(f"{len(values)} values, {len(rows)} rows, {len(clusters)} clusters")
    if baseline is not None and len(baseline) != len(values):
        raise ValueError(f"baseline has {len(baseline)} values for {len(values)} samples")
    chosen: dict[str, tuple[str, str]] = dict(levels or {})
    for term in terms:
        for factor in term.split(":"):
            if factor not in chosen:
                chosen[factor] = _levels(rows, factor)
    out: dict[str, FactorEffect] = {}
    for term in terms:
        per = _per_cluster(values, rows, clusters, term, chosen)
        if baseline is not None:
            base = _per_cluster(baseline, rows, clusters, term, chosen)
            per = {k: v - base[k] for k, v in per.items() if k in base}
        if not per:
            raise ValueError(f"no scenario has both levels needed for term {term!r}")
        keys = list(per)
        estimate, ci, se = cluster_bootstrap(
            [per[k] for k in keys], keys, n_boot=n_boot, level=level, seed=seed
        )
        factor = term.split(":")[-1]
        out[term] = FactorEffect(
            term=term,
            levels=chosen[factor],
            estimate=estimate,
            ci=ci,
            se=se,
            n_clusters=len(keys),
            level=level,
        )
    return out
