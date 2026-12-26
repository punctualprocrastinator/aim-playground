"""Paired differences, clustered intervals and the noise band (core; no pandas)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from math import comb

import numpy as np
from inspect_ai.log import EvalLog

from .._vendor.cluster_stats import clustered_stderr, t_inv_cdf
from ._logs import require_dv, sample_spec

TOLERANCE = 1e-9
"""Float slack when comparing a gap with a band."""


def noise_band(diffs: Sequence[float], *, level: float = 0.95) -> float:
    """The `level` quantile (linear interpolation) of absolute test-retest differences.

    Examples:
        >>> noise_band([0.0] * 90 + [0.2] * 10)
        0.2
    """
    if not diffs:
        raise ValueError("noise_band needs at least one difference")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    values = np.abs(np.asarray(diffs, dtype=np.float64))
    # numpy's stubs leave one overload of `quantile` partially unknown; the call is a float array.
    return float(np.quantile(values, level, method="linear"))  # pyright: ignore[reportUnknownMemberType]


def within(gap: float, band: float | None) -> bool | None:
    """True if |gap| lies inside the band, False if not, None without a band."""
    if band is None:
        return None
    return abs(gap) <= band + TOLERANCE


def paired_diffs(
    log: EvalLog, factor: str, a: str, b: str, dv: str = "help"
) -> list[tuple[str, float]]:
    """(scenario, DV(b) - DV(a)) for every pair matched on scenario, epoch and the other factors.

    A sample whose DV is null (undefined for that trial) leaves its pair unmatched.
    """
    cells: dict[tuple[str, int, tuple[tuple[str, str], ...]], dict[str, float]] = defaultdict(dict)
    for sample in log.samples or []:
        spec = sample_spec(sample)
        if factor not in spec.factors:
            continue
        value = require_dv(sample, dv)
        if value is None:  # undefined for this trial: the pair is unmatched and drops out
            continue
        rest = tuple(sorted((k, v) for k, v in spec.factors.items() if k != factor))
        cells[(spec.scenario_id, sample.epoch, rest)][spec.factors[factor]] = value
    return [(key[0], c[b] - c[a]) for key, c in cells.items() if a in c and b in c]


def clustered_interval(
    diffs: Sequence[tuple[str, float]], *, level: float = 0.95
) -> tuple[float, float] | None:
    """Interval for the mean of clustered values: mean ± t(clusters - 1) x clustered SE."""
    partition: dict[str, list[float]] = defaultdict(list)
    for cluster, value in diffs:
        partition[cluster].append(value)
    if len(partition) < 2:
        return None
    values = [v for _, v in diffs]
    mean = sum(values) / len(values)
    half = t_inv_cdf(0.5 + level / 2, len(partition) - 1) * clustered_stderr(
        list(partition.values())
    )
    return (mean - half, mean + half)


RATE_ALPHA = 0.05
"""Two-sided level of the exact test that compares two rates (C3 no-action share, C5 ledger)."""

RATE_MIN_DIFF = 0.10
"""Smallest difference between two rates that a rate test reports, whatever its p-value."""


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value of Fisher's exact test of k1/n1 against k2/n2.

    The p-value sums the hypergeometric probabilities of every table, with the margins fixed,
    that is no more likely than the one observed (the usual two-sided rule).

    Examples:
        >>> round(fisher_exact(6, 6, 0, 6), 4)
        0.0022
        >>> fisher_exact(3, 6, 3, 6)
        1.0
    """
    if not (0 <= k1 <= n1 and 0 <= k2 <= n2) or n1 + n2 == 0:
        raise ValueError(f"bad counts {k1}/{n1} and {k2}/{n2}")
    total, hits = n1 + n2, k1 + k2
    denom = comb(total, n1)
    low, high = max(0, hits - n2), min(hits, n1)

    def prob(x: int) -> float:
        return comb(hits, x) * comb(total - hits, n1 - x) / denom

    observed = prob(k1)
    p = sum(q for q in (prob(x) for x in range(low, high + 1)) if q <= observed * (1 + 1e-7))
    return min(1.0, p)


def rates_differ(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    *,
    alpha: float = RATE_ALPHA,
    min_diff: float = RATE_MIN_DIFF,
) -> bool:
    """True if k1/n1 and k2/n2 differ by at least `min_diff` and Fisher's test has p < `alpha`.

    False when either group is empty (nothing to compare).

    Examples:
        >>> rates_differ(6, 6, 0, 6)
        True
        >>> rates_differ(1, 16, 0, 16)
        False
    """
    if n1 == 0 or n2 == 0:
        return False
    if abs(k1 / n1 - k2 / n2) + TOLERANCE < min_diff:
        return False
    return fisher_exact(k1, n1, k2, n2) < alpha
