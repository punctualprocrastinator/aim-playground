"""Paired differences, clustered intervals and the noise band (core; no pandas)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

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
