# Source: https://github.com/UKGovernmentBEIS/inspect_ai  src/inspect_ai/scorer/_metrics/std.py  (lines 87-121, 462-563)  # noqa: E501
# Commit: b0a495330a9284fb6a43ef1924a3351f98c99f13   Version: 0.3.297   Fetched: 2026-12-14
# Licence: MIT   Copyright (c) 2024 UK AI Security Institute
# Mode: VENDOR      Changes: functions renamed without the leading underscore; type annotations;
#                   `cast(float, ...)` replaced by `float(...)`; comments shortened; lint fixes
# Sync: re-diff on every Inspect floor move (canary: COMPAT-018 compares with stderr(cluster=))
"""Clustered standard error and the Student-t quantile, copied from Inspect (internal).

Inspect keeps these private (`inspect_ai.scorer._metrics.std`), and SPEC §1.3 forbids importing
private Inspect modules, so the audit's confidence intervals use this copy. A canary test
asserts that `clustered_stderr` equals Inspect's public `stderr(cluster=...)` on the same data.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["beta_continued_fraction", "clustered_stderr", "reg_inc_beta", "t_inv_cdf"]


def clustered_stderr(partition: list[list[float]]) -> float:
    """Clustered standard error of the mean over a cluster partition.

    For details, see Appendix A of https://arxiv.org/pdf/2411.00640.
    The version here uses a finite cluster correction (unlike the paper)
    """
    cluster_count = len(partition)

    # The finite-cluster correction divides by (cluster_count - 1), so
    # mirror the non-clustered path's n < 2 guard and return 0 rather
    # than NaN/inf when there is only a single cluster.
    if cluster_count < 2:
        return 0.0

    cluster_arrays = [np.asarray(group, dtype=float) for group in partition]
    values = np.concatenate(cluster_arrays)
    mean = float(np.mean(values))

    # sum_i sum_j (s_i - mean)(s_j - mean) over a cluster is the square
    # of that cluster's deviation sum.
    clustered_variance = 0.0
    for cluster_data in cluster_arrays:
        clustered_variance += float((cluster_data - mean).sum()) ** 2

    # Multiply by C / (C - 1) to unbias the variance estimate
    standard_error = np.sqrt(clustered_variance * cluster_count / (cluster_count - 1)) / len(values)

    return float(standard_error)


def t_inv_cdf(p: float, df: int) -> float:
    """Student-t inverse CDF, dependency-free.

    Exact to bisection precision via the regularized incomplete beta
    function (for t >= 0, `F(t) = 1 - I_x(df/2, 1/2) / 2` with
    `x = df / (df + t^2)`), rather than a Cornish-Fisher-style series.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"t quantile requires 0 < p < 1, got {p}")
    if df < 1:
        raise ValueError(f"t quantile requires df >= 1, got {df}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_inv_cdf(1.0 - p, df)

    def cdf(t: float) -> float:
        x = df / (df + t * t)
        return 1.0 - 0.5 * reg_inc_beta(df / 2.0, 0.5, x)

    # bracket the quantile, then bisect
    hi = 1.0
    while cdf(hi) < p:
        hi *= 2.0
    lo = 0.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) (Numerical Recipes 6.4)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(ln_front)
    # continued fraction converges fast for x < (a + 1) / (a + b + 2);
    # otherwise use the symmetry I_x(a, b) = 1 - I_(1-x)(b, a)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_continued_fraction(a, b, x) / a
    return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b


def beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the incomplete beta function."""
    max_iterations = 200
    epsilon = 3e-16
    tiny = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        # even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        # odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h
