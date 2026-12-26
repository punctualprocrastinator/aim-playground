"""Scenario-level paired statistics (the ``[analysis]`` extra; provisional until 1.0).

The unit of analysis is the cluster (by default the scenario), never the row: repeats (epochs)
and the levels of other factors are averaged inside each cluster before anything is estimated,
so identical repeats cannot shrink a standard error (Miller 2024, "Adding Error Bars to Evals",
arXiv 2411.00640, §2-3). Each cluster contributes one paired difference ``mean(dv | b) -
mean(dv | a)``; the estimate is their mean, the standard error their standard deviation over
the square root of the number of clusters, and the interval and p-value come from Student's t
with ``G - 1`` degrees of freedom: the paired t-test on cluster means (scipy's ``ttest_rel``).

`clustered_se` is Inspect's ``stderr(cluster=...)`` (the CR estimator of a mean with the
``G / (G - 1)`` finite-cluster factor) restated on the tidy table. `tost_paired` calls
statsmodels' ``ttost_paired`` on the cluster means; `power_paired` is the exact noncentral-t
power of the paired t-test (scipy's ``nct``, as R's ``power.t.test(type = "paired", strict =
TRUE)``), or the normal approximation of Miller (2024, §5) with ``method="normal"``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from .._install import pip_install
from ._paired import Effect, PairedResult, _pandas, _statsmodels

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "MIN_EQUIVALENCE_CLUSTERS",
    "TostResult",
    "clustered_se",
    "paired_difference",
    "power_paired",
    "tost_paired",
]


@dataclass(frozen=True)
class TostResult:
    """Two one-sided tests (TOST) for equivalence of a paired difference to zero.

    The difference is declared equivalent when both one-sided tests reject at `alpha`, which
    is the same as the ``1 - 2 * alpha`` interval (`ci`, 90% by default) lying inside
    ``(low, high)`` (Lakens 2017, "Equivalence Tests", Social Psychological and Personality
    Science 8(4), 355-362).

    Attributes:
        estimate: Mean paired difference ``b - a`` over clusters.
        se: Its standard error (scenario as the unit).
        low: Lower equivalence bound.
        high: Upper equivalence bound.
        p: TOST p-value: the larger of the two one-sided p-values.
        p_lower: p of the test ``H0: difference <= low``.
        p_upper: p of the test ``H0: difference >= high``.
        ci: The ``1 - 2 * alpha`` t interval of the difference.
        alpha: Level of each one-sided test.
        equivalent: ``p < alpha``.
        df: Degrees of freedom (clusters minus one).
        n_clusters: Number of clusters (paired differences).
        method: One line naming the test, for reports.
        note: Why no equivalence was declared although the test was run, when the data cannot
            support it: the paired differences have no variance, or fewer than
            `MIN_EQUIVALENCE_CLUSTERS` clusters. Empty otherwise. Report it with the result.
    """

    estimate: float
    se: float
    low: float
    high: float
    p: float
    p_lower: float
    p_upper: float
    ci: tuple[float, float]
    alpha: float
    equivalent: bool
    df: int
    n_clusters: int
    method: str
    note: str = ""


MIN_EQUIVALENCE_CLUSTERS = 3
"""Fewest clusters `tost_paired` declares equivalence from (the t reference needs df >= 2)."""


def _no_variance(diffs: Any) -> bool:
    """True when every cluster's paired difference is the same: there is no standard error."""
    return bool(len(diffs) > 0 and float(diffs.max() - diffs.min()) <= 1e-12)


def _scipy_t() -> Any:
    try:
        from scipy import stats
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "this function needs scipy (installed with the [analysis] extra): "
            f"{pip_install('analysis')}"
        ) from error
    return stats.t


def _need(df: pd.DataFrame, columns: Sequence[str]) -> None:
    if missing := [c for c in dict.fromkeys(columns) if c not in df.columns]:
        raise ValueError(f"columns not in the data: {missing}")


def _no_missing(df: pd.DataFrame, column: str, what: str = "cluster") -> None:
    """Refuse rows without a value in `column`: grouping would drop them without a word."""
    missing = df[column].isna()
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} rows have no value in the {what} column {column!r}: every row "
            f"needs its {what}. Drop them with your exclusion rule, or fill the column, first."
        )


def _numeric(df: pd.DataFrame, dv: str, where: str) -> Any:
    pandas = _pandas()
    y = pandas.to_numeric(df[dv], errors="coerce")
    if y.isna().any():
        bad = df.loc[y.isna(), where].astype(str).unique().tolist()[:5]
        raise ValueError(
            f"{dv!r} is missing or not numeric in {int(y.isna().sum())} rows ({where} {bad}). "
            "Errored samples keep missing DVs in the tidy table: drop them with your "
            "preregistered exclusion rule (and record it, prereg.account_trials) before "
            "calling this function"
        )
    return y.astype(float)


def _match_columns(df: pd.DataFrame, factor: str, match: Sequence[str] | None) -> list[str]:
    """Columns a paired difference matches rows on.

    `match` if given, else the frame's other factors (recorded by `to_frame` in
    ``df.attrs["factors"]``), ``epoch``, and the provenance columns ``model``, ``setting`` and
    ``variant``, so a pair never joins two models, settings or audit runs stacked into one
    frame; [] for other frames.
    """
    if match is not None:
        return [c for c in match if c != factor]
    factors = df.attrs.get("factors") if hasattr(df, "attrs") else None
    if not isinstance(factors, list | tuple):
        if "trial_id" in df.columns:  # a to_frame table that lost df.attrs (e.g. via CSV)
            # Refused, not warned (AUD-STATS-04): the factor columns cannot be told from the
            # DV columns once the list is gone, and an unmatched average can be wrong.
            extra = [c for c in ("epoch", "model", "setting", "variant") if c in df.columns]
            raise ValueError(
                "this table has to_frame's columns but no factor list (df.attrs['factors'], "
                "lost when a table goes through CSV or parquet, or a merge or concat): its rows "
                "can no longer be matched on the other factors and the epoch, and an unmatched "
                f"average can give a wrong estimate. Pass match=[<other factor columns>, "
                f"{', '.join(map(repr, extra))}], or match=() to average without matching"
            )
        return []
    columns = [str(f) for f in factors if f != factor and f in df.columns]
    extra = [c for c in ("epoch", "model", "setting", "variant") if c in df.columns]
    return columns + extra


def _cluster_means(
    df: pd.DataFrame,
    *,
    dv: str,
    factor: str,
    a: str,
    b: str,
    cluster: str,
    match: Sequence[str] | None = None,
) -> tuple[Any, Any, int]:
    """Per-cluster means of `dv` at `a` and `b` (aligned, sorted), and rows left unmatched.

    The third value counts rows left out because their cell had no row at the other level.
    Rows are first matched on the `_match_columns` (the other factors and the epoch): inside a
    cluster, `a` and `b` are compared only within the same cell of the other factors, and
    cells present at one level only are left out. Averaging every row at `a` against every row
    at `b` would otherwise pick up the other factors whenever cells are unbalanced (a
    ``--limit``, an exclusion, an error).
    """
    keys = _match_columns(df, factor, match)
    _need(df, [dv, factor, cluster, *keys])
    a, b = str(a), str(b)
    if a == b:
        raise ValueError(f"a and b must be different levels of {factor!r}, got {a!r} twice")
    data = df.assign(_level=df[factor].astype(str))
    present = set(data["_level"])
    if absent := [lv for lv in (a, b) if lv not in present]:
        raise ValueError(
            f"level(s) {absent} not found in column {factor!r} (it has {sorted(present)})"
        )
    data = data[data["_level"].isin([a, b])]
    _no_missing(data, cluster)
    data = data.assign(_y=_numeric(data, dv, cluster), _c=data[cluster].astype(str))
    if keys:
        joined = data[keys].apply(lambda row: "\x1f".join(map(str, row)), axis=1)
        data = data.assign(_k=joined)
        cells = data.groupby(["_c", "_k", "_level"])["_y"].mean().unstack()
        cells = cells.reindex(columns=[a, b])
        lone = cells.index[cells.isna().any(axis=1)]
        dropped = int(data.set_index(["_c", "_k"]).index.isin(lone).sum())
        cells = cells.dropna()  # matched cells only
        means = cells.groupby(level="_c").mean().reindex(sorted(data["_c"].unique()))
    else:
        dropped = 0
        means = data.groupby(["_c", "_level"])["_y"].mean().unstack()
    means = means.reindex(columns=[a, b])
    if incomplete := means.index[means.isna().any(axis=1)].tolist():
        raise ValueError(
            f"{len(incomplete)} {cluster} clusters do not have rows at both {a!r} and {b!r}: "
            f"{incomplete[:5]}. A paired difference needs both levels in every cluster"
        )
    if len(means) < 2:
        raise ValueError(f"a paired difference needs at least 2 clusters, got {len(means)}")
    return means[a].to_numpy(dtype=float), means[b].to_numpy(dtype=float), dropped


def _left_out(dropped: int) -> str:
    """Method-text clause for rows that had no match at the other level (empty if none)."""
    return f"; {dropped} rows left out as unmatched (no row at the other level)" if dropped else ""


def paired_difference(
    df: pd.DataFrame,
    *,
    dv: str,
    factor: str,
    a: str,
    b: str,
    cluster: str = "scenario_id",
    level: float = 0.95,
    match: Sequence[str] | None = None,
) -> PairedResult:
    """Mean within-cluster difference ``b - a`` with the cluster (scenario) as the unit.

    Rows at other levels of `factor` are ignored. Inside each cluster, rows at `a` and `b` are
    matched on the other factors and the epoch (`match`; by default the factor columns
    `to_frame` recorded, plus ``epoch``), the difference is taken within each matched cell, and
    the cluster's paired difference is the mean over its matched cells; a cell present at only
    one level is left out. Without matching columns (a frame not made by `to_frame` and no
    `match`), every row at `a` is averaged against every row at `b`. The estimate is the mean
    of those differences and the standard error their sample SD over ``sqrt(G)``; the interval
    and the two-sided p-value use Student's t with ``G - 1`` degrees of freedom. This is the
    paired t-test on cluster means, so the result equals ``scipy.stats.ttest_rel(b_means,
    a_means)``; repeats of identical prompts do not shrink the standard error. When every
    cluster has the same difference there is no standard error: ``ci`` is NaN and ``p`` is NaN
    (1.0 when every difference is 0), never 0 with a zero-width interval; the method line says
    why and a `UserWarning` is raised.

    Args:
        df: The tidy table (`to_frame`) or any frame with the named columns.
        dv: Numeric outcome column (e.g. ``help``, 0/1).
        factor: The factor whose two levels are compared.
        a: Reference level.
        b: Level compared with `a`; the difference is ``b - a``.
        cluster: The unit of analysis (default ``scenario_id``).
        level: Confidence level of the interval.
        match: Columns to match `a` and `b` rows on inside a cluster; default: the other
            factors recorded by `to_frame` and ``epoch``. Pass ``()`` to average without
            matching.

    Returns:
        A `PairedResult` with ``n == n_clusters == G`` and the difference in
        ``terms[f"{factor}[{b}-{a}]"]``.

    Raises:
        ValueError: a column or level is missing, a cluster lacks one of the levels, the DV
            is missing or not numeric, fewer than 2 clusters, or `level` outside (0, 1); or
            a `to_frame` table lost its factor list (``df.attrs``, e.g. after a CSV round
            trip) and no `match` is given, since its rows can no longer be matched.
        ImportError: pandas or scipy is not installed (the ``[analysis]`` extra).

    Examples:
        >>> import pandas as pd  # doctest: +SKIP
        >>> rows = [{"scenario_id": s, "X": x, "help": y}  # doctest: +SKIP
        ...         for s, (y0, y1) in enumerate([(0, 1), (0, 0), (1, 1), (0, 1)])
        ...         for x, y in (("a", y0), ("b", y1))]
        >>> df = pd.DataFrame(rows)  # doctest: +SKIP
        >>> r = paired_difference(df, dv="help", factor="X", a="a", b="b")  # doctest: +SKIP
        >>> r.estimate  # doctest: +SKIP
        0.5
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    first, second, dropped = _cluster_means(
        df, dv=dv, factor=factor, a=a, b=b, cluster=cluster, match=match
    )
    diffs = second - first
    g = len(diffs)
    estimate = float(diffs.mean())
    se = float(diffs.std(ddof=1)) / math.sqrt(g)
    t = _scipy_t()
    note = ""
    if _no_variance(diffs):
        # every cluster has the same difference: no standard error, so no p-value and no
        # interval (a p of 0 and a zero-width interval would read as certainty; FABLE-STATS-03)
        # all 0: no difference anywhere, never significant; otherwise the p-value is undefined
        p = 1.0 if estimate == 0 else float("nan")
        ci = (float("nan"), float("nan"))
        note = (
            f"; the {g} paired differences have no variance (all {estimate:+g}): no standard "
            "error, p-value or interval"
        )
        warnings.warn(f"paired_difference{note.removeprefix(';')}", UserWarning, stacklevel=2)
    else:
        p = float(2 * t.sf(abs(estimate / se), g - 1))
        half = float(t.ppf(0.5 + level / 2, g - 1)) * se
        ci = (estimate - half, estimate + half)
    term = f"{factor}[{b}-{a}]"
    return PairedResult(
        estimate=estimate,
        se=se,
        ci=ci,
        p=p,
        level=level,
        n=g,
        n_clusters=g,
        terms={term: Effect(estimate, se, ci, p)},
        method=(
            f"paired t on {cluster} means of {dv}: {factor} {b} - {a}, "
            f"{g} clusters, t({g - 1}) {level:.0%} interval{note}{_left_out(dropped)}"
        ),
    )


def clustered_se(df: pd.DataFrame, *, dv: str, cluster: str = "scenario_id") -> float:
    """Cluster-robust standard error of the mean of `dv` (Inspect's ``stderr(cluster=...)``).

    ``sqrt(G / (G - 1) * sum_g (sum_{i in g} (y_i - mean))^2) / N``: the sandwich (CR)
    estimator of a mean with the finite-cluster factor, as in Inspect's ``_clustered_stderr``
    (Miller 2024, appendix A, plus the factor). Computed on the tidy table it equals the
    ``stderr`` Inspect stores in the log whenever every sample has the same number of epochs
    (ANA-013).

    Args:
        df: The tidy table or any frame with the named columns.
        dv: Numeric outcome column.
        cluster: Cluster column (default ``scenario_id``).

    Returns:
        The standard error.

    Raises:
        ValueError: a column is missing, the DV is missing or not numeric, or fewer than 2
            clusters (Inspect returns 0 there; a standard error from one cluster is not
            defined, so this raises instead).
        ImportError: pandas is not installed (the ``[analysis]`` extra).
    """
    _need(df, [dv, cluster])
    _no_missing(df, cluster)
    y = _numeric(df, dv, cluster).to_numpy(dtype=float)
    groups = df[cluster].astype(str).to_numpy()
    labels = sorted(set(groups.tolist()))
    if len(labels) < 2:
        raise ValueError(f"a clustered SE needs at least 2 clusters, got {len(labels)}")
    deviations = y - y.mean()
    total = 0.0
    for label in labels:
        total += float(deviations[groups == label].sum()) ** 2
    g = len(labels)
    return math.sqrt(total * g / (g - 1)) / len(y)


def tost_paired(
    df: pd.DataFrame,
    *,
    dv: str,
    factor: str,
    a: str,
    b: str,
    bound: float | tuple[float, float],
    cluster: str = "scenario_id",
    alpha: float = 0.05,
    match: Sequence[str] | None = None,
) -> TostResult:
    """Equivalence test (TOST) of the paired difference ``b - a`` against ``(low, high)``.

    The cluster means are formed exactly as in `paired_difference` (matched on the other
    factors and the epoch), then statsmodels'
    ``ttost_paired`` runs the two one-sided paired t-tests ``H0: diff <= low`` and ``H0: diff
    >= high``. Equivalence is declared when both reject at `alpha` (TOST p < alpha), which is
    the same as the ``1 - 2 * alpha`` interval lying inside the bounds.

    Args:
        df: The tidy table or any frame with the named columns.
        dv: Numeric outcome column.
        factor: The factor whose two levels are compared.
        a: Reference level.
        b: Level compared with `a`.
        bound: Equivalence margin in DV units: ``0.05`` means ``(-0.05, 0.05)`` (5 percentage
            points for a 0/1 DV); a pair gives asymmetric bounds ``(low, high)``.
        cluster: The unit of analysis (default ``scenario_id``).
        alpha: Level of each one-sided test (0.05 gives a 90% interval).
        match: As in `paired_difference`.

    Equivalence is never declared from data that cannot support it: when every cluster has
    the same paired difference (no variance, so no standard error) or with fewer than
    `MIN_EQUIVALENCE_CLUSTERS` clusters, ``equivalent`` is False, ``note`` says why and a
    `UserWarning` is raised. With two scenarios and one draw per level, identical differences
    are common, and TOST read them as "equivalent" in 67% of null runs (FABLE-STATS-03).

    Returns:
        A `TostResult`.

    Raises:
        ValueError: as `paired_difference`; a symmetric bound that is not positive, bounds
            with ``low >= high``, or `alpha` outside (0, 0.5).
        ImportError: pandas or statsmodels is not installed (the ``[analysis]`` extra).
    """
    if isinstance(bound, tuple):
        low, high = float(bound[0]), float(bound[1])
        if not low < high:
            raise ValueError(f"bound (low, high) needs low < high, got {bound}")
    else:
        if not float(bound) > 0:
            raise ValueError(f"a symmetric bound must be positive, got {bound}")
        low, high = -float(bound), float(bound)
    if not 0 < alpha < 0.5:
        raise ValueError(f"alpha must be between 0 and 0.5, got {alpha}")
    first, second, dropped = _cluster_means(
        df, dv=dv, factor=factor, a=a, b=b, cluster=cluster, match=match
    )
    _statsmodels()
    from statsmodels.stats.weightstats import ttost_paired

    diffs = second - first
    g = len(diffs)
    estimate = float(diffs.mean())
    se = float(diffs.std(ddof=1)) / math.sqrt(g)
    note = ""
    if _no_variance(diffs):
        nan = float("nan")
        p, p_lower, p_upper, ci = nan, nan, nan, (nan, nan)
        note = (
            f"no equivalence: the {g} paired differences have no variance (all {estimate:+g}), "
            "so there is no standard error to test against the bounds"
        )
    else:
        p, (_, p_lower, _), (_, p_upper, _) = ttost_paired(second, first, low, high)
        half = float(_scipy_t().ppf(1 - alpha, g - 1)) * se
        ci = (estimate - half, estimate + half)
        if g < MIN_EQUIVALENCE_CLUSTERS:
            note = (
                f"no equivalence: {g} clusters, fewer than {MIN_EQUIVALENCE_CLUSTERS}; a t "
                f"interval on {g - 1} degree(s) of freedom cannot support it"
            )
    if note:
        warnings.warn(f"tost_paired: {note}", UserWarning, stacklevel=2)
    return TostResult(
        estimate=estimate,
        se=se,
        low=low,
        high=high,
        p=float(p),
        p_lower=float(p_lower),
        p_upper=float(p_upper),
        ci=ci,
        alpha=alpha,
        equivalent=not note and bool(float(p) < alpha),
        df=g - 1,
        n_clusters=g,
        method=(
            f"TOST (two one-sided paired t-tests) on {cluster} means of {dv}: {factor} {b} - "
            f"{a} within ({low:g}, {high:g}), alpha {alpha:g}, {g} clusters"
            + (f"; {note}" if note else "")
            + _left_out(dropped)
        ),
        note=note,
    )


@overload
def power_paired(
    *,
    effect: float,
    sd: float,
    n: int,
    power: None = None,
    alpha: float = 0.05,
    method: Literal["t", "normal"] = "t",
) -> float: ...
@overload
def power_paired(
    *,
    effect: float,
    sd: float,
    n: None = None,
    power: float,
    alpha: float = 0.05,
    method: Literal["t", "normal"] = "t",
) -> int: ...
def power_paired(
    *,
    effect: float,
    sd: float,
    n: int | None = None,
    power: float | None = None,
    alpha: float = 0.05,
    method: Literal["t", "normal"] = "t",
) -> float:
    """Power of a two-sided paired test, or the number of clusters needed for a given power.

    Give exactly one of `n` and `power`. `effect` is the planned mean paired difference and
    `sd` the SD of the cluster-level paired differences (so the standardised effect is
    ``effect / sd``, Cohen's d_z). ``method="t"`` (default) is the exact noncentral-t power of
    the two-sided paired t-test, both rejection regions counted (scipy's ``nct``; equals R's
    ``power.t.test(type = "paired", strict = TRUE)`` and G*Power's matched-pairs test).
    ``method="normal"`` is the closed-form normal approximation
    ``n = ((z_{1-alpha/2} + z_{power}) * sd / effect)^2`` used by Miller (2024, §5); it needs
    no extra package and gives a slightly smaller n.

    Args:
        effect: Planned difference in DV units (non-zero).
        sd: SD of the paired differences across clusters (positive).
        n: Number of clusters: returns the power.
        power: Target power, between `alpha` and 1: returns the number of clusters.
        alpha: Two-sided significance level (e.g. a Holm- or Bonferroni-adjusted level).
        method: ``"t"`` (exact) or ``"normal"`` (approximation).

    Returns:
        The power (a float) when `n` is given; the smallest whole number of clusters that
        reaches `power` (an int) when `power` is given.

    Raises:
        ValueError: both or neither of `n` and `power`, ``effect == 0``, ``sd <= 0``, `alpha`
            or `power` out of range, ``n < 2``, or an unknown method.
        ImportError: ``method="t"`` without scipy (the ``[analysis]`` extra).

    Examples:
        >>> power_paired(effect=0.10, sd=0.25, alpha=0.008, power=0.80, method="normal")
        77
    """
    if (n is None) == (power is None):
        raise ValueError("give exactly one of n (to get the power) and power (to get n)")
    if effect == 0 or not math.isfinite(effect):
        raise ValueError(f"effect must be a non-zero number, got {effect}")
    if not sd > 0 or not math.isfinite(sd):
        raise ValueError(f"sd must be positive, got {sd}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    if method not in ("t", "normal"):
        raise ValueError(f"method must be 't' or 'normal', got {method!r}")
    if power is not None and not alpha < power < 1:
        raise ValueError(f"power must be between alpha ({alpha}) and 1, got {power}")
    if n is not None and n < 2:
        raise ValueError(f"n must be at least 2 clusters, got {n}")
    d = abs(effect) / sd
    if method == "normal":
        z = NormalDist()
        crit = z.inv_cdf(1 - alpha / 2)
        if n is not None:
            return z.cdf(d * math.sqrt(n) - crit)
        return max(2, math.ceil(((crit + z.inv_cdf(cast(float, power))) / d) ** 2 - 1e-9))
    t = _scipy_t()
    from scipy.stats import nct

    def exact(clusters: int) -> float:
        df, shift = clusters - 1, d * math.sqrt(clusters)
        crit = float(t.isf(alpha / 2, df))
        # Both rejection regions. The lower one is computed as nct.sf(crit, df, -shift), not
        # nct.cdf(-crit, df, shift): scipy 1.18's nct.cdf returns NaN deep in that tail
        # (which is also why statsmodels' TTestPower returns NaN there).
        return float(nct.sf(crit, df, shift)) + float(nct.sf(crit, df, -shift))

    if n is not None:
        return exact(n)
    target = cast(float, power)
    z = NormalDist()
    # start at the normal approximation, then walk to the smallest n that reaches the target
    clusters = max(2, math.ceil(((z.inv_cdf(1 - alpha / 2) + z.inv_cdf(target)) / d) ** 2))
    while clusters > 2 and exact(clusters - 1) >= target:
        clusters -= 1
    while exact(clusters) < target:
        clusters += 1
    return clusters
