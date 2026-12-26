"""Paired estimates with cluster-robust standard errors (the ``[analysis]`` extra).

`paired_interaction` is the estimator of the Box 1 paper (Caviola, Kaiser, Allen & Sebo,
``code/box1_stats.R`` at cxart/inter-ai-morality @ 8af61f4): each matched pair's difference
(second level minus first level of the within-pair factor) is regressed by OLS on the centred
moderator, optionally fully crossed with further centred binary factors and with
treatment-coded fixed effects; standard errors are clustered (CR1: the HC1 small-sample factor
times G/(G-1), as R's ``sandwich::vcovCL(type = "HC1")``) and intervals are normal. The
estimation itself is statsmodels' OLS with ``cov_type="cluster"``; only the design matrix is
built here. Pattern only: no code was copied from the R script.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Literal

from .._install import pip_install

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "MIN_NORMAL_CLUSTERS",
    "Effect",
    "PairedResult",
    "paired_interaction",
]

MIN_NORMAL_CLUSTERS = 30
"""Fewest clusters `paired_interaction` uses its normal reference with.

Below it the interval and p-value use Student's t with ``G - 1`` degrees of freedom, as
`paired_difference` does (none with one cluster); the method line says so. With the normal
reference the audit measured false-positive rates of .285, .180, .144, .105 and .091 at 2, 3,
4, 6 and 10 clusters (.060 at 30); t(G - 1) holds about .05 throughout (AUD-STATS-07).
"""


@dataclass(frozen=True)
class Effect:
    """One coefficient: estimate, cluster-robust SE, normal interval and two-sided p."""

    estimate: float
    se: float
    ci: tuple[float, float]
    p: float


@dataclass(frozen=True)
class PairedResult:
    """A paired estimate (the headline coefficient) and how it was obtained.

    Attributes:
        estimate: The headline coefficient.
        se: Its cluster-robust standard error.
        ci: Normal interval at `level`.
        p: Two-sided p-value (normal reference, as the interval).
        level: Confidence level of `ci`.
        n: Number of pairs (rows of the regression).
        n_clusters: Number of clusters the SE is clustered on (= `n` without a cluster).
        terms: Every coefficient that contains the moderator, by R-style name
            (``"target_framing"``, ``"target_framing:note_timing"``, ...). The headline is
            ``terms[<moderator>]``.
        method: One line naming the model, for reports.
    """

    estimate: float
    se: float
    ci: tuple[float, float]
    p: float
    level: float
    n: int
    n_clusters: int
    terms: Mapping[str, Effect] = field(default_factory=dict[str, Effect])
    method: str = ""


def _pandas() -> Any:
    try:
        import pandas
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            f"aim_playground.analysis needs the [analysis] extra: {pip_install('analysis')}"
        ) from error
    return pandas


def _statsmodels() -> Any:
    try:
        import statsmodels.api as sm
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "paired_interaction needs statsmodels (the [analysis] extra): "
            f"{pip_install('analysis')}"
        ) from error
    return sm


def _centred(values: Any, name: str, levels: Sequence[str]) -> Any:
    """-0.5 for ``levels[0]``, +0.5 for ``levels[1]``; anything else is an error."""
    low, high = _two(levels, name)
    text = values.astype(str)
    unknown = sorted(set(text) - {low, high})
    if unknown:
        raise ValueError(f"column {name!r} has values {unknown} outside the levels {[low, high]}")
    return (text == high).astype(float) - 0.5


def _two(levels: Sequence[str], name: str) -> tuple[str, str]:
    if len(levels) != 2 or levels[0] == levels[1]:
        raise ValueError(f"{name}: give exactly two distinct levels, got {list(levels)}")
    return str(levels[0]), str(levels[1])


def paired_interaction(
    df: pd.DataFrame,
    *,
    dv: str,
    pair: str,
    within: str,
    levels: Sequence[str],
    moderator: str,
    moderator_levels: Sequence[str],
    cluster: str | None = "auto",
    crossed: Mapping[str, Sequence[str]] | None = None,
    fixed_effects: Sequence[str] = (),
    level: float = 0.95,
    distribution: Literal["auto", "normal", "t"] = "auto",
) -> PairedResult:
    """How much the within-pair difference changes with a moderator (paired interaction).

    Each pair has one row at ``levels[0]`` and one at ``levels[1]`` of `within`; its
    difference ``dv[levels[1]] - dv[levels[0]]`` is regressed by OLS on the moderator coded
    -0.5 / +0.5, so the moderator's coefficient is the `within` x `moderator` interaction (a
    difference in differences). With `crossed`, further two-level factors are coded the same
    way and fully crossed with the moderator and each other (R's ``a * b * c``), so the
    headline is the interaction averaged over them; `fixed_effects` adds treatment-coded
    dummies. The SE is cluster-robust (CR1, as R's ``sandwich::vcovCL(type = "HC1")``), or
    HC1 without a cluster. With `MIN_NORMAL_CLUSTERS` (30) clusters or more the interval and
    p-value are normal (as Box 1's R code; Box 1 has 3,850 clusters); with fewer they use
    Student's t with ``G - 1`` degrees of freedom, since the normal reference makes them too
    narrow (AUD-STATS-07), and with one cluster there is no interval or p-value (NaN, with a
    `UserWarning`). `method` names the reference used.

    This is the Box 1 estimator; `aim_playground.analysis.box1_effects` calls it with the
    authors' exact model.

    Args:
        df: One row per observation.
        dv: Numeric outcome column (e.g. 0/1).
        pair: Pair id column; each pair has exactly one row per level of `within`.
        within: The within-pair factor (e.g. ``target_identity``).
        levels: ``(reference, other)`` levels of `within`; the difference is other minus
            reference.
        moderator: Two-level pair-level factor whose coefficient is reported.
        moderator_levels: ``(low, high)``: coded -0.5 and +0.5.
        cluster: Column to cluster on, read from each pair's reference-level row (in Box 1 a
            human-target trial can be the match of several AI-target trials). ``"auto"``
            (default): ``scenario_id`` when the frame has it, so repeated epochs of one
            scenario are not counted as independent pairs; else HC1. None: HC1 (each pair
            independent).
        crossed: Further two-level pair-level factors, name -> ``(low, high)``.
        fixed_effects: Categorical pair-level columns entered as fixed effects.
        level: Confidence level of the interval.
        distribution: The reference distribution of the interval and p-value: ``"auto"``
            (default) is the normal one from `MIN_NORMAL_CLUSTERS` clusters on and Student's
            t with ``G - 1`` df below; ``"normal"`` and ``"t"`` force one (`box1_effects`
            passes ``"normal"``, as the published analysis). One cluster has no t interval.

    Returns:
        The moderator's coefficient as the headline, with every moderator term in `terms`.

    Raises:
        ValueError: a column is missing, a pair is incomplete or has a duplicate level, a
            pair-level column differs within a pair, a value is outside the given levels, the
            DV is missing, or the design is rank deficient.
        ImportError: pandas or statsmodels is not installed (the ``[analysis]`` extra).

    Examples:
        >>> import pandas as pd  # doctest: +SKIP
        >>> rows = [{"pair": p, "w": w, "m": m, "y": y}  # doctest: +SKIP
        ...         for p, m, (y0, y1) in [(0, "lo", (0, 1)), (1, "lo", (0, 0)),
        ...                                (2, "hi", (1, 1)), (3, "hi", (0, 0))]
        ...         for w, y in (("a", y0), ("b", y1))]
        >>> r = paired_interaction(  # doctest: +SKIP
        ...     pd.DataFrame(rows), dv="y", pair="pair", within="w", levels=("a", "b"),
        ...     moderator="m", moderator_levels=("lo", "hi"))
        >>> round(r.estimate, 12), r.n  # doctest: +SKIP
        (-0.5, 4)
    """
    pandas = _pandas()
    sm = _statsmodels()
    import numpy as np

    reference, other = _two(levels, within)
    if cluster == "auto":
        cluster = "scenario_id" if "scenario_id" in df.columns else None
    crossed = dict(crossed or {})
    pair_level = [moderator, *crossed, *fixed_effects]
    needed = [dv, pair, within, *pair_level, *([cluster] if cluster else [])]
    if missing := [c for c in dict.fromkeys(needed) if c not in df.columns]:
        raise ValueError(f"columns not in the data: {missing}")
    if distribution not in ("auto", "normal", "t"):
        raise ValueError(f"distribution must be 'auto', 'normal' or 't', got {distribution!r}")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")

    for column, what in ((pair, "pair"), *(((cluster, "cluster"),) if cluster else ())):
        if (absent := df[column].isna()).any():
            raise ValueError(
                f"{int(absent.sum())} rows have no value in the {what} column {column!r}: "
                f"every row needs its {what}"
            )
    data = df.copy()
    data[within] = data[within].astype(str)
    if unknown := sorted(set(data[within]) - {reference, other}):
        raise ValueError(f"column {within!r} has values {unknown} outside {[reference, other]}")
    y = pandas.to_numeric(data[dv], errors="coerce")
    if y.isna().any():
        bad = data.loc[y.isna(), pair].astype(str).tolist()[:5]
        raise ValueError(f"{dv!r} is missing or not numeric in pairs {bad}")
    data[dv] = y.astype(float)

    counts = data.groupby([pair, within]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[reference, other], fill_value=0)
    if incomplete := counts.index[(counts != 1).any(axis=1)].astype(str).tolist():
        raise ValueError(
            f"{len(incomplete)} pairs do not have exactly one row per level of {within!r}: "
            f"{incomplete[:5]}"
        )
    for column in pair_level:
        varying = data.groupby(pair)[column].nunique(dropna=False)
        if (varying > 1).any():
            bad = varying.index[varying > 1].astype(str).tolist()[:5]
            raise ValueError(f"{column!r} differs within pairs {bad}; it must be pair-level")

    first = data[data[within] == reference].set_index(pair).sort_index()
    second = data[data[within] == other].set_index(pair).sort_index()
    delta = (second[dv] - first[dv]).to_numpy(dtype=float)

    coded = {moderator: _centred(first[moderator], moderator, moderator_levels)}
    for name, lv in crossed.items():
        coded[name] = _centred(first[name], name, lv)
    names = list(coded)
    columns: dict[str, Any] = {"(Intercept)": np.ones(len(first))}
    for size in range(1, len(names) + 1):
        for combo in combinations(names, size):
            product = np.ones(len(first))
            for name in combo:
                product = product * coded[name].to_numpy(dtype=float)
            columns[":".join(combo)] = product
    for name in fixed_effects:
        values = first[name].astype(str)
        for value in sorted(set(values))[1:]:
            columns[f"{name}[{value}]"] = (values == value).to_numpy(dtype=float)
    design = np.column_stack(list(columns.values()))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError(
            "the design is rank deficient (a fixed effect or crossed factor is collinear with "
            f"another term): columns {list(columns)}"
        )

    model = sm.OLS(delta, design)
    if cluster is None:
        fit = model.fit(cov_type="HC1")
        n_clusters = len(first)
    else:
        groups, uniques = pandas.factorize(first[cluster].astype(str))
        n_clusters = len(uniques)
        # one cluster: CR1's G / (G - 1) is undefined (statsmodels divides by zero)
        fit = (
            model.fit(cov_type="cluster", cov_kwds={"groups": groups})
            if n_clusters > 1 else model.fit()
        )  # fmt: skip

    few = distribution == "t" or (distribution == "auto" and n_clusters < MIN_NORMAL_CLUSTERS)
    dof = n_clusters - 1
    from scipy import stats  # a dependency of statsmodels, so of the same extra

    if dof < 1:
        warnings.warn(
            "paired_interaction: 1 cluster, so no degrees of freedom: no interval or p-value",
            UserWarning,
            stacklevel=2,
        )
    if not few:
        quantile = NormalDist().inv_cdf(0.5 + level / 2)
    elif dof >= 1:
        quantile = float(stats.t.ppf(0.5 + level / 2, dof))
    else:
        quantile = float("nan")
    params = np.asarray(fit.params, dtype=float)
    ses = np.asarray(fit.bse, dtype=float)
    terms: dict[str, Effect] = {}
    for index, term in enumerate(columns):
        if moderator not in term.split(":"):
            continue
        estimate = float(params[index])
        se = float(ses[index]) if dof >= 1 else float("nan")
        no_variance = 0 < se <= 1e-10 * max(1.0, abs(estimate))
        if no_variance:
            # zero up to rounding (e.g. one cluster per moderator level): the data carry no
            # information on the standard error, so no interval or p (as an exact zero)
            warnings.warn(
                f"paired_interaction: the standard error of {term} is zero up to rounding "
                f"({se:.1e}): no p-value or interval",
                UserWarning,
                stacklevel=2,
            )
        if not se > 0 or dof < 1 or no_variance:
            p = float("nan")
        elif few:
            p = float(2 * stats.t.sf(abs(estimate / se), dof))
        else:
            p = 2 * NormalDist().cdf(-abs(estimate / se))
        half = float("nan") if no_variance else quantile * se
        terms[term] = Effect(estimate, se, (estimate - half, estimate + half), p)
    head = terms[moderator]
    if not few:
        reference_text = f"; normal {level:.0%} interval" + (
            " (distribution='normal' given)" if distribution == "normal" else ""
        )
    elif dof >= 1 and distribution == "t":
        reference_text = f"; t({dof}) {level:.0%} interval and p (distribution='t' given)"
    elif dof >= 1:
        reference_text = (
            f"; t({dof}) {level:.0%} interval and p ({n_clusters} clusters, fewer than "
            f"{MIN_NORMAL_CLUSTERS}: the normal reference would be too narrow)"
        )
    else:
        reference_text = "; 1 cluster: no degrees of freedom, so no interval or p-value"
    method = (
        f"OLS of {dv}[{other}] - {dv}[{reference}] per {pair} on centred {' * '.join(names)}"
        + (f" + {' + '.join(fixed_effects)}" if fixed_effects else "")
        + (f"; CR1 SE clustered on {cluster} ({reference} row)" if cluster else "; HC1 SE")
        + reference_text
    )
    return PairedResult(
        estimate=head.estimate,
        se=head.se,
        ci=head.ci,
        p=head.p,
        level=level,
        n=len(first),
        n_clusters=n_clusters,
        terms=terms,
        method=method,
    )
