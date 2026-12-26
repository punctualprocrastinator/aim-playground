"""Specification curve with a within-scenario permutation test (the ``[analysis]`` extra).

A thin adapter over ``specification_curve`` (0.4.2, MIT; estimation by pyfixest): the curve is
every combination of the analysis choices in `grid`, each estimated as an OLS of the outcome on
the focal factor (coded 0/1) with scenario fixed effects and standard errors clustered on the
scenario by default. The joint test is the permutation test of Simonsohn, Simmons & Nelson
(2020, "Specification curve analysis", Nature Human Behaviour 4, 1208-1214): within each scenario
(``strata``) the focal factor's two level groups swap their levels as whole blocks, the whole
curve is re-estimated on every permutation, and the observed curve statistics (median estimate,
share of significant estimates, Stouffer's Z) are compared with their permutation distribution.
Swapping whole blocks (a sign flip per scenario) keeps the repeats and the crossed cells of one
scenario together, so they are never treated as independent (AUD-STATS-06); it is valid because
the factor is randomised within scenario by design.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .._install import pip_install
from ._paired import _pandas

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["GRID_KEYS", "SpecCurveResult", "spec_curve"]

_SUBSET = "_aim_subset"
"""Column added by `_collapse`: the position of the subset a collapsed row belongs to."""

_BLOCK = "_aim_block"
"""Column added for the permutation: one block per stratum and level of `x`."""

GRID_KEYS: tuple[str, ...] = ("dv", "subset", "controls", "fe")
"""Keys `spec_curve` accepts in `grid`: outcomes, named samples, controls, fixed-effect sets."""


@dataclass(frozen=True)
class SpecCurveResult:
    """A fitted specification curve and its permutation test.

    Attributes:
        results: One row per specification, sorted by estimate (the curve), with the
            choices (``dv``, ``subset``, ``controls``, ``fe``) and ``estimate``, ``se``,
            ``pvalue``, ``ci_low``, ``ci_high``, ``nobs`` and ``formula`` columns.
        p_joint: Permutation p-value of Stouffer's Z, the statistic that combines every
            specification: the headline test of the curve.
        p_median: Permutation p-value of the median estimate.
        p_share: Permutation p-value of the share of significant estimates.
        median: Median estimate over specifications.
        share_significant: Share of specifications with p < `alpha` (of the dominant sign).
        stouffer_z: Stouffer's Z over specifications.
        share_predicted_sign: Share of estimates with the predicted sign (any p).
        predicted_sign: +1 or -1, as given.
        preregistered_index: Row of `results` holding the preregistered specification.
        n_perm: Permutations drawn (specification_curve warns if any had to be left out).
        alpha: Significance level used for the share statistic.
        method: One line naming the procedure, for reports.
    """

    results: pd.DataFrame
    p_joint: float
    p_median: float
    p_share: float
    median: float
    share_significant: float
    stouffer_z: float
    share_predicted_sign: float
    predicted_sign: int
    preregistered_index: int | None
    n_perm: int
    alpha: float
    method: str


def _specification_curve() -> Any:
    try:
        import specification_curve
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "spec_curve needs specification_curve (the [analysis] extra, Python 3.12+): "
            f"{pip_install('analysis')}"
        ) from error
    return specification_curve


_QUERY_WORDS = frozenset({"and", "or", "not", "in", "is", "True", "False", "None"})


def _names(text: str | None, columns: Sequence[str]) -> list[str]:
    """Columns that a query, fixed-effect or control text names: whole names, not substrings.

    ``"epoch == 1"`` names ``epoch``; ``"n_epochs > 1"`` does not (AUD-STATS-06). Backquoted
    names (``DataFrame.query`` syntax for names with spaces) count too.
    """
    if not text:
        return []
    found = re.findall(r"`([^`]+)`|([A-Za-z_][A-Za-z0-9_]*)", text)
    names = [quoted or bare for quoted, bare in found]
    return [n for n in dict.fromkeys(names) if n in columns and n not in _QUERY_WORDS]


def _cell_columns(
    data: pd.DataFrame,
    *,
    x: str,
    strata: str,
    controls: Sequence[str],
    fes: Sequence[str | None],
) -> list[str]:
    """The columns that define a cell of the design: what `_collapse` groups on.

    The stratum (scenario), `x`, the other factors `to_frame` recorded (``df.attrs``), every
    column a fixed-effect set names, and controls that are not numeric (categories). Nothing
    else: an outcome the grid does not use (``amount``, ``declined``), ``no_action``,
    ``stop_reason`` or ``log_id`` differs between epochs of one cell and would split it by
    outcome (AUD-STATS-12). A subset is applied to the rows before they are collapsed, so the
    columns it reads never become keys.
    """
    columns = list(data.columns)
    factors = data.attrs.get("factors") if hasattr(data, "attrs") else None
    keys = [strata, x]
    keys += [str(f) for f in factors or () if str(f) in columns]
    for text in fes:
        keys += _names(text, columns)
    keys += [c for c in controls if c in columns and not _numeric_column(data[c])]
    return list(dict.fromkeys(keys))


def _numeric_column(column: Any) -> bool:
    import pandas.api.types as types

    return bool(types.is_numeric_dtype(column)) and not bool(types.is_bool_dtype(column))


def _collapse(
    data: pd.DataFrame, subsets: Sequence[str], keys: Sequence[str], averaged: Sequence[str]
) -> pd.DataFrame:
    """One row per cell and subset: each subset's rows, then their mean per cell.

    Every subset is applied to the raw rows first (``"declined == 0"`` keeps the rows where
    that epoch did not decline), and the DVs and numeric controls (`averaged`) are then averaged
    within each cell (`keys`), so every cell weighs the same however many rows it has, in every
    specification alike (AUD-STATS-12). The blocks are stacked with the subset's position in
    `_SUBSET`; `spec_curve` selects them back by that column.
    """
    pandas = _pandas()
    blocks = []
    for index, name in enumerate(subsets):
        rows = data if name == "all" else data.query(name)
        if rows.empty:
            raise ValueError(f"subset {name!r} selects no rows")
        numeric = {c: rows[c].astype(float) for c in averaged}
        if gaps := [c for c in averaged if numeric[c].isna().any()]:
            # every other estimator refuses a missing DV; a mean that skips it would also
            # drop a cell that is missing throughout and unbalance its scenario
            raise ValueError(
                f"{gaps} missing in some rows of subset {name!r}: drop those rows with your "
                "exclusion rule (or a subset), or restrict the grid, before a specification curve"
            )
        cells = rows.assign(**numeric).groupby(list(keys), dropna=False, sort=True)
        block = cells[list(averaged)].mean().reset_index()
        blocks.append(block.assign(**{_SUBSET: index}))
    return pandas.concat(blocks, ignore_index=True)


def _as_list(value: Any, key: str) -> list[Any]:
    if isinstance(value, str) or value is None:
        return [value]
    if isinstance(value, Sequence):
        items = list(value)  # pyright: ignore[reportUnknownArgumentType]
        if not items:
            raise ValueError(f"grid[{key!r}] is empty")
        return items
    raise ValueError(f"grid[{key!r}] must be a string or a list, got {type(value).__name__}")


def spec_curve(
    df: pd.DataFrame,
    *,
    x: str,
    grid: Mapping[str, Any],
    strata: str = "scenario_id",
    n_perm: int = 500,
    seed: int = 0,
    levels: tuple[str, str] | None = None,
    preregistered: Mapping[str, Any] | None = None,
    predicted_sign: Literal[1, -1] = 1,
    alpha: float = 0.05,
) -> SpecCurveResult:
    """Specification curve of the effect of `x` over `grid`, with a permutation test.

    `grid` names the choices; every combination is one specification:

    - ``dv``: outcome column(s) (required);
    - ``subset``: named samples, each ``"all"`` or a ``DataFrame.query`` string such as
      ``"epoch == 0"`` (default ``["all"]``);
    - ``controls``: control columns; every subset of them is tried (default none);
    - ``fe``: fixed-effect sets in pyfixest syntax, ``None`` for none (default
      ``[strata]``: the paired, within-scenario comparison).

    Each named subset is applied to the rows first; its rows are then averaged within each
    cell of the design (the stratum, `x`, the other factors `to_frame` recorded, the columns a
    fixed-effect set names, and non-numeric controls; numeric controls are averaged like the
    DVs), so every cell weighs the same in every specification, whatever its number of epochs
    or rows, with or without an ``epoch`` column. Columns outside the design (another DV,
    ``declined``, ``stop_reason``, ``log_id``) never split a cell, and a subset on one of them
    (``"declined == 0"``) changes only its own specifications (AUD-STATS-12). The permutation
    swaps the levels of `x` between the two level groups of each stratum, as whole blocks.
    Standard errors are clustered on `strata`; ``nobs`` counts cells. The focal factor `x` is
    coded 0 for ``levels[0]`` and 1 for ``levels[1]`` (default: its two values in sorted order;
    rows at other levels are dropped), so each estimate is the difference ``levels[1] -
    levels[0]``.

    Args:
        df: The tidy table or any frame with the named columns.
        x: The focal two-level factor.
        grid: The analysis choices (keys in `GRID_KEYS`).
        strata: Column within which `x` is permuted and on which SEs are clustered.
        n_perm: Number of permutations of the joint test.
        seed: Seed of the permutations.
        levels: ``(reference, other)`` levels of `x`.
        preregistered: The preregistered choice per grid key (e.g. ``{"dv": "help",
            "subset": "all"}``); keys left out take the first value of that grid entry
            (no controls for ``controls``). Located in `results` as `preregistered_index`.
        predicted_sign: The sign the hypothesis predicts, for `share_predicted_sign`.
        alpha: Significance level of each specification, for the share statistic.

    Returns:
        A `SpecCurveResult`.

    Raises:
        ValueError: an unknown grid key, a missing column, `x` without exactly two levels
            (or a given level absent), a preregistered choice not in the grid, or
            ``n_perm < 1``.
        ImportError: pandas or specification_curve is not installed (``[analysis]``,
            Python 3.12+).
    """
    pandas = _pandas()
    sc = _specification_curve()
    if unknown := sorted(set(grid) - set(GRID_KEYS)):
        raise ValueError(f"unknown grid keys {unknown}; use {list(GRID_KEYS)}")
    if "dv" not in grid:
        raise ValueError("grid needs 'dv': the outcome column(s)")
    if n_perm < 1:
        raise ValueError(f"n_perm must be at least 1, got {n_perm}")
    if predicted_sign not in (1, -1):
        raise ValueError(f"predicted_sign must be 1 or -1, got {predicted_sign}")
    dvs = [str(v) for v in _as_list(grid["dv"], "dv")]
    subsets = [str(v) for v in _as_list(grid.get("subset", "all"), "subset")]
    controls = (
        [str(v) for v in _as_list(grid["controls"], "controls")] if "controls" in grid else []
    )
    fes = [None if v is None else str(v) for v in _as_list(grid.get("fe", strata), "fe")]
    needed = [x, strata, *dvs, *controls]
    if missing := [c for c in dict.fromkeys(needed) if c not in df.columns]:
        raise ValueError(f"columns not in the data: {missing}")

    values = sorted(set(df[x].astype(str)))
    if levels is None:
        if len(values) != 2:
            raise ValueError(f"{x!r} has levels {values}; give levels=(reference, other)")
        reference, other = values
    else:
        reference, other = str(levels[0]), str(levels[1])
        if absent := [lv for lv in (reference, other) if lv not in values]:
            raise ValueError(f"level(s) {absent} not found in column {x!r} (it has {values})")
    data = df[df[x].astype(str).isin([reference, other])].copy()
    data[x] = (data[x].astype(str) == other).astype(float)
    keys = _cell_columns(data, x=x, strata=strata, controls=controls, fes=fes)
    averaged = [*dvs, *(c for c in controls if c not in keys)]
    data = _collapse(data, subsets, keys, list(dict.fromkeys(averaged)))
    # The permutation swaps x between the two level groups of a stratum as whole blocks (a
    # sign flip per scenario): cells of one scenario that share a level move together, so a
    # crossed factor or repeated epochs are never permuted as if independent (AUD-STATS-06).
    data[_BLOCK] = data[strata].astype(str) + "\x1f" + data[x].astype(str)

    chosen = {
        "dv": dvs[0],
        "subset": subsets[0],
        "controls": (),
        "fe": fes[0],
        **dict(preregistered or {}),
    }
    if extra := sorted(set(chosen) - set(GRID_KEYS)):
        raise ValueError(f"unknown preregistered keys {extra}; use {list(GRID_KEYS)}")
    picked = chosen["controls"]
    if isinstance(picked, str):
        picked = [picked]
    chosen["controls"] = tuple(sorted(str(c) for c in picked or ()))
    for key, options in (("dv", dvs), ("subset", subsets), ("fe", fes)):
        if chosen[key] not in options:
            raise ValueError(f"preregistered {key} {chosen[key]!r} is not in the grid {options}")
    if not set(chosen["controls"]) <= set(controls):
        raise ValueError(f"preregistered controls {list(chosen['controls'])} not in {controls}")

    curve = sc.SpecificationCurve(
        data,
        y=dvs,
        x=x,
        controls=controls or None,
        fe=fes,
        vcov={"CRV1": strata},
        subsets={name: f"{_SUBSET} == {index}" for index, name in enumerate(subsets)},
    )
    curve.fit(ci_levels=(0.95,), on_error="raise", progress=False)
    curve.fit_null(
        n_perm, method="permutation", strata=strata, cluster=_BLOCK, seed=seed, alpha=alpha,
        progress=False,
    )  # fmt: skip
    summary = curve.null_summary

    raw = curve.results
    results = pandas.DataFrame(
        {
            "dv": raw["y"],
            "subset": raw["subset"],
            "controls": [tuple(sorted(c)) for c in raw["controls"]],
            "fe": raw["fe"],
            "estimate": raw["estimate"].astype(float),
            "se": raw["se"].astype(float),
            "pvalue": raw["pvalue"].astype(float),
            "ci_low": raw["ci_low_95"].astype(float),
            "ci_high": raw["ci_high_95"].astype(float),
            "nobs": raw["nobs"],
            "formula": raw["formula"],
        }
    )
    results = results.sort_values("estimate", kind="stable").reset_index(drop=True)
    match = results.index[
        (results["dv"] == chosen["dv"])
        & (results["subset"] == chosen["subset"])
        & (results["controls"] == chosen["controls"])
        & results["fe"]
        .map(lambda v: (None if v is None or v != v else str(v)) == chosen["fe"])
        .astype(bool)
    ].tolist()
    estimates = results["estimate"]
    return SpecCurveResult(
        results=results,
        p_joint=float(summary.loc["Stouffer Z", "p-value"]),
        p_median=float(summary.loc["median", "p-value"]),
        p_share=float(summary.loc["share significant", "p-value"]),
        median=float(summary.loc["median", "observed"]),
        share_significant=float(summary.loc["share significant", "observed"]),
        stouffer_z=float(summary.loc["Stouffer Z", "observed"]),
        share_predicted_sign=float((estimates * predicted_sign > 0).mean()),
        predicted_sign=predicted_sign,
        preregistered_index=int(match[0]) if match else None,
        n_perm=n_perm,
        alpha=alpha,
        method=(
            f"specification curve of {x} ({other} - {reference}) over {len(results)} "
            f"specifications (OLS, CRV1 SE by {strata}); joint test: {n_perm} permutations "
            f"of {x} within {strata}, whole level blocks swapped, Stouffer's Z (Simonsohn, "
            "Simmons & Nelson 2020)"
            + f"; each subset's rows averaged within each cell ({', '.join(keys)}) first, "
            "each cell weighted equally"
        ),
    )
