"""Multiple-comparison adjustment and the saturation guard (the ``[analysis]`` extra).

`adjust` is a thin wrapper of statsmodels' ``multipletests``: Holm's step-down
family-wise-error correction (Holm 1979, Scandinavian Journal of Statistics 6(2), 65-70) and
the Benjamini-Hochberg false-discovery-rate step-up (Benjamini & Hochberg 1995, JRSS B 57(1),
289-300). The adjusted values equal R's ``p.adjust(method = "holm" / "BH")``.

`saturated_cells` is the saturation guard of DESIGN §11: a cell whose rate is below 5% or
above 95% has almost no room to move, so ratio statistics (odds ratios, relative risks) and
logit-scale contrasts computed from it are unstable or undefined. Flagged cells are reported
and left out of ratio statistics; `amount` or logit DVs are the alternative.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

from ._paired import _pandas, _statsmodels

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["adjust", "saturated_cells"]

_METHODS = {"holm": "holm", "fdr_bh": "fdr_bh", "bh": "fdr_bh"}


def adjust(
    pvalues: Sequence[float], *, method: Literal["holm", "fdr_bh", "bh"] = "holm"
) -> list[float]:
    """Adjusted p-values for a family of tests, in the input order.

    Compare each adjusted value with the unadjusted alpha: ``adjust(p)[i] < 0.05`` rejects
    hypothesis i with the family-wise error (Holm) or false discovery rate (BH) held at 5%.
    Name the family in the preregistration (``multiple_comparisons``) and adjust over exactly
    that family.

    Args:
        pvalues: Unadjusted p-values of one family, each in [0, 1].
        method: ``"holm"`` (family-wise error, the default for confirmatory families) or
            ``"fdr_bh"`` (Benjamini-Hochberg false discovery rate; ``"bh"`` is an alias).

    An undefined p-value (NaN: `tost_paired` or `paired_difference` on paired differences with
    no variance have no standard error) stays in the family: it is counted as p = 1, so it is
    never rejected and the other hypotheses are adjusted for the whole family, and it comes
    back as NaN, with a warning.

    Returns:
        Adjusted p-values (capped at 1), one per input, in the same order; ``[]`` for ``[]``.

    Raises:
        ValueError: a p-value outside [0, 1], or an unknown method.
        ImportError: statsmodels is not installed (the ``[analysis]`` extra).

    Examples:
        >>> adjust([0.01, 0.04, 0.03, 0.005], method="holm")  # doctest: +SKIP
        [0.03, 0.06, 0.06, 0.02]
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {sorted(_METHODS)}, got {method!r}")
    values = [float(p) for p in pvalues]
    undefined = [math.isnan(p) for p in values]
    if bad := [p for p in values if not (math.isnan(p) or 0 <= p <= 1)]:
        raise ValueError(f"p-values must be numbers in [0, 1], got {bad[:5]}")
    if not values:
        return []
    if any(undefined):
        warnings.warn(
            f"adjust: {sum(undefined)} of {len(values)} p-values are undefined (NaN: a test "
            "without a standard error). Each stays in the family, counted as p = 1 (never "
            "rejected), and comes back as NaN",
            UserWarning,
            stacklevel=2,
        )
    _statsmodels()
    from statsmodels.stats.multitest import multipletests

    counted = [1.0 if nan else p for p, nan in zip(values, undefined, strict=True)]
    adjusted = multipletests(counted, method=_METHODS[method])[1]
    return [float("nan") if nan else float(p) for p, nan in zip(adjusted, undefined, strict=True)]


def _check_bounds(low: float, high: float) -> None:
    if not 0 <= low < high <= 1:
        raise ValueError(f"need 0 <= low < high <= 1, got low={low}, high={high}")


@overload
def saturated_cells(
    data: Mapping[str, float], *, low: float = 0.05, high: float = 0.95
) -> list[str]: ...
@overload
def saturated_cells(
    data: pd.DataFrame, *, dv: str, by: str = "cell", low: float = 0.05, high: float = 0.95
) -> pd.DataFrame: ...
def saturated_cells(
    data: Mapping[str, float] | pd.DataFrame,
    *,
    dv: str | None = None,
    by: str = "cell",
    low: float = 0.05,
    high: float = 0.95,
) -> list[str] | pd.DataFrame:
    """Cells whose rate lies outside ``[low, high]`` (default 5-95%): the saturation guard.

    Two forms:

    - a mapping ``cell -> rate`` returns the names of the saturated cells, in input order;
    - the tidy table with ``dv=`` returns one row per value of `by` (default ``cell``) with
      columns ``by, n, rate, saturated``: the rate is the mean of `dv` in that cell.

    A rate exactly at a bound is not saturated. Leave flagged cells out of ratio statistics
    (odds ratios, relative risks, logit contrasts) and report them, e.g.
    ``df[~df["cell"].isin(flagged)]``; difference statistics on the probability scale stay
    defined but have little room to move.

    Args:
        data: ``{cell: rate}``, or a frame with `by` and `dv` columns.
        dv: The 0/1 (or [0, 1]) outcome column; required with a frame.
        by: Column that names the cell (frame form only).
        low: Lowest unsaturated rate.
        high: Highest unsaturated rate.

    Returns:
        The saturated cell names (mapping form) or the per-cell table (frame form).

    Raises:
        ValueError: bounds out of order or outside [0, 1]; a rate or DV value outside [0, 1]
            or missing; `dv` missing with a frame, or given with a mapping; a missing column.
        ImportError: the frame form without pandas (the ``[analysis]`` extra).

    Examples:
        >>> saturated_cells({"c1": 0.007, "c2": 0.5, "c3": 0.947, "c4": 0.96})
        ['c1', 'c4']
    """
    _check_bounds(low, high)
    if isinstance(data, Mapping):
        if dv is not None:
            raise ValueError("dv= is for the frame form; a mapping already holds the rates")
        rates: dict[str, float] = {str(k): float(v) for k, v in data.items()}
        if bad := [k for k, v in rates.items() if not (math.isfinite(v) and 0 <= v <= 1)]:
            raise ValueError(f"rates must be numbers in [0, 1]; check cells {bad[:5]}")
        return [k for k, v in rates.items() if v < low or v > high]
    if dv is None:
        raise ValueError(
            "saturated_cells(frame) needs dv=: the outcome column whose rate is checked"
        )
    return _saturated_frame(data, dv=dv, by=by, low=low, high=high)


def _saturated_frame(df: Any, *, dv: str, by: str, low: float, high: float) -> Any:
    pandas = _pandas()
    if missing := [c for c in dict.fromkeys([dv, by]) if c not in df.columns]:
        raise ValueError(f"columns not in the data: {missing}")
    y = pandas.to_numeric(df[dv], errors="coerce")
    if y.isna().any() or ((y < 0) | (y > 1)).any():
        raise ValueError(
            f"{dv!r} must be a rate in [0, 1] on every row (missing values come from errored "
            "samples: exclude them first, with the preregistered rule)"
        )
    grouped = y.groupby(df[by].astype(str), sort=False)
    table = pandas.DataFrame({"n": grouped.size(), "rate": grouped.mean()})
    table = table.rename_axis(by).reset_index()
    table["saturated"] = (table["rate"] < low) | (table["rate"] > high)
    return table
