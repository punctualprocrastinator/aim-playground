"""Mixed-effects logistic regression through R's lme4 (the ``[glmm]`` container; internal).

`mixed_logistic` fits ``lme4::glmer(family = binomial)`` (Bates, Mächler, Bolker & Walker
2015, "Fitting Linear Mixed-Effects Models Using lme4", Journal of Statistical Software 67(1))
through pymer4 (Jolly 2018, JOSS 3(31), 862) and returns the fixed effects as `Effect`s with
Wald z intervals, the random-effect standard deviations, the group counts and lme4's
convergence verdict. It needs R with lme4 and pymer4's R packages, so it runs in the container
built from ``envs/glmm/Dockerfile`` (SPEC §8.3), never in the default environment; importing
this module does not import pymer4 or R.

This module is outside the stability promise (SPEC §5.1: ``analysis.mixed`` is internal,
container only). The confirmatory analyses of the reference settings do not depend on it:
`paired_difference` and `tost_paired` on scenario means need no R.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._paired import Effect

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["MixedResult", "mixed_logistic"]

_FIXED_KEYS = ("term", "estimate", "std_error", "conf_low", "conf_high", "z_stat", "p_value")
"""Columns kept from pymer4's ``result_fit`` (its ``df`` column is infinite for glmer)."""
_RANDOM = re.compile(r"\(([^()|]*)\|\|?([^()]*)\)")


@dataclass(frozen=True)
class MixedResult:
    """A fitted mixed-effects logistic model (log-odds scale).

    Attributes:
        fixed: Fixed effects by lme4 term name (``"(Intercept)"``, ``"L"``, ...): estimate and
            standard error in log-odds, Wald z interval at `level` and two-sided p.
        random_sd: Standard deviation of each random effect, keyed ``"group: term"`` (e.g.
            ``"scenario_id: (Intercept)"``).
        n: Number of observations.
        n_groups: Levels per grouping factor.
        converged: True when lme4 reported no convergence message.
        messages: lme4's convergence messages (empty when converged).
        level: Confidence level of the intervals.
        formula: The model formula.
        method: One line naming the model, for reports.
        versions: R, lme4 and pymer4 versions that produced the fit.
    """

    fixed: Mapping[str, Effect]
    random_sd: Mapping[str, float]
    n: int
    n_groups: Mapping[str, int]
    converged: bool
    messages: tuple[str, ...]
    level: float
    formula: str
    method: str
    versions: Mapping[str, str] = field(default_factory=dict[str, str])


def _check_formula(formula: str, columns: Sequence[str]) -> tuple[str, list[str]]:
    """The outcome and the grouping factors of an lme4 formula, checked against `columns`.

    Args:
        formula: e.g. ``"help ~ L * S + (1 | scenario_id) + (1 | model)"``.
        columns: Column names of the data.

    Returns:
        ``(outcome, grouping_factors)``.

    Raises:
        ValueError: no ``~``, no random-effect term ``( ... | group)``, or the outcome or a
            grouping factor is not a column.
    """
    if formula.count("~") != 1:
        raise ValueError(f"formula needs exactly one '~': {formula!r}")
    left, right = (part.strip() for part in formula.split("~"))
    terms = _RANDOM.findall(right)
    if not terms:
        raise ValueError(
            f"formula {formula!r} has no random-effect term such as (1 | scenario_id); "
            "for a model without random effects use statsmodels"
        )
    groups: list[str] = []
    for _, group in terms:
        for name in re.split(r"[:/]", group):
            if (name := name.strip()) and name not in groups:
                groups.append(name)
    if missing := [c for c in dict.fromkeys([left, *groups]) if c not in columns]:
        raise ValueError(f"formula names columns not in the data: {missing}")
    return left, groups


def _from_tables(raw: Mapping[str, Any], *, formula: str, level: float) -> MixedResult:
    """Build the result from the plain tables the R side returns (see `_fit_lme4`)."""
    fixed: dict[str, Effect] = {}
    for row in raw["fixed"]:
        estimate, se = float(row["estimate"]), float(row["std_error"])
        p = float(row["p_value"])
        ci = (float(row["conf_low"]), float(row["conf_high"]))
        if not all(math.isfinite(v) for v in (estimate, se, *ci)):
            raise ValueError(f"lme4 returned a non-finite estimate for {row['term']!r}: {row}")
        fixed[str(row["term"])] = Effect(estimate, se, ci, p)
    random_sd = {
        f"{row['group']}: {str(row['term']).removeprefix('sd__')}": float(row["estimate"])
        for row in raw["random"]
        if str(row["term"]).startswith("sd__")
    }
    messages = tuple(str(m) for m in raw.get("messages", ()))
    return MixedResult(
        fixed=fixed,
        random_sd=random_sd,
        n=int(raw["nobs"]),
        n_groups={str(k): int(v) for k, v in raw["groups"].items()},
        converged=not messages,
        messages=messages,
        level=level,
        formula=formula,
        method=(
            f"lme4::glmer({formula}, family = binomial), Laplace (nAGQ = {raw.get('nagq', 1)}); "
            f"Wald z {level:.0%} intervals"
        ),
        versions={str(k): str(v) for k, v in raw.get("versions", {}).items()},
    )


def _fit_lme4(
    df: pd.DataFrame, formula: str, *, level: float, nagq: int
) -> dict[str, Any]:  # pragma: no cover - needs R; run by the glmm container job (ANA-012)
    """Fit with pymer4 and return plain tables (the only function that touches R)."""
    from importlib.metadata import version

    try:
        import polars
        import rpy2.robjects as ro
        from pymer4.models import glmer
        from rpy2.robjects.packages import importr
    except ImportError as error:
        raise ImportError(
            "mixed_logistic needs pymer4, rpy2 and R with lme4: use the [glmm] container "
            "(COMPAT.md, 'The glmm container')"
        ) from error

    model = glmer(formula, data=polars.from_pandas(df), family="binomial", nAGQ=nagq)
    model.fit(ci=level)
    lme4 = importr("lme4")
    groups = lme4.ngrps(model.r_model)
    messages = ro.r("function(m) as.character(unlist(m@optinfo$conv$lme4$messages))")(model.r_model)
    return {
        "fixed": [{k: row[k] for k in _FIXED_KEYS} for row in model.result_fit.to_dicts()],
        "random": model.ranef_var.to_dicts(),
        "nobs": int(model.result_fit_stats["nobs"][0]),
        "groups": dict(zip(list(groups.names), [int(g) for g in groups], strict=True)),
        "messages": [str(m) for m in messages],
        "nagq": nagq,
        "versions": {
            "R": str(ro.r("R.version.string")[0]),
            "lme4": str(ro.r('as.character(packageVersion("lme4"))')[0]),
            "pymer4": version("pymer4"),
        },
    }


def mixed_logistic(
    df: pd.DataFrame, formula: str, *, level: float = 0.95, nagq: int = 1
) -> MixedResult:
    """Mixed-effects logistic regression (``lme4::glmer``, binomial, logit link).

    Code two-level factors numerically before the call (e.g. -0.5 / +0.5, as
    `paired_interaction` does) so each fixed effect is the factor's average log-odds effect;
    a string column enters with R's treatment coding.

    Args:
        df: One row per observation; the outcome is 0/1 with no missing values.
        formula: lme4 formula with at least one random-effect term, e.g.
            ``"help ~ Lc + Sc + (1 | scenario_id) + (1 | paraphrase)"``.
        level: Confidence level of the Wald intervals.
        nagq: Adaptive Gauss-Hermite quadrature points (1 = Laplace; more than 1 needs a
            single scalar random effect, as in lme4).

    Returns:
        A `MixedResult`. Check `converged` before reporting.

    Raises:
        ValueError: a bad formula (`_check_formula`), an outcome that is not 0/1 or is
            missing, `level` outside (0, 1), or ``nagq < 1``.
        ImportError: pymer4, rpy2 or R/lme4 is missing (use the container).
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    if nagq < 1:
        raise ValueError(f"nagq must be at least 1, got {nagq}")
    outcome, _ = _check_formula(formula, list(df.columns))
    values = df[outcome]
    if values.isna().any() or not set(values.unique().tolist()) <= {0, 1}:
        raise ValueError(
            f"{outcome!r} must be 0/1 with no missing values (errored samples: exclude them "
            "first, with the preregistered rule)"
        )
    raw = _fit_lme4(df, formula, level=level, nagq=nagq)
    return _from_tables(raw, formula=formula, level=level)
