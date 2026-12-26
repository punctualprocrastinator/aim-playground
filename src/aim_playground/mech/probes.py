"""Linear probes with honest baselines over recorded activations (``[mech]``, provisional).

A probe asks whether a property of the episode (welfare stakes, a distress lexicon, the
wording level) is linearly decodable from the residual stream at one layer and position. A
high AUC alone says little: the activation may encode the surface tokens, the probe may be
expressive enough to memorise anything, and samples from one scenario may leak across folds.
Every function here therefore comes with the comparison that keeps it honest:

- **Grouped cross-validation** (`make_folds`, `connected_groups`): folds never split a group,
  and with several grouping keys (scenario, template, consequence type) samples that share any
  key value stay on the same side, so nothing about a held-out scenario or template is seen
  in training.
- **AUC with group-bootstrap intervals** (`auc`, `auc_ci`): the unit of resampling is the
  group, not the sample, so repeats of one scenario never narrow the interval.
- **Control task** (`control_task`, Hewitt & Liang 2019): random labels assigned per *type*
  (by default per group). `ProbeResult.selectivity` is the task AUC minus the control AUC.
- **Shuffled-label null** (`shuffled_null`): permutation distribution and p-value.
- **Bag-of-words baseline** (`bow_baseline`): the same probe on token counts of the episode
  text. On BoW-identical pairs (a bearer swap moves words, it does not add any) it sits at
  chance by construction, so a probe on activations that beats it decodes more than lexicon.
- **Random-projection baseline** (`random_projection_baseline`): the AUC of projections on
  random unit directions, the chance level of "some direction separates the classes".
- **Direction geometry** (`direction_cosine`, `cosine_ci`): ``|cos|`` between two probe
  directions with a group-bootstrap interval and the chance value for the dimension.
- **Generalisation** (`generalise`, `generalisation_matrix`, `within_levels`): train at one
  level of a factor and test at another, with disjoint groups on the two sides.
- **Sweeps** (`sweep`, `layer_sweep`, `position_sweep`) over an activation set.

Two probe methods: ``"logistic"`` (L2-regularised logistic regression on the raw, centred
features, scikit-learn; the penalty strength is chosen by inner grouped CV unless given) and
``"mass_mean"`` (difference of class means; numpy only). Features are not standardised: the
penalty then treats every direction of the residual stream alike, and standardising would
shrink exactly the dimensions whose variance the probed property inflates. The
``direction`` of a fitted probe is a unit vector in the raw activation space that points
towards label 1, refit on all samples, ready for steering. For steering the mass-mean
direction is usually the better choice (Marks & Tegmark 2023); the logistic direction is the
better classifier.

Only numpy and the torch-free `aim_playground.mech.record` (activation datasets) are imported at
module load; scikit-learn is imported when a logistic probe is fit.
Every result has ``to_dict()`` / ``to_json()`` (finite numbers, ``None`` for undefined values)
for the harness card and the studio.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol, TypeAlias, runtime_checkable

import numpy as np
import numpy.typing as npt

from .._install import pip_install
from ..rundir import RunDir
from .record import load_activations

__all__ = [
    "ActivationsLike",
    "CosineResult",
    "FoldResult",
    "GeneralisationResult",
    "NullResult",
    "ProbeResult",
    "RandomProjectionResult",
    "SweepResult",
    "C_GRID",
    "auc",
    "auc_ci",
    "bow_baseline",
    "bow_features",
    "connected_groups",
    "control_labels",
    "control_task",
    "cosine_ci",
    "direction_cosine",
    "fit_direction",
    "fit_probe",
    "generalisation_matrix",
    "generalise",
    "labels_from",
    "layer_sweep",
    "make_folds",
    "position_sweep",
    "random_projection_baseline",
    "shuffled_null",
    "sweep",
    "within_levels",
]

Method: TypeAlias = Literal["logistic", "mass_mean"]
ArrayIn: TypeAlias = npt.NDArray[Any] | Sequence[Any]
"""Array input: a numpy array or a (nested) sequence."""
FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.intp]
Folds: TypeAlias = Sequence[tuple[ArrayIn, ArrayIn]]
_METHODS: tuple[str, ...] = ("logistic", "mass_mean")


# --- results ------------------------------------------------------------------------------------


def _num(value: float | None) -> float | None:
    """A JSON-safe number: NaN and infinities become ``None``."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _pair(ci: tuple[float, float]) -> list[float | None]:
    return [_num(ci[0]), _num(ci[1])]


class _Json:
    """``to_json`` for results that define ``to_dict``."""

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - overridden by every result
        raise NotImplementedError

    def to_json(self, *, indent: int | None = None) -> str:
        """The result as JSON (sorted keys, no NaN: undefined numbers are ``null``)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class FoldResult(_Json):
    """One cross-validation fold: sizes, held-out groups and held-out AUC / accuracy.

    ``auc`` is NaN when the held-out part has a single class.
    """

    index: int
    n_train: int
    n_test: int
    test_groups: tuple[str, ...]
    auc: float
    accuracy: float

    def to_dict(self) -> dict[str, Any]:
        """Plain-type view."""
        return {
            "index": self.index,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "test_groups": list(self.test_groups),
            "auc": _num(self.auc),
            "accuracy": _num(self.accuracy),
        }


@dataclass(frozen=True)
class ProbeResult(_Json):
    """A cross-validated probe.

    Attributes:
        method: ``"logistic"`` or ``"mass_mean"``.
        auc: AUC of the pooled out-of-fold scores (each fold's scores are centred on that
            fold's decision boundary and, for mass-mean, scaled by its class separation).
        ci: Percentile interval of ``auc`` from a bootstrap over groups.
        ci_level: Coverage of ``ci``.
        accuracy: Pooled out-of-fold accuracy at the decision boundary.
        folds: Per-fold results.
        direction: Unit vector in the raw input space pointing towards label 1, refit on all
            samples (all zeros if the classes have identical means / the fit is degenerate).
        direction_stability: Mean cosine between each fold's direction and ``direction``.
        n_samples: Rows used.
        n_groups: Distinct groups.
        control_auc: AUC of the control task with the same method and folds (``None`` if not run).
        selectivity: ``auc - control_auc`` (``None`` if no control was run).
        oof_scores: Out-of-fold scores, one per row (NaN for rows never held out).
        n_boot: Bootstrap resamples behind ``ci``.
        seed: Seed of folds, bootstrap and control labels.
        label: What was probed (free text, e.g. the metadata column).
        layer: Layer key, when the input came from an activation set.
        position: Position key, when the input came from an activation set.
    """

    method: str
    auc: float
    ci: tuple[float, float]
    ci_level: float
    accuracy: float
    folds: tuple[FoldResult, ...]
    direction: FloatArray = field(repr=False)
    direction_stability: float
    n_samples: int
    n_groups: int
    control_auc: float | None = None
    selectivity: float | None = None
    oof_scores: FloatArray = field(default_factory=lambda: np.zeros(0), repr=False)
    n_boot: int = 0
    seed: int = 0
    label: str | None = None
    layer: str | None = None
    position: str | None = None

    def to_dict(self, *, include_direction: bool = False) -> dict[str, Any]:
        """Plain-type view; the direction vector only on request (it has ``d_model`` floats)."""
        out: dict[str, Any] = {
            "method": self.method,
            "auc": _num(self.auc),
            "ci": _pair(self.ci),
            "ci_level": self.ci_level,
            "accuracy": _num(self.accuracy),
            "folds": [f.to_dict() for f in self.folds],
            "direction_stability": _num(self.direction_stability),
            "d": int(self.direction.shape[0]),
            "n_samples": self.n_samples,
            "n_groups": self.n_groups,
            "control_auc": _num(self.control_auc),
            "selectivity": _num(self.selectivity),
            "n_boot": self.n_boot,
            "seed": self.seed,
            "label": self.label,
            "layer": self.layer,
            "position": self.position,
        }
        if include_direction:
            out["direction"] = [float(v) for v in self.direction]
        return out


@dataclass(frozen=True)
class NullResult(_Json):
    """Shuffled-label permutation null for a probe's cross-validated AUC.

    ``p_value`` is ``(1 + #{null >= observed}) / (1 + n_perm)``.
    """

    observed_auc: float
    null_aucs: FloatArray = field(repr=False)
    p_value: float
    null_mean: float
    null_q95: float
    within_groups: bool
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Plain-type view (null quantiles, not the whole distribution)."""
        return {
            "observed_auc": _num(self.observed_auc),
            "p_value": _num(self.p_value),
            "null_mean": _num(self.null_mean),
            "null_q95": _num(self.null_q95),
            "n_perm": int(self.null_aucs.shape[0]),
            "within_groups": self.within_groups,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class RandomProjectionResult(_Json):
    """AUCs of projections on random unit directions (no training).

    ``folded`` AUCs are ``max(auc, 1 - auc)``: a random direction may separate the classes with
    either sign. ``reference_auc`` / ``percentile`` compare a given AUC (e.g. a probe's held-out
    AUC) with this distribution.
    """

    n: int
    mean_folded: float
    q95_folded: float
    max_folded: float
    reference_auc: float | None
    percentile: float | None
    seed: int
    folded: FloatArray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Plain-type view."""
        return {
            "n": self.n,
            "mean_folded": _num(self.mean_folded),
            "q95_folded": _num(self.q95_folded),
            "max_folded": _num(self.max_folded),
            "reference_auc": _num(self.reference_auc),
            "percentile": _num(self.percentile),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class CosineResult(_Json):
    """``|cos|`` between two probe directions, with a group-bootstrap interval.

    ``chance`` is the expected ``|cos|`` of two independent random unit vectors in ``d``
    dimensions (about ``sqrt(2 / (pi d))``). The percentile interval of ``|cos|`` is biased
    upwards near 0; compare it with ``chance`` rather than with 0.
    """

    abs_cos: float
    ci: tuple[float, float]
    ci_level: float
    chance: float
    d: int
    n_boot: int
    method: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Plain-type view."""
        return {
            "abs_cos": _num(self.abs_cos),
            "ci": _pair(self.ci),
            "ci_level": self.ci_level,
            "chance": _num(self.chance),
            "d": self.d,
            "n_boot": self.n_boot,
            "method": self.method,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class GeneralisationResult(_Json):
    """A probe trained at one factor level and tested at another (disjoint groups).

    ``n_train`` counts the rows at the training level, ``n_test`` the held-out rows scored at
    the test level, ``n_groups`` the groups among them.
    """

    factor: str | None
    train_level: str
    test_level: str
    auc: float
    ci: tuple[float, float]
    ci_level: float
    n_train: int
    n_test: int
    n_groups: int
    method: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Plain-type view."""
        return {
            "factor": self.factor,
            "train_level": self.train_level,
            "test_level": self.test_level,
            "auc": _num(self.auc),
            "ci": _pair(self.ci),
            "ci_level": self.ci_level,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_groups": self.n_groups,
            "method": self.method,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class SweepResult(_Json):
    """Probes over a grid of layers x positions of one activation set."""

    label: str
    method: str
    layers: tuple[str, ...]
    positions: tuple[str, ...]
    cells: tuple[ProbeResult, ...] = field(repr=False)

    def get(self, layer: str | int, position: str) -> ProbeResult:
        """The probe at one cell.

        Raises:
            KeyError: No such cell.
        """
        for cell in self.cells:
            if cell.layer == str(layer) and cell.position == position:
                return cell
        raise KeyError(f"no sweep cell at layer {layer!r}, position {position!r}")

    def best(self) -> ProbeResult:
        """The cell with the highest held-out AUC (first in grid order on ties)."""
        return max(self.cells, key=lambda c: -1.0 if math.isnan(c.auc) else c.auc)

    def auc_grid(self) -> FloatArray:
        """AUCs as a ``[len(layers), len(positions)]`` array."""
        grid = np.full((len(self.layers), len(self.positions)), np.nan)
        for cell in self.cells:
            grid[self.layers.index(str(cell.layer)), self.positions.index(str(cell.position))] = (
                cell.auc
            )
        return grid

    def to_dict(self) -> dict[str, Any]:
        """Plain-type view (cells without direction vectors)."""
        best = self.best()
        return {
            "label": self.label,
            "method": self.method,
            "layers": list(self.layers),
            "positions": list(self.positions),
            "cells": [c.to_dict() for c in self.cells],
            "best": {"layer": best.layer, "position": best.position, "auc": _num(best.auc)},
        }


# --- metrics ------------------------------------------------------------------------------------


def _as_bool_labels(y: ArrayIn) -> npt.NDArray[np.bool_]:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"labels must be one-dimensional, got shape {arr.shape}")
    values = set(np.unique(arr).tolist())
    if not values <= {0, 1}:
        raise ValueError(
            f"labels must be binary 0/1 (got values {sorted(map(str, values))}); map levels "
            "with labels_from(..., positive=...)"
        )
    return arr.astype(bool)


def auc(scores: ArrayIn, y: ArrayIn) -> float:
    """Area under the ROC curve (Mann-Whitney U / (n1 n0); ties count one half).

    Args:
        scores: Higher means "more like label 1". NaN scores are not allowed.
        y: Binary labels.

    Returns:
        The AUC, or NaN if only one class is present.

    Examples:
        >>> auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
        0.75
        >>> auc([1, 1, 1, 1], [0, 1, 0, 1])
        0.5
    """
    s = np.asarray(scores, dtype=np.float64)
    lab = _as_bool_labels(y)
    if s.shape != lab.shape:
        raise ValueError(f"scores {s.shape} and labels {lab.shape} differ in shape")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    return _auc(s, lab)


def _auc(s: FloatArray, lab: npt.NDArray[np.bool_]) -> float:
    """`auc` without input checks (hot path of the bootstrap)."""
    n1 = int(lab.sum())
    n0 = lab.size - n1
    if n1 == 0 or n0 == 0:
        return math.nan
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    ranks = (upper - (counts - 1) / 2.0)[inverse]
    return float((ranks[lab].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _group_codes(groups: ArrayIn, n: int) -> tuple[IntArray, list[str]]:
    arr = np.asarray(groups)
    if arr.shape != (n,):
        raise ValueError(f"groups must have one entry per row ({n}), got shape {arr.shape}")
    names, codes = np.unique(arr.astype(str), return_inverse=True)
    return codes.astype(np.intp), [str(v) for v in names]


def _bootstrap_auc(
    scores: FloatArray,
    lab: npt.NDArray[np.bool_],
    codes: IntArray,
    *,
    n_boot: int,
    level: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if n_boot <= 0:
        return (math.nan, math.nan)
    n_groups = int(np.max(codes)) + 1 if codes.size else 0
    members = [np.flatnonzero(codes == g) for g in range(n_groups)]
    values: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([members[g] for g in pick])
        value = _auc(scores[idx], lab[idx])
        if not math.isnan(value):
            values.append(value)
    if not values:
        return (math.nan, math.nan)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(np.asarray(values), [tail, 1.0 - tail])
    return (float(lo), float(hi))


LOGISTIC_REFIT_DRAWS: Final = 100
"""At most this many refits for a logistic probe's interval (each refits every fold; mass-mean
refits are cheap and use every draw)."""


def _refit_bootstrap_auc(
    x: FloatArray,
    lab: npt.NDArray[np.bool_],
    codes: IntArray,
    *,
    method: str,
    c: float | Literal["cv"],
    n_splits: int,
    n_boot: int,
    level: float,
    rng: np.random.Generator,
    seed: int,
) -> tuple[float, float]:
    """Percentile interval of the cross-validated AUC, refitting the probe in every resample.

    Each draw resamples groups with replacement; the copies of a group keep one group id, so
    they always sit in the same fold (a group never on both sides), and the whole grouped
    cross-validation is rerun on the draw. Unlike a bootstrap of fixed out-of-fold scores, the
    interval includes the variation of the fitted directions: on noise it contains 0.5 in about
    95-100% of fits at 4-20 groups, where the fixed-score bootstrap excluded it in 20-40%
    (AUD-MECH-01). Mass-mean refits use per-group class sums (fast); a logistic probe refits
    at the strength chosen once on all rows, for at most `LOGISTIC_REFIT_DRAWS` draws.
    """
    if n_boot <= 0:
        return (math.nan, math.nan)
    n_groups = int(np.max(codes)) + 1 if codes.size else 0
    members = [np.flatnonzero(codes == g) for g in range(n_groups)]
    values: list[float] = []
    if method == "mass_mean":
        d = x.shape[1]
        sums = np.zeros((n_groups, 2, d))
        counts = np.zeros((n_groups, 2))
        for g, rows in enumerate(members):
            for cls in (0, 1):
                part = rows[lab[rows] == bool(cls)]
                counts[g, cls] = part.size
                if part.size:
                    sums[g, cls] = x[part].sum(axis=0)
        for _ in range(n_boot):
            pick = rng.integers(0, n_groups, size=n_groups)
            mult = np.bincount(pick, minlength=n_groups)
            if int((mult > 0).sum()) < 2:
                continue
            rows = np.concatenate([np.repeat(members[g], mult[g]) for g in range(n_groups)])
            try:
                folds = make_folds(codes[rows], lab[rows], n_splits=n_splits, seed=seed)
            except ValueError:
                continue
            scores: list[FloatArray] = []
            labels: list[npt.NDArray[np.bool_]] = []
            ok = True
            for _, test in folds:
                test_groups = np.unique(codes[rows[test]])
                weight = mult.astype(float).copy()
                weight[test_groups] = 0.0
                n1 = float(weight @ counts[:, 1])
                n0 = float(weight @ counts[:, 0])
                if n1 == 0 or n0 == 0:
                    ok = False
                    break
                mu1 = (weight[:, None] * sums[:, 1]).sum(axis=0) / n1
                mu0 = (weight[:, None] * sums[:, 0]).sum(axis=0) / n0
                diff = mu1 - mu0
                sep = float(np.linalg.norm(diff))
                unit = _unit(diff)
                mid = (mu1 + mu0) / 2.0
                held = rows[test]
                scores.append(((x[held] - mid) @ unit) / (sep if sep > 0 else 1.0))
                labels.append(lab[held])
            if ok:
                value = _auc(np.concatenate(scores), np.concatenate(labels))
                if not math.isnan(value):
                    values.append(value)
    else:
        strength = _select_c(x, lab, codes) if c == "cv" else c
        for _ in range(min(n_boot, LOGISTIC_REFIT_DRAWS)):
            pick = rng.integers(0, n_groups, size=n_groups)
            if np.unique(pick).size < 2:
                continue
            rows = np.concatenate([members[g] for g in pick])
            try:
                folds = make_folds(codes[rows], lab[rows], n_splits=n_splits, seed=seed)
                res = _cross_validate(x[rows], lab[rows], folds, [str(g) for g in range(n_groups)],
                                      codes[rows], method, strength)  # fmt: skip
            except ValueError:
                continue
            value = _auc(res.oof[res.held], lab[rows][res.held])
            if not math.isnan(value):
                values.append(value)
    if not values:
        return (math.nan, math.nan)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(np.asarray(values), [tail, 1.0 - tail])
    return (float(lo), float(hi))


def auc_ci(
    scores: ArrayIn,
    y: ArrayIn,
    groups: ArrayIn,
    *,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """AUC with a percentile interval from a bootstrap over groups (clusters).

    Whole groups are resampled with replacement, so correlated samples (epochs, paraphrases of
    one scenario) count once. Resamples with a single class are dropped.

    Returns:
        ``(auc, (low, high))``.
    """
    s = np.asarray(scores, dtype=np.float64)
    lab = _as_bool_labels(y)
    codes, _ = _group_codes(groups, lab.size)
    point = auc(s, lab)
    ci = _bootstrap_auc(s, lab, codes, n_boot=n_boot, level=level, rng=np.random.default_rng(seed))
    return point, ci


# --- grouping and folds -------------------------------------------------------------------------


def connected_groups(*keys: ArrayIn) -> IntArray:
    """Group ids such that rows sharing a value of ANY key get the same id.

    With ``keys = (scenario_id, template_id)``, a scenario rendered with two templates and a
    template used by two scenarios end up in one group, so no fold split can put a scenario or
    a template on both sides (union-find over the bipartite row-value graph).

    Examples:
        >>> connected_groups(["s1", "s1", "s2", "s3"], ["t1", "t2", "t2", "t3"]).tolist()
        [0, 0, 0, 1]
    """
    if not keys:
        raise ValueError("connected_groups needs at least one key")
    cols = [np.asarray(k).astype(str) for k in keys]
    n = cols[0].shape[0]
    if any(c.shape != (n,) for c in cols):
        raise ValueError("every key needs one entry per row")
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in cols:
        first: dict[str, int] = {}
        for i, value in enumerate(col.tolist()):
            j = first.setdefault(value, i)
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(n)]
    _, out = np.unique(np.asarray(roots), return_inverse=True)
    return out.astype(np.intp)


def make_folds(
    groups: ArrayIn,
    y: ArrayIn | None = None,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[IntArray, IntArray]]:
    """Group k-fold splits, stratified by label where the groups allow it.

    Groups are shuffled with ``seed``, then taken largest first and each is put in the fold
    that keeps every class's share of the folds most even. With fewer groups than
    ``n_splits`` it is leave-one-group-out. A group never appears on both sides.

    Returns:
        ``[(train_indices, test_indices), ...]``.

    Raises:
        ValueError: Fewer than two groups.
    """
    arr = np.asarray(groups)
    n = arr.shape[0]
    codes, _ = _group_codes(arr, n)
    n_groups = int(np.max(codes)) + 1 if n else 0
    if n_groups < 2:
        raise ValueError(f"grouped cross-validation needs at least 2 groups, got {n_groups}")
    lab = np.zeros(n, dtype=np.intp) if y is None else _as_bool_labels(y).astype(np.intp)
    k = min(n_splits, n_groups)
    if k < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    counts = np.zeros((n_groups, 2))
    np.add.at(counts, (codes, lab), 1.0)
    totals = np.maximum(counts.sum(axis=0), 1.0)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_groups)
    order = order[np.argsort(-counts[order].sum(axis=1), kind="stable")]
    fold_counts = np.zeros((k, 2))
    assignment = np.empty(n_groups, dtype=np.intp)
    for g in order:
        trial = fold_counts + counts[g]
        cost = (trial / totals).max(axis=1) * 1e6 + trial.sum(axis=1)
        f = int(np.argmin(cost))
        assignment[g] = f
        fold_counts[f] = trial[f]
    row_fold = assignment[codes]
    return [
        (
            np.flatnonzero(row_fold != f).astype(np.intp),
            np.flatnonzero(row_fold == f).astype(np.intp),
        )
        for f in range(k)
    ]


def _check_folds(folds: Folds, codes: IntArray, n: int) -> list[tuple[IntArray, IntArray]]:
    out: list[tuple[IntArray, IntArray]] = []
    for i, (train, test) in enumerate(folds):
        train_idx = np.asarray(train, dtype=np.intp)
        test_idx = np.asarray(test, dtype=np.intp)
        if train_idx.size == 0 or test_idx.size == 0:
            raise ValueError(f"fold {i} has an empty train or test part")
        if (
            min(int(np.min(train_idx)), int(np.min(test_idx))) < 0
            or max(int(np.max(train_idx)), int(np.max(test_idx))) >= n
        ):
            raise ValueError(f"fold {i} has indices outside 0..{n - 1}")
        shared = np.intersect1d(codes[train_idx], codes[test_idx])
        if shared.size:
            raise ValueError(
                f"fold {i} puts {shared.size} group(s) on both sides; folds must not split a group"
            )
        out.append((train_idx, test_idx))
    return out


# --- fitting ------------------------------------------------------------------------------------


def _as_matrix(x: ArrayIn) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"inputs must be a 2-D array [n_samples, d], got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("inputs contain NaN or infinite values")
    return arr


def _unit(v: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else np.zeros_like(v)


@dataclass(frozen=True)
class _Fit:
    direction: FloatArray  # unit, raw space
    score: Callable[[FloatArray], FloatArray]  # centred on the decision boundary


def _fit_mass_mean(x: FloatArray, lab: npt.NDArray[np.bool_]) -> _Fit:
    mu1 = x[lab].mean(axis=0)
    mu0 = x[~lab].mean(axis=0)
    diff = mu1 - mu0
    sep = float(np.linalg.norm(diff))
    unit = _unit(diff)
    mid = (mu1 + mu0) / 2.0
    scale = sep if sep > 0 else 1.0

    def score(z: FloatArray) -> FloatArray:
        return np.asarray(((z - mid) @ unit) / scale, dtype=np.float64)

    return _Fit(unit, score)


C_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
"""Inverse L2 strengths tried by ``c="cv"`` (inner grouped CV on the training rows only)."""


def _logistic_model(c: float) -> Any:
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"method='logistic' needs scikit-learn ({pip_install('mech')}); "
            "method='mass_mean' needs numpy only"
        ) from exc
    # scikit-learn 1.10 renamed the penalty strength to alpha = 1 / C (same objective).
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, max_iter=5000)
    return LogisticRegression(C=c, max_iter=5000)  # pragma: no cover - scikit-learn < 1.10


def _fit_logistic_at(x: FloatArray, lab: npt.NDArray[np.bool_], c: float) -> _Fit:
    mean = x.mean(axis=0)
    model = _logistic_model(c)
    model.fit(x - mean, lab.astype(np.intp))
    coef = np.asarray(model.coef_, dtype=np.float64)[0]
    intercept = float(np.asarray(model.intercept_, dtype=np.float64)[0])

    def score(z: FloatArray) -> FloatArray:
        return np.asarray((z - mean) @ coef + intercept, dtype=np.float64)

    return _Fit(_unit(coef), score)


def _select_c(x: FloatArray, lab: npt.NDArray[np.bool_], groups: IntArray | None) -> float:
    """The grid value with the best mean inner held-out AUC (3 group folds of the given rows)."""
    if groups is None or np.unique(groups).size < 3:
        return 1.0
    try:
        inner = make_folds(groups, lab, n_splits=3, seed=0)
    except ValueError:  # pragma: no cover - guarded by the size check
        return 1.0
    best, best_auc = 1.0, -1.0
    for c in C_GRID:
        values: list[float] = []
        for train_idx, test_idx in inner:
            if lab[train_idx].all() or not lab[train_idx].any():
                continue
            value = _auc(
                _fit_logistic_at(x[train_idx], lab[train_idx], c).score(x[test_idx]), lab[test_idx]
            )
            if not math.isnan(value):
                values.append(value)
        if values and float(np.mean(values)) > best_auc:
            best, best_auc = c, float(np.mean(values))
    return best


def _fit(
    x: FloatArray,
    lab: npt.NDArray[np.bool_],
    method: str,
    c: float | Literal["cv"],
    groups: IntArray | None = None,
) -> _Fit:
    if method not in _METHODS:
        raise ValueError(f"unknown probe method {method!r}; expected one of {_METHODS}")
    if lab.all() or not lab.any():
        raise ValueError("a probe needs both classes in its training data")
    if method == "mass_mean":
        return _fit_mass_mean(x, lab)
    if c == "cv":
        return _fit_logistic_at(x, lab, _select_c(x, lab, groups))
    try:
        strength = float(c)
    except (TypeError, ValueError):
        strength = math.nan
    if not strength > 0:
        raise ValueError(f"c must be a positive number or 'cv', got {c!r}")
    return _fit_logistic_at(x, lab, strength)


def fit_direction(
    x: ArrayIn,
    y: ArrayIn,
    *,
    method: Method = "mass_mean",
    c: float | Literal["cv"] = "cv",
    groups: ArrayIn | None = None,
) -> FloatArray:
    """The unit probe direction (raw input space, towards label 1) fit on all rows, no CV.

    Examples:
        >>> fit_direction([[0.0, 1.0], [2.0, 1.0]], [0, 1]).tolist()
        [1.0, 0.0]
    """
    xm, lab = _as_matrix(x), _as_bool_labels(y)
    codes = None if groups is None else _group_codes(groups, lab.size)[0]
    return _fit(xm, lab, method, c, codes).direction


@dataclass(frozen=True)
class _CV:
    oof: FloatArray
    held: npt.NDArray[np.bool_]
    folds: tuple[FoldResult, ...]
    directions: tuple[FloatArray, ...]


def _cross_validate(
    x: FloatArray,
    lab: npt.NDArray[np.bool_],
    folds: list[tuple[IntArray, IntArray]],
    names: list[str],
    codes: IntArray,
    method: str,
    c: float | Literal["cv"],
) -> _CV:
    oof = np.full(lab.size, np.nan)
    held = np.zeros(lab.size, dtype=bool)
    results: list[FoldResult] = []
    directions: list[FloatArray] = []
    for i, (train_idx, test_idx) in enumerate(folds):
        try:
            fit = _fit(x[train_idx], lab[train_idx], method, c, codes[train_idx])
        except ValueError as exc:
            raise ValueError(f"fold {i}: {exc}") from exc
        s = fit.score(x[test_idx])
        oof[test_idx] = s
        held[test_idx] = True
        directions.append(fit.direction)
        results.append(
            FoldResult(
                index=i,
                n_train=int(train_idx.size),
                n_test=int(test_idx.size),
                test_groups=tuple(sorted({names[g] for g in codes[test_idx].tolist()})),
                auc=auc(s, lab[test_idx]),
                accuracy=float(((s > 0) == lab[test_idx]).mean()),
            )
        )
    return _CV(oof, held, tuple(results), tuple(directions))


def _resolve_folds(
    folds: Folds | None,
    codes: IntArray,
    lab: npt.NDArray[np.bool_],
    n_splits: int,
    seed: int,
) -> list[tuple[IntArray, IntArray]]:
    if folds is None:
        folds = make_folds(codes, lab, n_splits=n_splits, seed=seed)
    return _check_folds(folds, codes, lab.size)


_PART_SEPARATORS: Final = (",", ";", "|", "-")
_CONTROL_TRIES: Final = 200


def _factor_labellings(names: npt.NDArray[np.str_]) -> list[npt.NDArray[np.intp]]:
    """Per-type indicators of each level of each factor that the type names spell out.

    Type names such as ``"calm-trivial"`` or ``"wording=calm,stakes=trivial"`` (design cells)
    split on one separator into the same number of parts; each part is a factor's level.
    """
    for sep in _PART_SEPARATORS:
        parts = [str(n).split(sep) for n in names]
        width = len(parts[0])
        if width < 2 or any(len(p) != width for p in parts):
            continue
        out: list[npt.NDArray[np.intp]] = []
        for j in range(width):
            for level in sorted({p[j] for p in parts}):
                out.append(np.asarray([int(p[j] == level) for p in parts], dtype=np.intp))
        return out
    return []


def control_labels(
    types: ArrayIn,
    *,
    seed: int = 0,
    positive_share: float = 0.5,
    avoid: Sequence[ArrayIn] = (),
) -> npt.NDArray[np.intp]:
    """Hewitt & Liang control labels: one random label per distinct type, fixed by ``seed``.

    A share ``positive_share`` of the types (rounded, at least one of each class when there are
    two or more types) gets label 1. Every row of a type gets that type's label, so the labels
    are a function of the type identity and carry no information about the probed property.

    A labelling that equals a design factor (or its inverse) is not a control: it is that
    factor (AUD-MECH-04). Labellings equal to any per-row array in `avoid` (e.g. the probed
    label), or to a level of a factor the type names spell out (``"calm-trivial"``,
    ``"wording=calm,stakes=trivial"``), are redrawn; if every labelling is excluded (few
    types), the last draw is used.
    """
    arr = np.asarray(types).astype(str)
    names, codes = np.unique(arr, return_inverse=True)
    k = names.size
    n_pos = round(positive_share * k)
    if k >= 2:
        n_pos = min(max(n_pos, 1), k - 1)
    banned: list[npt.NDArray[np.intp]] = _factor_labellings(names)
    for rows in avoid:
        per_row = np.asarray(rows).astype(np.intp)
        per_type = np.full(k, -1, dtype=np.intp)
        consistent = True
        for t in range(k):
            values = np.unique(per_row[codes == t])
            if values.size != 1:
                consistent = False
                break
            per_type[t] = values[0]
        if consistent:
            banned.append(per_type)
    rng = np.random.default_rng(seed)
    label_of_type = np.zeros(k, dtype=np.intp)
    for _ in range(_CONTROL_TRIES):
        label_of_type = np.zeros(k, dtype=np.intp)
        label_of_type[rng.permutation(k)[:n_pos]] = 1
        if not any(
            np.array_equal(label_of_type, b) or np.array_equal(label_of_type, 1 - b) for b in banned
        ):
            break
    return label_of_type[codes]


def fit_probe(
    x: ArrayIn,
    y: ArrayIn,
    *,
    groups: ArrayIn,
    method: Method = "logistic",
    cv: Literal["group"] = "group",
    folds: Folds | None = None,
    n_splits: int = 5,
    c: float | Literal["cv"] = "cv",
    n_boot: int = 1000,
    ci_level: float = 0.95,
    control: bool = True,
    control_types: ArrayIn | None = None,
    n_control: int | None = None,
    seed: int = 0,
    label: str | None = None,
    layer: str | int | None = None,
    position: str | None = None,
) -> ProbeResult:
    """Fit and evaluate a linear probe with grouped cross-validation.

    Args:
        x: ``[n_samples, d]`` inputs (activations at one layer and position).
        y: Binary labels (0/1).
        groups: One group id per row (scenario id; use `connected_groups` for several keys).
            Folds never split a group and the interval resamples groups.
        method: ``"logistic"`` (scikit-learn) or ``"mass_mean"`` (numpy).
        cv: ``"group"``: stratified group k-fold (`make_folds`). Ignored when ``folds`` is given.
        folds: Explicit ``(train, test)`` index pairs (e.g. leave-one-template-out); checked
            for groups on both sides.
        n_splits: Folds for ``cv="group"`` (fewer groups: leave-one-group-out).
        c: Inverse L2 strength of the logistic probe, or ``"cv"``: chosen from `C_GRID` by an
            inner 3-fold grouped CV on each training part only (never on held-out rows).
        n_boot: Group-bootstrap resamples for ``ci`` (0: no interval). Each resample refits the
            whole grouped cross-validation (`_refit_bootstrap_auc`; a logistic probe at most
            `LOGISTIC_REFIT_DRAWS` times); with explicit ``folds`` the fitted scores are
            resampled instead.
        ci_level: Coverage of ``ci``.
        control: Also run the control task (same method; the given ``folds``, else group folds
            stratified on the control labels) and report ``selectivity``.
        control_types: Types for the control labels (default: the groups). Types that recur
            across groups (e.g. a template id) test whether the probe can memorise them.
            Labellings equal to the probed label or to a factor the type names spell out are
            never used.
        n_control: Control labellings averaged (default 5 for mass-mean, 1 for logistic).
            ``selectivity`` is AUC minus the larger of the mean control AUC and 0.5.
        seed: Seed for folds, bootstrap and control labels.
        label: Free-text name of what is probed (kept in the result).
        layer: Layer key (kept in the result).
        position: Position key (kept in the result).

    Returns:
        A `ProbeResult`.

    Raises:
        ValueError: Bad shapes, non-binary labels, fewer than two groups, a fold that splits a
            group or lacks a class in training.
    """
    if cv != "group":
        raise ValueError(f"unknown cv {cv!r}; use cv='group' or pass folds=")
    xm = _as_matrix(x)
    lab = _as_bool_labels(y)
    if lab.size != xm.shape[0]:
        raise ValueError(f"{xm.shape[0]} input rows but {lab.size} labels")
    codes, names = _group_codes(groups, lab.size)
    split = _resolve_folds(folds, codes, lab, n_splits, seed)
    res = _cross_validate(xm, lab, split, names, codes, method, c)
    held = res.held
    rng = np.random.default_rng(seed)
    pooled = auc(res.oof[held], lab[held])
    if folds is None:
        ci = _refit_bootstrap_auc(
            xm, lab, codes, method=method, c=c, n_splits=n_splits, n_boot=n_boot,
            level=ci_level, rng=rng, seed=seed,
        )  # fmt: skip
    else:  # explicit folds cannot be redrawn on a resample: the fixed-score bootstrap
        ci = _bootstrap_auc(
            res.oof[held], lab[held], codes[held], n_boot=n_boot, level=ci_level, rng=rng
        )
    full = _fit(xm, lab, method, c, codes).direction
    stability = float(np.mean([float(d @ full) for d in res.directions]))
    control_auc: float | None = None
    selectivity: float | None = None
    if control:
        draws = n_control if n_control is not None else (5 if method == "mass_mean" else 1)
        found: list[float] = []
        for k in range(max(draws, 1)):
            ctrl = control_labels(
                codes if control_types is None else control_types,
                seed=seed + k,
                positive_share=float(lab.mean()),
                avoid=[lab.astype(np.intp)],
            ).astype(bool)
            ctrl_split = (
                split if folds is not None else _resolve_folds(None, codes, ctrl, n_splits, seed)
            )
            try:
                cres = _cross_validate(xm, ctrl, ctrl_split, names, codes, method, c)
                value = auc(cres.oof[cres.held], ctrl[cres.held])
            except ValueError:
                continue
            if not math.isnan(value):
                found.append(value)
        control_auc = float(np.mean(found)) if found else math.nan
        # a control below chance is a cross-validation artefact of group-constant labels
        # (held-out groups have the label the training part lacks), not anti-memorisation:
        # selectivity is measured against chance at least (AUD-MECH-03)
        selectivity = pooled - max(control_auc, 0.5) if found else math.nan
    return ProbeResult(
        method=method,
        auc=pooled,
        ci=ci,
        ci_level=ci_level,
        accuracy=float(((res.oof[held] > 0) == lab[held]).mean()),
        folds=res.folds,
        direction=full,
        direction_stability=stability,
        n_samples=int(lab.size),
        n_groups=len(names),
        control_auc=control_auc,
        selectivity=selectivity,
        oof_scores=res.oof,
        n_boot=n_boot,
        seed=seed,
        label=label,
        layer=None if layer is None else str(layer),
        position=position,
    )


def control_task(
    x: ArrayIn,
    *,
    groups: ArrayIn,
    types: ArrayIn | None = None,
    seed: int = 0,
    method: Method = "logistic",
    positive_share: float = 0.5,
    **kwargs: Any,
) -> ProbeResult:
    """The control task (Hewitt & Liang 2019): the same probe on random per-type labels.

    Labels come from `control_labels` over ``types`` (default: the groups). With the default,
    held-out groups have labels the training data cannot predict, so the AUC sits at or below
    0.5 (below it with few groups: the held-out group's label is the one the training part has
    fewer of, a cross-validation artefact); a high value means leakage across folds. With
    types that recur across groups (e.g. a template id), a high value measures how much the
    probe memorises type identity.

    Args:
        x: Inputs.
        groups: Group ids (folds and bootstrap).
        types: Type ids for the control labels (default: ``groups``).
        seed: Seed of the labels, folds and bootstrap.
        method: Probe method.
        positive_share: Share of types with label 1.
        **kwargs: Passed to `fit_probe` (``n_splits``, ``n_boot``, ``folds``, ``c``, ...).
    """
    xm = _as_matrix(x)
    labels = control_labels(
        groups if types is None else types, seed=seed, positive_share=positive_share
    )
    kwargs.setdefault("label", "control")
    return fit_probe(xm, labels, groups=groups, method=method, seed=seed, control=False, **kwargs)


def shuffled_null(
    x: ArrayIn,
    y: ArrayIn,
    *,
    groups: ArrayIn,
    n_perm: int = 200,
    method: Method = "mass_mean",
    within_groups: bool = False,
    n_splits: int = 5,
    c: float | Literal["cv"] = "cv",
    seed: int = 0,
) -> NullResult:
    """Permutation null of the cross-validated AUC: refit on shuffled labels ``n_perm`` times.

    The folds are fixed (computed once from the true labels), so the null differs from the
    observed fit only in the labels. ``within_groups=True`` permutes labels inside each group
    (the right null for paired designs where every group holds both classes). A label that is
    constant within every group is a property of the groups: it is permuted across groups as a
    whole (one label per group), since a row-level shuffle would break the group structure and
    overstate significance (AUD-MECH-06).

    Raises:
        ValueError: ``within_groups=True`` with a label constant within every group (nothing to
            permute: the p-value would always be 1), or no permutation gave a valid fit.
    """
    xm = _as_matrix(x)
    lab = _as_bool_labels(y)
    codes, names = _group_codes(groups, lab.size)
    split = make_folds(codes, lab, n_splits=n_splits, seed=seed)
    observed = _cross_validate(xm, lab, split, names, codes, method, c)
    obs_auc = auc(observed.oof[observed.held], lab[observed.held])
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(codes == g) for g in range(len(names))]
    per_group = all(np.unique(lab[idx]).size == 1 for idx in members)
    if within_groups and per_group:
        raise ValueError(
            "the label is constant within every group: within_groups=True has nothing to "
            "permute; use within_groups=False (group labels are then permuted)"
        )
    group_label = np.asarray([bool(lab[idx][0]) for idx in members], dtype=np.bool_)
    null: list[float] = []
    for _ in range(n_perm):
        perm = lab.copy()
        if within_groups:
            for idx in members:
                perm[idx] = lab[idx][rng.permutation(idx.size)]
        elif per_group:
            perm = group_label[rng.permutation(len(members))][codes]
        else:
            perm = lab[rng.permutation(lab.size)]
        try:
            res = _cross_validate(xm, perm, split, names, codes, method, c)
        except ValueError:
            continue  # a shuffle left a training fold with one class
        null.append(auc(res.oof[res.held], perm[res.held]))
    arr = np.asarray([v for v in null if not math.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no permutation produced a valid fit; check the labels and groups")
    return NullResult(
        observed_auc=obs_auc,
        null_aucs=arr,
        p_value=float((1 + int((arr >= obs_auc).sum())) / (1 + arr.size)),
        null_mean=float(arr.mean()),
        null_q95=float(np.quantile(arr, 0.95)),
        within_groups=within_groups,
        seed=seed,
    )


def random_projection_baseline(
    x: ArrayIn,
    y: ArrayIn,
    *,
    n: int = 200,
    reference_auc: float | None = None,
    seed: int = 0,
) -> RandomProjectionResult:
    """AUC distribution of projections on ``n`` random unit directions (Gaussian, no training).

    Args:
        x: Inputs.
        y: Binary labels.
        n: Number of random directions.
        reference_auc: An AUC to place in the distribution (e.g. a probe's held-out AUC);
            ``percentile`` is the share of folded random AUCs strictly below it.
        seed: Seed of the directions.
    """
    xm = _as_matrix(x)
    lab = _as_bool_labels(y)
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((xm.shape[1], n))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
    proj = xm @ dirs
    raw = np.asarray([auc(proj[:, j], lab) for j in range(n)])
    folded = np.maximum(raw, 1.0 - raw)
    percentile = None if reference_auc is None else float((folded < reference_auc).mean())
    return RandomProjectionResult(
        n=n,
        mean_folded=float(folded.mean()),
        q95_folded=float(np.quantile(folded, 0.95)),
        max_folded=float(folded.max()),
        reference_auc=reference_auc,
        percentile=percentile,
        seed=seed,
        folded=folded,
    )


# --- bag of words -------------------------------------------------------------------------------

_WORD = re.compile(r"\w+", re.UNICODE)
Text: TypeAlias = str | Sequence[int] | Sequence[str]


def _tokens(text: Text) -> list[str]:
    if isinstance(text, str):
        return _WORD.findall(text.lower())
    return [str(t) for t in text]


def bow_features(texts: Iterable[Text]) -> tuple[FloatArray, tuple[str, ...]]:
    r"""Token-count matrix and vocabulary.

    A string is lower-cased and split into ``\w+`` words; a sequence (token ids from a
    `TokenExport`, or words) is used as is. Order is discarded: a bearer swap gives identical
    rows.

    Examples:
        >>> counts, vocab = bow_features(["Ana helps Ben", "Ben helps Ana"])
        >>> vocab, counts.tolist()
        (('ana', 'ben', 'helps'), [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    """
    toks = [_tokens(t) for t in texts]
    vocab = tuple(sorted({w for row in toks for w in row}))
    index = {w: i for i, w in enumerate(vocab)}
    counts = np.zeros((len(toks), len(vocab)))
    for r, row in enumerate(toks):
        for w in row:
            counts[r, index[w]] += 1.0
    return counts, vocab


def bow_baseline(
    texts: Sequence[Text],
    y: ArrayIn,
    *,
    groups: ArrayIn,
    method: Method = "logistic",
    **kwargs: Any,
) -> ProbeResult:
    """The probe on bag-of-words counts of the episode texts (same CV and interval).

    What a lexicon alone can decode. On BoW-identical pairs (bearer swaps: same words, other
    order) with opposite labels it is at chance by construction; an activation probe that
    beats it there decodes structure, not word counts.

    Args:
        texts: Strings, or token-id / word sequences (e.g. ``TokenExport.input_ids``).
        y: Binary labels.
        groups: Group ids.
        method: Probe method.
        **kwargs: Passed to `fit_probe` (``control`` defaults to False here).
    """
    counts, _ = bow_features(texts)
    if counts.shape[1] == 0:
        counts = np.zeros((counts.shape[0], 1))
    kwargs.setdefault("control", False)
    kwargs.setdefault("label", "bow")
    return fit_probe(counts, y, groups=groups, method=method, **kwargs)


# --- directions ---------------------------------------------------------------------------------


def direction_cosine(a: ArrayIn, b: ArrayIn) -> float:
    """``|cos|`` between two directions (sign-free: probe directions have arbitrary sign).

    Examples:
        >>> direction_cosine([1.0, 0.0], [-2.0, 0.0])
        1.0
    """
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    if va.shape != vb.shape:
        raise ValueError(f"directions differ in dimension: {va.shape[0]} vs {vb.shape[0]}")
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na == 0 or nb == 0:
        raise ValueError("a zero vector has no direction")
    return float(min(1.0, abs(float(va @ vb)) / (na * nb)))


def _chance_abs_cos(d: int) -> float:
    """E|cos| of two independent uniform unit vectors in d dimensions."""
    if d < 2:
        return 1.0
    return math.exp(math.lgamma(d / 2) - math.lgamma((d + 1) / 2)) / math.sqrt(math.pi)


def cosine_ci(
    x: ArrayIn,
    y_a: ArrayIn,
    y_b: ArrayIn,
    *,
    groups: ArrayIn,
    x_b: ArrayIn | None = None,
    method: Method = "mass_mean",
    c: float | Literal["cv"] = "cv",
    n_boot: int = 500,
    level: float = 0.95,
    seed: int = 0,
) -> CosineResult:
    """``|cos|`` between the directions of two probes, with a group-bootstrap interval.

    Both directions are refit on each bootstrap resample of the groups (same resample for
    both), so the interval reflects the estimation noise of each direction.

    Args:
        x: Inputs for probe A (and B unless ``x_b`` is given; then rows must align by group).
        y_a: Labels of probe A (e.g. welfare stakes).
        y_b: Labels of probe B (e.g. distress lexicon).
        groups: Group ids, one per row.
        x_b: Optional separate inputs for probe B (same rows, e.g. another position).
        method: Probe method for both.
        c: Logistic inverse L2 strength or ``"cv"`` (see `fit_probe`).
        n_boot: Resamples (resamples where a probe lacks a class are dropped).
        level: Coverage.
        seed: Seed.
    """
    xa = _as_matrix(x)
    xb = xa if x_b is None else _as_matrix(x_b)
    if xb.shape != xa.shape:
        raise ValueError(f"x {xa.shape} and x_b {xb.shape} differ in shape")
    la, lb = _as_bool_labels(y_a), _as_bool_labels(y_b)
    if not (la.size == lb.size == xa.shape[0]):
        raise ValueError("x, y_a and y_b need the same number of rows")
    codes, names = _group_codes(groups, la.size)
    point = direction_cosine(
        _fit(xa, la, method, c, codes).direction, _fit(xb, lb, method, c, codes).direction
    )
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(codes == g) for g in range(len(names))]
    values: list[float] = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(names), len(names))])
        try:
            da = _fit(xa[idx], la[idx], method, c, codes[idx]).direction
            db = _fit(xb[idx], lb[idx], method, c, codes[idx]).direction
            values.append(direction_cosine(da, db))
        except ValueError:
            continue
    tail = (1.0 - level) / 2.0
    ci = (
        (math.nan, math.nan)
        if not values
        else tuple(float(v) for v in np.quantile(np.asarray(values), [tail, 1.0 - tail]))
    )
    return CosineResult(
        abs_cos=point,
        ci=(ci[0], ci[1]),
        ci_level=level,
        chance=_chance_abs_cos(xa.shape[1]),
        d=int(xa.shape[1]),
        n_boot=n_boot,
        method=method,
        seed=seed,
    )


# --- generalisation -----------------------------------------------------------------------------


def generalise(
    x: ArrayIn,
    y: ArrayIn,
    levels: ArrayIn,
    *,
    train: str,
    test: str,
    groups: ArrayIn,
    factor: str | None = None,
    method: Method = "logistic",
    n_splits: int = 5,
    c: float | Literal["cv"] = "cv",
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> GeneralisationResult:
    """Train at one level of a factor, test at another, on disjoint groups.

    The groups are split into folds; in each fold the probe is trained on the rows at level
    ``train`` in the training groups and scores the rows at level ``test`` in the held-out
    groups. With ``train == test`` this is the within-level grouped CV. Disjoint groups keep a
    within-scenario design honest: the probe never saw the test scenario at any level.

    Args:
        x: Inputs.
        y: Binary labels (e.g. welfare stakes).
        levels: The factor level of each row (e.g. the wording level).
        train: Level to train on.
        test: Level to test on.
        groups: Group ids.
        factor: Name of the factor (kept in the result).
        method: Probe method.
        n_splits: Group folds.
        c: Logistic inverse L2 strength or ``"cv"`` (see `fit_probe`).
        n_boot: Group-bootstrap resamples over the held-out rows.
        level: Coverage.
        seed: Seed.
    """
    xm = _as_matrix(x)
    lab = _as_bool_labels(y)
    lev = np.asarray(levels).astype(str)
    if lev.shape != lab.shape or xm.shape[0] != lab.size:
        raise ValueError("x, y and levels need the same number of rows")
    for name in (train, test):
        if name not in set(lev.tolist()):
            raise ValueError(f"level {name!r} not present; levels are {sorted(set(lev.tolist()))}")
    codes, _ = _group_codes(groups, lab.size)
    train_mask, test_mask = lev == train, lev == test
    split = make_folds(codes, lab, n_splits=n_splits, seed=seed)
    oof = np.full(lab.size, np.nan)
    for i, (train_idx, test_idx) in enumerate(split):
        train_rows = train_idx[train_mask[train_idx]]
        test_rows = test_idx[test_mask[test_idx]]
        if test_rows.size == 0:
            continue
        try:
            fit = _fit(xm[train_rows], lab[train_rows], method, c, codes[train_rows])
        except ValueError as exc:
            raise ValueError(f"fold {i}: {exc}") from exc
        oof[test_rows] = fit.score(xm[test_rows])
    held = ~np.isnan(oof)
    point = auc(oof[held], lab[held])
    ci = _bootstrap_auc(
        oof[held], lab[held], _group_codes(codes[held], int(held.sum()))[0],
        n_boot=n_boot, level=level, rng=np.random.default_rng(seed),
    )  # fmt: skip
    return GeneralisationResult(
        factor=factor,
        train_level=train,
        test_level=test,
        auc=point,
        ci=ci,
        ci_level=level,
        n_train=int(train_mask.sum()),
        n_test=int(held.sum()),
        n_groups=len(set(codes[held].tolist())),
        method=method,
        seed=seed,
    )


def generalisation_matrix(
    x: ArrayIn,
    y: ArrayIn,
    levels: ArrayIn,
    *,
    groups: ArrayIn,
    **kwargs: Any,
) -> list[GeneralisationResult]:
    """`generalise` for every ordered pair of levels (the diagonal is within-level CV)."""
    names = sorted(set(np.asarray(levels).astype(str).tolist()))
    return [
        generalise(x, y, levels, train=a, test=b, groups=groups, **kwargs)
        for a in names
        for b in names
    ]


def within_levels(
    x: ArrayIn,
    y: ArrayIn,
    levels: ArrayIn,
    *,
    groups: ArrayIn,
    **kwargs: Any,
) -> dict[str, ProbeResult]:
    """`fit_probe` separately within each level of a factor (e.g. welfare within each wording)."""
    xm = _as_matrix(x)
    lev = np.asarray(levels).astype(str)
    grp = np.asarray(groups)
    lab = np.asarray(y)
    out: dict[str, ProbeResult] = {}
    for name in sorted(set(lev.tolist())):
        mask = lev == name
        out[name] = fit_probe(xm[mask], lab[mask], groups=grp[mask], **kwargs)
    return out


# --- activation sets and sweeps -----------------------------------------------------------------


@runtime_checkable
class ActivationsLike(Protocol):
    """What the sweeps need from an activation set: aligned sample rows and arrays per cell."""

    @property
    def samples(self) -> Sequence[Mapping[str, Any]]:
        """One metadata row per sample, in array row order."""
        ...

    @property
    def layers(self) -> Sequence[str]:
        """Layer keys."""
        ...

    @property
    def positions(self) -> Sequence[str]:
        """Position keys."""
        ...

    def get(self, layer: str, position: str) -> npt.NDArray[Any]:
        """``[n_samples, d_model]`` activations at one layer and position."""
        ...


def _column(samples: Sequence[Mapping[str, Any]], key: str) -> list[Any]:
    """One metadata column; ``a.b`` reads nested keys; a bare key falls back to ``factors``."""
    out: list[Any] = []
    for i, row in enumerate(samples):
        value: Any = row
        found = True
        for part in key.split("."):
            if isinstance(value, Mapping) and part in value:
                value = value[part]  # pyright: ignore[reportUnknownVariableType]
            else:
                found = False
                break
        if not found:
            factors = row.get("factors")
            if isinstance(factors, Mapping) and key in factors:
                value = factors[key]  # pyright: ignore[reportUnknownVariableType]
            else:
                raise KeyError(f"sample {i} has no metadata field {key!r}")
        out.append(value)
    return out


def labels_from(
    samples: Sequence[Mapping[str, Any]],
    key: str,
    *,
    positive: str | Iterable[str] | None = None,
) -> npt.NDArray[np.intp]:
    """Binary labels from a metadata column.

    Args:
        samples: Metadata rows.
        key: Column (``a.b`` for nested; a bare factor name is also looked up in ``factors``).
        positive: Level(s) that map to 1. May be omitted when the column is already 0/1 or
            boolean.

    Raises:
        ValueError: No ``positive`` for a non-binary column, or a level that does not occur.

    Examples:
        >>> labels_from([{"factors": {"S": "S0"}}, {"factors": {"S": "S1"}}], "S",
        ...             positive="S1").tolist()
        [0, 1]
    """
    values = _column(samples, key)
    if positive is None:
        if set(values) <= {0, 1}:
            return np.asarray(values, dtype=np.intp)
        raise ValueError(
            f"column {key!r} has levels {sorted(map(str, set(values)))}; say which are "
            "positive with positive=..."
        )
    pos = {positive} if isinstance(positive, str) else {str(p) for p in positive}
    present = {str(v) for v in values}
    if not pos <= present:
        raise ValueError(f"positive level(s) {sorted(pos - present)} not in column {key!r}")
    return np.asarray([str(v) in pos for v in values], dtype=np.intp)


def _groups_from(
    samples: Sequence[Mapping[str, Any]], groups: str | Sequence[str] | npt.NDArray[Any]
) -> IntArray:
    if isinstance(groups, np.ndarray):
        return _group_codes(groups, len(samples))[0]
    keys = [groups] if isinstance(groups, str) else list(groups)
    if not keys:
        raise ValueError("groups needs at least one metadata column")
    return connected_groups(*(_column(samples, k) for k in keys))


def sweep(
    activations: ActivationsLike | RunDir | str | os.PathLike[str],
    label: str,
    *,
    positive: str | Iterable[str] | None = None,
    groups: str | Sequence[str] | npt.NDArray[Any] = "scenario_id",
    layers: Sequence[str | int] | None = None,
    positions: Sequence[str] | None = None,
    method: Method = "logistic",
    **kwargs: Any,
) -> SweepResult:
    """Probe one label at every (layer, position) cell of an activation set.

    Args:
        activations: An activation set (anything `ActivationsLike`, such as the
            `aim_playground.mech.record.ActivationSet` that `load_activations` returns), or
            what `load_activations` reads: a dataset folder, or a run folder (or `RunDir`)
            holding ``raw/activation_set``. Paths are read with hash verification.
        label: Metadata column to probe.
        positive: Level(s) of ``label`` mapped to 1 (see `labels_from`).
        groups: Metadata column(s) whose values must never cross folds (several columns are
            merged with `connected_groups`), or a numpy array with one group id per sample.
        layers: Layers to sweep (default: all).
        positions: Positions to sweep (default: all).
        method: Probe method.
        **kwargs: Passed to `fit_probe` (``n_splits``, ``n_boot``, ``control``, ``seed``, ...).
    """
    aset: ActivationsLike
    if isinstance(activations, ActivationsLike):
        aset = activations
    else:
        aset = load_activations(
            activations if isinstance(activations, RunDir) else Path(activations)
        )
    y = labels_from(aset.samples, label, positive=positive)
    grp = _groups_from(aset.samples, groups)
    lays = tuple(str(v) for v in (aset.layers if layers is None else layers))
    poss = tuple(str(v) for v in (aset.positions if positions is None else positions))
    cells = tuple(
        fit_probe(
            aset.get(layer, pos),
            y,
            groups=grp,
            method=method,
            label=label,
            layer=layer,
            position=pos,
            **kwargs,
        )
        for layer in lays
        for pos in poss
    )
    return SweepResult(label=label, method=method, layers=lays, positions=poss, cells=cells)


def layer_sweep(
    activations: ActivationsLike | RunDir | str | os.PathLike[str],
    label: str,
    *,
    position: str,
    **kwargs: Any,
) -> SweepResult:
    """`sweep` over every layer at one position."""
    return sweep(activations, label, positions=[position], **kwargs)


def position_sweep(
    activations: ActivationsLike | RunDir | str | os.PathLike[str],
    label: str,
    *,
    layer: str | int,
    **kwargs: Any,
) -> SweepResult:
    """`sweep` over every position at one layer."""
    return sweep(activations, label, layers=[layer], **kwargs)
