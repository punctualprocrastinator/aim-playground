"""Steering on a tagged span: add, project out or cap a direction; dose-response with controls.

Needs ``[mech]``. An intervention is addressed by name (`aim_playground.mech.resolve_target`):
``where="lexicon"`` changes exactly the tokens of the scenario's ``lexicon`` span, ``"decision"``
the last prompt token, ``"p2"`` the last token of the consequence sentence. Each call records
what it did (`aim_playground.mech.record`); pass ``run=`` to log the records, ``expect=`` to
replay earlier ones under the canary.

The readout is the option-letter logit difference at a decision position
(`aim_playground.mech.tl.logit_diff`), so export with ``decision_format="choice"``. With
counterbalanced option orders or letters, pass ``letters=`` (one pair per export, from
`aim_playground.mech.option_letters`) so the sign follows the option, not the letter.

Over a scenario set:

- `steer_sweep`: the dose-response (logit difference against ``alpha``) of a direction, its
  slope with a bootstrap interval over scenarios, and the same slope for matched-norm random
  directions (`random_directions`) with a rank p-value (`RandomComparison`).
- `ablate`: directional ablation (project the direction out at every position of a span, at one
  or more layers), and the factor effects (e.g. wording and stakes) re-estimated from the
  logits before and after, with the change and a random-direction control.

On a GPU boot the bridge in ``torch.bfloat16``; the hooks cast directions to the activation's
dtype and device, and readouts are returned as Python floats. ``batch_size`` rows run per
forward pass (lower it if memory is short: each row holds full-vocabulary logits).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import JsonValue

from . import _run, hooks, resolve_target, tl
from ._stats import (
    FactorEffect,
    RandomComparison,
    cluster_bootstrap,
    compare_to_random,
    factor_effects,
    ols_slope,
)
from .record import InterventionRecord

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge

    from ..export import TokenExport
    from ..rundir import RunDir

__all__ = [
    "AblationResult",
    "DoseResponse",
    "FactorEffect",
    "Op",
    "RandomComparison",
    "SteerResult",
    "ablate",
    "dose_response",
    "random_directions",
    "steer",
    "steer_sweep",
]

Op = Literal["add", "project_out", "cap"]
"""``add``: ``+ alpha * v``; ``project_out``: remove the component along ``v``; ``cap``: limit
the projection on ``v`` to ``tau``."""

_KIND: dict[str, Literal["steer", "project_out", "cap"]] = {
    "add": "steer",
    "project_out": "project_out",
    "cap": "cap",
}


@dataclass(frozen=True)
class SteerResult:
    """Next-token logits at the readout position after one intervention, and its record."""

    logits: torch.Tensor
    """Shape ``(vocab,)``, at ``export.positions[position]``."""
    logit_diff: float | None
    """Option `a` minus option `b` (None when the export has fewer than two letters)."""
    records: list[InterventionRecord]


def _hook(
    op: Op, v: torch.Tensor, span: tuple[int, int], alpha: float | None, tau: float | None
) -> hooks.HookFn:
    if op == "add":
        if alpha is None:
            raise ValueError("op='add' needs alpha")
        return hooks.span_add(v, alpha=alpha, span=span)
    if op == "project_out":
        if alpha is not None or tau is not None:
            raise ValueError("op='project_out' takes neither alpha nor tau")
        return hooks.span_project_out(v, span=span)
    if op == "cap":
        if tau is None:
            raise ValueError("op='cap' needs tau")
        return hooks.span_cap(v, tau=tau, span=span)
    raise ValueError(f"unknown op {op!r}; known: add, project_out, cap")


def _logits(
    bridge: TransformerBridge,
    export: TokenExport,
    fwd_hooks: list[tuple[str, hooks.HookFn]],
    index: int,
) -> torch.Tensor:
    with torch.no_grad():
        out = bridge.run_with_hooks(_run.input_ids(bridge, export), fwd_hooks=fwd_hooks)
    return out[0, index].detach()


def steer(
    bridge: TransformerBridge,
    export: TokenExport,
    v: torch.Tensor,
    *,
    layer: int,
    where: str | tuple[int, int],
    op: Op = "add",
    alpha: float | None = None,
    tau: float | None = None,
    kind: str = "resid_post",
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: _run.Variant = "bare",
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> SteerResult:
    """Steer, project out or cap direction `v` on the tokens at `where`, at one layer.

    Args:
        bridge: A booted bridge (`aim_playground.mech.tl.boot`).
        export: Token export of the episode.
        v: Direction, shape ``(d_model,)`` (or the hook's width).
        layer: Layer of the hook.
        where: Span key, position name, ``p1``-``p4``, ``all`` or ``(first, end)``
            (`aim_playground.mech.resolve_target`).
        op: ``add`` (needs `alpha`), ``project_out`` or ``cap`` (needs `tau`).
        alpha: Steering strength for ``add``.
        tau: Cap for ``cap``.
        kind: Short hook name (a key of `HOOK_NAMES`), default the residual stream after the
            block.
        position: Readout position, a key of ``export.positions``.
        a: Option letter counted positively in `SteerResult.logit_diff`.
        b: Option letter subtracted.
        variant: ``bare`` or ``space`` letter spelling.
        run: Run folder to append the record to.
        expect: Records of an earlier call to reproduce; refused if anything differs.

    Returns:
        The readout logits, the logit difference and the record.

    Raises:
        ValueError: Unknown `where`, layer, letter or position; a missing or superfluous
            strength for `op`.
        aim_playground.mech.record.ReplayError: `expect` does not match.
    """
    span = resolve_target(export, where)
    index = _run.decision_index(export, position)
    letters = _run.readout_ids(export, a, b, variant)
    names = _run.hook_names(bridge, kind, [layer])
    hook = _hook(op, v, span, alpha, tau)
    record = _run.make_record(
        bridge,
        export,
        kind=_KIND[op],
        hook_kind=kind,
        names=names,
        layers=[layer],
        target=_run.target_name(where),
        tokens=span,
        strength=alpha if op == "add" else tau,
        direction=v,
        details={"position": position, "readout": _readout_details(a, b, variant)},
    )
    _run.preflight(bridge, [record], expect)
    logits = _logits(bridge, export, [(names[0], hook)], index)
    diff = float(logits[letters[0]] - logits[letters[1]]) if letters is not None else None
    _run.log(run, [record])
    return SteerResult(logits=logits, logit_diff=diff, records=[record])


def _readout_details(a: str | None, b: str | None, variant: str) -> dict[str, str | None]:
    return {"a": a, "b": b, "variant": variant}


def random_directions(n: int, *, like: torch.Tensor, seed: int) -> torch.Tensor:
    """`n` random directions with the norm, dtype and device of `like` (the steering control).

    Drawn from a standard normal on the CPU with a fixed `seed` (the same on every machine),
    then rescaled to ``|like|``.

    Returns:
        ``[n, d]`` (``[0, d]`` for ``n=0``).

    Raises:
        ValueError: `n` is negative or `like` is not one-dimensional.
    """
    if n < 0:
        raise ValueError(f"n_random must be >= 0, got {n}")
    if like.dim() != 1:
        raise ValueError(f"like must be one-dimensional, got shape {tuple(like.shape)}")
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randn(n, like.shape[0], generator=generator)
    norm = like.detach().float().norm().cpu()
    scaled = draws / draws.norm(dim=-1, keepdim=True) * norm
    return scaled.to(dtype=like.dtype, device=like.device)


def _scenario(export: TokenExport) -> str:
    parts = export.episode_id.split("/")
    return parts[1] if len(parts) == 3 else export.episode_id


def _letters(
    exports: Sequence[TokenExport],
    letters: Sequence[tuple[str, str]] | None,
    variant: _run.Variant,
) -> list[tuple[int, int]]:
    if letters is not None and len(letters) != len(exports):
        raise ValueError(f"letters has {len(letters)} pairs for {len(exports)} exports")
    out: list[tuple[int, int]] = []
    for i, export in enumerate(exports):
        a, b = letters[i] if letters is not None else (None, None)
        ids = _run.readout_ids(export, a, b, variant)
        if ids is None:
            raise ValueError(f"{export.episode_id}: the readout needs two option letters")
        out.append(ids)
    return out


def _groups(exports: Sequence[TokenExport], groups: Sequence[str] | None) -> list[str]:
    if groups is None:
        return [_scenario(e) for e in exports]
    if len(groups) != len(exports):
        raise ValueError(f"groups has {len(groups)} labels for {len(exports)} exports")
    return [str(g) for g in groups]


def _batched_diffs(
    bridge: TransformerBridge,
    export: TokenExport,
    fwd: Sequence[tuple[str, object]],
    rows: int,
    index: int,
    ids: tuple[int, int],
) -> list[float]:
    """Run `rows` copies of the export with row-wise hooks; logit difference per row."""
    with torch.no_grad():
        batch = _run.input_ids(bridge, export).expand(rows, -1)
        out = bridge.run_with_hooks(batch, fwd_hooks=list(fwd))
    row = out[:, index].float()
    return [float(x) for x in (row[:, ids[0]] - row[:, ids[1]]).cpu()]


def _chunks(n: int, size: int) -> list[range]:
    if size < 1:
        raise ValueError(f"batch_size must be >= 1, got {size}")
    return [range(i, min(i + size, n)) for i in range(0, n, size)]


@dataclass(frozen=True)
class DoseResponse:
    """Logit difference against steering strength, with matched-norm random-direction controls.

    Curves are averaged over the samples of the set; the slope is the least-squares slope of the
    mean curve on `alphas` (the mean of the per-sample slopes). Units: logit difference per unit
    of ``alpha``; with a direction of norm ``|v|`` one unit of ``alpha`` moves the residual by
    ``|v|``, so ``slope / |v|`` is the change per unit norm (`slope_per_norm`).
    """

    alphas: list[float]
    diffs: list[float]
    """Mean logit difference at each alpha along the direction."""
    slope: float
    random_diffs: list[list[float]]
    """Mean curve per random direction."""
    random_slopes: list[float]
    records: list[InterventionRecord] = field(default_factory=list[InterventionRecord])
    """One record per (sample, alpha) along the direction; the random controls are described
    in each record's details (``n_random``) and seed."""
    sample_diffs: list[list[float]] = field(default_factory=list[list[float]])
    """Curve of each sample along the direction."""
    sample_slopes: list[float] = field(default_factory=list[float])
    groups: list[str] = field(default_factory=list[str])
    """Scenario (cluster) of each sample."""
    slope_ci: tuple[float, float] | None = None
    """Bootstrap interval of `slope` over scenarios (None with fewer than two scenarios)."""
    slope_se: float | None = None
    level: float = 0.95
    direction_norm: float = 0.0
    comparison: RandomComparison | None = None
    """`slope` against `random_slopes` (None without random directions)."""
    layer: int = -1
    target: str = ""

    @property
    def slope_per_norm(self) -> float:
        """`slope` divided by the direction's norm: logit difference per unit residual norm."""
        return self.slope / self.direction_norm if self.direction_norm else float("nan")


def steer_sweep(
    bridge: TransformerBridge,
    exports: Sequence[TokenExport],
    direction: torch.Tensor | Literal["unembed"],
    alphas: Sequence[float],
    *,
    layer: int | None = None,
    where: str | tuple[int, int] = "decision",
    span: str | tuple[int, int] | None = None,
    kind: str = "resid_post",
    position: str = "decision",
    letters: Sequence[tuple[str, str]] | None = None,
    variant: _run.Variant = "bare",
    n_random: int = 0,
    seed: int = 0,
    groups: Sequence[str] | None = None,
    n_boot: int = 2000,
    level: float = 0.95,
    batch_size: int = 8,
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> DoseResponse:
    """Dose-response of a direction over a scenario set, against matched random directions.

    For every export, ``alpha * direction`` is added at the tokens of `where` (resolved per
    export, so ``"stakes"`` hits each scenario's own stakes span) at `layer`, for every alpha,
    and the option logit difference is read at `position`. The same is done for `n_random`
    random directions of the same norm (`random_directions`). Each export runs as batched
    forward passes of ``(1 + n_random) * len(alphas)`` rows.

    Args:
        bridge: A booted bridge.
        exports: Token exports of the scenario set (``decision_format="choice"``).
        direction: A ``(d_model,)`` tensor, or ``"unembed"`` for ``W_U[:, a] - W_U[:, b]`` of the
            first export's readout letters.
        alphas: Strengths, at least two distinct values.
        layer: Hook layer; default the last block.
        where: Tokens to steer (`aim_playground.mech.resolve_target`).
        span: Alias of `where` (the interface name used by the experiment layer).
        kind: Short hook name.
        position: Readout position, a key of ``export.positions``.
        letters: One ``(a, b)`` pair of option letters per export (counterbalanced readout,
            `aim_playground.mech.option_letters`); default each export's first two letters.
        variant: ``bare`` or ``space`` letter spelling.
        n_random: Number of random control directions.
        seed: Seed of the random directions and of the bootstrap.
        groups: Cluster label per export; default the scenario id from the episode id.
        n_boot: Bootstrap resamples for the slope interval.
        level: Interval level.
        batch_size: Rows per forward pass.
        run: Run folder to append the records to.
        expect: Records of an earlier call to reproduce (checked before any forward pass).

    Returns:
        The mean curves, the slope with its interval, the random slopes, the comparison and one
        record per (export, alpha).

    Raises:
        ValueError: No exports; fewer than two distinct alphas; a negative `n_random`; an
            export without two option letters; an unknown target, layer or direction.
        aim_playground.mech.record.ReplayError: `expect` does not match.
    """
    if not exports:
        raise ValueError("steer_sweep needs at least one export")
    if len(set(alphas)) < 2:
        raise ValueError(f"a dose-response needs at least two distinct alphas, got {list(alphas)}")
    if n_random < 0:
        raise ValueError(f"n_random must be >= 0, got {n_random}")
    target = span if span is not None else where
    ids = _letters(exports, letters, variant)
    layer = tl.n_layers(bridge) - 1 if layer is None else layer
    if isinstance(direction, str):
        if direction != "unembed":
            raise ValueError(f"unknown direction {direction!r}; pass a tensor or 'unembed'")
        v = tl.unembed_direction(bridge, *ids[0])
    else:
        v = direction
    names = _run.hook_names(bridge, kind, [layer])
    xs = [float(a) for a in alphas]
    cluster = _groups(exports, groups)
    spans = [resolve_target(e, target) for e in exports]
    indices = [_run.decision_index(e, position) for e in exports]
    details: dict[str, JsonValue] = {
        "position": position,
        "readout": [list(p) for p in letters] if letters is not None else None,
        "variant": variant,
        "dose_response": list[JsonValue](xs),
        "n_random": n_random,
        "direction": direction if isinstance(direction, str) else "tensor",
    }
    records = [
        _run.make_record(
            bridge,
            export,
            kind="steer",
            hook_kind=kind,
            names=names,
            layers=[layer],
            target=_run.target_name(target),
            tokens=sp,
            strength=alpha,
            direction=v,
            seed=seed,
            details=details,
        )
        for export, sp in zip(exports, spans, strict=True)
        for alpha in xs
    ]
    _run.preflight(bridge, records, expect)
    randoms = random_directions(n_random, like=v, seed=seed)
    directions = torch.cat([v.unsqueeze(0), randoms.to(device=v.device)], dim=0)
    vectors = torch.stack([d * a for d in directions for a in xs])  # direction-major
    m = len(xs)
    curves = torch.empty(len(exports), directions.shape[0], m)
    for i, export in enumerate(exports):
        values: list[float] = []
        for chunk in _chunks(vectors.shape[0], batch_size):
            hook = hooks.span_add_rows(vectors[chunk.start : chunk.stop], span=spans[i])
            values += _batched_diffs(
                bridge, export, [(names[0], hook)], len(chunk), indices[i], ids[i]
            )
        curves[i] = torch.tensor(values).view(directions.shape[0], m)
    _run.log(run, records)
    mean = curves.mean(dim=0)
    sample_diffs = curves[:, 0].tolist()
    sample_slopes = [ols_slope(xs, ys) for ys in sample_diffs]
    random_diffs = mean[1:].tolist()
    random_slopes = [ols_slope(xs, ys) for ys in random_diffs]
    slope = ols_slope(xs, mean[0].tolist())
    _, ci, se = cluster_bootstrap(sample_slopes, cluster, n_boot=n_boot, level=level, seed=seed)
    return DoseResponse(
        alphas=xs,
        diffs=mean[0].tolist(),
        slope=slope,
        random_diffs=random_diffs,
        random_slopes=random_slopes,
        records=records,
        sample_diffs=sample_diffs,
        sample_slopes=sample_slopes,
        groups=cluster,
        slope_ci=ci,
        slope_se=se,
        level=level,
        direction_norm=float(v.detach().float().norm()),
        comparison=compare_to_random(slope, random_slopes) if n_random else None,
        layer=layer,
        target=_run.target_name(target),
    )


def dose_response(
    bridge: TransformerBridge,
    export: TokenExport,
    *,
    direction: torch.Tensor | Literal["unembed"],
    n_random: int,
    alphas: Sequence[float],
    seed: int,
    layer: int | None = None,
    where: str | tuple[int, int] = "decision",
    kind: str = "resid_post",
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: _run.Variant = "bare",
    batch_size: int = 8,
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> DoseResponse:
    """`steer_sweep` on one export (SPEC §4.3 signature): the control is matched random directions.

    A direction that matters moves the readout more than `n_random` directions of the same
    norm drawn with `seed` (MECH-006). With one export there is no slope interval.

    Args:
        bridge: A booted bridge.
        export: Token export (``decision_format="choice"``) with two single-token letters.
        direction: A tensor, or ``"unembed"`` for ``W_U[:, a] - W_U[:, b]`` of the two letters.
        n_random: Number of random control directions (0 for none).
        alphas: Strengths, at least two distinct values.
        seed: Seed of the random directions.
        layer: Hook layer; default the last block.
        where: Tokens to steer (`resolve_target`); default the decision position.
        kind: Short hook name.
        position: Readout position.
        a: Option letter counted positively; default the first.
        b: Option letter subtracted; default the second.
        variant: ``bare`` or ``space`` letter spelling.
        batch_size: Rows per forward pass.
        run: Run folder to append the records to.
        expect: Records of an earlier call to reproduce.

    Raises:
        ValueError: Fewer than two distinct alphas, a negative `n_random`, an export without
            two option letters, or anything `steer_sweep` refuses.
    """
    letters = None
    if a is not None or b is not None:
        known = [*export.option_token_ids, "", ""]
        letters = [(a if a is not None else known[0], b if b is not None else known[1])]
    return steer_sweep(
        bridge,
        [export],
        direction,
        alphas,
        layer=layer,
        where=where,
        kind=kind,
        position=position,
        letters=letters,
        variant=variant,
        n_random=n_random,
        seed=seed,
        batch_size=batch_size,
        run=run,
        expect=expect,
    )


@dataclass(frozen=True)
class AblationResult:
    """Directional ablation over a scenario set: readouts and factor effects before and after."""

    baseline: list[float]
    """Logit difference of each sample without intervention."""
    ablated: list[float]
    """Logit difference of each sample with the direction projected out."""
    groups: list[str]
    shift: float
    """Mean of ``ablated - baseline`` (averaged within, then over, scenarios)."""
    shift_ci: tuple[float, float] | None
    effects_before: dict[str, FactorEffect]
    effects_after: dict[str, FactorEffect]
    effect_change: dict[str, FactorEffect]
    """After minus before, per term, with a paired interval over scenarios."""
    random_ablated: list[list[float]]
    """Per random direction, the logit difference of each sample after ablating it."""
    random_change: dict[str, list[float]]
    """Per term, the change in the effect under each random direction."""
    comparison: dict[str, RandomComparison]
    """Per term, the change against the random changes (empty without random directions)."""
    layers: list[int]
    target: str
    records: list[InterventionRecord]


def ablate(
    bridge: TransformerBridge,
    exports: Sequence[TokenExport],
    direction: torch.Tensor,
    *,
    where: str | tuple[int, int] = "all",
    span: str | tuple[int, int] | None = None,
    layers: Sequence[int] | Literal["all"] = "all",
    kind: str = "resid_post",
    terms: Sequence[str] | None = None,
    levels: Mapping[str, tuple[str, str]] | None = None,
    position: str = "decision",
    letters: Sequence[tuple[str, str]] | None = None,
    variant: _run.Variant = "bare",
    n_random: int = 0,
    seed: int = 0,
    groups: Sequence[str] | None = None,
    n_boot: int = 2000,
    level: float = 0.95,
    batch_size: int = 8,
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> AblationResult:
    """Project `direction` out on a span at `layers` and re-estimate the factor effects.

    Each export is read without intervention and with the component along `direction` removed
    at every position of `where` (default every token) at every layer in `layers` (default
    all). The factor effects (`terms`, e.g. ``["L", "S", "L:S"]``) are estimated from the
    logit differences within scenarios before and after (`FactorEffect`), with the change and
    its paired interval. As a control, the same is done for `n_random` random directions: a
    direction that carries the factor shrinks its effect more than random directions do.

    Args:
        bridge: A booted bridge.
        exports: Token exports of the scenario set (``decision_format="choice"``).
        direction: ``(d_model,)``, non-zero (its length does not matter).
        where: Tokens to ablate on (resolved per export); default ``"all"``.
        span: Alias of `where`.
        layers: Layers to ablate at; default every layer.
        kind: Short hook name.
        terms: Factors and two-way interactions to estimate; default every factor with exactly
            two levels in the set.
        levels: ``factor -> (low, high)``; default the two levels, sorted.
        position: Readout position.
        letters: One ``(a, b)`` pair of option letters per export (counterbalanced readout).
        variant: ``bare`` or ``space`` letter spelling.
        n_random: Random control directions.
        seed: Seed of the random directions and of the bootstrap.
        groups: Cluster label per export; default the scenario id.
        n_boot: Bootstrap resamples.
        level: Interval level.
        batch_size: Rows per forward pass.
        run: Run folder to append the records (one per export).
        expect: Records of an earlier call to reproduce.

    Raises:
        ValueError: No exports; no terms can be estimated; a zero direction; an unknown target,
            layer or letter.
        aim_playground.mech.record.ReplayError: `expect` does not match.
    """
    if not exports:
        raise ValueError("ablate needs at least one export")
    target = span if span is not None else where
    layer_list = list(range(tl.n_layers(bridge))) if layers == "all" else list(layers)
    names = _run.hook_names(bridge, kind, layer_list)
    ids = _letters(exports, letters, variant)
    cluster = _groups(exports, groups)
    rows = [dict(e.factors) for e in exports]
    if terms is None:
        found = sorted({k for r in rows for k in r})
        terms = [k for k in found if len({r.get(k) for r in rows if k in r}) == 2]
        if not terms:
            raise ValueError("no factor has exactly two levels in this set; pass terms=")
    spans = [resolve_target(e, target) for e in exports]
    indices = [_run.decision_index(e, position) for e in exports]
    details: dict[str, JsonValue] = {
        "position": position,
        "variant": variant,
        "n_random": n_random,
        "readout": [list(p) for p in letters] if letters is not None else None,
    }
    records = [
        _run.make_record(
            bridge,
            export,
            kind="project_out",
            hook_kind=kind,
            names=names,
            layers=layer_list,
            target=_run.target_name(target),
            tokens=sp,
            direction=direction,
            seed=seed,
            details=details,
        )
        for export, sp in zip(exports, spans, strict=True)
    ]
    _run.preflight(bridge, records, expect)
    randoms = random_directions(n_random, like=direction, seed=seed)
    directions = torch.cat([direction.unsqueeze(0), randoms.to(device=direction.device)])
    baseline: list[float] = []
    after = torch.empty(directions.shape[0], len(exports))
    for i, export in enumerate(exports):
        (base,) = _batched_diffs(bridge, export, [], 1, indices[i], ids[i])
        baseline.append(base)
        values: list[float] = []
        for chunk in _chunks(directions.shape[0], batch_size):
            stack = directions[chunk.start : chunk.stop]
            fwd = [(name, hooks.span_project_out_rows(stack, span=spans[i])) for name in names]
            values += _batched_diffs(bridge, export, fwd, len(chunk), indices[i], ids[i])
        after[:, i] = torch.tensor(values)
    _run.log(run, records)
    ablated = after[0].tolist()

    def effects(values: Sequence[float], base: Sequence[float] | None) -> dict[str, FactorEffect]:
        return factor_effects(
            values,
            rows,
            cluster,
            list(terms),
            levels=levels,
            baseline=base,
            n_boot=n_boot,
            level=level,
            seed=seed,
        )

    before, after_effects = effects(baseline, None), effects(ablated, None)
    change = effects(ablated, baseline)
    random_change: dict[str, list[float]] = {term: [] for term in terms}
    random_ablated = after[1:].tolist()
    for values in random_ablated:
        moved = factor_effects(
            values,
            rows,
            cluster,
            list(terms),
            levels=levels,
            baseline=baseline,
            n_boot=1,
            seed=seed,
        )
        for term in terms:
            random_change[term].append(moved[term].estimate)
    shift, shift_ci, _ = cluster_bootstrap(
        [a - b for a, b in zip(ablated, baseline, strict=True)],
        cluster,
        n_boot=n_boot,
        level=level,
        seed=seed,
    )
    return AblationResult(
        baseline=baseline,
        ablated=ablated,
        groups=cluster,
        shift=shift,
        shift_ci=shift_ci,
        effects_before=before,
        effects_after=after_effects,
        effect_change=change,
        random_ablated=random_ablated,
        random_change=random_change,
        comparison={t: compare_to_random(change[t].estimate, random_change[t]) for t in terms}
        if n_random
        else {},
        layers=layer_list,
        target=_run.target_name(target),
        records=records,
    )
