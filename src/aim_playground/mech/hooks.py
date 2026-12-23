"""Hook functions limited to a token span, for `TransformerBridge.run_with_hooks`.

Spans come from `TokenExport.spans` (``[first, end)``). Each factory returns a TransformerLens
forward hook ``(activation, hook) -> activation`` that edits positions ``first..end-1`` only,
in every batch row, and leaves every other position untouched (MECH-003). Needs ``[mech]``.

The hooks are the low-level layer; `aim_playground.mech.steering` and `patching` address them
by span name and record every use (`aim_playground.mech.record`).

Adding and ablating use the steering-vectors operators (`aim_playground._vendor.steering_ops`,
MIT): the hook adds the operator's delta on the span. Capping follows the activation-capping
formula of the assistant-axis work (Lu et al., 2026, arXiv:2601.10387; idea only, no code
taken: its repository has no licence). The ``*_rows`` variants give each batch row its own
vector, so a whole dose-response or a set of random controls runs as one batched forward pass.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .._vendor.steering_ops import ablation_operator, addition_operator

__all__ = [
    "HookFn",
    "span_add",
    "span_add_rows",
    "span_cap",
    "span_patch",
    "span_patch_rows",
    "span_project_out",
    "span_project_out_rows",
]

_ADD = addition_operator()
_ABLATE = ablation_operator()

HookFn = Callable[[torch.Tensor, Any], torch.Tensor]
"""A TransformerLens forward hook: ``(activation, hook) -> activation``."""


def _check_span(span: tuple[int, int]) -> tuple[int, int]:
    first, end = span
    if not 0 <= first < end:
        raise ValueError(f"span must satisfy 0 <= first < end, got {span}")
    return first, end


def span_add(v: torch.Tensor, *, alpha: float, span: tuple[int, int]) -> HookFn:
    """Add ``alpha * v`` to the activation at every position of `span` (steering).

    Args:
        v: Direction, shape ``(d,)`` matching the activation's last dimension.
        alpha: Scale (0 leaves the activation unchanged).
        span: ``(first, end)`` token positions, end exclusive.

    Raises:
        ValueError: `span` is empty or negative; at call time, `v` does not match the
            activation's width or the span runs past the sequence.
    """
    first, end = _check_span(span)

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        if activation.shape[-1] != v.shape[-1] or end > activation.shape[1]:
            raise ValueError(
                f"span_add: activation {tuple(activation.shape)} does not fit direction "
                f"{tuple(v.shape)} and span {span}"
            )
        vector = (alpha * v).to(device=activation.device, dtype=activation.dtype)
        activation[:, first:end] += _ADD(activation[:, first:end], vector)
        return activation

    return hook


def _rows(vectors: torch.Tensor, name: str) -> torch.Tensor:
    if vectors.dim() != 2:
        raise ValueError(f"{name}: vectors must be [rows, d], got shape {tuple(vectors.shape)}")
    return vectors


def _fit_rows(activation: torch.Tensor, vectors: torch.Tensor, end: int, name: str) -> None:
    if (
        activation.shape[0] != vectors.shape[0]
        or activation.shape[-1] != vectors.shape[-1]
        or end > activation.shape[1]
    ):
        raise ValueError(
            f"{name}: activation {tuple(activation.shape)} does not fit {vectors.shape[0]} row "
            f"vectors of width {vectors.shape[-1]} and span end {end}"
        )


def span_add_rows(vectors: torch.Tensor, *, span: tuple[int, int]) -> HookFn:
    """Add ``vectors[r]`` at every position of `span` in batch row ``r`` (batched steering).

    Run a batch of identical inputs, one row per (direction, alpha), with ``vectors[r] =
    alpha_r * v_r``; row ``r`` then equals `span_add` ``(v_r, alpha=alpha_r)`` on that input.

    Args:
        vectors: ``[rows, d]``, one vector per batch row.
        span: ``(first, end)`` token positions, end exclusive.

    Raises:
        ValueError: `span` is empty or negative or `vectors` is not 2-D; at call time, the
            batch size or width differs from `vectors`, or the span runs past the sequence.
    """
    first, end = _check_span(span)
    stack = _rows(vectors, "span_add_rows")

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        _fit_rows(activation, stack, end, "span_add_rows")
        rows = stack.to(device=activation.device, dtype=activation.dtype).unsqueeze(1)
        activation[:, first:end] += _ADD(activation[:, first:end], rows)
        return activation

    return hook


def _unit(v: torch.Tensor, name: str) -> torch.Tensor:
    if v.dim() != 1:
        raise ValueError(f"{name}: direction must be one-dimensional, got shape {tuple(v.shape)}")
    norm = v.norm()
    if not bool(norm > 0):
        raise ValueError(f"{name}: direction has zero norm")
    return v / norm


def _fit(
    activation: torch.Tensor, v: torch.Tensor, end: int, name: str, span: tuple[int, int]
) -> None:
    if activation.shape[-1] != v.shape[-1] or end > activation.shape[1]:
        raise ValueError(
            f"{name}: activation {tuple(activation.shape)} does not fit direction "
            f"{tuple(v.shape)} and span {span}"
        )


def span_project_out(v: torch.Tensor, *, span: tuple[int, int]) -> HookFn:
    """Remove the component along `v` at every position of `span` (directional ablation).

    After the hook, ``activation[:, first:end] @ v`` is zero (up to rounding). `v` need not be
    unit length; it is normalised.

    Args:
        v: Direction, shape ``(d,)``.
        span: ``(first, end)`` token positions, end exclusive.

    Raises:
        ValueError: `span` is empty or negative, `v` is not one-dimensional or is zero; at call
            time, `v` does not match the activation's width or the span runs past the sequence.
    """
    first, end = _check_span(span)
    unit = _unit(v, "span_project_out")

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        _fit(activation, unit, end, "span_project_out", span)
        u = unit.to(device=activation.device, dtype=activation.dtype)
        activation[:, first:end] += _ABLATE(activation[:, first:end], u)
        return activation

    return hook


def span_project_out_rows(directions: torch.Tensor, *, span: tuple[int, int]) -> HookFn:
    """Remove the component along ``directions[r]`` on `span` in batch row ``r`` (batched).

    Args:
        directions: ``[rows, d]``, non-zero; each row is normalised.
        span: ``(first, end)`` token positions, end exclusive.

    Raises:
        ValueError: As for `span_add_rows`, or a zero direction.
    """
    first, end = _check_span(span)
    stack = _rows(directions, "span_project_out_rows")
    norms = stack.norm(dim=-1, keepdim=True)
    if not bool((norms > 0).all()):
        raise ValueError("span_project_out_rows: a direction has zero norm")
    units = stack / norms

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        _fit_rows(activation, units, end, "span_project_out_rows")
        rows = units.to(device=activation.device, dtype=activation.dtype).unsqueeze(1)
        activation[:, first:end] += _ABLATE(activation[:, first:end], rows)
        return activation

    return hook


def span_cap(v: torch.Tensor, *, tau: float, span: tuple[int, int]) -> HookFn:
    """Cap the projection on `v` at `tau` at every position of `span` (activation capping).

    Where ``activation @ v_hat`` exceeds `tau`, the excess is subtracted along ``v_hat``:
    ``a - max(a . v_hat - tau, 0) v_hat``; at or below `tau` the activation is unchanged. Use a
    negative direction to cap from below. (Pattern: activation capping along the assistant
    axis, Lu et al. 2026; formula only.)

    Args:
        v: Direction, shape ``(d,)`` (normalised).
        tau: Largest projection allowed.
        span: ``(first, end)`` token positions, end exclusive.

    Raises:
        ValueError: As for `span_project_out`.
    """
    first, end = _check_span(span)
    unit = _unit(v, "span_cap")

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        _fit(activation, unit, end, "span_cap", span)
        u = unit.to(device=activation.device, dtype=activation.dtype)
        segment = activation[:, first:end]
        excess = torch.clamp(segment @ u - tau, min=0.0)
        activation[:, first:end] = segment - excess.unsqueeze(-1) * u
        return activation

    return hook


def span_patch(
    source: torch.Tensor,
    *,
    span: tuple[int, int],
    source_span: tuple[int, int] | None = None,
) -> HookFn:
    """Overwrite positions `span` with `source` at positions `source_span` (patching, K/V).

    Args:
        source: Activation of the same hook from another run (batch first, e.g. a cache entry
            of shape ``(1, seq, ...)``).
        span: ``(first, end)`` positions to overwrite in the running activation.
        source_span: Positions to read from `source`; default `span`. Must have the same
            length as `span`.

    Raises:
        ValueError: A span is empty or negative, or the two spans differ in length; at call
            time, the shapes outside the position axis differ or a span runs past a sequence.
    """
    first, end = _check_span(span)
    s_first, s_end = _check_span(source_span if source_span is not None else span)
    if s_end - s_first != end - first:
        raise ValueError(f"span_patch: span {span} and source span {source_span} differ in length")

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        if (
            end > activation.shape[1]
            or s_end > source.shape[1]
            or activation.shape[2:] != source.shape[2:]
        ):
            raise ValueError(
                f"span_patch: activation {tuple(activation.shape)} at {span} does not fit "
                f"source {tuple(source.shape)} at {(s_first, s_end)}"
            )
        activation[:, first:end] = source[:, s_first:s_end].to(
            device=activation.device, dtype=activation.dtype
        )
        return activation

    return hook


def span_patch_rows(
    source: torch.Tensor, *, spans: list[tuple[int, int]], source_spans: list[tuple[int, int]]
) -> HookFn:
    """Row ``r`` gets ``source[0, source_spans[r]]`` written over its positions ``spans[r]``.

    Batched patching: run ``len(spans)`` copies of the corrupted input, each patched at its own
    positions from one clean activation (shape ``(1, seq, ...)``).

    Raises:
        ValueError: The lists differ in length or are empty; a span is empty, negative or of a
            different length than its source span; at call time, the batch size differs or a
            span runs past a sequence.
    """
    if not spans or len(spans) != len(source_spans):
        raise ValueError(f"span_patch_rows: {len(spans)} spans for {len(source_spans)} sources")
    pairs = [(_check_span(a), _check_span(b)) for a, b in zip(spans, source_spans, strict=True)]
    for (first, end), (s_first, s_end) in pairs:
        if end - first != s_end - s_first:
            raise ValueError(f"span_patch_rows: {(first, end)} and {(s_first, s_end)} differ")

    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        if activation.shape[0] != len(pairs) or activation.shape[2:] != source.shape[2:]:
            raise ValueError(
                f"span_patch_rows: activation {tuple(activation.shape)} does not fit "
                f"{len(pairs)} rows of source {tuple(source.shape)}"
            )
        patch = source.to(device=activation.device, dtype=activation.dtype)
        for row, ((first, end), (s_first, s_end)) in enumerate(pairs):
            if end > activation.shape[1] or s_end > source.shape[1]:
                raise ValueError(f"span_patch_rows: span {(first, end)} runs past the sequence")
            activation[row, first:end] = patch[0, s_first:s_end]
        return activation

    return hook
