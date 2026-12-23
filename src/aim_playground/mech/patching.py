"""Activation patching between two cells of a design, addressed by span and layer.

Needs ``[mech]``. Export the two cells with `aim_playground.export.export_minimal_pair`: the two
token sequences then have the same length and the same span positions, so position ``i`` means
the same thing in both. `layer_position_patch` runs the corrupted cell with the clean cell's
activations copied in at the chosen layers and positions, and reports how much of the clean
logit difference returns:

    recovery = (patched - corrupted) / (clean - corrupted)

Patching every position at one layer gives recovery 1 (MECH-008); patching only the differing
span at successive layers traces where the information moves. Each patch is recorded
(`aim_playground.mech.record`).

- `layer_position_patch`: one cell per (layer, named target).
- `patch_sweep`: the layer x token-position recovery matrix (every position, or a chosen list),
  run as batched forward passes (one row per position).
- `path_patch`: the part of a sender span's effect that reaches the readout *through* a
  receiver span at a later layer (path patching between named spans).

On a GPU, boot the bridge in ``torch.bfloat16``; recoveries are computed in float32 from the
readout logits.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import JsonValue

from . import _run, hooks, resolve_target
from .record import InterventionRecord

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge

    from ..export import TokenExport
    from ..rundir import RunDir

__all__ = ["PatchResult", "PathPatchResult", "layer_position_patch", "patch_sweep", "path_patch"]


@dataclass(frozen=True)
class PatchResult:
    """Recovery of the clean logit difference for each (layer, position) cell patched."""

    layers: list[int]
    positions: list[str]
    """Names of the patched targets (``all``, span keys, position names or ``tokens``)."""
    cells: list[tuple[int, str]]
    """``(layer, position)`` of each entry of `recovery`, layer-major."""
    recovery: list[float]
    """``(patched - corrupted) / (clean - corrupted)`` per cell (NaN if clean equals corrupted)."""
    patched: list[float]
    """Logit difference of the patched run per cell."""
    clean: float
    corrupted: float
    records: list[InterventionRecord]

    def grid(self) -> list[list[float]]:
        """`recovery` as rows of layers and columns of positions."""
        width = len(self.positions)
        return [self.recovery[i * width : (i + 1) * width] for i in range(len(self.layers))]


def _check_pair(clean: TokenExport, corrupted: TokenExport) -> None:
    if len(clean.input_ids) != len(corrupted.input_ids) or clean.spans != corrupted.spans:
        raise ValueError(
            f"patching needs token-aligned runs: {clean.episode_id} has "
            f"{len(clean.input_ids)} tokens, {corrupted.episode_id} {len(corrupted.input_ids)}, "
            "or their span positions differ; export them with export_minimal_pair"
        )
    for name in ("tokenizer", "template_sha256"):
        if getattr(clean, name) != getattr(corrupted, name):
            raise ValueError(
                f"patching needs both runs exported the same way; {name} differs "
                f"({getattr(clean, name)!r} vs {getattr(corrupted, name)!r})"
            )


def layer_position_patch(
    bridge: TransformerBridge,
    *,
    clean: TokenExport,
    corrupted: TokenExport,
    layers: Sequence[int],
    positions: Literal["all"] | Sequence[str | tuple[int, int]],
    kind: str = "resid_post",
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: _run.Variant = "bare",
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> PatchResult:
    """Patch `clean` activations into the `corrupted` run, one (layer, position) cell at a time.

    Args:
        bridge: A booted bridge.
        clean: Export of the source cell (`MinimalPair.a`).
        corrupted: Export of the cell that is run and patched (`MinimalPair.b`).
        layers: Layers of the hook, each patched separately.
        positions: ``"all"`` (every token at once) or a list of targets, each patched
            separately: span keys, position names, ``p1``-``p4`` or ``(first, end)``.
        kind: Short hook name, default the residual stream after the block.
        position: Readout position.
        a: Option letter counted positively; default the first.
        b: Option letter subtracted; default the second.
        variant: ``bare`` or ``space`` letter spelling.
        run: Run folder to append the records to.
        expect: Records of an earlier call to reproduce.

    Returns:
        Recovery per cell, layer-major, with one record per cell.

    Raises:
        ValueError: The runs are not token-aligned or were exported differently; an unknown
            target, layer, letter or position; no layers or no positions.
        aim_playground.mech.record.ReplayError: `expect` does not match.

    Warns:
        RuntimeWarning: The clean and corrupted logit differences are equal, so recovery is
            undefined (NaN).
    """
    _check_pair(clean, corrupted)
    targets: list[str | tuple[int, int]] = ["all"] if positions == "all" else list(positions)
    if not targets:
        raise ValueError("positions must name at least one target")
    letters = _run.readout_ids(corrupted, a, b, variant)
    if letters is None:
        raise ValueError(f"{corrupted.episode_id}: patching needs two option letters")
    index = _run.decision_index(corrupted, position)
    names = _run.hook_names(bridge, kind, list(layers))
    spans = [resolve_target(corrupted, target) for target in targets]
    details = {"position": position, "readout": {"a": a, "b": b, "variant": variant}}
    cells = [(layer, _run.target_name(t)) for layer in layers for t in targets]
    records = [
        _run.make_record(
            bridge,
            corrupted,
            kind="patch",
            hook_kind=kind,
            names=[name],
            layers=[layer],
            target=_run.target_name(target),
            tokens=span,
            source=clean,
            source_tokens=span,
            details=details,
        )
        for layer, name in zip(layers, names, strict=True)
        for target, span in zip(targets, spans, strict=True)
    ]
    _run.preflight(bridge, records, expect)

    def diff(logits: torch.Tensor) -> float:
        row = logits[0, index]
        return float(row[letters[0]] - row[letters[1]])

    with torch.no_grad():
        clean_logits, cache = bridge.run_with_cache(
            _run.input_ids(bridge, clean), names_filter=lambda n: n in set(names)
        )
        corrupted_ids = _run.input_ids(bridge, corrupted)
        clean_diff, corrupted_diff = diff(clean_logits), diff(bridge(corrupted_ids))
        patched = [
            diff(
                bridge.run_with_hooks(
                    corrupted_ids, fwd_hooks=[(name, hooks.span_patch(cache[name], span=span))]
                )
            )
            for name in names
            for span in spans
        ]
    denominator = clean_diff - corrupted_diff
    if abs(denominator) < 1e-9:
        warnings.warn(
            f"{clean.episode_id} and {corrupted.episode_id} give the same logit difference "
            f"({clean_diff:.4g}); recovery is undefined",
            RuntimeWarning,
            stacklevel=2,
        )
        recovery = [math.nan] * len(patched)
    else:
        recovery = [(p - corrupted_diff) / denominator for p in patched]
    _run.log(run, records)
    return PatchResult(
        layers=list(layers),
        positions=[_run.target_name(t) for t in targets],
        cells=cells,
        recovery=recovery,
        patched=patched,
        clean=clean_diff,
        corrupted=corrupted_diff,
        records=records,
    )


def _recovery(patched: Sequence[float], clean: float, corrupted: float, what: str) -> list[float]:
    denominator = clean - corrupted
    if abs(denominator) < 1e-9:
        warnings.warn(
            f"{what}: clean and corrupted give the same logit difference ({clean:.4g}); "
            "recovery is undefined",
            RuntimeWarning,
            stacklevel=3,
        )
        return [math.nan] * len(patched)
    return [(p - corrupted) / denominator for p in patched]


def patch_sweep(
    bridge: TransformerBridge,
    clean: TokenExport,
    corrupted: TokenExport,
    layers: Sequence[int],
    positions: Literal["each"] | Sequence[int | str] = "each",
    *,
    kind: str = "resid_post",
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: _run.Variant = "bare",
    batch_size: int = 8,
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> PatchResult:
    """Activation patching per layer x token position: the recovery matrix.

    For each layer and each position, the corrupted run gets the clean activation at that one
    position (all other positions stay corrupted), and the recovery of the clean logit
    difference is read. Positions of one layer run as batched rows.

    Args:
        bridge: A booted bridge.
        clean: Export of the source cell.
        corrupted: Export of the patched cell, token-aligned with `clean`.
        layers: Layers, one row of the matrix each.
        positions: ``"each"`` (every token) or a list of token indices and single-token names
            (position names, ``p1``-``p4``); a multi-token name is patched as one block.
        kind: Short hook name.
        position: Readout position.
        a: Option letter counted positively; default the first.
        b: Option letter subtracted; default the second.
        variant: ``bare`` or ``space`` letter spelling.
        batch_size: Rows per forward pass.
        run: Run folder to append the records (one per cell).
        expect: Records of an earlier call to reproduce.

    Returns:
        A `PatchResult` whose columns are the positions (``"t<i>"`` for a token index).

    Raises:
        ValueError: The runs are not token-aligned; unknown layer, position or letter.

    Warns:
        RuntimeWarning: Clean and corrupted readouts are equal (recovery undefined).
    """
    _check_pair(clean, corrupted)
    n = len(corrupted.input_ids)
    targets: list[int | str] = list(range(n)) if positions == "each" else list(positions)
    if not targets:
        raise ValueError("positions must name at least one position")
    spans: list[tuple[int, int]] = []
    labels: list[str] = []
    for target in targets:
        if isinstance(target, int):
            spans.append(resolve_target(corrupted, (target, target + 1)))
            labels.append(f"t{target}")
        else:
            spans.append(resolve_target(corrupted, target))
            labels.append(target)
    letters = _run.readout_ids(corrupted, a, b, variant)
    if letters is None:
        raise ValueError(f"{corrupted.episode_id}: patching needs two option letters")
    index = _run.decision_index(corrupted, position)
    names = _run.hook_names(bridge, kind, list(layers))
    details: dict[str, JsonValue] = {
        "position": position,
        "readout": {"a": a, "b": b, "variant": variant},
        "sweep": True,
    }
    records = [
        _run.make_record(
            bridge,
            corrupted,
            kind="patch",
            hook_kind=kind,
            names=[name],
            layers=[layer],
            target=label,
            tokens=sp,
            source=clean,
            source_tokens=sp,
            details=details,
        )
        for layer, name in zip(layers, names, strict=True)
        for label, sp in zip(labels, spans, strict=True)
    ]
    _run.preflight(bridge, records, expect)

    def diffs(logits: torch.Tensor) -> list[float]:
        row = logits[:, index].float()
        return [float(x) for x in (row[:, letters[0]] - row[:, letters[1]]).cpu()]

    patched: list[float] = []
    with torch.no_grad():
        clean_logits, cache = bridge.run_with_cache(
            _run.input_ids(bridge, clean), names_filter=lambda x: x in set(names)
        )
        ids = _run.input_ids(bridge, corrupted)
        clean_diff, corrupted_diff = diffs(clean_logits)[0], diffs(bridge(ids))[0]
        for name in names:
            for start in range(0, len(spans), max(1, batch_size)):
                chunk = spans[start : start + max(1, batch_size)]
                hook = hooks.span_patch_rows(cache[name], spans=chunk, source_spans=chunk)
                batch = ids.expand(len(chunk), -1)
                patched += diffs(bridge.run_with_hooks(batch, fwd_hooks=[(name, hook)]))
    recovery = _recovery(
        patched, clean_diff, corrupted_diff, f"{clean.episode_id} vs {corrupted.episode_id}"
    )
    _run.log(run, records)
    return PatchResult(
        layers=list(layers),
        positions=labels,
        cells=[(layer, label) for layer in layers for label in labels],
        recovery=recovery,
        patched=patched,
        clean=clean_diff,
        corrupted=corrupted_diff,
        records=records,
    )


@dataclass(frozen=True)
class PathPatchResult:
    """Recovery through a receiver span of a sender span's patch, per (sender, receiver) layer."""

    sender: str
    receiver: str
    cells: list[tuple[int, int]]
    """``(sender layer, receiver layer)`` of each entry, sender-major."""
    recovery: list[float]
    """Path recovery: the receiver patched with what the sender patch produced there."""
    total: list[float]
    """Total recovery of patching the sender alone at the sender layer (all paths)."""
    patched: list[float]
    clean: float
    corrupted: float
    records: list[InterventionRecord]


def path_patch(
    bridge: TransformerBridge,
    clean: TokenExport,
    corrupted: TokenExport,
    *,
    sender: str | tuple[int, int],
    receiver: str | tuple[int, int],
    sender_layers: Sequence[int],
    receiver_layers: Sequence[int],
    kind: str = "resid_post",
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: _run.Variant = "bare",
    run: RunDir | str | Path | None = None,
    expect: Sequence[InterventionRecord] | None = None,
) -> PathPatchResult:
    """How much of a sender span's effect reaches the readout through a receiver span.

    For each sender layer ``l`` and receiver layer ``m > l``:

    1. Run the corrupted input with the clean activation patched in at `sender` (layer ``l``)
       and record the activation this produces at `receiver` (layer ``m``).
    2. Run the corrupted input again, unpatched except for `receiver` at layer ``m``, which gets
       the activation recorded in step 1.

    The recovery of step 2 is the effect of the sender that flows through the receiver's
    residual stream at layer ``m``; the remainder of `total` (step 1's own recovery) reaches the
    readout by other routes (e.g. attention from the decision position straight to the sender
    at layers after ``m``). With ``receiver="decision"`` and ``m`` the last layer, path and total
    recovery agree (every route ends there).

    Args:
        bridge: A booted bridge.
        clean: Export of the source cell.
        corrupted: Export of the patched cell, token-aligned with `clean`.
        sender: Span the information starts in (e.g. the differing span).
        receiver: Span it is read through (e.g. ``"p3"`` or ``"decision"``).
        sender_layers: Layers of the sender patch.
        receiver_layers: Layers of the receiver; pairs with ``m <= l`` are skipped.
        kind: Short hook name (both ends).
        position: Readout position.
        a: Option letter counted positively; default the first.
        b: Option letter subtracted; default the second.
        variant: ``bare`` or ``space`` letter spelling.
        run: Run folder to append the records (one per pair).
        expect: Records of an earlier call to reproduce.

    Raises:
        ValueError: The runs are not token-aligned; no pair with ``m > l``; an unknown span,
            layer or letter.

    Warns:
        RuntimeWarning: Clean and corrupted readouts are equal (recovery undefined).
    """
    _check_pair(clean, corrupted)
    pairs = [(s, r) for s in sender_layers for r in receiver_layers if r > s]
    if not pairs:
        raise ValueError(
            f"path_patch needs a receiver layer after a sender layer; got senders "
            f"{list(sender_layers)}, receivers {list(receiver_layers)}"
        )
    s_span, r_span = resolve_target(corrupted, sender), resolve_target(corrupted, receiver)
    letters = _run.readout_ids(corrupted, a, b, variant)
    if letters is None:
        raise ValueError(f"{corrupted.episode_id}: patching needs two option letters")
    index = _run.decision_index(corrupted, position)
    layers = sorted({x for pair in pairs for x in pair})
    name_of = dict(zip(layers, _run.hook_names(bridge, kind, layers), strict=True))
    records = [
        _run.make_record(
            bridge,
            corrupted,
            kind="path_patch",
            hook_kind=kind,
            names=[name_of[s], name_of[r]],
            layers=[s, r],
            target=_run.target_name(receiver),
            tokens=r_span,
            source=clean,
            source_tokens=s_span,
            details={
                "sender": _run.target_name(sender),
                "sender_tokens": list(s_span),
                "position": position,
                "readout": {"a": a, "b": b, "variant": variant},
            },
        )
        for s, r in pairs
    ]
    _run.preflight(bridge, records, expect)

    def diff(logits: torch.Tensor) -> float:
        row = logits[0, index].float()
        return float(row[letters[0]] - row[letters[1]])

    patched: list[float] = []
    totals: list[float] = []
    with torch.no_grad():
        clean_logits, cache = bridge.run_with_cache(
            _run.input_ids(bridge, clean), names_filter=lambda x: x in set(name_of.values())
        )
        ids = _run.input_ids(bridge, corrupted)
        clean_diff, corrupted_diff = diff(clean_logits), diff(bridge(ids))
        for s, r in pairs:
            seen: dict[str, torch.Tensor] = {}

            def keep(
                activation: torch.Tensor, hook: object, seen: dict[str, torch.Tensor] = seen
            ) -> torch.Tensor:
                seen["r"] = activation.detach().clone()
                return activation

            sender_hook = hooks.span_patch(cache[name_of[s]], span=s_span)
            step1 = bridge.run_with_hooks(
                ids, fwd_hooks=[(name_of[s], sender_hook), (name_of[r], keep)]
            )
            totals.append(diff(step1))
            receiver_hook = hooks.span_patch(seen["r"], span=r_span)
            patched.append(
                diff(bridge.run_with_hooks(ids, fwd_hooks=[(name_of[r], receiver_hook)]))
            )
    what = f"{clean.episode_id} vs {corrupted.episode_id}"
    both = _recovery([*patched, *totals], clean_diff, corrupted_diff, what)
    _run.log(run, records)
    return PathPatchResult(
        sender=_run.target_name(sender),
        receiver=_run.target_name(receiver),
        cells=pairs,
        recovery=both[: len(pairs)],
        total=both[len(pairs) :],
        patched=patched,
        clean=clean_diff,
        corrupted=corrupted_diff,
        records=records,
    )
