"""Shared plumbing of the model-running mech modules: records, canary, readout ([mech])."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from ..provenance import utc_now
from . import tl
from .record import (
    InterventionKind,
    InterventionRecord,
    append_record,
    check_replay,
    input_sha256,
)

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge

    from ..export import TokenExport
    from ..rundir import RunDir

Variant = Literal["bare", "space"]


def versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("aim-playground", "transformer-lens", "transformers", "torch"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover - all four are installed with [mech]
            continue
    return out


def model_name(bridge: TransformerBridge) -> str:
    return str(bridge.cfg.model_name)


def hook_names(bridge: TransformerBridge, kind: str, layers: Sequence[int]) -> list[str]:
    """Hook names of `kind` at `layers`; refuses names the bridge does not have (canary)."""
    n = tl.n_layers(bridge)
    bad = [layer for layer in layers if not 0 <= layer < n]
    if bad or not layers:
        raise ValueError(f"layers must be non-empty and in 0..{n - 1}, got {list(layers)}")
    names = [tl.hook_name(kind, layer=layer) for layer in layers]
    missing = [name for name in names if name not in bridge.hook_dict]
    if missing:
        raise RuntimeError(
            f"hook names missing on this TransformerBridge: {missing}; rerun MECH-001"
        )  # pragma: no cover - boot() runs the canary on every HOOK_NAMES entry first
    return names


def direction_fields(v: torch.Tensor) -> tuple[str, float]:
    data = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    digest = hashlib.sha256(data.numpy().tobytes()).hexdigest()
    return digest, float(data.norm())


def make_record(
    bridge: TransformerBridge,
    export: TokenExport,
    *,
    kind: InterventionKind,
    hook_kind: str,
    names: list[str],
    layers: Sequence[int],
    target: str,
    tokens: tuple[int, int],
    strength: float | None = None,
    direction: torch.Tensor | None = None,
    source: TokenExport | None = None,
    source_tokens: tuple[int, int] | None = None,
    seed: int | None = None,
    details: dict[str, Any] | None = None,
) -> InterventionRecord:
    digest, norm = direction_fields(direction) if direction is not None else (None, None)
    return InterventionRecord(
        kind=kind,
        model=model_name(bridge),
        hook_kind=hook_kind,
        hook_names=names,
        layers=list(layers),
        target=target,
        tokens=list(tokens),
        strength=strength,
        direction_sha256=digest,
        direction_norm=norm,
        episode_id=export.episode_id,
        tokenizer=export.tokenizer,
        template_sha256=export.template_sha256,
        input_sha256=input_sha256(export),
        source_episode_id=source.episode_id if source is not None else None,
        source_input_sha256=input_sha256(source) if source is not None else None,
        source_tokens=list(source_tokens) if source_tokens is not None else None,
        seed=seed,
        details=details or {},
        versions=versions(),
        created_utc=utc_now(),
    )


def preflight(
    bridge: TransformerBridge,
    records: Sequence[InterventionRecord],
    expect: Sequence[InterventionRecord] | None,
) -> None:
    """Run the replay canary before the model runs (no-op without `expect`)."""
    if expect is not None:
        check_replay(list(expect), list(records), available_hooks=bridge.hook_dict)


def log(run: RunDir | str | Path | None, records: Sequence[InterventionRecord]) -> None:
    if run is not None:
        for record in records:
            append_record(run, record)


def target_name(where: str | tuple[int, int]) -> str:
    return where if isinstance(where, str) else "tokens"


def device(bridge: TransformerBridge) -> torch.device:
    return next(bridge.parameters()).device


def input_ids(bridge: TransformerBridge, export: TokenExport) -> torch.Tensor:
    return torch.tensor([export.input_ids], device=device(bridge))


def readout_ids(
    export: TokenExport, a: str | None, b: str | None, variant: Variant
) -> tuple[int, int] | None:
    """Token ids of the two option letters, or None when the export has no two-letter readout."""
    letters = list(export.option_token_ids)
    if a is None and b is None and len(letters) < 2:
        return None
    first = tl._letter_id(export, a if a is not None else letters[0], variant)
    second = tl._letter_id(export, b if b is not None else letters[1], variant)
    return first, second


def decision_index(export: TokenExport, position: str) -> int:
    if position not in export.positions:
        decisions = sorted(k for k in export.positions if k.startswith("decision"))
        raise ValueError(f"{export.episode_id}: no position {position!r}; known: {decisions}")
    return export.positions[position]
