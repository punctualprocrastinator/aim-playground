"""Record activations of a scenario set at design positions and layers ([mech]).

`record_activations` runs every export of a scenario set through a booted bridge, reads the
hook activations at the named positions (``p1``-``p4``, span keys, position names, each
optionally ``@first``/``@mean``; see `aim_playground.mech.record.parse_position`) at each
layer, and writes them with one metadata row per sample to an activation dataset
(`aim_playground.mech.record.write_activation_set`), which `load_activations` reads back with
numpy alone. The dataset's ``dataset.json`` holds the sha256 of every array, the model, the
dtype, the hook names and the package versions and git state of the recording.

GPU: boot with ``dtype=torch.bfloat16, device="cuda"``; activations are cast to float32 on the
CPU before they are stored, so a dataset recorded on a GPU in bf16 reads like one recorded on a
CPU. Samples run one at a time (no padding, so positions are exact).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from pydantic import JsonValue

from ..provenance import git_state, harness_source
from . import _run, tl
from .record import ActivationSet, parse_position, sample_rows, write_activation_set

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge

    from ..export import TokenExport
    from ..rundir import RunDir
    from ..spec import EpisodeSpec

__all__ = ["DESIGN_POSITIONS", "record_activations"]

DESIGN_POSITIONS = ("p1", "p2", "p3", "p4")
"""The default positions: label, stakes, end of the recipient message, decision."""


def _reduce(segment: torch.Tensor, how: str) -> torch.Tensor:
    if how == "mean":
        return segment.float().mean(dim=0)
    return segment[0 if how == "first" else -1].float()


def record_activations(
    bridge: TransformerBridge,
    exports: Sequence[TokenExport],
    *,
    out: RunDir | str | Path,
    layers: Sequence[int] | None = None,
    positions: Sequence[str] = DESIGN_POSITIONS,
    kind: str = "resid_post",
    specs: Sequence[EpisodeSpec] | None = None,
    meta: Sequence[Mapping[str, JsonValue]] | None = None,
    provenance: Mapping[str, JsonValue] | None = None,
) -> ActivationSet:
    """Run a scenario set through `bridge` and store activations at `positions` x `layers`.

    Args:
        bridge: A booted bridge (`aim_playground.mech.tl.boot`; bf16 on a GPU is fine).
        exports: Token exports of the scenario set (e.g. ``[export_tokens(s, tok) for s in
            specs]``), all from the same tokenizer and template.
        out: A new or empty folder, or a `RunDir` (stored under ``raw/activation_set``).
        layers: Layers to read; default every layer.
        positions: Position keys (`parse_position`); default ``p1``-``p4``.
        kind: Short hook name (a key of `aim_playground.mech.HOOK_NAMES`).
        specs: The exports' specs, same order (adds the spec hash; see `sample_rows`).
        meta: Per-export metadata, same order (``epoch``, ``template_id``, anything else).
        provenance: Extra provenance to store (e.g. the experiment config); package versions,
            the harness git state, the device and the dtype are always stored.

    Returns:
        The dataset as written (`aim_playground.mech.record.ActivationSet`).

    Raises:
        ValueError: No exports; exports from different tokenizers or templates; an unknown
            layer, hook kind or position; mismatched `specs` or `meta`.
        aim_playground.mech.record.ActivationDataError: `out` is not empty.
    """
    if not exports:
        raise ValueError("record_activations needs at least one export")
    kinds = {(e.tokenizer, e.template_sha256) for e in exports}
    if len(kinds) != 1:
        raise ValueError(
            f"exports come from {len(kinds)} tokenizer/template combinations "
            f"{sorted(kinds, key=str)}; "
            "record one dataset per tokenizer and template"
        )
    layer_list = list(range(tl.n_layers(bridge))) if layers is None else list(layers)
    names = _run.hook_names(bridge, kind, layer_list)
    model = _run.model_name(bridge)
    first_param = next(bridge.parameters())
    dtype, device = str(first_param.dtype), str(first_param.device)
    rows = sample_rows(exports, positions, model=model, dtype=dtype, specs=specs, meta=meta)
    wanted = set(names)
    buffers: dict[tuple[int, str], list[np.ndarray]] = {
        (layer, key): [] for layer in layer_list for key in positions
    }
    for export, row in zip(exports, rows, strict=True):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(
                _run.input_ids(bridge, export), names_filter=lambda n: n in wanted
            )
        for layer, name in zip(layer_list, names, strict=True):
            activation = cache[name][0]
            for key in positions:
                first, end = row.tokens[key]
                vector = _reduce(activation[first:end], parse_position(key)[1])
                buffers[layer, key].append(vector.cpu().numpy())
        del cache
    harness = harness_source()
    state = git_state(harness) if harness is not None else None
    record: dict[str, JsonValue] = {
        "versions": dict(_run.versions()),
        "harness_git": state.model_dump(mode="json") if state is not None else None,
        "tokenizer": exports[0].tokenizer,
        "template_sha256": exports[0].template_sha256,
        **dict(provenance or {}),
    }
    return write_activation_set(
        out,
        {key: np.stack(vectors) for key, vectors in buffers.items()},
        rows,
        model=model,
        dtype=dtype,
        hook_kind=kind,
        device=device,
        hook_names=dict(zip(layer_list, names, strict=True)),
        provenance=record,
    )
