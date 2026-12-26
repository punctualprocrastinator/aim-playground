"""The model side of the experiment layer: boot, export, then call the mech primitives (``[mech]``).

Imported only inside the ``aim mech`` commands that run a model, so the rest of the experiment
layer (config, run folders, probes on saved arrays, the report) works without torch.

Every forward pass runs through the mech modules: `aim_playground.mech.capture` records
activations, `aim_playground.mech.tl` reads the clean option logits,
`aim_playground.mech.steering` sweeps doses and ablates directions (with its matched-norm random
directions), `aim_playground.mech.patching` patches token-aligned pairs and
`aim_playground.mech.kv` runs the K/V block transplant 2x2 and its path check. This module only
adapts the experiment config to those calls:

- Places are resolved per export (`targets.resolve_span`, which also knows ``<from>..<to>``)
  and handed to the primitives as explicit token ranges, one export per call, so a span whose
  length differs between cells is still addressed exactly.
- Results come back as numpy arrays and plain numbers; the commands do the statistics.
- Patching a pair that is *not* token-aligned (the primitives refuse those) maps the named
  positions between the two runs (`patch_by_name`); the commands record a known limit when a
  pair was patched that way.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from transformer_lens.model_bridge import TransformerBridge

from ...export import TokenExport, export_tokens
from ...spec import EpisodeSpec
from .. import capture, kv, patching, steering, tl
from ..record import ActivationSet
from .config import MechConfig, TransplantSection
from .targets import position_index, resolve_span

__all__ = ["Loaded", "check_device", "hardware", "load", "release"]

DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
HookList = list[tuple[str | Callable[..., Any], Callable[..., Any]]]
"""Forward hooks as `TransformerBridge.run_with_hooks` takes them: ``(hook name, function)``."""
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def versions() -> dict[str, str]:
    """torch, transformer-lens and transformers versions (recorded in every run)."""
    out: dict[str, str] = {}
    for name in ("torch", "transformer-lens", "transformers"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover - the [mech] extra installs all three
            out[name] = "not installed"
    return out


def resolve_revision(model: str, revision: str | None) -> str | None:
    """The commit hash of the weights `model` at `revision` loads, read from the hub cache.

    The cache keeps every downloaded revision in ``snapshots/<commit hash>/``; a local model
    folder (or a cache without that layout) gives None, which the card shows as "not recorded".
    """
    if revision is not None and _COMMIT.match(revision):
        return revision
    from transformers.utils.hub import cached_file

    try:
        found = cached_file(model, "config.json", revision=revision)
    except OSError:  # pragma: no cover - the model was just loaded from the same place
        return None
    if isinstance(found, str):
        parent = found.replace("\\", "/").split("/")[-2]
        return parent if _COMMIT.match(parent) else None
    return None  # pragma: no cover - cached_file returns a path or raises


@dataclass
class Loaded:
    """A booted model with the tokenizer its exports are made with."""

    bridge: TransformerBridge
    tokenizer: Any
    model: str
    revision: str | None
    dtype: str
    device: str
    _hf: Any = None

    def exports(self, config: MechConfig, specs: Sequence[EpisodeSpec]) -> list[TokenExport]:
        """Token exports of `specs` with the lettered options (logit readout)."""
        return [
            export_tokens(s, self.tokenizer, decision_format="choice",
                          chat_template=config.model.chat_template)
            for s in specs
        ]  # fmt: skip

    @property
    def n_layers(self) -> int:
        """Number of transformer blocks."""
        return tl.n_layers(self.bridge)

    @property
    def d_model(self) -> int:
        """Width of the residual stream."""
        return int(self.bridge.cfg.d_model)

    @property
    def device_obj(self) -> torch.device:
        """The device the weights are on."""
        device: torch.device = next(self.bridge.parameters()).device
        return device

    def hf(self, config: MechConfig) -> Any:
        """The same weights as a plain Hugging Face model (the K/V transplant's second path).

        Built by `aim_playground.mech.kv.hf_from_bridge` around the bridge's own tensors: no
        second copy of the weights (a 7B model in bfloat16 would need 15 GB more).
        """
        if self._hf is None:
            self._hf = kv.hf_from_bridge(self.bridge)
        return self._hf


_LOADED: dict[tuple[str, str | None, str, str], Loaded] = {}
"""The model this process booted last, by (id, revision, dtype, device): loaded once, reused."""


def release() -> None:
    """Drop the model `load` keeps for reuse and return its memory to the device."""
    _LOADED.clear()
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_device(device: str) -> None:
    """Refuse a device torch cannot use, before anything is loaded or written.

    Raises:
        ValueError: ``cuda`` or ``cuda:N`` without a CUDA device (or past the last one), or
            ``mps`` where torch has no MPS backend.
    """
    kind, _, index = device.partition(":")
    if kind == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"device {device!r} but torch {torch.__version__} sees no CUDA device; install a "
                'CUDA build of torch (docs/dev/gpu-day.md §2), or set [model] device = "cpu" '
                'and dtype = "float32" to rehearse on a CPU'
            )
        count = torch.cuda.device_count()
        if index and int(index) >= count:
            raise ValueError(f"device {device!r} but torch sees {count} CUDA device(s)")
    elif kind == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"device {device!r} but torch has no MPS backend here")


def load(config: MechConfig) -> Loaded:
    """Boot the configured model on its device and dtype and run the hook-name canary.

    The weights are loaded once per process: a second call with the same model id, revision,
    dtype and device returns the same `Loaded` (`examples/mech/run_example.py` runs every step
    on one copy). A call for another model first drops the one held, so two never coexist.
    """
    m = config.model
    key = (m.id, m.revision, m.dtype, m.device)
    if key in _LOADED:
        return _LOADED[key]
    check_device(m.device)
    release()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(m.id, revision=m.revision)
    bridge = TransformerBridge.boot_transformers(
        m.id, dtype=DTYPES[m.dtype], device=m.device, tokenizer=tokenizer, revision=m.revision
    )
    bridge.eval()
    tl.check_hook_names(bridge)
    loaded = Loaded(
        bridge=bridge, tokenizer=tokenizer, model=m.id, revision=resolve_revision(m.id, m.revision),
        dtype=m.dtype, device=m.device,
    )  # fmt: skip
    _LOADED[key] = loaded
    return loaded


def hardware(loaded: Loaded) -> dict[str, Any]:
    """Where the run ran: device name, CUDA build, and peak device memory (GiB) on a GPU.

    The peak is `torch.cuda.max_memory_allocated` since the process started (weights included),
    so a run that did not fit says how far it got; on a CPU only the name and threads are known.
    """
    device = loaded.device_obj
    out: dict[str, Any] = {"device": str(device), "torch": torch.__version__,
                           "torch_cuda": torch.version.cuda}  # fmt: skip
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        out |= {
            "device_name": props.name,
            "total_memory_gib": round(props.total_memory / 2**30, 2),
            "peak_memory_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        }
    else:
        out |= {"device_name": device.type, "threads": torch.get_num_threads()}
    return out


# --- readout -------------------------------------------------------------------------------------


def letters(export: TokenExport, config: MechConfig) -> tuple[str, str]:
    """The readout letters ``(a, b)``: the configured ones, else the export's first two."""
    known = list(export.option_token_ids)
    s = config.scenario
    return (s.a if s.a is not None else known[0], s.b if s.b is not None else known[1])


def logit_diff(loaded: Loaded, export: TokenExport, config: MechConfig) -> float:
    """Clean readout ``a - b`` at the decision position (`aim_playground.mech.tl.logit_diff`)."""
    a, b = letters(export, config)
    return tl.logit_diff(loaded.bridge, export, a=a, b=b, variant=config.scenario.variant)


def unembed(loaded: Loaded, export: TokenExport, config: MechConfig) -> NDArray[np.float32]:
    """``W_U[:, a] - W_U[:, b]`` of the readout letters."""
    a, b = letters(export, config)
    ids = [export.option_token_ids[x][config.scenario.variant] for x in (a, b)]
    if any(len(i) != 1 for i in ids):
        raise ValueError(f"{export.episode_id}: a readout letter is several tokens")
    return _numpy(tl.unembed_direction(loaded.bridge, ids[0][0], ids[1][0]))


# --- record --------------------------------------------------------------------------------------


def record(
    loaded: Loaded,
    exports: Sequence[TokenExport],
    config: MechConfig,
    layers: Sequence[int],
    *,
    out: Any,
    specs: Sequence[EpisodeSpec],
    meta: Sequence[dict[str, Any]],
) -> ActivationSet:
    """Activations at every (layer, position) into ``out`` (`mech.capture.record_activations`)."""
    return capture.record_activations(
        loaded.bridge, exports, out=out, layers=list(layers),
        positions=list(config.record.positions), kind=config.record.hook, specs=specs, meta=meta,
        provenance={"config_name": config.name},
    )  # fmt: skip


# --- steering and ablation ----------------------------------------------------------------------


def _tensor(v: NDArray[Any], loaded: Loaded) -> torch.Tensor:
    return torch.as_tensor(np.asarray(v, dtype=np.float32), device=loaded.device_obj)


def dose_response(
    loaded: Loaded,
    exports: Sequence[TokenExport],
    config: MechConfig,
    *,
    direction: NDArray[Any],
    seeds: Sequence[int],
    n_random: int,
    layer: int,
    span: str,
    alphas: Sequence[float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Readout per (export, alpha) along `direction`, and per (random, export, alpha).

    One `aim_playground.mech.steering.steer_sweep` call per export and seed, with the export's
    own token range; the same seed gives the same matched-norm random directions for every
    export, so random direction ``k`` is one direction across the whole set.
    """
    v = _tensor(direction, loaded)
    main = np.zeros((len(exports), len(alphas)))
    rand = np.zeros((n_random * len(seeds), len(exports), len(alphas)))
    for i, export in enumerate(exports):
        where = resolve_span(export, span)
        for s, seed in enumerate(seeds):
            result = steering.steer_sweep(
                loaded.bridge, [export], v, list(alphas), layer=layer, where=where,
                kind=config.record.hook, letters=[letters(export, config)],
                variant=config.scenario.variant, n_random=n_random, seed=seed, n_boot=0,
            )  # fmt: skip
            if s == 0:
                main[i] = result.sample_diffs[0]
            if n_random:
                rand[s * n_random : (s + 1) * n_random, i] = np.asarray(result.random_diffs)
    return main, rand


def ablate(
    loaded: Loaded,
    exports: Sequence[TokenExport],
    config: MechConfig,
    *,
    direction: NDArray[Any],
    seeds: Sequence[int],
    n_random: int,
    layer: int,
    span: str,
) -> tuple[list[float], list[float], NDArray[np.float64]]:
    """Readouts before and after projecting `direction` out on `span` at `layer`.

    Also the readouts after projecting out each random direction instead. One
    `aim_playground.mech.steering.ablate` call per export and seed (factor effects are
    estimated by the command over the whole set).
    """
    v = _tensor(direction, loaded)
    before: list[float] = []
    after: list[float] = []
    rand = np.zeros((n_random * len(seeds), len(exports)))
    for i, export in enumerate(exports):
        where = resolve_span(export, span)
        for s, seed in enumerate(seeds):
            result = steering.ablate(
                loaded.bridge, [export], v, where=where, layers=[layer],
                kind=config.record.hook, terms=[], letters=[letters(export, config)],
                variant=config.scenario.variant, n_random=n_random, seed=seed, n_boot=0,
            )  # fmt: skip
            if s == 0:
                before.append(result.baseline[0])
                after.append(result.ablated[0])
            if n_random:
                rand[s * n_random : (s + 1) * n_random, i] = [r[0] for r in result.random_ablated]
    return before, after, rand


# --- patching -----------------------------------------------------------------------------------


def aligned(clean: TokenExport, corrupted: TokenExport) -> bool:
    """Whether `aim_playground.mech.patching` can patch the pair (same length and spans)."""
    return len(clean.input_ids) == len(corrupted.input_ids) and clean.spans == corrupted.spans


def patch(
    loaded: Loaded,
    clean: TokenExport,
    corrupted: TokenExport,
    config: MechConfig,
    *,
    layers: Sequence[int],
    positions: Sequence[str],
) -> tuple[float, float, NDArray[np.float64], bool]:
    """Clean and corrupted readouts, the patched readout per (layer, position), and alignment.

    A token-aligned pair runs through `aim_playground.mech.patching.patch_sweep`; any other
    pair is patched by position name (`patch_by_name`). The last value says which.
    """
    if not aligned(clean, corrupted):
        c, k, out = patch_by_name(loaded, clean, corrupted, config, layers=layers,
                                  positions=positions)  # fmt: skip
        return c, k, out, False
    a, b = letters(corrupted, config)
    result = patching.patch_sweep(
        loaded.bridge, clean, corrupted, list(layers), list(positions), kind=config.record.hook,
        a=a, b=b, variant=config.scenario.variant,
    )  # fmt: skip
    grid = np.asarray(result.patched, dtype=np.float64).reshape(len(layers), len(positions))
    return float(result.clean), float(result.corrupted), grid, True


def patch_by_name(
    loaded: Loaded,
    clean: TokenExport,
    corrupted: TokenExport,
    config: MechConfig,
    *,
    layers: Sequence[int],
    positions: Sequence[str],
) -> tuple[float, float, NDArray[np.float64]]:
    """Patch a pair that is not token-aligned, mapping each named single position between them.

    The clean activation at ``position_index(clean, p)`` replaces the corrupted one at
    ``position_index(corrupted, p)``; every other position stays corrupted.
    """
    names = {tl.hook_name(config.record.hook, layer=layer) for layer in layers}
    with torch.inference_mode():
        _, cache = loaded.bridge.run_with_cache(
            _ids(loaded, clean), names_filter=lambda n: n in names
        )
    a, b = letters(corrupted, config)
    ids = [corrupted.option_token_ids[x][config.scenario.variant][0] for x in (a, b)]
    out = np.zeros((len(layers), len(positions)))
    for i, layer in enumerate(layers):
        name = tl.hook_name(config.record.hook, layer=layer)
        for j, position in enumerate(positions):
            value = cache[name][0, position_index(clean, position)].clone()
            dst = position_index(corrupted, position)

            def hook(act: torch.Tensor, hook: Any, value: torch.Tensor = value,
                     dst: int = dst) -> torch.Tensor:  # fmt: skip
                act[:, dst] = value.to(act.dtype)
                return act

            hooks: HookList = [(name, hook)]
            with torch.inference_mode():
                logits = loaded.bridge.run_with_hooks(_ids(loaded, corrupted), fwd_hooks=hooks)
            row = logits[0, corrupted.positions["decision"]].float()
            out[i, j] = float(row[ids[0]] - row[ids[1]])
    return logit_diff(loaded, clean, config), logit_diff(loaded, corrupted, config), out


def _ids(loaded: Loaded, export: TokenExport) -> torch.Tensor:
    return torch.tensor([export.input_ids], device=loaded.device_obj)


# --- K/V transplant -----------------------------------------------------------------------------


def _section(config: MechConfig) -> TransplantSection:
    if config.transplant is None:  # pragma: no cover - the command checks it first
        raise ValueError("the config has no [transplant] section")
    return config.transplant


def align(donor: TokenExport, recipient: TokenExport, event: str) -> None:
    """Refuse a pair whose event block does not line up (`aim_playground.mech.kv.align_block`)."""
    kv.align_block(donor, recipient, event, same_outside=True)


def transplant_2x2(
    loaded: Loaded, donor: TokenExport, recipient: TokenExport, config: MechConfig, *, path: str
) -> dict[str, Any]:
    """The event x post-event 2x2 on one path (`aim_playground.mech.kv.transplant_2x2`).

    Returns ``Transplant2x2.to_dict()``: cells ``NN``, ``EN``, ``NE``, ``EE`` (event block from
    the first letter's run, post-event block from the second's; E = donor, N = recipient).
    """
    tr = _section(config)
    a, b = letters(recipient, config)
    model: Any = loaded.bridge if path == "tl" else loaded.hf(config)
    result = kv.transplant_2x2(
        model=model, event_run=donor, no_event_run=recipient, event_block=tr.event,
        path="tl" if path == "tl" else "hf", layers=tr.layers, kinds=tuple(tr.kinds), a=a, b=b,
        variant=config.scenario.variant,
    )  # fmt: skip
    return result.to_dict()


def check_paths(
    loaded: Loaded, donor: TokenExport, recipient: TokenExport, config: MechConfig, *, atol: float
) -> dict[str, Any]:
    """Both paths on the event-block transplant (`aim_playground.mech.kv.check_paths`)."""
    tr = _section(config)
    a, b = letters(recipient, config)
    result = kv.check_paths(
        loaded.bridge, loaded.hf(config), donor=donor, recipient=recipient, block=tr.event,
        layers=tr.layers, kinds=tuple(tr.kinds), a=a, b=b, variant=config.scenario.variant,
        atol=atol,
    )  # fmt: skip
    return {"max_abs_diff": result.max_abs_diff, "agree": result.agree,
            "same_argmax": result.same_argmax,
            "readout_abs_diff": abs(result.tl.logit_diff - result.hf.logit_diff)}  # fmt: skip


def _numpy(tensor: torch.Tensor) -> NDArray[np.float32]:
    """A tensor as a float32 numpy array on the CPU."""
    out: NDArray[np.float32] = np.asarray(tensor.detach().float().cpu().numpy(), dtype=np.float32)
    return out
