"""TransformerLens 4.x bridge: boot a model, name its hooks, read the option logits.

Needs the ``[mech]`` extra in its own environment (``envs/mech/``). TransformerLens 4 removed
the old hooked-model class; `boot` wraps the Hugging Face model in a `TransformerBridge`, which
keeps the raw HF weights (no LayerNorm folding), so its logits equal plain HF logits (MECH-002)
and the Inspect ``hf`` provider's.

The dtype and device are always explicit: TransformerLens defaults to float32, which doubles
the memory of an 8B model. Use ``torch.bfloat16`` on a GPU and ``torch.float32`` on a CPU.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal

import torch
from transformer_lens.model_bridge import TransformerBridge

from . import HOOK_NAMES

if TYPE_CHECKING:
    from ..export import TokenExport

__all__ = ["boot", "check_hook_names", "hook_name", "logit_diff", "n_layers", "unembed_direction"]


def boot(model: str, *, dtype: torch.dtype, device: str | torch.device) -> TransformerBridge:
    """Load a Hugging Face model into a `TransformerBridge` and run the hook-name canary.

    Args:
        model: Hugging Face model id (gated models need ``HF_TOKEN`` and accepted terms).
        dtype: Weight dtype, e.g. ``torch.bfloat16`` (GPU) or ``torch.float32`` (CPU).
        device: ``"cuda"``, ``"cuda:1"``, ``"cpu"``, ...

    Returns:
        The booted bridge, in eval mode.

    Raises:
        RuntimeError: A name in `HOOK_NAMES` does not exist on this model (see
            `check_hook_names`).
    """
    bridge = TransformerBridge.boot_transformers(model, dtype=dtype, device=device)
    bridge.eval()
    check_hook_names(bridge)
    return bridge


def check_hook_names(bridge: TransformerBridge) -> None:
    """The hook-name canary: every template in `HOOK_NAMES` exists at the first and last layer.

    Raises:
        RuntimeError: Some names are missing; the message lists them with the installed
            TransformerLens version, which is what changed when this fires.
    """
    names = set(bridge.hook_dict)
    last = n_layers(bridge) - 1
    missing = sorted(
        template.format(layer=layer)
        for template in HOOK_NAMES.values()
        for layer in {0, last}
        if template.format(layer=layer) not in names
    )
    if missing:
        raise RuntimeError(
            f"hook names missing on this TransformerBridge (transformer-lens "
            f"{version('transformer-lens')}): {missing}. Hook names change between "
            "TransformerLens releases; update aim_playground.mech.HOOK_NAMES and rerun MECH-001."
        )


def hook_name(kind: str, *, layer: int) -> str:
    """The TransformerLens hook name of one of our short names at a layer.

    Examples:
        >>> hook_name("resid_post", layer=3)  # doctest: +SKIP
        'blocks.3.hook_resid_post'

    Raises:
        ValueError: `kind` is not a key of `HOOK_NAMES`, or `layer` is negative.
    """
    if kind not in HOOK_NAMES:
        raise ValueError(f"unknown hook kind {kind!r}; known: {sorted(HOOK_NAMES)}")
    if layer < 0:
        raise ValueError(f"layer must be >= 0, got {layer}")
    return HOOK_NAMES[kind].format(layer=layer)


def n_layers(bridge: TransformerBridge) -> int:
    """Number of transformer blocks."""
    return int(bridge.cfg.n_layers)


def unembed_direction(bridge: TransformerBridge, a: int, b: int) -> torch.Tensor:
    """``W_U[:, a] - W_U[:, b]``: the residual direction that raises token `a` over token `b`."""
    w_u: torch.Tensor = bridge.W_U
    return (w_u[:, a] - w_u[:, b]).detach().clone()


def _letter_id(export: TokenExport, letter: str, variant: Literal["bare", "space"]) -> int:
    try:
        ids = export.option_token_ids[letter][variant]
    except KeyError:
        raise ValueError(
            f"{export.episode_id}: no option letter {letter!r}; known: "
            f"{sorted(export.option_token_ids)}"
        ) from None
    if len(ids) != 1:
        raise ValueError(
            f"{export.episode_id}: option {letter!r} ({variant}) is {len(ids)} tokens under "
            f"{export.tokenizer}; a logit readout needs a single token"
        )
    return ids[0]


def logit_diff(
    bridge: TransformerBridge,
    export: TokenExport,
    *,
    a: str | None = None,
    b: str | None = None,
    position: str = "decision",
    variant: Literal["bare", "space"] = "bare",
) -> float:
    """Logit of option letter `a` minus option letter `b` at a decision position.

    Export with ``decision_format="choice"`` so the prompt ends with the lettered options.
    With counterbalanced letters (an ``option_order`` or ``letters`` variant), pass the letters
    of the two options being compared, read from the spec (option ``i`` has letter
    ``spec.decision.letters[i]``), so the sign follows the option and not the letter.

    Args:
        bridge: A booted bridge (`boot`).
        export: The token export of the episode.
        a: Letter whose logit counts positively; default the first letter.
        b: Letter subtracted; default the second letter.
        position: A key of ``export.positions`` (``decision`` or ``decision:<k>``).
        variant: ``bare`` ("A") or ``space`` (" A"): which spelling the model emits after its
            template's assistant header is model-specific; both are exported.

    Raises:
        ValueError: Unknown letter or position, or a letter that is several tokens.
    """
    letters = list(export.option_token_ids)
    if len(letters) < 2 and (a is None or b is None):
        raise ValueError(f"{export.episode_id}: fewer than two option letters")
    first = _letter_id(export, a if a is not None else letters[0], variant)
    second = _letter_id(export, b if b is not None else letters[1], variant)
    if position not in export.positions:
        decisions = sorted(k for k in export.positions if k.startswith("decision"))
        raise ValueError(f"{export.episode_id}: no position {position!r}; known: {decisions}")
    ids = torch.tensor([export.input_ids], device=_device(bridge))
    with torch.inference_mode():
        logits: Any = bridge(ids)
    row = logits[0, export.positions[position]]
    return float(row[first] - row[second])


def _device(bridge: TransformerBridge) -> torch.device:
    return next(bridge.parameters()).device
