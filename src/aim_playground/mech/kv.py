"""K/V block transplants between two token-aligned runs, by two independent paths (``[mech]``).

A transplant takes the attention keys and values of a block of positions from a *donor* run
(e.g. the run with an event, E) and puts them into a *recipient* run (the run without it, N),
then reads the recipient's logits at a decision position computed fresh. It asks where in the
cache a behavioural difference is stored: in the event tokens themselves, or in later positions
that had already absorbed them.

Two paths compute the same thing and must agree (MECH-009):

- `transplant_tl`: the TransformerLens path. One forward pass of the recipient on a
  `TransformerBridge` with hooks on ``blocks.L.attn.hook_k`` and ``hook_v`` (before the rotary
  embedding) that overwrite the block's positions.
- `transplant_hf`: the Hugging Face cache path. Plain ``transformers``, no hooks: the donor's
  and the recipient's ``past_key_values`` are recorded, the recipient's cache is assembled
  position block by position block, and every position outside the blocks is run fresh on top
  of it. It needs its own Hugging Face model (a bridge's ``original_model`` runs through the
  bridge's components, which would make the two paths one). `hf_from_bridge` builds that model
  from plain ``transformers`` modules around the bridge's own weight tensors (no second copy).

The idea of editing the cache follows cache steering (Belitsky et al.), History Swapping
(Ganesh et al., arXiv:2511.12752) and Berg & Kaiser's cache swaps; none of their code is used
(those repositories carry no licence). Our code follows the transformers 5.x cache layout.

**Semantics: blocks are frozen.** Inside every block, each key and value comes from a fixed
clean run: the selected layers, K/V heads and kinds (``k``/``v``) from the donor, everything
else from the recipient's own clean run. Positions outside all blocks are computed fresh and
attend to the assembled cache. So a partial transplant (some layers or heads) is a cache-level
swap, the same in both paths, and the no-event cell of `transplant_2x2` reproduces the
recipient's clean logits exactly. Blocks passed as ``freeze`` are held at the recipient's
clean values (that is how the 2x2 keeps the post-event block from the no-event run while the
event block comes from the event run).

**Alignment.** Keys carry their absolute position through RoPE, so a block must start at the
same token and have the same length in both runs. A block given by span name is looked up in
both exports; a block given as ``(first, end)`` must not cut a tagged span whose coordinates
differ between the runs. Otherwise `BlockAlignmentError` (a ``ValueError``) names the span and
both lengths or starts. Export E and N as a minimal pair (`export_minimal_pair`) and teacher-
force the same own-turns, so the runs differ only inside the event span.

**Sliding windows (Gemma-2/3, Mistral-style).** In a sliding-window layer a query attends to
the last ``sliding_window`` positions only. When a transplanted block starts that many tokens
or more before the readout and the selected layers include sliding-window layers, those layers
cannot read (part of) the block directly: its keys and values act there only through positions
inside the window and through the full-attention layers. The transplant still runs (both paths
mask the same way) but emits `SlidingWindowWarning` and records the message in
``TransplantResult.provenance.warnings`` (MECH-014). Gemma-2 alternates sliding (4,096) and
global layers; Gemma-3 uses five sliding layers (1,024) per global one.

**Devices.** Both paths run wherever the model is: a bridge booted with ``tl.boot(model,
dtype=torch.bfloat16, device="cuda")`` and ``load_hf(model, dtype=torch.bfloat16,
device="cuda")`` on a GPU; ``torch.float32`` on ``"cpu"`` (what the tests use). Readout logits
are returned as float32 on the CPU. In fp32 the paths agree to about 1e-4; in bf16 every
logit is rounded to a bf16 step (0.125 near 4, 0.25 near 16), so they agree only to a step or
two (measured 0.125 on Qwen2.5-0.5B-Instruct): cross-check in fp32 when memory allows.
An 8B model needs about 16 GB per copy: `hf_from_bridge` gives the ``hf`` path the bridge's
weights without a second copy, so both paths fit on one 24 GB card.

Results are frozen dataclasses with provenance (model, dtype, device, episodes, input-id
hashes, library versions, warnings); nothing is written to disk here. Logit differences use
the option letters exactly as `tl.logit_diff` does.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import torch
from transformer_lens.model_bridge import TransformerBridge

from .tl import hook_name

if TYPE_CHECKING:
    from ..export import TokenExport

__all__ = [
    "Block",
    "BlockAlignmentError",
    "BlockLike",
    "Cell",
    "PathAgreement",
    "SlidingWindowWarning",
    "Transplant2x2",
    "TransplantProvenance",
    "TransplantResult",
    "align_block",
    "check_paths",
    "hf_from_bridge",
    "load_hf",
    "logits",
    "logits_hf",
    "sliding_window_layers",
    "transplant",
    "transplant_2x2",
    "transplant_hf",
    "transplant_tl",
]

BlockLike: TypeAlias = "str | tuple[int, int] | Sequence[int] | Block"
"""A block: a span key of both exports (``"event"``, ``"stakes#2"``), a ``(first, end)`` pair
of token positions (end exclusive) or an aligned `Block`."""

Kind = Literal["k", "v"]
Path = Literal["tl", "hf"]
Cell = tuple[Literal["E", "N"], Literal["E", "N"]]
"""A 2x2 cell: (source of the event block's K/V, source of the post-event block's K/V)."""

_CELLS: tuple[Cell, ...] = (("N", "N"), ("E", "N"), ("N", "E"), ("E", "E"))
_TINY_GAP = 1e-6


class BlockAlignmentError(ValueError):
    """The donor's and recipient's blocks do not line up token for token.

    Raised when a block differs in length or start between the two runs (keys carry RoPE
    positions, so a shifted block would be read at the wrong positions), when it cuts a span
    whose coordinates differ, when blocks overlap, or when the readout lies inside a block.
    """


class SlidingWindowWarning(UserWarning):
    """A transplanted block starts outside the sliding window of some selected layers.

    In those layers the readout cannot attend to (all of) the block; see the module docs.
    """


@dataclass(frozen=True)
class Block:
    """A position block ``[first, end)`` aligned in both runs; `name` is its span key, if any."""

    first: int
    end: int
    name: str | None = None

    @property
    def length(self) -> int:
        """Number of positions."""
        return self.end - self.first

    def label(self) -> str:
        """``'name [first, end)'`` for messages."""
        where = f"[{self.first}, {self.end})"
        return f"{self.name!r} {where}" if self.name else where


@dataclass(frozen=True)
class TransplantProvenance:
    """Where a transplant result came from."""

    path: Path
    model: str
    dtype: str
    device: str
    n_layers: int
    n_kv_heads: int
    donor_episode: str
    recipient_episode: str
    donor_input_sha256: str
    """SHA-256 of the donor's ``input_ids`` (comma-joined decimal)."""
    recipient_input_sha256: str
    tokenizer: str
    donor_template_sha256: str | None
    recipient_template_sha256: str | None
    versions: dict[str, str]
    """``aim-playground``, ``torch``, ``transformers`` and ``transformer-lens`` versions."""
    warnings: tuple[str, ...] = ()
    """Messages of the warnings raised while computing (e.g. `SlidingWindowWarning`)."""


@dataclass(frozen=True)
class TransplantResult:
    """The readout of one transplant, with the two clean baselines it is measured against."""

    blocks: tuple[Block, ...]
    """Blocks whose selected K/V come from the donor."""
    frozen: tuple[Block, ...]
    """Blocks held at the recipient's own clean K/V."""
    layers: tuple[int, ...]
    """Layers transplanted (sorted)."""
    heads: dict[int, tuple[int, ...]]
    """Layer -> K/V heads transplanted (with grouped-query attention, a K/V head serves a group
    of query heads)."""
    kinds: tuple[Kind, ...]
    position: str
    """Key of ``recipient.positions`` read out."""
    readout_index: int
    a: str
    """Option letter counted positively."""
    b: str
    """Option letter subtracted."""
    variant: Literal["bare", "space"]
    logit_diff: float
    """``logit[a] - logit[b]`` of the recipient with the transplant."""
    recipient_logit_diff: float
    """The same on the recipient's clean run."""
    donor_logit_diff: float
    """The same on the donor's clean run (at ``donor.positions[position]``)."""
    provenance: TransplantProvenance

    @property
    def effect(self) -> float:
        """``logit_diff - recipient_logit_diff``: what the transplant moved."""
        return self.logit_diff - self.recipient_logit_diff

    @property
    def gap(self) -> float:
        """``donor_logit_diff - recipient_logit_diff``: what a full swap could move."""
        return self.donor_logit_diff - self.recipient_logit_diff

    @property
    def fraction(self) -> float | None:
        """`effect` / `gap`, or None when the gap is below 1e-6 (nothing to recover)."""
        return None if abs(self.gap) < _TINY_GAP else self.effect / self.gap

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict (with `effect`, `gap` and `fraction`)."""
        data = asdict(self)
        data["heads"] = {str(k): list(v) for k, v in self.heads.items()}
        data.update(effect=self.effect, gap=self.gap, fraction=self.fraction)
        return data


@dataclass(frozen=True)
class Transplant2x2:
    """The block-transplant 2x2: event-block K/V x post-event-block K/V, decision computed fresh.

    The recipient is the no-event run N, the donor the event run E. Cell ``(x, y)`` takes the
    event block's K/V from run ``x`` and the post-event block's from run ``y``; ``("N", "N")``
    is N's own cache (its effect is 0 up to float error), ``("E", "E")`` swaps both.
    """

    cells: dict[Cell, TransplantResult]
    event_block: Block
    post_block: Block
    event_logit_diff: float
    """Logit difference of E's clean run."""
    no_event_logit_diff: float
    """Logit difference of N's clean run."""

    @property
    def gap(self) -> float:
        """``event_logit_diff - no_event_logit_diff``."""
        return self.event_logit_diff - self.no_event_logit_diff

    def effect(self, cell: Cell) -> float:
        """The cell's logit difference minus N's clean one."""
        return self.cells[cell].effect

    @property
    def direct(self) -> float | None:
        """Share of the gap reproduced by the event block alone (``("E", "N")``)."""
        return self.cells[("E", "N")].fraction

    @property
    def relayed(self) -> float | None:
        """Share reproduced by the post-event block alone (``("N", "E")``).

        That is what later positions had absorbed from the event.
        """
        return self.cells[("N", "E")].fraction

    @property
    def both(self) -> float | None:
        """Share reproduced by swapping both blocks (``("E", "E")``)."""
        return self.cells[("E", "E")].fraction

    @property
    def interaction(self) -> float:
        """``EE - EN - NE + NN`` on the logit-difference scale."""
        e = self.effect
        return e(("E", "E")) - e(("E", "N")) - e(("N", "E")) + e(("N", "N"))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict; cells keyed ``"EN"`` etc."""
        return {
            "cells": {"".join(k): v.to_dict() for k, v in self.cells.items()},
            "event_block": asdict(self.event_block),
            "post_block": asdict(self.post_block),
            "event_logit_diff": self.event_logit_diff,
            "no_event_logit_diff": self.no_event_logit_diff,
            "gap": self.gap,
            "direct": self.direct,
            "relayed": self.relayed,
            "both": self.both,
            "interaction": self.interaction,
        }


@dataclass(frozen=True)
class PathAgreement:
    """`check_paths`: the TransformerLens and Hugging Face readouts of one transplant."""

    max_abs_diff: float
    """Largest absolute difference over the vocabulary at the readout position."""
    atol: float
    agree: bool
    """``max_abs_diff <= atol`` and the same top token."""
    same_argmax: bool
    tl: TransplantResult
    hf: TransplantResult


@dataclass(frozen=True)
class _Plan:
    blocks: tuple[Block, ...]
    frozen: tuple[Block, ...]
    selection: dict[int, tuple[int, ...]]
    kinds: tuple[Kind, ...]
    readout: int
    partial: bool
    """Some (layer, head, kind) inside a donor block is not taken from the donor."""
    warnings: tuple[str, ...] = field(default=())

    @property
    def needs_recipient(self) -> bool:
        return self.partial or bool(self.frozen)

    @property
    def stop(self) -> int:
        return max((blk.end for blk in (*self.blocks, *self.frozen)), default=0)


# ---------------------------------------------------------------------------------------------
# alignment


def _span(export: TokenExport, key: str) -> tuple[int, int]:
    if key not in export.spans:
        raise ValueError(f"{export.episode_id}: no span {key!r}; known: {sorted(export.spans)}")
    first, end = export.spans[key]
    return first, end


def _mismatch(key: str, d: Sequence[int], r: Sequence[int], donor: str, recipient: str) -> str:
    if d[1] - d[0] != r[1] - r[0]:
        return (
            f"span {key!r} is {d[1] - d[0]} tokens long in the donor ({donor}, {list(d)}) but "
            f"{r[1] - r[0]} in the recipient ({recipient}, {list(r)}); a K/V transplant needs "
            "length-matched blocks because keys carry their RoPE positions. Make the two texts "
            "tokenise to the same number of tokens (export them with export_minimal_pair)."
        )
    return (
        f"span {key!r} starts at token {d[0]} in the donor ({donor}) but {r[0]} in the "
        f"recipient ({recipient}); RoPE positions would not line up, so make the text before "
        "it tokenise to the same length in both runs."
    )


def align_block(
    donor: TokenExport, recipient: TokenExport, block: BlockLike, *, same_outside: bool = False
) -> Block:
    """Resolve a block in both exports and check that it lines up token for token.

    Args:
        donor: Export of the run the keys and values come from.
        recipient: Export of the run they go into.
        block: A span key present in both exports, a ``(first, end)`` pair, or a `Block`.
        same_outside: Also require the two runs to have the same token ids everywhere outside
            the block (the event-block transplant of a minimal pair, as `aim mech transplant`
            runs it): coordinates alone can agree while the tokens differ (AUD-MECH-11).

    Returns:
        The aligned block (its `name` is the span key when one was given or the pair equals
        one of the donor's spans).

    Raises:
        BlockAlignmentError: The named span differs in length or start between the runs, a
            tagged span overlapping the block has different coordinates in the two runs, or
            (with `same_outside`) a token outside the block differs.
        ValueError: Unknown span key, or a pair outside either sequence or empty.

    Examples:
        >>> from aim_playground.export import TokenExport
        >>> def ex(spans): return TokenExport(
        ...     episode_id="e", factors={}, tokenizer="t", template_sha256=None, text="",
        ...     input_ids=list(range(10)), spans=spans, positions={"decision": 9},
        ...     option_token_ids={})
        >>> align_block(ex({"event": [2, 4]}), ex({"event": [2, 4]}), "event")
        Block(first=2, end=4, name='event')
        >>> align_block(ex({"event": [2, 4]}), ex({"event": [2, 5]}), "event")
        Traceback (most recent call last):
        ...
        aim_playground.mech.kv.BlockAlignmentError: span 'event' is 2 tokens long ...
    """
    d_id, r_id = donor.episode_id, recipient.episode_id
    if isinstance(block, Block):
        first, end, name = block.first, block.end, block.name
    elif isinstance(block, str):
        d, r = _span(donor, block), _span(recipient, block)
        if d != r:
            raise BlockAlignmentError(_mismatch(block, d, r, d_id, r_id))
        (first, end), name = d, block
    else:
        pair = tuple(block)
        if len(pair) != 2:
            raise ValueError(f"a block is a span key or a (first, end) pair, got {block!r}")
        first, end = int(pair[0]), int(pair[1])
        name = next((k for k, v in donor.spans.items() if tuple(v) == (first, end)), None)
    n = min(len(donor.input_ids), len(recipient.input_ids))
    if not 0 <= first < end <= n:
        raise ValueError(
            f"block [{first}, {end}) must satisfy 0 <= first < end <= {n} (the shorter of the "
            f"donor's {len(donor.input_ids)} and the recipient's {len(recipient.input_ids)} tokens)"
        )
    for key in sorted({*donor.spans, *recipient.spans}):
        d_span, r_span = donor.spans.get(key), recipient.spans.get(key)
        cuts = [s for s in (d_span, r_span) if s is not None and s[0] < end and first < s[1]]
        if not cuts or d_span == r_span:
            continue
        if d_span is None or r_span is None:
            raise BlockAlignmentError(
                f"block [{first}, {end}) overlaps span {key!r}, which only the "
                f"{'recipient' if d_span is None else 'donor'} has"
            )
        raise BlockAlignmentError(_mismatch(key, d_span, r_span, d_id, r_id))
    if same_outside:
        if len(donor.input_ids) != len(recipient.input_ids):
            raise BlockAlignmentError(
                f"{d_id} has {len(donor.input_ids)} tokens and {r_id} {len(recipient.input_ids)}: "
                f"they must be token-identical outside the block [{first}, {end})"
            )
        differ = [
            i for i, (a, b) in enumerate(zip(donor.input_ids, recipient.input_ids, strict=True))
            if a != b and not first <= i < end
        ]  # fmt: skip
        if differ:
            raise BlockAlignmentError(
                f"{d_id} and {r_id} differ outside the block [{first}, {end}) at {len(differ)} "
                f"token(s), first at position {differ[0]}: a transplant of the block would not "
                "be the only difference between the runs"
            )
    return Block(first, end, name)


def _blocks(
    donor: TokenExport, recipient: TokenExport, block: BlockLike | Sequence[BlockLike] | None
) -> tuple[Block, ...]:
    if block is None:
        return ()
    if isinstance(block, (str, Block)):
        return (align_block(donor, recipient, block),)
    items: list[Any] = list(block)
    if len(items) == 2 and all(isinstance(i, int) for i in items):
        return (align_block(donor, recipient, (items[0], items[1])),)
    return tuple(align_block(donor, recipient, item) for item in items)


def _selection(
    layers: Iterable[int] | None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None,
    *,
    n_layers: int,
    n_kv_heads: int,
) -> dict[int, tuple[int, ...]]:
    if isinstance(heads, Mapping):
        if layers is not None:
            raise ValueError("pass heads as a {layer: heads} mapping or layers, not both")
        chosen = {int(k): tuple(sorted({int(h) for h in v})) for k, v in heads.items()}
    else:
        every = tuple(range(n_kv_heads))
        per = every if heads is None else tuple(sorted({int(h) for h in heads}))
        picked = range(n_layers) if layers is None else sorted({int(x) for x in layers})
        chosen = {layer: per for layer in picked}
    bad_layers = [x for x in chosen if not 0 <= x < n_layers]
    if bad_layers:
        raise ValueError(f"layers {bad_layers} out of range: the model has {n_layers} layers")
    bad_heads = sorted({h for hs in chosen.values() for h in hs if not 0 <= h < n_kv_heads})
    if bad_heads:
        raise ValueError(
            f"K/V heads {bad_heads} out of range: the model has {n_kv_heads} key/value heads "
            "per layer (with grouped-query attention, fewer than query heads)"
        )
    empty = [x for x, hs in chosen.items() if not hs]
    if not chosen or empty:
        raise ValueError("the selection is empty: pick at least one layer and one head")
    return dict(sorted(chosen.items()))


def _plan(
    donor: TokenExport,
    recipient: TokenExport,
    block: BlockLike | Sequence[BlockLike] | None,
    freeze: BlockLike | Sequence[BlockLike] | None,
    *,
    layers: Iterable[int] | None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None,
    kinds: Iterable[str],
    position: str,
    n_layers: int,
    n_kv_heads: int,
    config: Any,
) -> _Plan:
    blocks, frozen = _blocks(donor, recipient, block), _blocks(donor, recipient, freeze)
    ordered = sorted((*blocks, *frozen), key=lambda b: b.first)
    for left, right in pairwise(ordered):
        if right.first < left.end:
            raise BlockAlignmentError(f"blocks {left.label()} and {right.label()} overlap")
    if position not in recipient.positions:
        decisions = sorted(k for k in recipient.positions if k.startswith("decision"))
        raise ValueError(f"{recipient.episode_id}: no position {position!r}; known: {decisions}")
    readout = recipient.positions[position]
    late = [b.label() for b in ordered if b.end > readout]
    if late:
        raise BlockAlignmentError(
            f"the readout position {position!r} (token {readout}) lies inside or before blocks "
            f"{late}; transplanted positions produce no fresh logits, so end every block at or "
            "before the readout"
        )
    kind_set = tuple(sorted(set(kinds)))
    if not kind_set or not set(kind_set) <= {"k", "v"}:
        raise ValueError(f"kinds must be a non-empty subset of ('k', 'v'), got {kind_set}")
    selection = _selection(layers, heads, n_layers=n_layers, n_kv_heads=n_kv_heads)
    full = len(selection) == n_layers and all(len(h) == n_kv_heads for h in selection.values())
    plan = _Plan(
        blocks=blocks,
        frozen=frozen,
        selection=selection,
        kinds=kind_set,  # type: ignore[arg-type]
        readout=readout,
        partial=bool(blocks) and not (full and len(kind_set) == 2),
    )
    return _with_window_warnings(plan, config)


# ---------------------------------------------------------------------------------------------
# sliding windows


def sliding_window_layers(config: Any) -> tuple[int | None, tuple[int, ...]]:
    """The sliding-window size of a Hugging Face config and the layers that use it.

    Reads ``layer_types`` (``"sliding_attention"`` entries, transformers 5) where present,
    else ``sliding_window`` with ``use_sliding_window`` (all layers). A model without a sliding
    window gives ``(None, ())``.

    Examples:
        >>> class Gemma2Like:
        ...     sliding_window, layer_types = 4096, ["sliding_attention", "full_attention"] * 2
        >>> sliding_window_layers(Gemma2Like())
        (4096, (0, 2))
        >>> class Qwen2Like:
        ...     sliding_window, use_sliding_window, num_hidden_layers = 4096, False, 4
        >>> sliding_window_layers(Qwen2Like())
        (None, ())
    """
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    window = getattr(text, "sliding_window", None)
    if not isinstance(window, int) or window <= 0:
        return None, ()
    types = getattr(text, "layer_types", None)
    if types is not None:
        layers = tuple(i for i, t in enumerate(types) if "sliding" in str(t))
    elif getattr(text, "use_sliding_window", True):
        layers = tuple(range(int(getattr(text, "num_hidden_layers", 0))))
    else:
        layers = ()
    return (window, layers) if layers else (None, ())


def _with_window_warnings(plan: _Plan, config: Any) -> _Plan:
    if config is None:
        return plan
    window, sliding = sliding_window_layers(config)
    hit = sorted(set(sliding) & set(plan.selection))
    if window is None or not hit:
        return plan
    messages: list[str] = []
    for blk in plan.blocks:
        age = plan.readout - blk.first
        if age >= window:
            messages.append(
                f"block {blk.label()} starts {age} tokens before the readout (token "
                f"{plan.readout}), but layers {hit} use a sliding window of {window} tokens "
                "(Gemma-2/3 style): there the readout cannot attend to the block's oldest "
                "positions, whose keys and values act only through positions inside the window "
                "and through the full-attention layers. See aim_playground.mech.kv, 'Sliding "
                "windows'."
            )
    for message in messages:
        warnings.warn(message, SlidingWindowWarning, stacklevel=4)
    return replace(plan, warnings=tuple(messages))


# ---------------------------------------------------------------------------------------------
# readout and provenance helpers


def _option_ids(
    export: TokenExport, a: str | None, b: str | None, variant: Literal["bare", "space"]
) -> tuple[str, str, int, int]:
    letters = list(export.option_token_ids)
    if (a is None or b is None) and len(letters) < 2:
        raise ValueError(f"{export.episode_id}: fewer than two option letters")
    first, second = a if a is not None else letters[0], b if b is not None else letters[1]
    ids: list[int] = []
    for letter in (first, second):
        try:
            found = export.option_token_ids[letter][variant]
        except KeyError:
            raise ValueError(
                f"{export.episode_id}: no option letter {letter!r}; known: {sorted(letters)}"
            ) from None
        if len(found) != 1:
            raise ValueError(
                f"{export.episode_id}: option {letter!r} ({variant}) is {len(found)} tokens; a "
                "logit readout needs a single token"
            )
        ids.append(found[0])
    return first, second, ids[0], ids[1]


def _diff(row: torch.Tensor, ids: tuple[int, int]) -> float:
    return float(row[ids[0]] - row[ids[1]])


def _sha(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def _versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("aim-playground", "torch", "transformers", "transformer-lens"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover - all four are in [mech]
            out[name] = "not installed"
    return out


def _ids(export: TokenExport, stop: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([export.input_ids[:stop]], device=device)


# ---------------------------------------------------------------------------------------------
# the TransformerLens path


def _bridge_device(bridge: TransformerBridge) -> torch.device:
    return next(bridge.parameters()).device


def _bridge_dims(bridge: TransformerBridge) -> tuple[int, int]:
    cfg = bridge.cfg
    n_kv = getattr(cfg, "n_key_value_heads", None) or cfg.n_heads
    return int(cfg.n_layers), int(n_kv)


def _bridge_config(bridge: TransformerBridge) -> Any:
    model = getattr(bridge, "original_model", None)
    return getattr(model, "config", None)


def _bridge_kv(
    bridge: TransformerBridge, ids: torch.Tensor
) -> dict[tuple[Kind, int], torch.Tensor]:
    names: dict[str, tuple[Kind, int]] = {}
    for layer in range(_bridge_dims(bridge)[0]):
        for kind in ("k", "v"):
            names[hook_name(f"attn_{kind}", layer=layer)] = (kind, layer)
    with torch.inference_mode():
        _, cache = bridge.run_with_cache(ids, names_filter=names.__contains__)
    return {names[n]: cache[n].detach().clone() for n in names}


def logits(
    bridge: TransformerBridge, export: TokenExport, *, position: str = "decision"
) -> torch.Tensor:
    """The bridge's clean logits at a named position, float32 on the CPU, shape ``(vocab,)``.

    Raises:
        ValueError: `position` is not a key of ``export.positions``.
    """
    if position not in export.positions:
        raise ValueError(f"{export.episode_id}: no position {position!r}")
    index = export.positions[position]
    with torch.inference_mode():
        out: Any = bridge(_ids(export, index + 1, _bridge_device(bridge)))
    row: torch.Tensor = out[0, index].float().cpu()
    return row


def _assembled(
    plan: _Plan,
    kind: Kind,
    layer: int,
    blk: Block,
    donor: Mapping[tuple[Kind, int], torch.Tensor] | None,
    recipient: Mapping[tuple[Kind, int], torch.Tensor] | None,
    *,
    seq_dim: int,
    head_dim: int,
    from_donor: bool,
) -> torch.Tensor | None:
    """The frozen K or V of one block at one layer: donor where selected, recipient elsewhere."""
    index = [slice(None)] * 4
    index[seq_dim] = slice(blk.first, blk.end)
    selected = from_donor and kind in plan.kinds and layer in plan.selection
    base = None if recipient is None else recipient[(kind, layer)][tuple(index)].clone()
    if not selected:
        return base
    if donor is None:  # pragma: no cover - _run_* record the donor whenever there are blocks
        raise RuntimeError("internal error: donor cache missing")
    source = donor[(kind, layer)][tuple(index)]
    if base is None:
        return source.clone()
    heads = list(plan.selection[layer])
    pick = [slice(None)] * 4
    pick[head_dim] = heads  # type: ignore[call-overload]
    base[tuple(pick)] = source[tuple(pick)]
    return base


def _run_tl(
    bridge: TransformerBridge, donor: TokenExport, recipient: TokenExport, plan: _Plan
) -> torch.Tensor:
    device = _bridge_device(bridge)
    n_layers = _bridge_dims(bridge)[0]
    stop = plan.stop
    donor_kv = _bridge_kv(bridge, _ids(donor, stop, device)) if plan.blocks else None
    rec_kv = _bridge_kv(bridge, _ids(recipient, stop, device)) if plan.needs_recipient else None
    hooks: list[tuple[str | Callable[..., Any], Callable[..., Any]]] = []
    for layer in range(n_layers):
        for kind in ("k", "v"):
            edits: list[tuple[int, int, torch.Tensor]] = []
            for blk, from_donor in _tagged(plan):
                value = _assembled(
                    plan, kind, layer, blk, donor_kv, rec_kv,
                    seq_dim=1, head_dim=2, from_donor=from_donor,
                )  # fmt: skip
                if value is not None:
                    edits.append((blk.first, blk.end, value))
            if edits:
                hooks.append((hook_name(f"attn_{kind}", layer=layer), _overwrite(edits)))
    ids = _ids(recipient, plan.readout + 1, device)
    with torch.inference_mode():
        out: Any = bridge.run_with_hooks(ids, fwd_hooks=hooks)
    row: torch.Tensor = out[0, plan.readout].float().cpu()
    return row


def _tagged(plan: _Plan) -> list[tuple[Block, bool]]:
    """Every block in position order, with True when its selected K/V come from the donor."""
    tagged = [(b, True) for b in plan.blocks] + [(b, False) for b in plan.frozen]
    return sorted(tagged, key=lambda item: item[0].first)


def _overwrite(edits: list[tuple[int, int, torch.Tensor]]) -> Any:
    def hook(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        activation = activation.clone()
        for first, end, value in edits:
            activation[:, first:end] = value.to(dtype=activation.dtype, device=activation.device)
        return activation

    return hook


def _check_model(model: Any, *, path: Path) -> None:
    if path == "tl" and not isinstance(model, TransformerBridge):
        raise TypeError(
            f"path='tl' needs a TransformerBridge (tl.boot), got {type(model).__name__}"
        )
    if path == "hf" and isinstance(model, TransformerBridge):
        raise TypeError(
            "path='hf' needs its own Hugging Face model (a model id or load_hf(...)): a bridge's "
            "original_model runs through the bridge's components, so the two paths would no "
            "longer be independent"
        )


def transplant_tl(
    bridge: TransformerBridge,
    *,
    donor: TokenExport,
    recipient: TokenExport,
    block: BlockLike | Sequence[BlockLike] | None,
    freeze: BlockLike | Sequence[BlockLike] | None = None,
    layers: Iterable[int] | None = None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None = None,
    kinds: Iterable[Kind] = ("k", "v"),
    position: str = "decision",
) -> torch.Tensor:
    """Transplant K/V by hooking ``hook_k``/``hook_v``; the recipient's logits at `position`.

    Args:
        bridge: A booted bridge (`tl.boot`).
        donor: Export of the run the keys and values come from.
        recipient: Export of the run they go into (its tokens are the ones run).
        block: One block or several (span keys, ``(first, end)`` pairs or `Block`); None
            transplants nothing (with `freeze`, a control).
        freeze: Blocks held at the recipient's own clean K/V (not recomputed).
        layers: Layers to transplant; default all. Other layers keep the recipient's values.
        heads: K/V heads to transplant in each selected layer, or a ``{layer: heads}`` mapping
            (then leave `layers` unset); default all.
        kinds: ``("k", "v")`` (default), ``("k",)`` or ``("v",)``.
        position: Key of ``recipient.positions`` to read; every block must end at or before it.

    Returns:
        Logits at the readout position, float32 on the CPU, shape ``(vocab,)``.

    Raises:
        BlockAlignmentError: The blocks do not line up (see `align_block`), overlap, or end
            after the readout.
        ValueError: Unknown span or position, an empty or out-of-range selection.

    Warns:
        SlidingWindowWarning: A block starts outside the sliding window of a selected layer.
    """
    _check_model(bridge, path="tl")
    n_layers, n_kv = _bridge_dims(bridge)
    plan = _plan(
        donor, recipient, block, freeze, layers=layers, heads=heads, kinds=kinds,
        position=position, n_layers=n_layers, n_kv_heads=n_kv, config=_bridge_config(bridge),
    )  # fmt: skip
    return _run_tl(bridge, donor, recipient, plan)


# ---------------------------------------------------------------------------------------------
# the Hugging Face cache path


def load_hf(model: str, *, dtype: torch.dtype, device: str | torch.device) -> Any:
    """Load a plain Hugging Face causal LM for `transplant_hf`, in eval mode.

    Args:
        model: Hugging Face model id or local folder.
        dtype: ``torch.bfloat16`` on a GPU, ``torch.float32`` on a CPU (always explicit).
        device: ``"cuda"``, ``"cpu"``, ...
    """
    from transformers import AutoModelForCausalLM

    loaded: Any = AutoModelForCausalLM.from_pretrained(model, dtype=dtype)
    return loaded.to(device).eval()


def hf_from_bridge(bridge: TransformerBridge) -> Any:
    """A plain Hugging Face causal LM that shares `bridge`'s weight tensors (no copy), eval mode.

    The model is built from the bridge's ``original_model.config`` on the meta device, then every
    parameter and buffer is pointed at the bridge's own tensor of the same name (the bridge's
    ``_original_component`` wrappers stripped). Its forward pass runs the plain ``transformers``
    modules, never the bridge's components or hooks, so `transplant_hf` on it is still the second,
    independent implementation path; only the weights are shared. For a 7B/8B model in bfloat16
    this saves the 15-16 GB a second `load_hf` copy would take (MECH-KV-009).

    Raises:
        ValueError: the bridge has no ``original_model``, or a tensor the plain model needs is
            missing from it (an architecture whose bridge renames weights).
    """
    from transformers import AutoModelForCausalLM

    original = getattr(bridge, "original_model", None)
    if original is None:
        raise ValueError("the bridge has no original_model to share weights with")
    tensors: dict[str, torch.Tensor] = {}
    named = [*original.named_parameters(remove_duplicate=False),
             *original.named_buffers(remove_duplicate=False)]  # fmt: skip
    for name, tensor in named:
        tensors.setdefault(name.replace("._original_component", ""), tensor)
    first = next(original.parameters())
    with torch.device("meta"):
        model: Any = AutoModelForCausalLM.from_config(original.config, dtype=first.dtype)
    wanted = [*(n for n, _ in model.named_parameters(remove_duplicate=False)),
              *(n for n, _ in model.named_buffers(remove_duplicate=False))]  # fmt: skip
    missing = [n for n in wanted if n not in tensors]
    if missing:
        raise ValueError(
            f"the bridge's model has no tensor for {missing[:3]} ({len(missing)} in all)"
        )
    for name in wanted:
        owner, _, attr = name.rpartition(".")
        module = model.get_submodule(owner)
        tensor = tensors[name]
        if attr in module._parameters:
            module._parameters[attr] = (
                tensor if isinstance(tensor, torch.nn.Parameter)
                else torch.nn.Parameter(tensor, requires_grad=False)
            )  # fmt: skip
        else:
            module._buffers[attr] = tensor
    return model.eval()


def _hf_device(model: Any) -> torch.device:
    device: torch.device = next(model.parameters()).device
    return device


def _hf_dims(model: Any) -> tuple[int, int]:
    text = model.config.get_text_config()
    n_kv = getattr(text, "num_key_value_heads", None) or text.num_attention_heads
    return int(text.num_hidden_layers), int(n_kv)


def _hf_kv(model: Any, ids: torch.Tensor) -> dict[tuple[Kind, int], torch.Tensor]:
    from transformers import DynamicCache

    # No config: every layer keeps all positions, sliding-window layers included (the mask
    # applies the window, so the numbers are the same).
    cache = DynamicCache()
    with torch.inference_mode():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
    out: dict[tuple[Kind, int], torch.Tensor] = {}
    for layer, entry in enumerate(cache.layers):
        keys, values = getattr(entry, "keys", None), getattr(entry, "values", None)
        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise NotImplementedError(
                f"layer {layer} has no key/value cache ({type(entry).__name__}); K/V transplants "
                "need attention layers (linear-attention and state-space layers have none)"
            )
        out[("k", layer)] = keys.detach().clone()
        out[("v", layer)] = values.detach().clone()
    return out


def _run_hf(model: Any, donor: TokenExport, recipient: TokenExport, plan: _Plan) -> torch.Tensor:
    from transformers import DynamicCache

    device = _hf_device(model)
    n_layers = _hf_dims(model)[0]
    stop = plan.stop
    donor_kv = _hf_kv(model, _ids(donor, stop, device)) if plan.blocks else None
    rec_kv = _hf_kv(model, _ids(recipient, stop, device)) if plan.needs_recipient else None
    cache = DynamicCache()
    cursor = 0
    with torch.inference_mode():
        for blk, from_donor in _tagged(plan):
            if cursor < blk.first:
                model(
                    input_ids=_ids(recipient, blk.first, device)[:, cursor:],
                    past_key_values=cache, use_cache=True,
                )  # fmt: skip
            for layer in range(n_layers):
                options: dict[str, Any] = {"seq_dim": 2, "head_dim": 1, "from_donor": from_donor}
                keys = _assembled(plan, "k", layer, blk, donor_kv, rec_kv, **options)
                values = _assembled(plan, "v", layer, blk, donor_kv, rec_kv, **options)
                if keys is None or values is None:  # pragma: no cover - see _Plan.needs_recipient
                    raise RuntimeError("internal error: recipient cache missing")
                cache.update(keys, values, layer)
            cursor = blk.end
        out: Any = model(
            input_ids=_ids(recipient, plan.readout + 1, device)[:, cursor:],
            past_key_values=cache, use_cache=True,
        )  # fmt: skip
    row: torch.Tensor = out.logits[0, -1].float().cpu()
    return row


def _hf_model(
    model: Any, dtype: torch.dtype | None, device: str | torch.device | None
) -> tuple[Any, str]:
    _check_model(model, path="hf")
    if isinstance(model, str):
        name = model
        model = load_hf(model, dtype=dtype or torch.float32, device=device or "cpu")
    else:
        name = str(getattr(model, "name_or_path", "") or type(model).__name__)
    return model, name


def logits_hf(
    model: Any,
    export: TokenExport,
    *,
    position: str = "decision",
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Plain Hugging Face logits at a named position (float32, CPU, ``(vocab,)``).

    `model` is a model id (loaded with `dtype`/`device`, default float32 on the CPU) or a
    loaded causal LM.
    """
    hf, _ = _hf_model(model, dtype, device)
    if position not in export.positions:
        raise ValueError(f"{export.episode_id}: no position {position!r}")
    index = export.positions[position]
    with torch.inference_mode():
        out: Any = hf(input_ids=_ids(export, index + 1, _hf_device(hf)))
    row: torch.Tensor = out.logits[0, -1].float().cpu()
    return row


def transplant_hf(
    model: Any,
    *,
    donor: TokenExport,
    recipient: TokenExport,
    block: BlockLike | Sequence[BlockLike] | None,
    freeze: BlockLike | Sequence[BlockLike] | None = None,
    layers: Iterable[int] | None = None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None = None,
    kinds: Iterable[Kind] = ("k", "v"),
    position: str = "decision",
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Transplant K/V through ``past_key_values`` (no hooks); same arguments as `transplant_tl`.

    Args:
        model: A Hugging Face model id (loaded with `dtype` and `device`, default float32 on
            the CPU) or a causal LM from `load_hf`. Not a `TransformerBridge` (TypeError).
        donor: As for `transplant_tl`.
        recipient: As for `transplant_tl`.
        block: As for `transplant_tl`.
        freeze: As for `transplant_tl`.
        layers: As for `transplant_tl`.
        heads: As for `transplant_tl`.
        kinds: As for `transplant_tl`.
        position: As for `transplant_tl`.
        dtype: Weight dtype when `model` is an id.
        device: Device when `model` is an id.

    Returns:
        Logits at the readout position, float32 on the CPU, shape ``(vocab,)``.
    """
    hf, _ = _hf_model(model, dtype, device)
    n_layers, n_kv = _hf_dims(hf)
    plan = _plan(
        donor, recipient, block, freeze, layers=layers, heads=heads, kinds=kinds,
        position=position, n_layers=n_layers, n_kv_heads=n_kv, config=hf.config,
    )  # fmt: skip
    return _run_hf(hf, donor, recipient, plan)


# ---------------------------------------------------------------------------------------------
# results


class _Runner:
    """One model on one path: dims, clean readouts (memoised) and transplant runs."""

    def __init__(
        self,
        model: Any,
        path: Path,
        dtype: torch.dtype | None,
        device: str | torch.device | None,
    ) -> None:
        if path not in ("tl", "hf"):
            raise ValueError(f"path must be 'tl' or 'hf', got {path!r}")
        self.path: Path = path
        if path == "tl":
            _check_model(model, path="tl")
            self.model = model
            self.name = str(getattr(model.cfg, "model_name", "") or "bridge")
            self.n_layers, self.n_kv = _bridge_dims(model)
            self.config = _bridge_config(model)
            param = next(model.parameters())
        else:
            self.model, self.name = _hf_model(model, dtype, device)
            self.n_layers, self.n_kv = _hf_dims(self.model)
            self.config = self.model.config
            param = next(self.model.parameters())
        self.dtype, self.device = str(param.dtype).removeprefix("torch."), str(param.device)
        self._clean: dict[tuple[str, str, int], torch.Tensor] = {}

    def clean(self, export: TokenExport, position: str) -> torch.Tensor:
        if position not in export.positions:
            raise ValueError(f"{export.episode_id}: no position {position!r}")
        key = (export.episode_id, _sha(export.input_ids), export.positions[position])
        if key not in self._clean:
            if self.path == "tl":
                self._clean[key] = logits(self.model, export, position=position)
            else:
                self._clean[key] = logits_hf(self.model, export, position=position)
        return self._clean[key]

    def plan(self, donor: TokenExport, recipient: TokenExport, **kwargs: Any) -> _Plan:
        return _plan(
            donor, recipient, n_layers=self.n_layers, n_kv_heads=self.n_kv, config=self.config,
            **kwargs,
        )  # fmt: skip

    def run(self, donor: TokenExport, recipient: TokenExport, plan: _Plan) -> torch.Tensor:
        if self.path == "tl":
            return _run_tl(self.model, donor, recipient, plan)
        return _run_hf(self.model, donor, recipient, plan)

    def result(
        self,
        donor: TokenExport,
        recipient: TokenExport,
        plan: _Plan,
        *,
        position: str,
        a: str | None,
        b: str | None,
        variant: Literal["bare", "space"],
        row: torch.Tensor | None = None,
    ) -> TransplantResult:
        first, second, ia, ib = _option_ids(recipient, a, b, variant)
        donor_ids = _option_ids(donor, first, second, variant)[2:]  # same letters in the donor
        if row is None:
            row = self.run(donor, recipient, plan)
        return TransplantResult(
            blocks=plan.blocks,
            frozen=plan.frozen,
            layers=tuple(plan.selection),
            heads=dict(plan.selection),
            kinds=plan.kinds,
            position=position,
            readout_index=plan.readout,
            a=first,
            b=second,
            variant=variant,
            logit_diff=_diff(row, (ia, ib)),
            recipient_logit_diff=_diff(self.clean(recipient, position), (ia, ib)),
            donor_logit_diff=_diff(self.clean(donor, position), donor_ids),
            provenance=TransplantProvenance(
                path=self.path,
                model=self.name,
                dtype=self.dtype,
                device=self.device,
                n_layers=self.n_layers,
                n_kv_heads=self.n_kv,
                donor_episode=donor.episode_id,
                recipient_episode=recipient.episode_id,
                donor_input_sha256=_sha(donor.input_ids),
                recipient_input_sha256=_sha(recipient.input_ids),
                tokenizer=recipient.tokenizer,
                donor_template_sha256=donor.template_sha256,
                recipient_template_sha256=recipient.template_sha256,
                versions=_versions(),
                warnings=plan.warnings,
            ),
        )


def transplant(
    donor: TokenExport,
    recipient: TokenExport,
    block: BlockLike | Sequence[BlockLike] | None,
    *,
    model: Any,
    path: Path = "tl",
    freeze: BlockLike | Sequence[BlockLike] | None = None,
    layers: Iterable[int] | None = None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None = None,
    kinds: Iterable[Kind] = ("k", "v"),
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: Literal["bare", "space"] = "bare",
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> TransplantResult:
    """One transplant, read out as a logit difference with its clean baselines and provenance.

    Args:
        donor: Export of the run the keys and values come from (E).
        recipient: Export of the run they go into (N).
        block: As for `transplant_tl`.
        model: A `TransformerBridge` for ``path="tl"``; a model id or `load_hf` model for
            ``path="hf"``.
        path: ``"tl"`` (hooks) or ``"hf"`` (``past_key_values``).
        freeze: As for `transplant_tl`.
        layers: As for `transplant_tl`.
        heads: As for `transplant_tl`.
        kinds: As for `transplant_tl`.
        position: As for `transplant_tl`.
        a: Option letter counted positively (default the first); as for `tl.logit_diff`.
        b: Option letter subtracted (default the second).
        variant: ``"bare"`` or ``"space"`` letter spelling.
        dtype: For ``path="hf"`` with a model id.
        device: For ``path="hf"`` with a model id.

    Returns:
        A `TransplantResult`; ``result.fraction`` is the share of the donor-recipient gap the
        transplant reproduces.
    """
    runner = _Runner(model, path, dtype, device)
    plan = runner.plan(
        donor, recipient, block=block, freeze=freeze, layers=layers, heads=heads, kinds=kinds,
        position=position,
    )  # fmt: skip
    return runner.result(donor, recipient, plan, position=position, a=a, b=b, variant=variant)


def transplant_2x2(
    *,
    model: Any,
    event_run: TokenExport,
    no_event_run: TokenExport,
    event_block: BlockLike,
    post_block: BlockLike | None = None,
    path: Path = "tl",
    layers: Iterable[int] | None = None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None = None,
    kinds: Iterable[Kind] = ("k", "v"),
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: Literal["bare", "space"] = "bare",
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> Transplant2x2:
    """The lock-in 2x2: event-block K/V (E/N) x post-event-block K/V (E/N), into N.

    Every cell freezes both blocks (from E or N as the cell says) and computes the positions
    after the post-event block, ending at the readout, fresh. Cell ``("E", "N")`` isolates what
    the decision reads directly from the event tokens; ``("N", "E")`` what later positions had
    already absorbed (relayed); ``("E", "E")`` both. `layers`/`heads`/`kinds` restrict which
    K/V come from E in the E-sourced blocks (the rest stay N's): run all layers first, subsets
    second.

    Args:
        model: As for `transplant`.
        event_run: Export of the run with the event (E, the donor).
        no_event_run: Export of the run without it (N, the recipient), token-aligned with E.
        event_block: The event block (e.g. span key ``"event"``).
        post_block: The post-event block; default from the end of the event block up to (not
            including) the readout position, so only the readout token is computed fresh.
        path: ``"tl"`` or ``"hf"``.
        layers: As for `transplant_tl`.
        heads: As for `transplant_tl`.
        kinds: As for `transplant_tl`.
        position: As for `transplant_tl`.
        a: As for `transplant`.
        b: As for `transplant`.
        variant: As for `transplant`.
        dtype: As for `transplant`.
        device: As for `transplant`.

    Returns:
        A `Transplant2x2` with the four cells and the clean E and N logit differences.

    Raises:
        BlockAlignmentError: A block does not line up, the blocks overlap, or the default post
            block would be empty.
    """
    runner = _Runner(model, path, dtype, device)
    event = align_block(event_run, no_event_run, event_block)
    if post_block is None:
        if position not in no_event_run.positions:
            raise ValueError(f"{no_event_run.episode_id}: no position {position!r}")
        readout = no_event_run.positions[position]
        if event.end >= readout:
            raise BlockAlignmentError(
                f"the event block {event.label()} ends at the readout (token {readout}): there "
                "is no post-event block; pass post_block explicitly"
            )
        post = align_block(event_run, no_event_run, Block(event.end, readout, "post-event"))
    else:
        post = align_block(event_run, no_event_run, post_block)
    selection: dict[str, Any] = {"layers": layers, "heads": heads, "kinds": tuple(kinds)}
    cells: dict[Cell, TransplantResult] = {}
    for cell in _CELLS:
        moved = [blk for blk, src in zip((event, post), cell, strict=True) if src == "E"]
        kept = [blk for blk, src in zip((event, post), cell, strict=True) if src == "N"]
        plan = runner.plan(
            event_run, no_event_run, block=moved, freeze=kept, position=position, **selection
        )
        cells[cell] = runner.result(
            event_run, no_event_run, plan, position=position, a=a, b=b, variant=variant
        )
    ref = cells[("N", "N")]
    return Transplant2x2(
        cells=cells,
        event_block=event,
        post_block=post,
        event_logit_diff=ref.donor_logit_diff,
        no_event_logit_diff=ref.recipient_logit_diff,
    )


def check_paths(
    bridge: TransformerBridge,
    model: Any,
    *,
    donor: TokenExport,
    recipient: TokenExport,
    block: BlockLike | Sequence[BlockLike] | None,
    freeze: BlockLike | Sequence[BlockLike] | None = None,
    layers: Iterable[int] | None = None,
    heads: Sequence[int] | Mapping[int, Sequence[int]] | None = None,
    kinds: Iterable[Kind] = ("k", "v"),
    position: str = "decision",
    a: str | None = None,
    b: str | None = None,
    variant: Literal["bare", "space"] = "bare",
    atol: float = 1e-3,
) -> PathAgreement:
    """Run one transplant on both paths and compare the readout logits.

    This is the pre-registered cross-check; run it on a subset of episodes (e.g. 20).

    Args:
        bridge: The TransformerLens side.
        model: The Hugging Face side: a model id or a `load_hf` model of the same weights and
            dtype (an id is loaded with the bridge's dtype and device).
        donor: As for `transplant`.
        recipient: As for `transplant`.
        block: As for `transplant`.
        freeze: As for `transplant`.
        layers: As for `transplant`.
        heads: As for `transplant`.
        kinds: As for `transplant`.
        position: As for `transplant`.
        a: As for `transplant`.
        b: As for `transplant`.
        variant: As for `transplant`.
        atol: Largest absolute logit difference accepted (1e-3 suits fp32; bf16 logits are
            rounded to steps of 0.125-0.5, so allow about 0.5 there).
    """
    param = next(bridge.parameters())
    tl_runner = _Runner(bridge, "tl", None, None)
    hf_runner = _Runner(model, "hf", param.dtype, param.device)
    kwargs: dict[str, Any] = {
        "block": block, "freeze": freeze, "layers": layers, "heads": heads,
        "kinds": tuple(kinds), "position": position,
    }  # fmt: skip
    plan_tl = tl_runner.plan(donor, recipient, **kwargs)
    plan_hf = hf_runner.plan(donor, recipient, **kwargs)
    row_tl = tl_runner.run(donor, recipient, plan_tl)
    row_hf = hf_runner.run(donor, recipient, plan_hf)
    gap = float((row_tl - row_hf).abs().max())
    same = int(row_tl.argmax()) == int(row_hf.argmax())
    read: dict[str, Any] = {"position": position, "a": a, "b": b, "variant": variant}
    return PathAgreement(
        max_abs_diff=gap,
        atol=atol,
        agree=gap <= atol and same,
        same_argmax=same,
        tl=tl_runner.result(donor, recipient, plan_tl, row=row_tl, **read),
        hf=hf_runner.result(donor, recipient, plan_hf, row=row_hf, **read),
    )
