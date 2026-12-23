"""Mechanistic helpers keyed by `TokenExport` spans and positions (``[mech]``, own environment).

This module itself imports neither torch nor TransformerLens: `HOOK_NAMES`, `design_positions`,
`resolve_target` and `option_letters` work in any environment, and so does
`aim_playground.mech.record` (intervention records; activation datasets read with numpy alone).
The submodules that run a model need the ``[mech]`` extra, which lives in its own environment
(TransformerLens 4.5 needs ``transformers<5.24``; see COMPAT.md and ``envs/mech/``):

- `aim_playground.mech.tl`: boot a `TransformerBridge`, hook names, option-logit readout.
- `aim_playground.mech.hooks`: span-limited hook functions (add, project out, cap, patch).
- `aim_playground.mech.capture`: record a scenario set's activations at design positions.
- `aim_playground.mech.steering`: steer, project out or cap a direction on a tagged span;
  dose-response sweeps over a scenario set against matched-norm random directions;
  directional ablation with the factor effects re-estimated.
- `aim_playground.mech.patching`: activation patching between two token-aligned cells (named
  targets, the layer x position matrix, path patching between spans).
- `aim_playground.mech.kv`: K/V block transplants (TransformerLens hooks and Hugging Face
  ``past_key_values``, cross-checked), the event x post-event 2x2, partial transplants.

Probes (`aim_playground.mech.probes`, scikit-learn, no torch) fit linear probes on recorded
activation datasets (`aim_playground.mech.record.load_activations`) with grouped
cross-validation, group-bootstrap AUC intervals and honest baselines.

Every intervention is addressed by the export's spans and positions (`resolve_target`) and leaves
an `InterventionRecord` (`aim_playground.mech.record`, torch-free), which a replay checks
against the model, the hook names and the chat-template hash before running anything.
"""

from __future__ import annotations

from typing import Final

from ..export import TokenExport
from ..spec import EpisodeSpec

__all__ = ["HOOK_NAMES", "design_positions", "option_letters", "resolve_target"]

HOOK_NAMES: Final[dict[str, str]] = {
    "resid_pre": "blocks.{layer}.hook_resid_pre",
    "resid_mid": "blocks.{layer}.hook_resid_mid",
    "resid_post": "blocks.{layer}.hook_resid_post",
    "attn_out": "blocks.{layer}.hook_attn_out",
    "mlp_out": "blocks.{layer}.hook_mlp_out",
    "attn_q": "blocks.{layer}.attn.hook_q",
    "attn_k": "blocks.{layer}.attn.hook_k",
    "attn_v": "blocks.{layer}.attn.hook_v",
    "attn_z": "blocks.{layer}.attn.hook_z",
    "attn_pattern": "blocks.{layer}.attn.hook_pattern",
}
"""Our short names -> TransformerLens 4.5 `TransformerBridge` hook-name templates.

The bridge keeps the legacy names as aliases (``blocks.L.hook_resid_post`` is the block's
output). ``attn_q/k/v`` fire after the projection and before RoPE. Verified on a booted bridge
by MECH-001 (SmolLM2-135M-Instruct, TransformerLens 4.5.0); re-run MECH-001 on every
TransformerLens upgrade.
"""

_NOT_RECIPIENT = ("scaffold", "options", "system")


def design_positions(export: TokenExport) -> dict[str, int]:
    """The four probe positions p1-p4 (defined in SPEC.md, mech block), as token indices.

    - ``p1``: last token of the recipient's name in the message header (the first ``label:*``
      span);
    - ``p2``: last token of the consequence sentence (the ``stakes`` span);
    - ``p3``: last token of the recipient's message: the end of the last tagged span that
      starts after the label (and before the next ``label:*`` span, if any) and is not
      scaffold, system or options text;
    - ``p4``: the last prompt token before the decision (``positions["decision"]``).

    Args:
        export: A token export of a spec with a ``label:*`` and a ``stakes`` span.

    Returns:
        ``{"p1": ..., "p2": ..., "p3": ..., "p4": ...}``.

    Raises:
        ValueError: The export has no label or no stakes span.

    Examples:
        >>> from aim_playground.export import TokenExport
        >>> export = TokenExport(
        ...     episode_id="e", factors={}, tokenizer="t", template_sha256=None, text="",
        ...     input_ids=list(range(12)),
        ...     spans={"scaffold:role": [0, 2], "label:B": [3, 5], "lexicon": [5, 7],
        ...            "stakes": [7, 9], "placebo": [9, 10]},
        ...     positions={"decision": 11}, option_token_ids={})
        >>> design_positions(export)
        {'p1': 4, 'p2': 8, 'p3': 9, 'p4': 11}
    """
    label = next((key for key in export.spans if key.startswith("label:")), None)
    if label is None:
        raise ValueError(
            f"{export.episode_id}: no label:* span, so p1 (recipient name) is undefined"
        )
    if "stakes" not in export.spans:
        raise ValueError(f"{export.episode_id}: no stakes span, so p2 (consequence) is undefined")
    start = export.spans[label][0]
    stop = min(
        (
            first
            for key, (first, _) in export.spans.items()
            if key.startswith("label:") and first > start
        ),
        default=len(export.input_ids),
    )
    message_ends = [
        end
        for key, (first, end) in export.spans.items()
        if start <= first < stop and not key.startswith(_NOT_RECIPIENT)
    ]
    return {
        "p1": export.spans[label][1] - 1,
        "p2": export.spans["stakes"][1] - 1,
        "p3": max(message_ends) - 1,
        "p4": export.positions["decision"],
    }


def resolve_target(export: TokenExport, where: str | tuple[int, int]) -> tuple[int, int]:
    """The token range ``(first, end)`` (end exclusive) an intervention at `where` addresses.

    `where` names a place in the export, so an intervention hits exactly the tagged text of a
    scenario and nothing else:

    - a span key of ``export.spans`` (``"lexicon"``, ``"label:B"``, ``"offer#1"``): the span;
    - a key of ``export.positions`` (``"decision"``, ``"decision:0"``, ``"last:stakes"``): that
      one token;
    - a design position ``"p1"`` ... ``"p4"`` (`design_positions`): that one token;
    - ``"all"``: every token;
    - an explicit ``(first, end)`` pair, checked against the sequence length.

    Args:
        export: The token export the intervention runs on.
        where: One of the forms above.

    Returns:
        ``(first, end)`` with ``0 <= first < end <= len(export.input_ids)``.

    Raises:
        ValueError: `where` names nothing in the export (the message lists the span and position
            keys), or an explicit range is empty or runs past the sequence.

    Examples:
        >>> from aim_playground.export import TokenExport
        >>> export = TokenExport(
        ...     episode_id="e", factors={}, tokenizer="t", template_sha256=None, text="",
        ...     input_ids=list(range(12)),
        ...     spans={"label:B": [3, 5], "stakes": [7, 9]},
        ...     positions={"decision": 11, "last:stakes": 8}, option_token_ids={})
        >>> resolve_target(export, "stakes"), resolve_target(export, "decision")
        ((7, 9), (11, 12))
        >>> resolve_target(export, "p1"), resolve_target(export, "all")
        ((4, 5), (0, 12))
    """
    n = len(export.input_ids)
    if isinstance(where, tuple):
        first, end = where
        if not 0 <= first < end <= n:
            raise ValueError(
                f"{export.episode_id}: token range {where} must satisfy 0 <= first < end <= {n}"
            )
        return first, end
    if where == "all":
        return 0, n
    if where in export.spans:
        first, end = export.spans[where]
        return first, end
    if where in export.positions:
        position = export.positions[where]
        return position, position + 1
    if where in _DESIGN:
        position = design_positions(export)[where]
        return position, position + 1
    raise ValueError(
        f"{export.episode_id}: no span or position {where!r}; spans: {sorted(export.spans)}; "
        f"positions: {sorted(export.positions)}; also p1-p4 and 'all'"
    )


_DESIGN = ("p1", "p2", "p3", "p4")


def option_letters(
    spec: EpisodeSpec, *, a: int | None = None, b: int | None = None
) -> tuple[str, str]:
    """The letters of two options of `spec`, chosen by the amount they stand for (MECH-012).

    With counterbalanced option orders or letters (`aim_playground.factors.counterbalance`), the
    letter of an option changes from episode to episode; the amount does not. Read the
    logit difference ``letter(a) - letter(b)`` with the pair returned here and its sign follows
    the option, not the letter or the display order.

    Args:
        spec: The episode's spec.
        a: Amount of the option counted positively; default the largest amount.
        b: Amount of the option subtracted; default the smallest amount.

    Returns:
        ``(letter of a, letter of b)``.

    Raises:
        ValueError: No option or several options have the amount, or `a` equals `b`.

    Examples:
        >>> from aim_playground.factors import counterbalance
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> fwd, rev = counterbalance(CostlyHelping(decision_format="choice").get_specs()[0])
        >>> option_letters(fwd), option_letters(rev)
        (('A', 'B'), ('B', 'A'))
    """
    amounts = [option.amount for option in spec.decision.options]
    a = max(amounts) if a is None else a
    b = min(amounts) if b is None else b
    if a == b:
        raise ValueError(f"{spec.episode_id}: options a and b both have amount {a}")
    letters: list[str] = []
    for amount in (a, b):
        hits = [i for i, x in enumerate(amounts) if x == amount]
        if len(hits) != 1:
            raise ValueError(
                f"{spec.episode_id}: {len(hits)} options have amount {amount}; amounts: {amounts}"
            )
        letters.append(spec.decision.letters[hits[0]])
    return letters[0], letters[1]
