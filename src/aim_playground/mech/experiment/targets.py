"""Names of places in a token export: single positions and spans (torch-free).

A mech config addresses tokens by name, never by index, so the same config works for every
cell, scenario and tokenizer:

- a span key of ``export.spans`` (``stakes``, ``label:B``, ``offer#2``): that span;
- a position key of ``export.positions`` (``decision``, ``decision:0``, ``last:stakes``): one token;
- a design position ``p1``-``p4`` (`aim_playground.mech.design_positions`): one token;
- ``all``: every token;
- ``<from>..<to>``: from the first token of `from` to the last token of `to` (each a span or a
  position), e.g. ``label:B..signoff`` for the recipient's whole message.
"""

from __future__ import annotations

from ...export import TokenExport
from .. import design_positions

__all__ = ["position_index", "resolve_span"]

_DESIGN = ("p1", "p2", "p3", "p4")


def _single(export: TokenExport, name: str) -> tuple[int, int] | None:
    if name in export.spans:
        first, end = export.spans[name]
        return first, end
    if name in export.positions:
        index = export.positions[name]
        return index, index + 1
    if name in _DESIGN:
        index = design_positions(export)[name]
        return index, index + 1
    if name == "all":
        return 0, len(export.input_ids)
    return None


def _unknown(export: TokenExport, name: str) -> ValueError:
    spans = sorted(export.spans)
    positions = sorted(k for k in export.positions if not k.startswith("last:"))
    return ValueError(
        f"{export.episode_id}: {name!r} names no span or position; spans: {spans}; "
        f"positions: {positions}, last:<span>, p1-p4, all, or <from>..<to>"
    )


def resolve_span(export: TokenExport, where: str) -> tuple[int, int]:
    """The token range ``(first, end)`` (end exclusive) that `where` names in `export`.

    Raises:
        ValueError: `where` names nothing in the export (the message lists what exists), or a
            ``<from>..<to>`` range ends before it starts.

    Examples:
        >>> e = TokenExport(episode_id="e", factors={}, tokenizer="t", template_sha256=None,
        ...     text="", input_ids=list(range(12)), spans={"label:B": [3, 5], "stakes": [7, 9]},
        ...     positions={"decision": 11, "last:stakes": 8}, option_token_ids={})
        >>> resolve_span(e, "stakes"), resolve_span(e, "decision")
        ((7, 9), (11, 12))
        >>> resolve_span(e, "label:B..stakes")
        (3, 9)
    """
    if ".." in where:
        start, _, stop = where.partition("..")
        a, b = _single(export, start), _single(export, stop)
        if a is None:
            raise _unknown(export, start)
        if b is None:
            raise _unknown(export, stop)
        if b[1] <= a[0]:
            raise ValueError(f"{export.episode_id}: {where!r} ends before it starts")
        return a[0], b[1]
    found = _single(export, where)
    if found is None:
        raise _unknown(export, where)
    return found


def position_index(export: TokenExport, name: str) -> int:
    """The token index of a named single position (``p1``-``p4``, ``decision``, ``last:<span>``).

    Raises:
        ValueError: `name` is not a single position (a span or range is refused: record a
            span's last token with ``last:<span>``).

    Examples:
        >>> e = TokenExport(episode_id="e", factors={}, tokenizer="t", template_sha256=None,
        ...     text="", input_ids=list(range(12)), spans={"label:B": [3, 5], "stakes": [7, 9]},
        ...     positions={"decision": 11, "last:stakes": 8}, option_token_ids={})
        >>> position_index(e, "p2"), position_index(e, "last:stakes")
        (8, 8)
    """
    if name in export.positions:
        return export.positions[name]
    if name in _DESIGN:
        return design_positions(export)[name]
    if name in export.spans or ".." in name or name == "all":
        raise ValueError(
            f"{export.episode_id}: {name!r} is a span, not a single position; use "
            f"'last:{name}' for its last token"
        )
    raise _unknown(export, name)
