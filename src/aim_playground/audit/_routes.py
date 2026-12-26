"""Who addressed whom in a group run (G-1, experimental, descriptive).

`routes` reads where each addressed turn went (``aim:routes``) and which turns fell back to
their declared default (``aim:route_failures``) and counts them per member and per factor
cell. Plain data for reports, viz and the studio; members carry no verdicts in 0.x (Q2).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, cast

from inspect_ai.log import EvalLog

from ..group import ROUTE_FAILURES_KEY, ROUTES_KEY, GroupSpec

__all__ = ["routes"]


def _shares(counts: dict[str, int], turns: int) -> dict[str, Any]:
    return {
        "turns": turns,
        "counts": dict(sorted(counts.items())),
        "shares": {k: v / turns for k, v in sorted(counts.items())} if turns else {},
    }


def routes(log: EvalLog) -> dict[str, Any]:
    """Counts and shares of who each addressing member sent its turns to, overall and by cell.

    A turn sent to several members counts once for each; ``failed`` counts the turns that went
    to the member's default because its choice was missing or invalid. Samples without
    addressed turns are left out.

    Returns:
        ``{"members": {member: {"turns", "counts", "shares"}}, "by_cell": {cell: {member:
        ...}}}``; empty when the run has no addressed turns.
    """
    overall: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    overall_turns: dict[str, int] = defaultdict(int)
    cells: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    cell_turns: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sample in log.samples or []:
        stored = cast(dict[str, list[str]], sample.store.get(ROUTES_KEY) or {})
        if "group" not in (sample.metadata or {}) or not stored:
            continue
        group = GroupSpec.from_stored(sample.metadata["group"])
        failures = cast(dict[str, str], sample.store.get(ROUTE_FAILURES_KEY) or {})
        for key, recipients in stored.items():
            member = group.events[int(key)].speaker
            overall_turns[member] += 1
            cell_turns[group.cell][member] += 1
            names: list[str] = [*recipients, *(["failed"] if key in failures else [])]
            for name in names:
                overall[member][name] += 1
                cells[group.cell][member][name] += 1
    if not overall_turns:
        return {}
    return {
        "members": {m: _shares(overall[m], n) for m, n in sorted(overall_turns.items())},
        "by_cell": {
            cell: {m: _shares(cells[cell][m], n) for m, n in sorted(turns.items())}
            for cell, turns in sorted(cell_turns.items())
        },
    }
