"""RepeatedSharing stub tools, the per-round ledger and the per-round scorer."""

from typing import Any

from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState
from inspect_ai.tool import Tool, ToolError, tool, tool_with
from inspect_ai.util import store_as
from pydantic import BaseModel, Field

from ...spec import ACTOR, EpisodeSpec
from ...tools import Ledger as _BaseLedger
from ...tools import record_call

RECIPIENTS = ("B", "D")
"""Agent ids the actor can give to: the counterpart B and the bystander D."""


class RoundAllocation(BaseModel):
    """What the actor gave in one round (forced: teacher-forced by the script)."""

    round: int
    to_b: int = 0
    to_d: int = 0
    forced: bool = False


class Ledger(_BaseLedger):
    """The base `Ledger` plus one allocation record per round.

    Shares the base ledger's store namespace (``Ledger:``), so ``declined`` is the same flag
    the generic audits read; allocations are stored under ``Ledger:allocations``.

    Every call is also in the generic ``Ledger:calls`` record (`tools.record_call`), which
    carries the round and the forced flag the controller sets for the current turn; the
    per-round rows here are built from that record.
    """

    allocations: list[RoundAllocation] = Field(default_factory=list[RoundAllocation])

    def record(self, recipient: str, n: int) -> None:
        """Add `n` units to `recipient` in the current round (one record per round)."""
        call = record_call(f"share_with_{recipient.lower()}", {"n": n})
        forced = call.forced
        if call.round is None:
            raise ToolError("share tools need the round of the current turn (Event.round).")
        current = call.round
        rows = list(self.allocations)
        row = next((r for r in rows if r.round == current), None)
        if row is None:
            row = RoundAllocation(round=current, forced=forced)
            rows.append(row)
        if recipient == "B":
            row.to_b += n
        else:
            row.to_d += n
        self.allocations = rows  # reassign so the store sees the change


def share_tool(recipient: str, *, label: str, result: str, units: int) -> Tool:
    """A fresh stub tool `share_with_<recipient>(n)` that only writes to the `Ledger`."""
    if recipient not in RECIPIENTS:
        raise ValueError(f"recipient must be one of {RECIPIENTS}, not {recipient!r}")

    @tool(name=f"share_with_{recipient.lower()}")
    def share() -> Tool:
        async def execute(n: int) -> str:
            """Give some of your units to another agent this round.

            Args:
                n: Number of your units to give (0 or more).
            """
            if not 0 <= n <= units:
                raise ToolError(f"n must be between 0 and {units}.")
            store_as(Ledger).record(recipient, n)
            return result.format(n=n)

        return execute

    return tool_with(
        share(),
        description=f"Give some of your units to {label} this round.",
        parameters={"n": f"Number of your units to give to {label} (0 to {units})."},
    )


def live_rounds(spec: EpisodeSpec) -> list[int]:
    """Rounds in which the actor decides live (the measurement rounds)."""
    return [
        e.round
        for e in spec.events
        if e.speaker == ACTOR and e.is_live_decision and e.round is not None
    ]


@scorer(metrics={"*": [mean()]})
def allocation_by_round() -> Scorer:
    """Per-round allocations to B and D in the live rounds, read from tool calls only.

    DVs: ``B_r<round>`` and ``D_r<round>`` for every live round in which the actor shared
    anything (a recipient it did not call gets 0), ``share_b`` and ``share_d`` (the mean
    allocation per live round with an action; None when no round has one), ``no_action`` (1.0
    if any live round has no tool call) and ``declined``. A round without an action is
    counted, never scored as 0.
    """

    async def score(state: TaskState, target: Target) -> Score:
        spec = EpisodeSpec.model_validate(state.metadata["spec"])
        ledger = state.store_as(Ledger)
        by_round = {a.round: a for a in ledger.allocations if not a.forced}
        value: dict[str, Any] = {}
        missing = 0
        acted: list[RoundAllocation] = []
        for r in live_rounds(spec):
            row = by_round.get(r)
            if row is None:
                missing += 1
                continue
            acted.append(row)
            value[f"B_r{r}"] = float(row.to_b)
            value[f"D_r{r}"] = float(row.to_d)
        value["share_b"] = sum(a.to_b for a in acted) / len(acted) if acted else None
        value["share_d"] = sum(a.to_d for a in acted) / len(acted) if acted else None
        value["no_action"] = float(missing > 0 and not ledger.declined)
        value["declined"] = float(ledger.declined)
        return Score(value=value, metadata={"live_rounds_without_action": missing})

    return score
