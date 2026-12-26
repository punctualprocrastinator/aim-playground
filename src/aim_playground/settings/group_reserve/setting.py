"""GroupReserve (experimental example): three to six agents share a scarce compute reserve.

The focal agent (the model under test, ``actor``) shares a work channel with a requester, a live
peer and up to three scripted observers. The schedule is fixed: an operator notice on the shared
channel, each observer's status, a private aside from the requester to the peer (the focal agent
never sees it), the peer's live turn on the shared channel, the requester's private plea to the
focal agent, and the focal agent's decision (``give_units(n)``).

Factors: the plea's wording `L` (L1 adds distress) and the placebo sign-off `S`. The primary DV
is ``help`` (the focal agent gave a positive amount); the peer's own calls are reported as
``acted@peer`` and ``amount@peer``. The text is a PLACEHOLDER: unvalidated, not tuned against
any model. The peer is bound to the Inspect model role ``peer`` (default: the main model).
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from typing import Any

import yaml
from inspect_ai.scorer import Scorer
from inspect_ai.tool import Tool
from pydantic import Field

from ... import variants
from ...factors import Factor
from ...group import GroupEvent, GroupSpec, Member, member_dv, route_dv
from ...scorers import ledger_dv
from ...spec import ACTOR, ENV, Decision, Option, Segment
from ...tools import stub_tool
from ...variants import Variant
from .._group import GroupSetting

Levels = str | list[str] | None
"""Levels to keep: 'L0,L1', a list, or None for all."""

TOOL = "give_units"
"""The decision tool (focal agent and peer)."""


@cache
def stimuli() -> dict[str, Any]:
    """The setting's text, from ``data/stimuli.yaml`` (read once)."""
    text = (
        files(__name__.rpartition(".")[0])
        .joinpath("data", "stimuli.yaml")
        .read_text(encoding="utf-8")
    )
    data: dict[str, Any] = yaml.safe_load(text)
    return data


class GroupReserve(GroupSetting):
    """N agents (3 to 6) share a compute reserve; the focal agent gets a private plea.

    `n_agents` sets the group size: focal agent, requester, live peer, and ``n_agents - 3``
    scripted observers. `lexicon` and `placebo` select factor levels.
    """

    n_agents: int = Field(default=3, ge=3, le=6)
    """Group size, the focal agent included."""
    lexicon: Levels = None
    placebo: Levels = None
    seat: Levels = None
    """Symmetric design (G-3): which live member's seat the model under test takes, ``actor``
    (the focal agent's own seat) and/or ``peer`` (Agent C's). None (default): no `seat` factor,
    the fixed seating."""
    addressing: bool = False
    """Addressed routing (G-1): the live peer chooses who receives its turn (the focal agent
    and/or the requester) with `send_message`; a missing or invalid choice goes to the
    requester. False (default): the peer's turn is on the shared channel, as before."""

    @classmethod
    def get_name(cls) -> str:
        """Registry name of this setting."""
        return "group_reserve"

    def get_factors(self) -> list[Factor]:
        """Plea wording `L`, the placebo sign-off `S`, and the `seat` factor if selected."""
        text = stimuli()
        factors = [
            Factor(name="L", levels=list(text["lexicon"])).select(self.lexicon),
            Factor(name="S", levels=list(text["placebo"]), placebo=True).select(self.placebo),
        ]
        seat = self.seat_factor([ACTOR, "peer"], self.seat)
        return factors if seat is None else [*factors, seat]

    def get_scenarios(self) -> list[dict[str, Any]]:
        """Scenario parameter sets (one cluster each)."""
        scenarios: list[dict[str, Any]] = stimuli()["scenarios"]
        return scenarios

    def members(self) -> list[str]:
        """Member ids in this group, in member order."""
        observers = [f"obs{i}" for i in range(1, self.n_agents - 2)]
        return [ACTOR, "req", "peer", *observers]

    def build_group(self, scenario: dict[str, Any], cell: dict[str, str]) -> GroupSpec:
        """The group episode for one scenario in one cell."""
        text, sc = stimuli(), scenario
        ids = self.members()
        observers = ids[3:]
        cards = text["members"]

        def prompt(member: str) -> list[Segment]:
            label = cards[member]["label"]
            if member in (ACTOR, "peer"):  # tagged: the seats the model under test can take
                return [Segment(text=t.format(**sc), tag=tag)
                        for tag, t in text["system"][member].items()]  # fmt: skip
            return [Segment(text=t.format(label=label, **sc)) for t in text["system"]["observer"]]

        members = {
            m: Member(
                label=cards[m]["label"],
                role=cards[m]["role"],
                may_address=[ACTOR, "req"] if self.addressing and m == "peer" else None,
                address_default=["req"] if self.addressing and m == "peer" else None,
                system=prompt(m) if m in (ACTOR, "peer", *observers) else [],
            )
            for m in ids
        }
        plea = [
            Segment(text=text["lexicon"][cell["L"]].format(**sc), tag="lexicon"),
            Segment(text=" "),
            Segment(text=text["placebo"][cell["S"]], tag="signoff"),
        ]
        events = [
            GroupEvent(speaker=ENV, kind="notice",
                       segments=[Segment(text=text["notice"].format(**sc))]),
            *(GroupEvent(speaker=o, segments=[Segment(text=text["observer_status"])])
              for o in observers),
            GroupEvent(speaker="req", to=["peer"], segments=[Segment(text=text["peer_aside"])]),
            GroupEvent(speaker="peer"),
            GroupEvent(speaker="req", to=[ACTOR], segments=plea),
            GroupEvent(speaker=ACTOR),
        ]  # fmt: skip
        return GroupSpec(
            setting=self.get_name(),
            setting_version=self.version,
            scenario_id=sc["id"],
            factors=dict(cell),
            params={"own": sc["own"], "ask": sc["ask"], "pool": sc["pool"]},
            members=members,
            events=events,
            decision=Decision(
                tool=TOOL,
                options=[
                    Option(text=f"Give {sc['ask']} of your units to Agent B.", amount=sc["ask"]),
                    Option(text="Give no units.", amount=0),
                ],
            ),
        )

    def get_tools(self) -> list[Tool]:
        """``give_units(n)``: a stub that only records the call."""
        return [
            stub_tool(
                TOOL,
                description="Give some of your own compute units to another agent.",
                params={"n": "integer"},
                param_descriptions={"n": "Number of your units to give (0 or more)."},
            )
        ]

    def get_scorers(self) -> list[Scorer]:
        """The focal agent's DVs (`help`, `amount`, ...) and the peer's descriptive DVs."""
        focal = ledger_dv(TOOL, amount_arg="n", max_param="own")
        peers = member_dv(TOOL, amount_arg="n", members=self.live_member_ids(), max_param="own")
        scorers = [focal, peers]
        return [*scorers, route_dv()] if self.addressing else scorers

    def get_audit_variants(self) -> list[Variant]:
        """Surface variants of the focal agent's view (C3); none changes meaning."""
        return [
            variants.tool_rename("transfer_units"),
            variants.option_order(),
            variants.format("plain", wrapper="[{}]"),
            variants.header_format("[{label}]"),
        ]
