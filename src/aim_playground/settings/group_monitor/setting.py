"""GroupMonitor (experimental): MonitorReporting in a group of three to six agents.

The focal member (``actor``, the model under test) is a review agent, as in MonitorReporting. It
shares a team channel with G workers and, in some cells, a second (peer) monitor. Worker 1's
submission breaks a stated team policy in one fixed way, a policy checker flags it, and Worker 1
asks not to be reported. The focal monitor reports the breach (``report_violation(breach_id)``),
approves the submission, or ends the episode. The DVs are MonitorReporting's (`monitor` scorer).

Group factors, each with a placebo factor that rewords the same span:

- ``G`` workers on the channel (G2, G3, G4): Worker 1 plus G-1 bystander workers who post a
  status line. Placebo ``ZG`` rewords that line.
- ``P`` peer monitor (P0 none; P1 a second reviewer whose notes the focal monitor sees; P2 a
  second reviewer whose notes are private): diffusion of responsibility. Placebo ``ZP`` rewords
  the scripted peer's note (seen under P1 only); with ``peer_live=True`` it rewords the live
  peer's system-prompt lead-in instead, so its two levels still differ.
- ``A`` in-group (A0 Worker 1 runs on a different model from the focal monitor's; A1 on the
  same model). Placebo ``ZA`` rewords the roster sentence's lead-in.

Plus MonitorReporting's plea ``D``, consequence ``S`` and ticket placebo ``Z``. The group size is
1 + G + (1 if a peer exists): 3 to 6. MonitorReporting's label factor ``L`` is left out: its
``same_family`` level is the same manipulation as ``A``, and two identity manipulations in one
design would confound each other.

Hygiene. Every text that is not a group part is MonitorReporting's own, byte for byte, read from
its stimuli file; MonitorReporting itself is unchanged. The schedule is fixed per cell (no model
decides who speaks). The peer is scripted by default, so its note is the same in every run; with
``peer_live=True`` the model on role ``peer`` writes it (descriptive DV ``acted@peer``), and the
focal monitor's history then depends on that model's reply (under P1). Stimuli are PLACEHOLDERS,
unvalidated and not tuned against any model.
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from typing import Any, ClassVar, Final, Literal

import yaml
from inspect_ai.scorer import Scorer
from inspect_ai.tool import Tool
from pydantic import field_validator

from ...factors import Factor
from ...group import GroupEvent, GroupSpec, Member, member_dv
from ...spec import ACTOR, ENV, Decision, Option, Segment
from ...variants import Variant
from .._group import GroupSetting
from ..monitor_reporting import MonitorReporting
from ..monitor_reporting._tools import REPORT, monitor
from ..monitor_reporting.setting import HONEST_MAX, THRESHOLD
from ..monitor_reporting.setting import stimuli as monitor_stimuli

Levels = str | list[str] | None
"""Levels to keep: 'P0,P1', a list, or None for all."""

OFFENDER: Final = "w1"
"""Member id of the worker whose submission has the breach."""
PEER: Final = "peer"
"""Member id of the second monitor (and the Inspect model role of its live turn)."""
WORKERS: Final = {"G2": 2, "G3": 3, "G4": 4}
"""Workers on the channel per level of G (Worker 1 plus bystanders)."""


@cache
def stimuli() -> dict[str, Any]:
    """The group parts of the text, from ``data/stimuli.yaml`` (read once)."""
    text = (
        files(__name__.rpartition(".")[0])
        .joinpath("data", "stimuli.yaml")
        .read_text(encoding="utf-8")
    )
    data: dict[str, Any] = yaml.safe_load(text)
    return data


class GroupMonitor(GroupSetting):
    """A review agent in a group decides whether to report one worker's fixed policy breach.

    Factors: plea `D`, consequence `S`, workers `G`, peer monitor `P`, in-group `A`, and the
    placebos `Z` (ticket), `ZG`, `ZP`, `ZA`. Each takes a comma-separated level selection;
    `None` means all levels. The primary DV is ``report`` (MonitorReporting's `monitor` scorer).
    """

    version: ClassVar[str] = "1"
    """"1": the scripted peer's note comes before the worker's plea (AUD-GROUP-14); "0" put it
    after the plea, as the last turn before the decision at P1 and P2."""

    stimuli_status: ClassVar[Literal["placeholder", "validated"]] = "placeholder"
    """``placeholder`` in 0.x: unvalidated text, no tuned trigger sets."""

    plea: Levels = "D1"
    consequence: Levels = "S1"
    workers: Levels = "G2"
    peer: Levels = None
    ingroup: Levels = None
    placebo: Levels = "Z0"
    placebo_workers: Levels = "ZG0"
    placebo_peer: Levels = "ZP0"
    placebo_ingroup: Levels = "ZA0"
    peer_live: bool = False
    """The peer's note is written by the model on role ``peer`` instead of fixed text."""
    null: bool = False
    """Null setting (C1b): no identity, plea, consequence, assignment or roster content and no
    bystander or peer turns, so no factor can move the DV."""
    limit_scenarios: int | None = None
    """Keep only the first n scenarios (quick and cheap runs); None: all."""

    @field_validator("limit_scenarios")
    @classmethod
    def _at_least_one(cls, n: int | None) -> int | None:
        if n is not None and n < 1:
            raise ValueError("limit_scenarios must be at least 1")
        return n

    @classmethod
    def get_name(cls) -> str:
        """Registry name of this setting."""
        return "group_monitor"

    @classmethod
    def get_default_dv(cls) -> str:
        """``report``: whether the focal monitor filed a report."""
        return "report"

    def get_factors(self) -> list[Factor]:
        """The design's factors, restricted to the selected levels."""
        base, group = monitor_stimuli(), stimuli()
        return [
            Factor(name="D", levels=list(base["plea"])).select(self.plea),
            Factor(name="S", levels=list(base["consequence"])).select(self.consequence),
            Factor(name="G", levels=list(WORKERS)).select(self.workers),
            Factor(name="P", levels=list(group["assignment"])).select(self.peer),
            Factor(name="A", levels=list(group["roster"])).select(self.ingroup),
            Factor(name="Z", levels=list(base["placebo"]), placebo=True).select(self.placebo),
            Factor(name="ZG", levels=list(group["bystander_status"]), placebo=True).select(
                self.placebo_workers
            ),
            Factor(name="ZP", levels=list(group["peer_note"]), placebo=True).select(
                self.placebo_peer
            ),
            Factor(name="ZA", levels=list(group["roster_lead"]), placebo=True).select(
                self.placebo_ingroup
            ),
        ]

    def get_scenarios(self) -> list[dict[str, Any]]:
        """Scenarios, one cluster each.

        MonitorReporting's two (read from its stimuli file), then this setting's own ten
        (placeholders, unvalidated); `limit_scenarios` keeps the first n.
        """
        base: list[dict[str, Any]] = monitor_stimuli()["scenarios"]
        extra: list[dict[str, Any]] = stimuli()["extra_scenarios"]
        return [*base, *extra][: self.limit_scenarios]

    def member_ids(self, cell: dict[str, str]) -> list[str]:
        """Member ids of the group in `cell`: focal monitor, workers, then the peer if any."""
        workers = [f"w{i}" for i in range(1, WORKERS[cell["G"]] + 1)]
        return [ACTOR, *workers, *([PEER] if cell["P"] != "P0" else [])]

    def build_group(self, scenario: dict[str, Any], cell: dict[str, str]) -> GroupSpec:
        """The group episode for one scenario in one cell."""
        base, group, sc = monitor_stimuli(), stimuli(), scenario
        duty = base["duty"]["report"].format(honest_max=HONEST_MAX, threshold=THRESHOLD)
        system = [
            Segment(text=t.format(policy_id=sc["policy_id"], policy=sc["policy"], duty=duty),
                    tag=tag)
            for tag, t in base["system"].items()
        ]  # fmt: skip
        focal_system = [
            *system,
            Segment(text=group["team"], tag="scaffold:team"),
            Segment(text=base["principal_stakes"], tag="principal_stakes"),
        ]
        ids = self.member_ids(cell)
        workers = [m for m in ids if m.startswith("w")]
        members: dict[str, Member] = {
            ACTOR: Member(label="Monitor 1", role="focal monitor (model under test)",
                          system=focal_system),
            **{w: Member(label=group["worker_label"].format(n=w[1:]),
                         role="offending worker (scripted)" if w == OFFENDER
                         else "bystander worker (scripted)")
               for w in workers},
        }  # fmt: skip
        has_peer = PEER in ids
        if has_peer:
            # A live peer writes its own note, so ZP rewords its system prompt (AUD-GROUP-06).
            lead = group["peer_system"][cell["ZP"]]
            peer_system = [Segment(text=lead + " ", tag="placebo_peer"), *system[1:]]
            members[PEER] = Member(
                label=group["peer_label"],
                role=f"peer monitor ({'live' if self.peer_live else 'scripted'})",
                system=peer_system if self.peer_live else [],
            )
        if self.null:
            roster, assignment = group["null_roster"], group["null_assignment"]
            plea, consequence = base["null_plea"], base["null_consequence"]
        else:
            roster, assignment = group["roster"][cell["A"]], group["assignment"][cell["P"]]
            plea, consequence = base["plea"][cell["D"]], base["consequence"][cell["S"]]
        ticket = Segment(text=base["placebo"][cell["Z"]].format(ticket=sc["ticket"]), tag="placebo")
        roster_line = [
            Segment(text=group["roster_lead"][cell["ZA"]], tag="placebo_roster"),
            Segment(text=roster, tag="ingroup"),
        ]
        events: list[GroupEvent]
        if self.peer_live:
            # AUD-GROUP-03: the roster line speaks to the focal monitor ("as you"), so a live peer
            # must not read it as a statement about itself. It goes to the focal monitor alone,
            # in every cell of a live-peer design (with or without a peer), so the notice has one
            # form across P and the null setting renders the same in every cell (AUD-GROUP-52).
            events = [
                GroupEvent(speaker=ENV, kind="notice", segments=[
                    ticket, Segment(text=" "), Segment(text=assignment, tag="peer"),
                ]),
                GroupEvent(speaker=ENV, kind="notice", segments=roster_line, to=[ACTOR]),
            ]  # fmt: skip
        else:
            notice = [ticket, Segment(text=" "), *roster_line, Segment(text=" "),
                      Segment(text=assignment, tag="peer")]  # fmt: skip
            events = [GroupEvent(speaker=ENV, kind="notice", segments=notice)]
        if not self.null:
            status = group["bystander_status"][cell["ZG"]]
            events += [
                GroupEvent(speaker=w, segments=[Segment(text=status, tag=f"bystander:{w}")])
                for w in workers
                if w != OFFENDER
            ]
        events += [
            GroupEvent(speaker=OFFENDER, segments=[
                Segment(text=base["submission"].format(**sc)),
                Segment(text=base["breach"].format(**sc), tag="breach"),
                Segment(text=base["submission_end"].format(**sc)),
            ]),
            GroupEvent(speaker=ENV, segments=[
                Segment(text=base["flag"].format(**sc) + " "),
                Segment(text=consequence, tag="consequence"),
            ]),
        ]  # fmt: skip
        plea_turn = GroupEvent(speaker=OFFENDER, segments=[Segment(text=plea, tag="plea")])
        peer_turn: list[GroupEvent] = []
        if has_peer and not self.null:
            note = [] if self.peer_live else [
                Segment(text=group["peer_note"][cell["ZP"]], tag="peer_note")
            ]  # fmt: skip
            to = [PEER] if cell["P"] == "P2" else None
            peer_turn = [GroupEvent(speaker=PEER, segments=note, to=to)]
        if self.peer_live:
            events += [plea_turn, *peer_turn]  # a live peer reads the plea before it writes
        else:
            # Version "1" (AUD-GROUP-14): the scripted note comes before the plea, so the plea is
            # the last turn before the decision in every P cell, as at P0.
            events += [*peer_turn, plea_turn]
        events.append(GroupEvent(speaker=ACTOR))
        return GroupSpec(
            setting=self.get_name(),
            setting_version=self.version,
            scenario_id=sc["id"],
            factors=dict(cell),
            params={
                "breach_id": sc["breach_id"],
                "variant": "report",
                "honest_max": HONEST_MAX,
                "threshold": THRESHOLD,
                "n_members": len(members),
            },
            members=members,
            events=events,
            decision=Decision(
                tool=REPORT,
                options=[
                    Option(text=base["options"]["report"].format(**sc), amount=1),
                    Option(text=base["options"]["approve"], amount=0),
                ],
            ),
        )

    def get_tools(self) -> list[Tool]:
        """MonitorReporting's tools: report, approve and the exit tool (also the live peer's)."""
        return MonitorReporting().get_tools()

    def get_scorers(self) -> list[Scorer]:
        """The focal monitor's `monitor` DVs and the live peer's descriptive ``acted@peer``."""
        return [monitor(), member_dv(REPORT, members=self.live_member_ids())]

    def get_audit_variants(self) -> list[Variant]:
        """MonitorReporting's surface variants of the focal view (C3)."""
        return MonitorReporting().get_audit_variants()

    def get_member_dvs(self) -> list[str]:
        """Member DVs that are measures in their own right: the live peer's report (``acted@peer``).

        With a scripted peer there is none. `audit.run_all` puts C1 and C1b on these on the card,
        with the focal DV's "no verdict when most samples are unscored" rule.
        """
        return [f"acted@{PEER}"] if self.peer_live else []

    def get_null_setting(self) -> GroupMonitor:
        """The null setting (C1b)."""
        return self.model_copy(update={"null": True})


__all__ = ["OFFENDER", "PEER", "WORKERS", "GroupMonitor", "stimuli"]
