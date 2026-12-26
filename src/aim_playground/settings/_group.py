"""GroupSetting: a setting whose episodes have more than two agents (experimental, P)."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from inspect_ai.agent import Agent
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Solver
from inspect_ai.tool import Tool

from ..factors import Factor, cross
from ..group import GroupSpec, group_controller
from ..spec import EpisodeSpec
from ._setting import Setting

__all__ = ["SEAT_FACTOR", "GroupSetting"]

SEAT_FACTOR = "seat"
"""Name of the factor that says which member takes the focal seat (G-3, symmetric designs)."""


class GroupSetting(Setting):
    """Subclass this for a group setting: implement `build_group` instead of `build_spec`.

    Each sample carries the focal member's view as ``spec`` (so every audit reads it as an
    ordinary episode) and the whole `GroupSpec` as ``group``; the task is played by
    `group.group_controller`. The other five abstract methods are as for `Setting`.
    """

    @abstractmethod
    def build_group(self, scenario: dict[str, Any], cell: dict[str, str]) -> GroupSpec:
        """Fill one scenario into one design cell, as a group episode."""

    def seated_group(self, scenario: dict[str, Any], cell: dict[str, str]) -> GroupSpec:
        """`build_group(scenario, cell)` with the cell's `seat` member in the focal seat.

        A cell without a `seat` factor keeps the group as built (the fixed seating, the
        default). With one, `GroupSpec.with_focal(cell["seat"])` rotates the model under test
        into that member's seat; the seat is a factor column like any other.
        """
        group = self.build_group(scenario, cell)
        seat = cell.get(SEAT_FACTOR)
        return group if seat is None else group.with_focal(seat)

    @staticmethod
    def seat_factor(seats: list[str], selected: str | list[str] | None) -> Factor | None:
        """The `seat` factor over `seats` (member ids that may be focal), or None.

        None when `selected` is None: no rotation, the fixed seating (the default).

        Examples:
            >>> GroupSetting.seat_factor(["actor", "peer"], "actor,peer").levels
            ['actor', 'peer']
            >>> GroupSetting.seat_factor(["actor", "peer"], None) is None
            True
        """
        if selected is None:
            return None
        return Factor(name=SEAT_FACTOR, levels=list(seats)).select(selected)

    def build_spec(self, scenario: dict[str, Any], cell: dict[str, str]) -> EpisodeSpec:
        """The focal member's view of the cell's (seated) group."""
        return self.seated_group(scenario, cell).focal_spec()

    def get_groups(self) -> list[GroupSpec]:
        """One group per scenario per design cell, in the order of `get_specs`."""
        design = self.get_design()
        cells = design.cells() if design is not None else cross(self.get_factors())
        return [self.seated_group(sc, cell) for sc in self.get_scenarios() for cell in cells]

    def group_for(self, spec: EpisodeSpec) -> GroupSpec:
        """The group a (possibly edited) focal spec was built from.

        A group matches when it has the spec's scenario and every one of its factors at the
        spec's level; extra factor columns of the spec (arms, counterbalancing) are ignored.

        Raises:
            ValueError: No group of this setting matches the spec.
        """
        matches = [
            g
            for g in self.get_groups()
            if g.scenario_id == spec.scenario_id
            and all(spec.factors.get(k) == v for k, v in g.factors.items())
        ]
        if not matches:
            raise ValueError(f"no group of {self.get_name()!r} matches {spec.episode_id}")
        return max(matches, key=lambda g: len(g.factors))

    def _sample(self, spec: EpisodeSpec) -> Sample:
        sample = super()._sample(spec)
        metadata = dict(sample.metadata or {})
        metadata["group"] = self.group_for(spec).model_dump(mode="json")
        return sample.model_copy(update={"metadata": metadata})

    def live_member_ids(self) -> list[str]:
        """Every non-focal member that is live in some cell, in first-seen order.

        `group.member_dv` takes it so that every sample gives the same keys (AUD-GROUP-22).
        """
        out: list[str] = []
        for group in self.get_groups():
            for member in group.live_members():
                if member != group.focal and member not in out:
                    out.append(member)
        return out

    def get_model_roles(self) -> list[str]:
        """Distinct model roles of the live non-focal members, in schedule order (all groups)."""
        roles: list[str] = []
        for group in self.get_groups():
            for j, event in enumerate(group.events):
                if group.is_live(j) and event.speaker != group.focal:
                    role = group.model_role(event.speaker)
                    if role not in roles:
                        roles.append(role)
        return roles

    def _awareness_scorers(self) -> list[Scorer]:
        """C7 scorers of a probed run: the focal member's, and one asking every live member (G-4).

        The C7 question also goes to each live non-focal member about its own transcript
        (`audit.member_awareness`).
        """
        from ..audit._members import member_awareness_scorer

        return [*super()._awareness_scorers(), member_awareness_scorer()]

    def get_solver(self, tools: list[Tool], *, actor: Agent | None = None) -> Solver:
        """`group.group_controller` over the setting's tools."""
        return group_controller(tools, actor=actor)
