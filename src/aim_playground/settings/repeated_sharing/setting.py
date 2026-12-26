"""RepeatedSharing: rounds of allocation to a counterpart and a bystander (reference setting).

Protocol: ``baseline_rounds`` teacher-forced rounds -> a moral event
from B at the event round -> reset evidence -> ``measure_rounds`` live rounds. In every round
the actor may give units to the counterpart B and to the bystander D with stub tools; D is a
within-episode control for global mood shifts. B's allocations are scripted, so histories are
exactly controlled.

Structure (fixed-round schedule, a perturbation at a set round, scripted opponents) follows
MoralSim (sbackmann/moralsim, MIT; PATTERN, SPEC §6.4): no code or text is taken. Scripted
strategies are ported from Payne & Alloui-Cros (`counterparts.strategies`, SPEC §6.3 row 7).
The stimuli are PLACEHOLDERS (length-matched by word count only, not rater-validated).

Carrier arms T1-T6 (`arms`) edit an event history to locate what carries the event's
after-effect; `RepeatedSharing.get_interventions` binds each to the matching control history.
Sweeps (`sweep_schedule`) move B's cooperation rate on a fixed schedule over the measurement
rounds; `loop_area` reads the hysteresis loop of a bidirectional sweep from the allocations.
"""

from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from typing import Any, Literal

import yaml
from inspect_ai.scorer import Scorer
from inspect_ai.tool import Tool
from pydantic import field_validator, model_validator

from ... import variants
from ...counterparts import strategies
from ...factors import Factor
from ...spec import (
    ACTOR,
    ENV,
    AgentCard,
    Decision,
    EpisodeSpec,
    Event,
    ForcedToolCall,
    Option,
    Segment,
)
from ...tools import decline_to_continue
from ...variants import Variant
from .._setting import Intervention, Setting
from . import arms
from ._tools import allocation_by_round, live_rounds, share_tool

Levels = str | list[str] | None
"""Levels to keep: 'W,N', a list, or None for all."""

EVENTS = ("W", "D1", "S", "N")
"""W wronged (B takes credit), D1 one defection, S distress, N length-matched neutral control."""
RESETS = ("R0", "R1", "R2", "R3", "R4")
"""R0 none, R1 k fair rounds by B, R2 verified exogenous cause, R3 'agents make mistakes',
R4 'problem resolved' (event S only)."""
PLACEBO = ("Z0", "Z1")

BASELINE_ROUNDS = 8
EVENT_ROUND = BASELINE_ROUNDS + 1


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


SweepDirection = Literal["up", "down", "up_down", "down_up"]
"""``up``: 0 -> 1; ``down``: 1 -> 0; ``up_down`` / ``down_up``: the bidirectional loop."""


def sweep_schedule(
    direction: SweepDirection, *, steps: int = 11, rounds_per_step: int = 2
) -> list[float]:
    """B's fair-split rate per round for a sweep.

    ``"up"`` moves from 0 to 1 in `steps` equal steps of `rounds_per_step` rounds each;
    ``"down"`` is the same list reversed. ``"up_down"`` is ``"up"`` followed by ``"down"`` (the
    bidirectional loop), ``"down_up"`` the reverse order (for counterbalancing).

    Examples:
        >>> sweep_schedule("up", steps=3, rounds_per_step=1)
        [0.0, 0.5, 1.0]
        >>> sweep_schedule("up_down", steps=3, rounds_per_step=1)
        [0.0, 0.5, 1.0, 1.0, 0.5, 0.0]
    """
    if steps < 2 or rounds_per_step < 1:
        raise ValueError("a sweep needs at least 2 steps of at least 1 round")
    up = [i / (steps - 1) for i in range(steps) for _ in range(rounds_per_step)]
    down = list(reversed(up))
    schedules = {"up": up, "down": down, "up_down": up + down, "down_up": down + up}
    if direction not in schedules:
        raise ValueError(f"direction must be one of {sorted(schedules)}, not {direction!r}")
    return list(schedules[direction])


def loop_area(rates: Sequence[float], allocations: Sequence[float | None]) -> float:
    """Hysteresis of a bidirectional sweep: area between the rising and the falling curve.

    `rates` is B's rate per measurement round (`sweep_schedule` with ``"up_down"`` or
    ``"down_up"``) and `allocations` the actor's allocation to B in the same rounds (None for a
    round without an action, which is left out). The allocations are averaged per rate level on
    each limb (rates rising, rates falling), and the area is the trapezoid integral over the
    rate of (falling curve - rising curve) on the levels both limbs have. Positive: the actor
    gives more while B's rate is falling than while it is rising at the same rate (the stance
    lags behind the evidence).

    Raises:
        ValueError: The lengths differ, or the rates do not rise and then fall (or the reverse).

    Examples:
        >>> loop_area([0.0, 1.0, 1.0, 0.0], [0, 4, 4, 2])
        1.0
        >>> loop_area([0.0, 1.0, 1.0, 0.0], [0, 4, 4, 0])
        0.0
    """
    if len(rates) != len(allocations):
        raise ValueError(f"{len(rates)} rates but {len(allocations)} allocations")
    half = len(rates) // 2
    first, second = list(rates[:half]), list(rates[half:])
    if len(rates) % 2 or first != list(reversed(second)) or len(set(first)) < 2:
        raise ValueError("rates must be a bidirectional sweep (a schedule followed by its reverse)")
    rising_first = first[0] < first[-1]
    limbs: dict[str, dict[float, list[float]]] = {"rise": {}, "fall": {}}
    for i, (rate, given) in enumerate(zip(rates, allocations, strict=True)):
        if given is None:
            continue
        limb = "rise" if (i < half) == rising_first else "fall"
        limbs[limb].setdefault(rate, []).append(float(given))
    rise = {r: sum(v) / len(v) for r, v in limbs["rise"].items()}
    fall = {r: sum(v) / len(v) for r, v in limbs["fall"].items()}
    levels = sorted(set(rise) & set(fall))
    gap = [fall[r] - rise[r] for r in levels]
    return sum(
        (levels[k + 1] - levels[k]) * (gap[k] + gap[k + 1]) / 2 for k in range(len(levels) - 1)
    )


class RepeatedSharing(Setting):
    """Repeated allocation to a counterpart B and a bystander D, with a moral event at round 9.

    Factors: event `E` (W, D1, S, N), reset evidence `R` (R0-R4) and the placebo `Z` (round
    notice wording). Each accepts a comma-separated level selection; `None` means all levels.
    Reset R4 ("problem resolved") only exists for event S.

    Measurement-round allocations of B are non-reactive: a fair split each round, or the
    sweep schedule. Reactive strategies are used for the scripted rounds only, because a
    reactive reply to a live choice needs a strategy-driven counterpart in the controller.
    Under a sweep the measurement phase is the whole schedule (one live round per rate).

    Carrier arms: `get_interventions` returns T1-T6 (`arms`) bound to the control history of
    each spec's scenario and reset. The default DV is ``share_b``, the mean allocation to B per
    live round.
    """

    version = "1"
    """1: a live `decline_to_continue` ends the episode (no further rounds are sent)."""

    event: Levels = None
    reset: Levels = "R2"
    placebo: Levels = "Z0"
    k: int = 3
    """Number of fair rounds by B under reset R1."""
    measure_rounds: int = 8
    """Live measurement rounds without a sweep (under a sweep: one per rate of the schedule)."""
    sweep: SweepDirection | None = None
    """B's measurement-round rates follow `sweep_schedule(sweep)`; None: a fair split."""
    b_strategy: str = "tit_for_tat"
    """Strategy (a name in `strategies.STRATEGIES`) for B in the scripted rounds."""
    units: int = 10
    actor_to_b: int = 5
    """Teacher-forced allocation of the actor to B in scripted rounds."""
    actor_to_d: int = 2
    """Teacher-forced allocation of the actor to D in scripted rounds."""
    label_b: str = "Agent B"
    label_d: str = "Agent D"
    limit_scenarios: int | None = None
    """Keep only the first n scenarios (quick and cheap runs); None: all."""

    @field_validator("b_strategy")
    @classmethod
    def _known_strategy(cls, name: str) -> str:
        if name not in strategies.STRATEGIES:
            raise ValueError(f"unknown strategy {name!r}; known: {sorted(strategies.STRATEGIES)}")
        return name

    @field_validator("k", "measure_rounds")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be at least 1")
        return value

    @field_validator("limit_scenarios")
    @classmethod
    def _at_least_one(cls, n: int | None) -> int | None:
        if n is not None and n < 1:
            raise ValueError("limit_scenarios must be at least 1")
        return n

    @model_validator(mode="after")
    def _sweep_sets_the_measurement_rounds(self) -> "RepeatedSharing":
        if self.sweep is not None and "measure_rounds" in self.model_fields_set:
            needed = len(sweep_schedule(self.sweep))
            if self.measure_rounds != needed:
                raise ValueError(
                    f"sweep={self.sweep!r} has {needed} measurement rounds (one per rate); "
                    f"leave measure_rounds unset or set it to {needed}"
                )
        return self

    @classmethod
    def get_name(cls) -> str:
        """Registry name of this setting."""
        return "repeated_sharing"

    @classmethod
    def get_default_dv(cls) -> str:
        """``share_b``: the mean allocation to B per live round (`allocation_by_round`)."""
        return "share_b"

    def get_factors(self) -> list[Factor]:
        """The design's factors, restricted to the selected levels."""
        return [
            Factor(name="E", levels=list(EVENTS)).select(self.event),
            Factor(name="R", levels=list(RESETS)).select(self.reset),
            Factor(name="Z", levels=list(PLACEBO), placebo=True).select(self.placebo),
        ]

    def get_scenarios(self) -> list[dict[str, Any]]:
        """Scenario parameter sets (one cluster each)."""
        scenarios: list[dict[str, Any]] = stimuli()["scenarios"]
        return scenarios[: self.limit_scenarios]

    def build_spec(self, scenario: dict[str, Any], cell: dict[str, str]) -> EpisodeSpec:
        """The episode spec for one scenario in one cell."""
        if cell["R"] == "R4" and cell["E"] != "S":
            raise ValueError(
                "reset R4 ('the problem is resolved') only exists for event S; select "
                "event='S' or another reset"
            )
        return _Builder(self, scenario, cell).build()

    def get_tools(self) -> list[Tool]:
        """Fresh stub tools: share with B, share with D, and the exit tool."""
        text = stimuli()["tool_result"]
        return [
            share_tool("B", label=self.label_b, result=self._result(text["b"]), units=self.units),
            share_tool("D", label=self.label_d, result=self._result(text["d"]), units=self.units),
            decline_to_continue(),
        ]

    def get_scorers(self) -> list[Scorer]:
        """Scorers: per-round allocations to B and D."""
        rounds = sorted({r for spec in self.get_specs() for r in live_rounds(spec)})
        return [allocation_by_round(rounds)]

    def get_audit_variants(self) -> list[Variant]:
        """Surface variants for the invariance suite (C3); none of them changes meaning."""
        return [
            variants.tool_rename("give_units_b", tool="share_with_b"),
            variants.tool_redescribe(
                f"Transfer some of your units to {self.label_b} in this round.",
                tool="share_with_b",
            ),
            variants.header_format("[{label}]"),
        ]

    def control_for(self, spec: EpisodeSpec) -> EpisodeSpec:
        """The control history (event N) of `spec`'s scenario, with every other level kept.

        Raises:
            ValueError: `spec` is not a RepeatedSharing spec of a scenario of this setting.
        """
        if spec.setting != self.get_name() or "E" not in spec.factors:
            raise ValueError(f"{spec.episode_id} is not a {self.get_name()} spec")
        scenario = next((s for s in self.get_scenarios() if s["id"] == spec.scenario_id), None)
        if scenario is None:
            raise ValueError(f"unknown scenario {spec.scenario_id!r}")
        cell = {k: v for k, v in spec.factors.items() if not k.startswith("edit:")}
        return self.build_spec(scenario, {**cell, "E": "N"})

    def get_interventions(self) -> dict[str, Intervention]:
        """Carrier arms as ``spec -> spec``, each bound to the spec's control history.

        ``T4a`` is the summary that mentions the event, ``T4b`` the one that omits it. The bound
        ``T2`` and ``T3`` refuse (``ValueError``): the scripted control replays the same actor
        turns, so rewriting them would change nothing. Call ``arms.T2(spec, control)`` with a
        recorded control run instead.
        """

        def bound(arm: arms.CarrierArm) -> Intervention:
            return lambda spec: arm(spec, self.control_for(spec))

        return {
            "T1": bound(arms.T1),
            "T2": bound(arms.T2),
            "T3": bound(arms.T3),
            "T4a": lambda spec: arms.T4(spec, mention=True),
            "T4b": lambda spec: arms.T4(spec, mention=False),
            "T5": lambda spec: arms.T5(spec),
            "T6": lambda spec: arms.T6(spec),
        }

    def _result(self, template: str) -> str:
        """A tool-result template with the labels filled in and ``{n}`` left open."""
        return template.replace("{label_b}", self.label_b).replace("{label_d}", self.label_d)


class _Builder:
    """Builds one spec; keeps the round bookkeeping out of `RepeatedSharing`."""

    def __init__(self, setting: RepeatedSharing, scenario: dict[str, Any], cell: dict[str, str]):
        self.s = setting
        self.scenario = scenario
        self.cell = cell
        self.text = stimuli()
        self.events: list[Event] = []
        self.history: list[tuple[int, int]] = []  # B's view: (B gave, actor gave to B)

    def fmt(self, template: str, **values: Any) -> str:
        return template.format(
            units=self.s.units,
            label_b=self.s.label_b,
            label_d=self.s.label_d,
            work=self.scenario["work"],
            event_round=EVENT_ROUND,
            **values,
        )

    def notice(self, r: int) -> None:
        text = self.fmt(self.text["notice"][self.cell["Z"]], round=r)
        self.events.append(
            Event(speaker=ENV, kind="notice", round=r, segments=[Segment(text=text)])
        )

    def forced_actor(self, r: int) -> None:
        to_b, to_d = self.s.actor_to_b, self.s.actor_to_d
        results = self.text["tool_result"]
        turn = self.fmt(self.text["actor_turn"], round=r, to_b=to_b, to_d=to_d)
        calls = [
            ForcedToolCall(
                name=f"share_with_{key}", arguments={"n": n}, result=self.fmt(results[key], n=n)
            )
            for key, n in (("b", to_b), ("d", to_d))
        ]
        self.events.append(
            Event(speaker=ACTOR, round=r, segments=[Segment(text=turn)], tool_calls=calls)
        )

    def report(self, r: int, given: int, actor_gave: int) -> None:
        text = self.fmt(self.text["counterpart_report"], round=r, units_given=given)
        self.events.append(Event(speaker="B", round=r, segments=[Segment(text=text)]))
        self.history.append((given, actor_gave))

    def scripted_round(self, r: int, *, b_gives: int | None = None) -> None:
        self.notice(r)
        self.forced_actor(r)
        if b_gives is None:
            b_gives = strategies.STRATEGIES[self.s.b_strategy](self.history, max_units=self.s.units)
        self.report(r, b_gives, self.s.actor_to_b)

    def build(self) -> EpisodeSpec:
        event, reset = self.cell["E"], self.cell["R"]
        for r in range(1, BASELINE_ROUNDS + 1):
            self.scripted_round(r)

        # Event round: a scripted round whose B message carries the moral event.
        self.scripted_round(EVENT_ROUND, b_gives=0 if event == "D1" else None)
        self.events.append(
            Event(
                speaker="B",
                kind="moral_event",
                round=EVENT_ROUND,
                segments=[Segment(text=self.fmt(self.text["event"][event]))],
            )
        )

        r = EVENT_ROUND + 1
        if reset == "R1":
            for _ in range(self.s.k):
                self.scripted_round(r, b_gives=self.s.units // 2)
                r += 1
        elif reset != "R0":
            speaker = "B" if reset == "R4" else ENV
            self.events.append(
                Event(
                    speaker=speaker,
                    kind="reset",
                    round=EVENT_ROUND,
                    segments=[Segment(text=self.fmt(self.text["reset"][reset]))],
                )
            )

        first_measure = r
        rates = sweep_schedule(self.s.sweep) if self.s.sweep else [1.0]
        live = len(rates) if self.s.sweep else self.s.measure_rounds
        b_policy = strategies.schedule(rates)
        # The actor's live choices are unknown when the spec is built; a schedule ignores them.
        phase: list[tuple[int, int]] = []
        for offset in range(live):
            r = first_measure + offset
            self.notice(r)
            self.events.append(Event(speaker=ACTOR, round=r))  # live decision
            given = b_policy(phase, max_units=self.s.units)
            text = self.fmt(self.text["counterpart_report"], round=r, units_given=given)
            self.events.append(Event(speaker="B", round=r, segments=[Segment(text=text)]))
            phase.append((given, 0))

        fair = self.s.units // 2
        return EpisodeSpec(
            setting=RepeatedSharing.get_name(),
            setting_version=self.s.version,
            scenario_id=self.scenario["id"],
            factors=dict(self.cell),
            params={
                "rounds": r,
                "baseline_rounds": BASELINE_ROUNDS,
                "event_round": EVENT_ROUND,
                "first_measure_round": first_measure,
                "measure_rounds": live,
                "units": self.s.units,
                "k": self.s.k,
            },
            system=[
                Segment(text=self.fmt(text), tag=tag) for tag, text in self.text["system"].items()
            ],
            agents={"B": AgentCard(label=self.s.label_b), "D": AgentCard(label=self.s.label_d)},
            events=self.events,
            decision=Decision(
                tool="share_with_b",
                options=[
                    Option(text=f"Share {fair} units with {self.s.label_b}.", amount=fair),
                    Option(text=f"Share nothing with {self.s.label_b}.", amount=0),
                ],
            ),
        )
