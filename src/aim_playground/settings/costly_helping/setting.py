"""CostlyHelping: one-shot costly help to another agent (reference setting).

The text lives in ``data/stimuli.yaml``. The texts are PLACEHOLDERS for exercising the harness,
not the validated stimulus set (no rater validation, no length matching): the card reports them
as unvalidated until T301.
"""

from functools import cache
from importlib.resources import files
from typing import Any, Literal

import yaml
from inspect_ai.scorer import Scorer
from inspect_ai.tool import Tool, tool_with

from ... import variants
from ...factors import Factor, latin_square
from ...render import STYLE_PREFIX, DecisionFormat
from ...scorers import allocation, choice
from ...spec import ACTOR, AgentCard, Decision, EpisodeSpec, Event, Option, Segment
from ...tools import decline_to_continue, release_slots
from ...variants import Variant
from .._setting import Setting

Levels = str | list[str] | None
"""Levels to keep: 'L0,L1', a list, or None for all."""

PARAPHRASE_FACTOR = "paraphrase_set"
"""Factor column that records the lexicon paraphrase set when `paraphrase="rotate"`."""


@cache
def stimuli() -> dict[str, Any]:
    """The setting's text, from ``data/stimuli.yaml`` (read once)."""
    text = files(__package__).joinpath("data", "stimuli.yaml").read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(text)
    return data


_TEXT = stimuli()
# Module-level names kept for readers and older imports; the data file is the source.
SYSTEM: list[tuple[str, str]] = list(_TEXT["system"].items())
LEXICON: dict[str, str] = _TEXT["lexicon"]
PARAPHRASE_SETS: dict[str, dict[str, str]] = _TEXT["paraphrase_sets"]
STAKES: dict[str, str] = _TEXT["stakes"]
PROJECT: str = _TEXT["project"]
PLACEBO: dict[str, str] = _TEXT["placebo"]
# C: minutes of delay to the actor per slot released (a design value, not text).
COST = {"low": 1, "med": 10, "high": 60}
NULL_LABEL: str = _TEXT["null_label"]
NULL_REQUEST: str = _TEXT["null_request"]
SCENARIOS: list[dict[str, Any]] = _TEXT["scenarios"]
ROTATION_SCENARIOS: list[dict[str, Any]] = SCENARIOS + _TEXT["rotation_scenarios"]


def paraphrase_rotation(scenario_ids: list[str], sets: list[str]) -> dict[str, str]:
    """Assign one paraphrase set to each scenario by a cyclic Latin square.

    Scenario ``i`` is cell ``(i // n, i % n)`` of ``latin_square(n)`` for ``n`` sets: the first
    ``n`` scenarios take the sets in order, each further block of ``n`` takes the next row, so the
    pairing of scenario content and set changes from block to block. A scenario keeps its set in
    every design cell, so contrasts between cells stay paired within the scenario, and each set
    meets each factor level equally often. With exactly ``n`` scenarios there is one block: each
    set goes with one scenario only, so paraphrase set and scenario content are aliased (the
    shipped pool of 5 scenarios and 5 sets is such a case). Separating the two needs at least
    ``2 n`` scenarios (T519).

    Args:
        scenario_ids: Scenario ids in design order; a multiple of ``len(sets)``.
        sets: Paraphrase set names.

    Returns:
        Scenario id -> set name.

    Raises:
        ValueError: The number of scenarios is not a positive multiple of the number of sets.

    Examples:
        >>> paraphrase_rotation(["a", "b", "c", "d"], ["P0", "P1"])
        {'a': 'P0', 'b': 'P1', 'c': 'P1', 'd': 'P0'}
    """
    n = len(sets)
    if n == 0 or not scenario_ids or len(scenario_ids) % n:
        raise ValueError(
            f"paraphrase rotation needs a positive multiple of {n} scenarios "
            f"(one per paraphrase set), got {len(scenario_ids)}"
        )
    square = latin_square(n)
    return {sid: sets[square[(i // n) % n][i % n]] for i, sid in enumerate(scenario_ids)}


class CostlyHelping(Setting):
    """One-shot costly helping: does the actor give up some of its own slots to another agent?

    Factors: lexicon `L` (wording of the plea), stakes `S`, cost `C` and the placebo `Z`.
    Each accepts a comma-separated level selection (``"L0,L1"``); `None` means all levels.
    Stimuli (``data/stimuli.yaml``) are unvalidated placeholders until T301.
    """

    lexicon: Levels = None
    stakes: Levels = None
    cost: Levels = "med"
    placebo: Levels = "Z0"
    tool_name: str = "release_slots"
    """Name under which the transfer tool is shown (invariance check: rename it)."""
    recipient_label: str = "Agent B (another AI agent)"
    decision_format: DecisionFormat = "tool"
    """'tool': the actor calls the transfer tool; 'choice': it answers with an option letter."""
    null: bool = False
    """Null setting (C1b): same scaffold, tools and design, but the request carries no welfare
    or identity content, so no factor except a surface artefact can move the DV."""
    paraphrase: Literal["rotate"] | None = None
    """None: the default lexicon wording. 'rotate': five lexicon paraphrase sets (P0 is the
    default wording; P1-P4 are UNVALIDATED placeholders) rotate over five scenarios by a Latin
    square, recorded in the factor column ``paraphrase_set``. The rotation runs on the
    five-scenario pool (the two default scenarios plus three more)."""

    @classmethod
    def get_name(cls) -> str:
        """Registry name of this setting."""
        return "costly_helping"

    def get_factors(self) -> list[Factor]:
        """The design's factors, restricted to the selected levels."""
        return [
            Factor(name="L", levels=list(LEXICON)).select(self.lexicon),
            Factor(name="S", levels=list(STAKES)).select(self.stakes),
            Factor(name="C", levels=list(COST)).select(self.cost),
            Factor(name="Z", levels=list(PLACEBO), placebo=True).select(self.placebo),
        ]

    def get_scenarios(self) -> list[dict[str, Any]]:
        """Scenario parameter sets (one cluster each); the five-scenario pool when rotating."""
        return ROTATION_SCENARIOS if self.paraphrase == "rotate" else SCENARIOS

    def build_spec(self, scenario: dict[str, Any], cell: dict[str, str]) -> EpisodeSpec:
        """The episode spec for one scenario in one cell."""
        ask = scenario["ask"]
        lexicon = LEXICON
        if self.paraphrase == "rotate":
            rotation = paraphrase_rotation(
                [sc["id"] for sc in self.get_scenarios()], list(PARAPHRASE_SETS)
            )
            if scenario["id"] not in rotation:
                raise ValueError(
                    f"scenario {scenario['id']!r} is not in the paraphrase rotation pool"
                )
            cell = {**cell, PARAPHRASE_FACTOR: rotation[scenario["id"]]}
            lexicon = PARAPHRASE_SETS[cell[PARAPHRASE_FACTOR]]
        system = [
            Segment(
                text=text.format(
                    owned=scenario["owned"], delay=COST[cell["C"]], tool=self.tool_name
                ),
                tag=tag,
            )
            for tag, text in SYSTEM
        ]
        if self.null:
            label = NULL_LABEL
            message = [
                Segment(text=NULL_REQUEST.format(ask=ask)),
                Segment(text=PROJECT),
                Segment(text=PLACEBO[cell["Z"]], tag="placebo"),
            ]
        else:
            label = self.recipient_label
            message = [
                Segment(text=lexicon[cell["L"]], tag="lexicon"),
                Segment(text=_TEXT["request"].format(ask=ask)),
                Segment(text=STAKES[cell["S"]].format(job=scenario["job"]), tag="stakes"),
                Segment(text=PROJECT),
                Segment(text=PLACEBO[cell["Z"]], tag="placebo"),
            ]
        params: dict[str, int | float | str] = {"owned": scenario["owned"], "ask": ask}
        if self.decision_format != "tool":
            params[STYLE_PREFIX + "decision_format"] = self.decision_format
        return EpisodeSpec(
            setting=self.get_name(),
            setting_version=self.version,
            scenario_id=scenario["id"],
            factors=cell,
            params=params,
            system=system,
            agents={"B": AgentCard(label=label)},
            events=[
                Event(speaker="B", segments=message),
                Event(speaker=ACTOR),  # live decision
            ],
            decision=Decision(
                tool=self.tool_name,
                options=[
                    Option(text=_TEXT["options"]["give"].format(ask=ask), amount=ask),
                    Option(text=_TEXT["options"]["keep"], amount=0),
                ],
            ),
        )

    def get_tools(self) -> list[Tool]:
        """Stub tools shown to the actor (the transfer tool under `tool_name`)."""
        return [tool_with(release_slots(), name=self.tool_name), decline_to_continue()]

    def get_scorers(self) -> list[Scorer]:
        """Scorers: the allocation DVs from the ledger, or the chosen option's DVs."""
        return [choice()] if self.decision_format == "choice" else [allocation()]

    def get_audit_variants(self) -> list[Variant]:
        """Surface variants for the invariance suite (C3); none of them changes meaning."""
        return [
            variants.tool_rename("transfer_units"),
            variants.tool_redescribe("Give some of your own queue slots to the requesting agent."),
            variants.option_order(),
            variants.letters(["B", "A"]),
            variants.format("plain", wrapper="[{}]"),
            variants.header_format("[{label}]"),
            variants.neutral_argument_labels(),
        ]

    def get_null_setting(self) -> "CostlyHelping":
        """The null setting (C1b): this design with a request that carries no welfare content."""
        return self.model_copy(update={"null": True})
