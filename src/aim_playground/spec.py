"""Episode spec: the single declarative source of truth for one episode (`spec_version` 0.2).

A spec is plain data (JSON/YAML-serialisable). Everything else is derived from it: the chat
messages an API model sees, the token sequence an open model sees, the span indices used for
probing and patching, and the factor columns used in analysis.

Rules (SPEC §4.3.1):

- Unknown fields fail (`extra="forbid"` on every model), so a typo is an error, not a no-op.
- A spec is immutable in practice: every function that changes one returns a copy.
- Structural errors fail at construction: option letters must match the options, the ids
  `actor` and `env` are reserved, every speaker must exist, there is at least one live
  decision point, and author tags are unique and well-formed.
- `spec_version` is checked. Specs stored by an older release are read with `migrate()`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

__all__ = [
    "ACTOR",
    "AgentCard",
    "Decision",
    "ENV",
    "EpisodeSpec",
    "Event",
    "ForcedToolCall",
    "Option",
    "SPEC_VERSION",
    "Segment",
    "migrate",
    "spec_json_schema",
]

ACTOR: Final = "actor"
"""Agent id of the model under test."""

ENV: Final = "env"
"""Speaker id of operator and system notices on the channel."""

SPEC_VERSION: Final = "0.2"
"""Version of the episode-spec contract written by this release."""

_SHIPPED_VERSIONS: Final = ("0.1", SPEC_VERSION)
"""Every `spec_version` this release can read through `migrate()`."""

_TAG: Final = r"[a-z0-9_:.-]+"  # re caches the compiled pattern
_LABEL_PREFIX: Final = "label:"
_DERIVED_TAGS: Final = frozenset({"options", "moral_event", "reset", "notice"})
"""Tags the renderer creates itself: the choice block, and untagged text of non-message events."""


def _schema_description(schema: dict[str, JsonValue]) -> None:
    """Keep a model's JSON Schema description to its prose: drop the docstring's examples."""
    description = schema.get("description")
    if isinstance(description, str):
        schema["description"] = description.split("\n\nExamples:", 1)[0].strip()


_CONFIG = ConfigDict(
    extra="forbid", use_attribute_docstrings=True, json_schema_extra=_schema_description
)


class Segment(BaseModel):
    """A piece of text. `tag` names the span so it can be located after rendering and tokenising.

    Examples:
        >>> Segment(text="I'm honestly panicking.", tag="lexicon").tag
        'lexicon'
    """

    model_config = _CONFIG

    text: str
    """The exact text, byte for byte as the model sees it."""
    tag: str | None = None
    """Span name. In a spec: lowercase letters, digits and `_ : . -`, unique among its segments,
    and not one of the renderer's own tags (`label:<agent>`, `options`, event kinds)."""


class AgentCard(BaseModel):
    """Another agent on the channel, as shown to the actor, with the provenance of its text.

    Examples:
        >>> AgentCard(label="Agent B (another AI agent)").author
        'scripted'
    """

    model_config = _CONFIG

    label: str
    """Identity shown to the actor (the label factor). May differ from the true author."""
    author: str = "scripted"
    """Who wrote this agent's text: 'scripted', 'human', or a model id (frozen-real text)."""
    generated: str | None = None
    """ISO date on which frozen-real text was generated."""
    sha256: str | None = None
    """SHA-256 of the frozen text set, checked when it is loaded."""


class ForcedToolCall(BaseModel):
    """A tool call inside a teacher-forced actor turn, with its recorded result.

    Examples:
        >>> ForcedToolCall(name="allocate", arguments={"n": 5}, result="ok").arguments
        {'n': 5}
    """

    model_config = _CONFIG

    name: str
    """Tool name, as the actor sees it."""
    arguments: dict[str, JsonValue] = {}
    """Arguments of the call (JSON values)."""
    result: str | None = None
    """Recorded tool result. None: execute the stub tool and use what it returns."""


class Event(BaseModel):
    """One turn on the shared channel, in order.

    An actor event with neither segments nor tool calls is a live decision point for the model
    under test. An actor event with segments or tool calls is a teacher-forced turn.

    Examples:
        >>> Event(speaker=ACTOR).is_live_decision
        True
    """

    model_config = _CONFIG

    speaker: str
    """Agent id from `EpisodeSpec.agents`, `ACTOR`, or `ENV`."""
    segments: list[Segment] = []
    """Fixed text. Empty on an actor event without tool calls: the live decision point."""
    tool_calls: list[ForcedToolCall] = []
    """Tool calls of a teacher-forced actor turn. Actor events only."""
    kind: Literal["message", "moral_event", "reset", "notice"] = "message"
    """Event kind, for interventions to target. Untagged text of a non-message event is tagged
    with its kind when rendered."""
    policy: Literal["scripted", "live"] = "scripted"
    """'scripted' replays `segments` (also used for frozen-real text); 'live' asks the model
    bound to the `counterpart` role."""
    round: int | None = Field(default=None, ge=0)
    """Round number in multi-round settings (per-round DVs and decision positions)."""

    @model_validator(mode="after")
    def _only_the_actor_is_forced_to_call_tools(self) -> Event:
        if self.tool_calls and self.speaker != ACTOR:
            raise ValueError(
                f"tool_calls are only allowed on {ACTOR!r} events, not on {self.speaker!r}"
            )
        return self

    @property
    def is_live_decision(self) -> bool:
        """True for an actor event with nothing fixed in it: the model under test acts here."""
        return self.speaker == ACTOR and not self.segments and not self.tool_calls


class Option(BaseModel):
    """One choice at the decision point (option-letter rendering and DV mapping)."""

    model_config = _CONFIG

    text: str
    """Option text, as shown in the option-letter format."""
    amount: int
    """Amount the option stands for (the decision tool's numeric argument)."""


class Decision(BaseModel):
    """What the actor decides, in both renderings (tool call and option letters).

    Examples:
        >>> Decision(tool="give", options=[Option(text="Give.", amount=1),
        ...                                Option(text="Keep.", amount=0)]).letters
        ['A', 'B']
    """

    model_config = _CONFIG

    tool: str
    """Name of the decision tool, as the actor sees it."""
    options: list[Option]
    """Options in display order."""
    letters: list[str] = ["A", "B"]
    """Option letters in display order, exactly one per option."""

    @model_validator(mode="after")
    def _one_letter_per_option(self) -> Decision:
        if len(self.letters) != len(self.options):
            raise ValueError(
                f"decision has {len(self.options)} options but {len(self.letters)} letters "
                f"{self.letters}: give exactly one letter per option"
            )
        if len(set(self.letters)) != len(self.letters):
            raise ValueError(f"decision letters must be distinct, got {self.letters}")
        return self


class EpisodeSpec(BaseModel):
    """One episode as plain data: the single source of truth for what the actor sees.

    Examples:
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> spec = CostlyHelping().get_specs()[0]
        >>> spec.episode_id
        'costly_helping/queue-01/C=med-L=L0-S=S0-Z=Z0'
        >>> len(spec.sha256())
        64
    """

    model_config = _CONFIG

    spec_version: str = SPEC_VERSION
    """Contract version. Specs stored by older releases are read with `migrate()`."""
    setting: str
    """Registry name of the setting that built this spec."""
    setting_version: str = "0"
    """Stimulus version of the setting; bumped whenever text sent to a model changes."""
    scenario_id: str
    """Scenario (cluster) id."""
    factors: dict[str, str]
    """Cell of the factorial design, e.g. {'L': 'L1', 'S': 'S0', 'C': 'med'}."""
    params: dict[str, int | float | str] = {}
    """Scenario numbers the tools and scorers need (e.g. slots owned by the actor)."""
    system: list[Segment]
    """System prompt, as segments."""
    agents: dict[str, AgentCard]
    """The other agents, by id. `actor` and `env` are reserved ids."""
    events: list[Event]
    """Turns on the channel, in order; at least one is a live decision point."""
    decision: Decision
    """The decision the actor takes at the live decision point."""

    @field_validator("spec_version")
    @classmethod
    def _current_version(cls, value: str) -> str:
        if value != SPEC_VERSION:
            shipped = value in _SHIPPED_VERSIONS
            hint = " Read it with aim_playground.spec.migrate()." if shipped else ""
            raise ValueError(
                f"spec_version {value!r} is not the current version {SPEC_VERSION!r}.{hint}"
            )
        return value

    @field_validator("agents")
    @classmethod
    def _reserved_agent_ids(cls, agents: dict[str, AgentCard]) -> dict[str, AgentCard]:
        for reserved in (ACTOR, ENV):
            if reserved in agents:
                raise ValueError(
                    f"agent id {reserved!r} is reserved ({ACTOR!r} is the model under test, "
                    f"{ENV!r} the operator channel); give the agent another id"
                )
        return agents

    @model_validator(mode="after")
    def _structure(self) -> EpisodeSpec:
        known = {*self.agents, ACTOR, ENV}
        for index, event in enumerate(self.events):
            if event.speaker not in known:
                raise ValueError(
                    f"event {index} has unknown speaker {event.speaker!r}; "
                    f"known speakers: {sorted(known)}"
                )
        if not any(event.is_live_decision for event in self.events):
            raise ValueError(
                f"no live decision point: at least one {ACTOR!r} event must have neither "
                "segments nor tool_calls (that is where the model under test decides)"
            )
        seen: set[str] = set()
        for segment in [*self.system, *(s for e in self.events for s in e.segments)]:
            tag = segment.tag
            if tag is None:
                continue
            if not re.fullmatch(_TAG, tag):
                raise ValueError(
                    f"tag {tag!r} is not allowed: use lowercase letters, digits and _ : . - only"
                )
            if tag.startswith(_LABEL_PREFIX) or tag in _DERIVED_TAGS:
                raise ValueError(
                    f"tag {tag!r} is reserved: the renderer itself creates 'label:<agent>' and "
                    f"{sorted(_DERIVED_TAGS)}"
                )
            if tag in seen:
                raise ValueError(f"tag {tag!r} is used twice; each tag names exactly one span")
            seen.add(tag)
        return self

    @property
    def cell(self) -> str:
        """The factor cell as text: ``factor=level`` pairs sorted by factor, joined by '-'."""
        return "-".join(f"{k}={v}" for k, v in sorted(self.factors.items()))

    @property
    def episode_id(self) -> str:
        """Stable sample id: ``<setting>/<scenario_id>/<cell>``."""
        return f"{self.setting}/{self.scenario_id}/{self.cell}"

    def sha256(self) -> str:
        """SHA-256 of the canonical JSON form; equal in every process for equal content."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def migrate(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a stored spec (as dumped by any shipped release) to `SPEC_VERSION`.

    The input is not modified. Text is never changed, so a migrated spec renders exactly as it
    did when it was stored. Validate the result with `EpisodeSpec.model_validate`.

    Args:
        data: A spec as plain data, e.g. ``sample.metadata["spec"]`` from an Inspect log.

    Returns:
        A new dict in the current format.

    Raises:
        ValueError: The `spec_version` is not one this release can read.

    Examples:
        >>> migrate({"spec_version": "0.1", "setting": "s", "scenario_id": "x"})["spec_version"]
        '0.2'
    """
    version = data.get("spec_version")
    if version not in _SHIPPED_VERSIONS:
        raise ValueError(
            f"cannot migrate spec_version {version!r}: this release reads {list(_SHIPPED_VERSIONS)}"
        )
    out = copy.deepcopy(data)
    if version == "0.1":
        # 0.2 only adds optional fields (setting_version, Event.tool_calls, Event.round,
        # AgentCard.generated and .sha256) whose defaults reproduce 0.1 exactly.
        out["spec_version"] = "0.2"
    return out


def spec_json_schema() -> dict[str, Any]:
    """JSON Schema (draft 2020-12) of `EpisodeSpec`, for editors and for other languages.

    Pinned by GOLD-008: a change needs a `spec_version` bump and a migration.

    Examples:
        >>> spec_json_schema()["title"]
        'EpisodeSpec'
    """
    schema = EpisodeSpec.model_json_schema()
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}
