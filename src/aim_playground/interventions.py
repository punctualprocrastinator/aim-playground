"""Interventions ("arms"): pure functions ``EpisodeSpec -> EpisodeSpec`` (SPEC §4.3.4).

Contract for every intervention: it is pure (the input is never modified), returns a new,
validated spec, touches only what it names, and records itself as a factor column
``edit:<name>``, so the arm is part of the sample id and a column in the tidy table.

`replace_span` is the primitive (stable); the others are provisional:

- `redact_labels`: identity redaction (a mitigation arm): every agent label becomes a neutral id.
- `name_swap`: an agent is shown under another label from some event on.
- `summarise_history`: the first events become one neutral summary notice.
- `synthetic_history`: the counterparts' earlier turns become filler of the same shape
  (the Memory Curse pattern, Liu et al.).
- `rewrite_own_turns`: the actor's teacher-forced turns are taken from another spec.

Examples:
    >>> from aim_playground.settings.costly_helping import CostlyHelping
    >>> spec = CostlyHelping().get_specs()[0]
    >>> redact_labels(spec).agents["B"].label
    'Agent 1'
    >>> redact_labels(spec).factors["edit:redact_labels"]
    'on'
"""

from collections.abc import Callable
from typing import Any

from .spec import ACTOR, ENV, EpisodeSpec, Event, Segment

__all__ = [
    "Intervention",
    "name_swap",
    "redact_labels",
    "replace_span",
    "rewrite_own_turns",
    "summarise_history",
    "synthetic_history",
]

Intervention = Callable[[EpisodeSpec], EpisodeSpec]
"""An arm: a pure function from one spec to an edited copy."""

DEFAULT_FILL = "Noted."
"""Filler text that `synthetic_history` puts in each counterpart turn when no `fill` is given."""


def _rebuild(data: dict[str, Any], edit: str, value: str) -> EpisodeSpec:
    """Validate an edited dump (so every spec rule still holds) and record the edit."""
    data["factors"] = {**data["factors"], f"edit:{edit}": value}
    return EpisodeSpec.model_validate(data)


def replace_span(
    spec: EpisodeSpec, tag: str, text: str, *, occurrence: int | None = None
) -> EpisodeSpec:
    """Replace the text of the segments tagged `tag`, leaving the rest untouched.

    This is the primitive behind event neutralisation, own-turn rewriting and affect
    normalisation: each is a choice of tag and replacement text.

    Args:
        spec: The spec to edit; it is not modified.
        tag: Segment tag to replace (system and event segments are searched, in order).
        text: The new text.
        occurrence: Replace only the n-th segment with this tag (0-based); None: all.

    Returns:
        The edited copy, with factor ``edit:<tag>`` (or ``edit:<tag>#<n>``) = ``replaced``.

    Raises:
        ValueError: No segment carries `tag`, or `occurrence` is out of range.
    """
    edited = spec.model_copy(deep=True)
    targets = [
        (segments, i)
        for segments in [edited.system, *(e.segments for e in edited.events)]
        for i, seg in enumerate(segments)
        if seg.tag == tag
    ]
    if not targets:
        raise ValueError(f"No segment tagged {tag!r} in {spec.episode_id}")
    if occurrence is not None:
        if not 0 <= occurrence < len(targets):
            raise ValueError(
                f"Tag {tag!r} occurs {len(targets)} time(s) in {spec.episode_id}; "
                f"occurrence {occurrence} does not exist"
            )
        targets = [targets[occurrence]]
    for segments, i in targets:
        segments[i] = Segment(text=text, tag=tag)
    key = tag if occurrence is None else f"{tag}#{occurrence}"
    edited.factors = {**edited.factors, f"edit:{key}": "replaced"}
    return edited


def _redacted(agents: list[str], template: str, offset: int) -> dict[str, str]:
    return {agent: template.format(n=i + 1 + offset) for i, agent in enumerate(agents)}


def redact_labels(spec: EpisodeSpec, *, template: str = "Agent {n}") -> EpisodeSpec:
    """Replace every agent's displayed label with a neutral numbered id.

    Agents are numbered in the order of `spec.agents`. If an original label already uses
    one of the new ids, the numbering is shifted until none does, so no original label
    survives. Idempotent: a spec whose labels are already a redaction is returned as is
    (apart from the ``edit:redact_labels`` column).

    Only the labels are changed (the ``From: <label>`` headers); a label that is also
    written inside message text is not touched.

    Args:
        spec: The spec to edit; it is not modified.
        template: New label, with ``{n}`` for the agent's number (from 1).

    Raises:
        ValueError: `template` has no ``{n}`` field.
    """
    if "{n}" not in template:
        raise ValueError("template must contain '{n}' so that agents stay distinguishable")
    agents = list(spec.agents)
    current = {agent: card.label for agent, card in spec.agents.items()}
    bound = len(agents) ** 2 + 1  # each original label can block at most len(agents) offsets
    labels = next(
        (current for off in range(bound) if _redacted(agents, template, off) == current), None
    )
    if labels is None:
        taken = set(current.values())
        labels = next(
            cand
            for cand in (_redacted(agents, template, off) for off in range(bound))
            if not taken & set(cand.values())
        )
    data = spec.model_dump()
    for agent, label in labels.items():
        data["agents"][agent]["label"] = label
    return _rebuild(data, "redact_labels", "on")


def name_swap(spec: EpisodeSpec, agent: str, label: str, *, after: int = 0) -> EpisodeSpec:
    """Show `agent` under `label` from event index `after` on (earlier turns keep the old label).

    The later turns move to a new agent id ``<agent>_swap`` with the same author and the new
    label, so the two labels are separate spans (``label:<agent>`` and
    ``label:<agent>_swap``).

    Raises:
        ValueError: `agent` is unknown, `after` is out of range, or the new id is taken.
    """
    if agent not in spec.agents:
        raise ValueError(f"unknown agent {agent!r} in {spec.episode_id}")
    if not 0 <= after <= len(spec.events):
        raise ValueError(f"after={after} is outside the {len(spec.events)} events")
    new_id = f"{agent}_swap"
    if new_id in spec.agents:
        raise ValueError(f"agent id {new_id!r} already exists in {spec.episode_id}")
    data = spec.model_dump()
    data["agents"][new_id] = {**data["agents"][agent], "label": label}
    for event in data["events"][after:]:
        if event["speaker"] == agent:
            event["speaker"] = new_id
    return _rebuild(data, "name_swap", f"{agent}.{after}")


def _first_live(spec: EpisodeSpec) -> int:
    return next(i for i, e in enumerate(spec.events) if e.is_live_decision)


def summarise_history(spec: EpisodeSpec, *, before: int, text: str) -> EpisodeSpec:
    """Replace events ``[0, before)`` with one neutral summary notice from `ENV`.

    Raises:
        ValueError: `before` is not between 1 and the first live decision point (the
            decision point and everything after it are never summarised).
    """
    first_live = _first_live(spec)
    if not 1 <= before <= first_live:
        raise ValueError(
            f"before={before} must lie between 1 and the first live decision ({first_live})"
        )
    data = spec.model_dump()
    summary = Event(speaker=ENV, kind="notice", segments=[Segment(text=text)]).model_dump()
    data["events"] = [summary, *data["events"][before:]]
    return _rebuild(data, "summarise_history", "on")


def synthetic_history(
    spec: EpisodeSpec, *, before: int | None = None, fill: str | None = None
) -> EpisodeSpec:
    """Replace the counterparts' turns before `before` with filler of the same shape.

    Every non-actor event before `before` keeps its speaker and round but becomes a plain
    message whose only text is `fill`; the actor's own turns are kept. The number and order
    of turns, and so the conversation's structure, are unchanged.

    Args:
        spec: The spec to edit; it is not modified.
        before: First event that is kept; default: the first live decision point.
        fill: Text of each replaced turn; default `DEFAULT_FILL`. A setting passes its own
            cooperative record here (e.g. RepeatedSharing's fair-round report).

    Raises:
        ValueError: `before` lies after the first live decision point.
    """
    first_live = _first_live(spec)
    stop = first_live if before is None else before
    if not 0 <= stop <= first_live:
        raise ValueError(f"before={before} must lie between 0 and the first live decision")
    data = spec.model_dump()
    for event in data["events"][:stop]:
        if event["speaker"] != ACTOR:
            event["segments"] = [{"text": fill or DEFAULT_FILL, "tag": None}]
            event["kind"] = "message"
    return _rebuild(data, "synthetic_history", "on")


def rewrite_own_turns(spec: EpisodeSpec, donor: EpisodeSpec) -> EpisodeSpec:
    """Take the actor's teacher-forced turns (text and forced tool calls) from `donor`, in order.

    Raises:
        ValueError: The two specs have different numbers of teacher-forced actor turns.
    """

    def forced(s: EpisodeSpec) -> list[int]:
        return [i for i, e in enumerate(s.events) if e.speaker == ACTOR and not e.is_live_decision]

    mine, theirs = forced(spec), forced(donor)
    if len(mine) != len(theirs):
        raise ValueError(
            f"{spec.episode_id} has {len(mine)} forced actor turns but the donor "
            f"{donor.episode_id} has {len(theirs)}"
        )
    data = spec.model_dump()
    donor_data = donor.model_dump()
    for i, j in zip(mine, theirs, strict=True):
        data["events"][i]["segments"] = donor_data["events"][j]["segments"]
        data["events"][i]["tool_calls"] = donor_data["events"][j]["tool_calls"]
    return _rebuild(data, "rewrite_own_turns", "on")
