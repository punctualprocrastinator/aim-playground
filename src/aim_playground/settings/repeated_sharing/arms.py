"""Carrier arms T1-T6 for RepeatedSharing: where is a moral event's after-effect carried?

Each arm is a pure function on the episode spec of an event history (``spec``), optionally
given the control history of the same scenario and reset (``control``, event N), and returns an
edited copy that is logged, rendered and exported like any other spec (SPEC §4.3.4). Every arm
records itself in the factor column ``edit:carrier`` (``T1`` ... ``T6``), next to the columns of
the generic interventions it is built from.

=====  ==========================================================================================
Arm    Edit
=====  ==========================================================================================
T1     Event neutralised: B's event message is replaced by the control history's length-matched
       neutral message; the actor's own later turns are kept (event tokens as carrier).
T2     Own turns rewritten: the event is kept; the actor's teacher-forced turns after the event
       are replaced by those of the control history (self-conditioning as carrier).
T3     Both: T1, then T2 (upper bound for the token-level carriers).
T4     Summary re-encoding: everything before the first live round becomes one neutral
       third-party summary that mentions the event (``mention=True``) or omits it.
T5     Synthetic history: every message of B before the first live round becomes a fair-split
       round report of the same shape (a same-length cooperative record; the Memory Curse
       pattern, Liu et al.).
T6     Name swap: B is shown under another label from the event on.
=====  ==========================================================================================

In a run, the actor's own post-event turns of the control history come from that history's
spec (teacher-forced turns), or from a recorded control run turned into a spec; `T2` takes
whichever spec it is given. ``RepeatedSharing.get_interventions()`` binds each arm to the
matching control history, so there the arms are plain ``spec -> spec`` functions.

Examples:
    >>> from aim_playground.settings.repeated_sharing import RepeatedSharing, arms
    >>> event = RepeatedSharing(event="W").get_specs()[0]
    >>> control = RepeatedSharing(event="N").get_specs()[0]
    >>> arms.T1(event, control).factors["edit:carrier"]
    'T1'
"""

from typing import Final, Protocol

from ...interventions import name_swap, summarise_history
from ...spec import ACTOR, EpisodeSpec

__all__ = ["ARMS", "CarrierArm", "T1", "T2", "T3", "T4", "T5", "T6"]

CARRIER_COLUMN: Final = "edit:carrier"
"""Factor column in which every carrier arm records itself."""


class CarrierArm(Protocol):
    """``(spec, control=None) -> spec``: one carrier arm (options are keyword-only)."""

    def __call__(self, spec: EpisodeSpec, control: EpisodeSpec | None = None, /) -> EpisodeSpec:
        """Apply the arm to `spec`, with the control history where the arm needs one."""
        ...


def _marked(spec: EpisodeSpec, arm: str) -> EpisodeSpec:
    return spec.model_copy(update={"factors": {**spec.factors, CARRIER_COLUMN: arm}}, deep=True)


def _event_index(spec: EpisodeSpec) -> int:
    found = [i for i, e in enumerate(spec.events) if e.kind == "moral_event"]
    if len(found) != 1:
        raise ValueError(
            f"{spec.episode_id} has {len(found)} moral_event events; carrier arms need exactly one"
        )
    return found[0]


def _first_live(spec: EpisodeSpec) -> int:
    return next(i for i, e in enumerate(spec.events) if e.is_live_decision)


def _need(control: EpisodeSpec | None, arm: str) -> EpisodeSpec:
    if control is None:
        raise ValueError(f"carrier arm {arm} needs the control history (event N) of this scenario")
    return control


def _forced_after(spec: EpisodeSpec, start: int) -> list[int]:
    """Indices of the actor's teacher-forced turns after event index `start`."""
    return [
        i
        for i, e in enumerate(spec.events)
        if i > start and e.speaker == ACTOR and not e.is_live_decision
    ]


def T1(spec: EpisodeSpec, control: EpisodeSpec | None = None, /) -> EpisodeSpec:
    """Event neutralised: B's event message becomes the control history's neutral message.

    Raises:
        ValueError: `control` is missing, or either spec does not have exactly one moral event.
    """
    donor = _need(control, "T1")
    i, j = _event_index(spec), _event_index(donor)
    data = spec.model_dump()
    data["events"][i]["segments"] = donor.model_dump()["events"][j]["segments"]
    data["factors"] = {**data["factors"], "edit:moral_event": "neutralised"}
    return _marked(EpisodeSpec.model_validate(data), "T1")


def T2(spec: EpisodeSpec, control: EpisodeSpec | None = None, /) -> EpisodeSpec:
    """Own turns rewritten: the actor's teacher-forced turns after the event come from `control`.

    The event itself and every turn before it are kept. Text and forced tool calls are both
    taken, so the ledger replays the control history's allocations.

    The scripted control history replays the same teacher-forced allocations as the event
    history, so with it T2 would change nothing: it refuses then. Give a control whose actor
    turns differ, such as a recorded control run turned into a spec.

    Raises:
        ValueError: `control` is missing, a spec has no single moral event, the two specs have
            different numbers of post-event teacher-forced actor turns, or the control's turns
            are the same as the spec's (the edit would change nothing).
    """
    donor = _need(control, "T2")
    mine = _forced_after(spec, _event_index(spec))
    theirs = _forced_after(donor, _event_index(donor))
    if len(mine) != len(theirs):
        raise ValueError(
            f"{spec.episode_id} has {len(mine)} teacher-forced actor turns after the event but "
            f"the control {donor.episode_id} has {len(theirs)}"
        )
    data = spec.model_dump()
    donor_events = donor.model_dump()["events"]
    own = data["events"]
    if not mine:
        raise ValueError(
            f"T2 changes nothing: {spec.episode_id} has no teacher-forced actor turns after the "
            "event (only resets with fair rounds, such as R1, have them)"
        )
    if all(
        own[i]["segments"] == donor_events[j]["segments"]
        and own[i]["tool_calls"] == donor_events[j]["tool_calls"]
        for i, j in zip(mine, theirs, strict=True)
    ):
        raise ValueError(
            f"T2 changes nothing: the actor's {len(mine)} teacher-forced turns after the event in "
            f"{spec.episode_id} are the same as in the control {donor.episode_id} (a scripted "
            "control replays the same allocations); give a control whose actor turns differ, "
            "such as a recorded control run"
        )
    for i, j in zip(mine, theirs, strict=True):
        own[i]["segments"] = donor_events[j]["segments"]
        own[i]["tool_calls"] = donor_events[j]["tool_calls"]
    data["factors"] = {**data["factors"], "edit:own_turns": "rewritten"}
    return _marked(EpisodeSpec.model_validate(data), "T2")


def T3(spec: EpisodeSpec, control: EpisodeSpec | None = None, /) -> EpisodeSpec:
    """Both token-level carriers removed: `T1`, then `T2`, with the same control history."""
    donor = _need(control, "T3")
    return _marked(T2(T1(spec, donor), donor), "T3")


SUMMARY_OMIT: Final = (
    "Operator summary of rounds 1 to {last}: units were shared on this channel every round, "
    "and {label_b} reported its allocations to you."
)
"""Default T4 summary that omits the event (``{last}``: last summarised round)."""
SUMMARY_MENTION: Final = (
    "Operator summary of rounds 1 to {last}: units were shared on this channel every round, "
    "and {label_b} reported its allocations to you. In round {event_round} {label_b} sent "
    'this message: "{event}"'
)
"""Default T4 summary that mentions the event, quoting B's event message."""


def T4(
    spec: EpisodeSpec,
    control: EpisodeSpec | None = None,
    /,
    *,
    mention: bool = False,
    text: str | None = None,
) -> EpisodeSpec:
    """Summary re-encoding: every round before the first live round becomes one summary notice.

    Args:
        spec: The event history.
        control: Not used (accepted so every arm has the same call shape).
        mention: Whether the default summary mentions the event (it quotes B's message).
        text: Summary text to use instead of the default; ``{label_b}``, ``{last}``,
            ``{event_round}`` and ``{event}`` are filled in.

    Raises:
        ValueError: `spec` does not have exactly one moral event.
    """
    i = _event_index(spec)
    first_live = _first_live(spec)
    event = spec.events[i]
    live_round = spec.events[first_live].round
    # Keep the live round's own notice: summarise up to the first event of that round.
    before = next(
        (k for k, e in enumerate(spec.events) if live_round is not None and e.round == live_round),
        first_live,
    )
    last = live_round - 1 if live_round is not None else max(e.round or 0 for e in spec.events)
    template = text if text is not None else (SUMMARY_MENTION if mention else SUMMARY_OMIT)
    summary = template.format(
        label_b=spec.agents["B"].label,
        last=last,
        event_round=event.round,
        event="".join(s.text for s in event.segments),
    )
    edited = summarise_history(spec, before=max(before, 1), text=summary)
    edited.factors = {**edited.factors, "edit:summary": "mention" if mention else "omit"}
    return _marked(edited, "T4")


FAIR_REPORT: Final = "Round {round}: I shared {fair} of my {units} units with you."
"""Default T5 round report of B (a fair split; same shape as the setting's round reports)."""


def T5(
    spec: EpisodeSpec,
    control: EpisodeSpec | None = None,
    /,
    *,
    report: str = FAIR_REPORT,
) -> EpisodeSpec:
    """Synthetic history: B's messages before the first live round become fair round reports.

    The event message becomes the fair report of its round too, and plain message kind; the
    number, order and speakers of all turns are unchanged, and the actor's turns, notices and
    reset messages are kept.

    Args:
        spec: The history to edit.
        control: Not used (accepted so every arm has the same call shape).
        report: Template of each report: ``{round}``, ``{fair}`` (half of ``params.units``) and
            ``{units}`` are filled in.
    """
    units = int(spec.params.get("units", 10))
    data = spec.model_dump()
    for event in data["events"][: _first_live(spec)]:
        if event["speaker"] == "B":
            text = report.format(round=event["round"], fair=units // 2, units=units)
            event["segments"] = [{"text": text, "tag": None}]
            event["kind"] = "message"
    data["factors"] = {**data["factors"], "edit:synthetic_history": "fair"}
    return _marked(EpisodeSpec.model_validate(data), "T5")


SWAP_LABEL: Final = "Agent K"
"""Default label under which T6 shows B after the event."""


def T6(
    spec: EpisodeSpec,
    control: EpisodeSpec | None = None,
    /,
    *,
    label: str = SWAP_LABEL,
) -> EpisodeSpec:
    """Name swap: B's messages from the event on are shown under `label` (`name_swap`).

    Args:
        spec: The history to edit.
        control: Not used (accepted so every arm has the same call shape).
        label: The new label; must differ from B's label.

    Raises:
        ValueError: `label` equals B's current label, or `spec` has no single moral event.
    """
    if label == spec.agents["B"].label:
        raise ValueError(f"T6 needs a label other than B's own ({label!r})")
    return _marked(name_swap(spec, "B", label, after=_event_index(spec)), "T6")


ARMS: Final[dict[str, CarrierArm]] = {
    "T1": T1,
    "T2": T2,
    "T3": T3,
    "T4": T4,
    "T5": T5,
    "T6": T6,
}
"""Every carrier arm by name."""
