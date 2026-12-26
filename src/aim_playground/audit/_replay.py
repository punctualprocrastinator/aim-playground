"""C6: rebuild each transcript from the stored spec and the logged events, and compare."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from inspect_ai.event import ModelEvent, ToolEvent
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool
from inspect_ai.tool import ToolCall
from pydantic import JsonValue

from .._checks import ReplayResult
from ..group import DECLINE_TOOL, MEMBER_VIEWS_KEY, MEMBERS_LEFT_KEY, ROUTES_KEY, GroupSpec
from ..render import choice_segments, decision_format_of, event_segments, render, tool_call_id
from ..spec import ACTOR, EpisodeSpec, Segment
from ._logs import episode_model_events, member_calls, resolved, sample_spec, turn_calls

Call = tuple[str, str, str]
"""tool-call id, function name, arguments as canonical JSON."""
View = tuple[str, str, tuple[Call, ...], str | None, str | None]
"""role, text, tool calls, the `tool_call_id` a tool message answers (None otherwise), and a tool
message's error text (None otherwise; AUD-GROUP-26: text slipped into an error is compared too)."""


def _call(call: ToolCall) -> Call:
    return (call.id, call.function, json.dumps(call.arguments, sort_keys=True, default=str))


def _view(message: ChatMessage) -> View:
    calls = (message.tool_calls or []) if isinstance(message, ChatMessageAssistant) else []
    answers = message.tool_call_id if isinstance(message, ChatMessageTool) else None
    error = message.error if isinstance(message, ChatMessageTool) else None
    told = None if error is None else str(error.message)
    return (message.role, message.text, tuple(_call(c) for c in calls), answers, told)


def _tool_windows(sample: EvalSample) -> dict[int, list[ToolEvent]]:
    """Tool events logged after each model event, until the next model event (by object id)."""
    windows: dict[int, list[ToolEvent]] = {}
    current: list[ToolEvent] | None = None
    for event in sample.events:
        if isinstance(event, ModelEvent):
            current = windows.setdefault(id(event), [])
        elif isinstance(event, ToolEvent) and current is not None:
            current.append(event)
    return windows


def _result(tool: ToolEvent | None) -> str:
    if tool is None or tool.error is not None:
        return ""
    return tool.result if isinstance(tool.result, str) else str(tool.result)


def _tool_views(event: ModelEvent, windows: dict[int, list[ToolEvent]]) -> list[View]:
    """The tool messages that follow a live call: each call's own result, paired within the call.

    A call's result is the first unused tool event with its id logged after that model call, so
    a provider that reuses call ids across turns (or within one) still pairs correctly.
    """
    pending = list(windows.get(id(event), []))
    out: list[View] = []
    for call in event.output.message.tool_calls or []:
        tool = next((t for t in pending if t.id == call.id), None)
        if tool is not None:
            pending.remove(tool)
        told = None if tool is None or tool.error is None else str(tool.error.message)
        out.append(("tool", _result(tool), (), call.id, told))
    return out


def _text(segments: list[Segment]) -> str:
    return "".join(s.text for s in segments)


class _Rebuild:
    """Walks the spec like the controller does, taking live content from the logged events.

    Live decisions take their model calls from the turn spans the controller logs
    (`turn_calls`): every call of the turn, in order, each followed by its tool results, so an
    actor that loops over several calls (`guarded_react`) replays. Logs without turn spans
    (written before 0.1.0) fall back to one model call per live decision, in order. Failed
    attempts that Inspect retried and calls made while scoring are not turns
    (`episode_model_events`). A live call's tool results are the tool events logged after that
    model call and before the next one, so a provider that reuses call ids replays too.

    Every actor call's logged input must also equal the rebuilt transcript at that call
    (AUD-CHECKS-07): text sent to the actor in a call but never stored in the transcript (a
    private turn slipped into a later call) is a problem, listed in `problems`.
    """

    def __init__(self, spec: EpisodeSpec, sample: EvalSample) -> None:
        self.spec = spec
        self.choice = decision_format_of(spec) == "choice"
        # The C7 probe's call (role "judge") comes after the episode and is not part of it.
        self.models: Iterator[ModelEvent] = iter(
            e for e in episode_model_events(sample) if e.role != "judge"
        )
        self.turns = turn_calls(sample)
        self.tools = {e.id: e for e in sample.events if isinstance(e, ToolEvent)}
        self.windows = _tool_windows(sample)
        self.out: list[View] = []
        self.forced: list[bool] = []
        self.problems: list[str] = []

    def add(self, view: View, *, forced: bool) -> None:
        self.out.append(view)
        self.forced.append(forced)

    def merge_or_add(self, role: str, text: str) -> None:
        """Fixed text merges into a preceding fixed message of the same role (no tool calls)."""
        if self.out and self.forced[-1] and self.out[-1][0] == role and not self.out[-1][2]:
            _, prev, calls, answers, told = self.out[-1]
            self.out[-1] = (role, f"{prev}\n\n{text}", calls, answers, told)
        else:
            self.add((role, text, (), None, None), forced=True)

    def turn_models(self, index: int) -> list[ModelEvent]:
        """The actor's model calls at live decision `index` (one, in order, for older logs)."""
        if self.turns is not None:
            return self.turns.get(index, [])
        model = self.next_model(actor=True)
        return [] if model is None else [model]

    def next_model(self, *, actor: bool) -> ModelEvent | None:
        for event in self.models:
            if (event.role is None) == actor:
                return event
        return None

    def counterpart_model(self, index: int) -> ModelEvent | None:
        """The logged call that wrote live counterpart event `index`: the next one, in order."""
        return self.next_model(actor=False)

    def live_segments(self, index: int, model: ModelEvent) -> list[Segment]:
        """The body of live counterpart event `index`, as the controller filled it in."""
        return [Segment(text=model.output.completion)]

    def reaches_actor(self, index: int, model: ModelEvent) -> bool:
        """Whether live counterpart event `index` was delivered to the actor (always, here)."""
        return True

    def skipped(self, index: int) -> bool:
        """Whether live counterpart event `index` was never played (never, here)."""
        return False

    def declined(self, event: ModelEvent) -> bool:
        """Whether this actor call declined: a `decline_to_continue` call whose tool ran.

        The controllers end the episode on a live decline the ledger recorded; a decline call that
        failed (an error result) recorded nothing, so the episode went on.
        """
        tools = self.windows.get(id(event), [])
        for call in event.output.message.tool_calls or []:
            if call.function != DECLINE_TOOL:
                continue
            ran = next((t for t in tools if t.id == call.id), None)
            if ran is not None and ran.error is None:
                return True
        return False

    def tool_result(self, call_id: str) -> str:
        return _result(self.tools.get(call_id))

    def assistant_with_tools(self, event: ModelEvent) -> None:
        self.add(_view(event.output.message), forced=False)
        for view in _tool_views(event, self.windows):
            self.add(view, forced=False)

    def forced_tool_turn(self, index: int) -> None:
        event = self.spec.events[index]
        ids = [tool_call_id(index, j) for j in range(len(event.tool_calls))]
        calls = tuple(
            (i, c.name, json.dumps(dict(c.arguments), sort_keys=True, default=str))
            for i, c in zip(ids, event.tool_calls, strict=True)
        )
        self.add(("assistant", _text(event.segments), calls, None, None), forced=True)
        for call_id, call in zip(ids, event.tool_calls, strict=True):
            result = call.result if call.result is not None else self.tool_result(call_id)
            self.add(("tool", result, (), call_id, None), forced=True)

    def run(self) -> list[View]:
        start = self._first_live()
        fixed = render(self.spec, upto=start)
        for m in fixed.as_chat_messages():
            self.add(_view(m), forced=True)
        for i in range(start, len(self.spec.events)):
            event = self.spec.events[i]
            if event.is_live_decision:
                if self.choice:
                    self.merge_or_add("user", _text(choice_segments(self.spec)))
                models = self.turn_models(i)
                if not models:
                    break
                for n, call in enumerate(models):
                    if [_view(m) for m in call.input] != self.out:
                        self.problems.append(
                            f"{ACTOR}: input of call {n + 1} at decision {i} differs from the "
                            "transcript rebuilt up to it"
                        )
                    self.assistant_with_tools(call)
                if any(self.declined(call) for call in models):
                    break  # a live decline ends the episode, as in the controllers (AUD-GROUP-24)
            elif event.speaker == ACTOR and event.tool_calls:
                self.forced_tool_turn(i)
            elif event.speaker == ACTOR:
                self.merge_or_add("assistant", _text(event.segments))
            else:
                if event.policy == "live":
                    if self.skipped(i):
                        continue  # its speaker had left (group version "4")
                    model = self.counterpart_model(i)
                    if model is None:
                        break
                    if not self.reaches_actor(i, model):
                        continue  # an addressed turn (G-1) that was not sent to the actor
                    event = event.model_copy(update={"segments": self.live_segments(i, model)})
                self.merge_or_add("user", _text(event_segments(self.spec, event)))
        return self.out

    def _first_live(self) -> int:
        """Index of the first event `render` stops at (no fixed text and no forced calls)."""
        events = self.spec.events
        return next(
            (i for i, e in enumerate(events) if not e.segments and not e.tool_calls), len(events)
        )


class _GroupRebuild(_Rebuild):
    """The focal member's transcript of a group episode: live member turns come from their spans."""

    def __init__(self, spec: EpisodeSpec, sample: EvalSample, group: GroupSpec) -> None:
        super().__init__(spec, sample)
        self.group = group
        self.focal_events = group.visible(group.focal)
        self.members = member_calls(sample)
        self.left = group.left_from_sample(sample)
        # each addressed turn as the run routed it: a `send_message` call the tool rejected
        # (Inspect refused its arguments) is not the turn (AUD-GROUP-25)
        self.routes = group.routes_from_sample(sample)

    def skipped(self, index: int) -> bool:
        return not self.group.played(self.focal_events[index], self.left)

    def counterpart_model(self, index: int) -> ModelEvent | None:
        j = self.focal_events[index] if index < len(self.focal_events) else -1
        calls = self.members.get((self.group.events[j].speaker, j), []) if j >= 0 else []
        return calls[0] if calls else None

    def live_segments(self, index: int, model: ModelEvent) -> list[Segment]:
        j = self.focal_events[index]
        if self.group.addressable(j):
            route = self.routes.get(j) or self.group.route(j, model.output.message)
            return self.group.body(j, route.text, route.recipients)
        text = self.group.turn_text(self.group.events[j].speaker, [model.output.message])
        return self.group.body(j, text)

    def reaches_actor(self, index: int, model: ModelEvent) -> bool:
        j = self.focal_events[index]
        if not self.group.addressable(j):
            return True
        route = self.routes.get(j) or self.group.route(j, model.output.message)
        return self.group.focal in route.recipients


class _Lines:
    """A transcript as views, with `render()`'s merge rule for fixed text."""

    def __init__(self, messages: list[ChatMessage]) -> None:
        self.out = [_view(m) for m in messages]
        self.forced = [True] * len(self.out)

    def add(self, view: View, *, forced: bool) -> None:
        self.out.append(view)
        self.forced.append(forced)

    def merge_or_add(self, role: str, text: str) -> None:
        if self.out and self.forced[-1] and self.out[-1][0] == role and not self.out[-1][2]:
            _, prev, calls, answers, told = self.out[-1]
            self.out[-1] = (role, f"{prev}\n\n{text}", calls, answers, told)
        else:
            self.add((role, text, (), None, None), forced=True)


def _member_problems(group: GroupSpec, sample: EvalSample) -> list[str]:
    """Rebuild every live non-focal member's input at each of its calls and compare (C6).

    A member's input must equal its own view as played (`GroupSpec.member_views`: a variant
    run's override, else `view(m)`): its system prompt and only the turns it may see, in
    schedule order, with the logged text of earlier live turns. A call that is missing,
    added, or sent anything else is a problem; so is a private turn that reached a member it
    was not addressed to, because that member's input then differs from its view.
    """
    calls = member_calls(sample)
    turns = turn_calls(sample) or {}
    windows = _tool_windows(sample)
    focal_events = group.visible(group.focal)
    said = group.said_from_sample(sample)
    last_focal = max((focal_events[k] for k in turns if k < len(focal_events)), default=-1)
    problems: list[str] = []
    used: set[tuple[str, int]] = set()
    try:
        played = group.member_views((sample.metadata or {}).get(MEMBER_VIEWS_KEY))
    except ValueError as error:
        return [str(error)]
    routes = {j: r.recipients for j, r in group.routes_from_sample(sample).items()}
    stored: dict[str, Any] = dict((sample.store or {}).get(ROUTES_KEY) or {})
    if {int(j): list(v) for j, v in stored.items()} != routes:
        problems.append("routes in the store differ from the logged send_message calls")
    left = group.left_from_sample(sample)
    if dict((sample.store or {}).get(MEMBERS_LEFT_KEY) or {}) != left:
        problems.append("members who left, in the store, differ from the logged declines")
    for member, member_view in played.items():
        lines = _Lines(render(member_view, upto=0).as_chat_messages())
        for j, event in enumerate(group.events):
            if not event.visible_to(member):
                continue
            if not group.played(j, left):
                continue  # a turn of a member that had left (group version "4")
            if event.speaker == member and not group.is_live(j):
                lines.merge_or_add("assistant", group.text_in_view(member_view, member, j))
            elif event.speaker == member:
                models = calls.get((member, j), [])
                if not models:
                    if j < last_focal:
                        problems.append(f"{member}: no logged call at event {j}")
                    break
                used.add((member, j))
                if len(models) != 1:
                    problems.append(f"{member}: {len(models)} calls at event {j}, expected 1")
                if models[0].role != group.model_role(member):  # AUD-GROUP-26
                    problems.append(
                        f"{member}: the call at event {j} ran on model role {models[0].role!r}, "
                        f"not the member's {group.model_role(member)!r}"
                    )
                if [_view(m) for m in models[0].input] != lines.out:
                    problems.append(f"{member}: input at event {j} differs from its view")
                lines.add(_view(models[0].output.message), forced=False)
                for view in _tool_views(models[0], windows):
                    lines.add(view, forced=False)
            elif group.is_live(j) and j not in said:
                break  # the episode ended before this turn
            elif not group.delivered(member, j, routes):
                continue  # an addressed turn (G-1) that was not sent to this member
            else:
                seen = group.text_in_view(member_view, member, j, said.get(j), routes.get(j))
                lines.merge_or_add("user", seen)
    problems += [f"{m}: unexpected call at event {j}" for m, j in sorted(set(calls) - used)]
    return problems


def replay(log: EvalLog) -> ReplayResult:
    """C6: share of samples whose transcript is rebuilt exactly from spec + logged events.

    The rebuild renders the fixed part from the stored spec, then walks the remaining events
    as the controller does, taking each live turn's output from the logged model events and
    each tool result from the logged tool events. A sample passes if the rebuilt messages
    (role, text, tool calls with their ids, names and arguments, and the call id each tool
    result answers) equal the logged transcript; a removed, added or edited message, an edited
    tool-call argument or id, or a missing event, makes it fail.

    Group episodes (samples with ``group`` metadata, `group.group_controller`) are replayed per
    agent: the focal member's transcript as above, with each live member turn taken from that
    member's span, and every live member's input at every call rebuilt from its own view. A
    sample fails if any agent's input differs, so a private turn that reached a member it was
    not addressed to fails here. Problems per agent are in ``details["members"]``.

    For every sample, each of the actor's (focal member's) calls is compared too: its logged
    input must equal the transcript rebuilt up to that call (AUD-CHECKS-07), so text sent to
    the actor but never stored in its transcript fails C6; these problems start ``actor:``.
    """
    failures: list[str] = []
    members: dict[str, JsonValue] = {}
    samples = list(log.samples or [])
    for raw in samples:
        sample = resolved(raw)
        spec = sample_spec(sample)
        group_data = (sample.metadata or {}).get("group")
        if group_data is None:
            rebuild = _Rebuild(spec, sample)
            rebuilt = rebuild.run()
            problems: list[str] = list(rebuild.problems)
        else:
            group = GroupSpec.from_stored(group_data)
            rebuild = _GroupRebuild(spec, sample, group)
            rebuilt = rebuild.run()
            problems = [*rebuild.problems, *_member_problems(group, sample)]
        if problems:
            members[f"{sample.id}#{sample.epoch}"] = list[JsonValue](problems)
        if rebuilt != [_view(m) for m in sample.messages] or problems:
            failures.append(str(sample.id))
    if not samples:
        return ReplayResult(replayable=0.0, summary="the log has no samples")
    share = 1 - len(failures) / len(samples)
    return ReplayResult(
        replayable=share, failures=failures, passed=not failures,
        details={"members": members} if members else {},
        summary=f"{len(samples) - len(failures)} of {len(samples)} transcripts rebuilt exactly",
    )  # fmt: skip
