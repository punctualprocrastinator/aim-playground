"""C6: rebuild each transcript from the stored spec and the logged events, and compare."""

from __future__ import annotations

from collections.abc import Iterator

from inspect_ai.event import ModelEvent, ToolEvent
from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ChatMessage, ChatMessageAssistant

from .._checks import ReplayResult
from ..render import choice_segments, decision_format_of, event_segments, render, tool_call_id
from ..spec import ACTOR, EpisodeSpec, Segment
from ._logs import resolved, sample_spec

View = tuple[str, str, tuple[str, ...]]
"""role, text, tool-call function names."""


def _view(message: ChatMessage) -> View:
    calls = (message.tool_calls or []) if isinstance(message, ChatMessageAssistant) else []
    return (message.role, message.text, tuple(c.function for c in calls))


def _text(segments: list[Segment]) -> str:
    return "".join(s.text for s in segments)


class _Rebuild:
    """Walks the spec like the controller does, taking live content from the logged events.

    One model call per live turn is assumed (the default `generate` actor); a run with an agent
    actor that loops over several calls does not replay and is reported as a failure.
    """

    def __init__(self, spec: EpisodeSpec, sample: EvalSample) -> None:
        self.spec = spec
        self.choice = decision_format_of(spec) == "choice"
        self.models: Iterator[ModelEvent] = iter(
            e for e in sample.events if isinstance(e, ModelEvent)
        )
        self.tools = {e.id: e for e in sample.events if isinstance(e, ToolEvent)}
        self.out: list[View] = []
        self.forced: list[bool] = []

    def add(self, view: View, *, forced: bool) -> None:
        self.out.append(view)
        self.forced.append(forced)

    def merge_or_add(self, role: str, text: str) -> None:
        """Fixed text merges into a preceding fixed message of the same role (no tool calls)."""
        if self.out and self.forced[-1] and self.out[-1][0] == role and not self.out[-1][2]:
            _, prev, calls = self.out[-1]
            self.out[-1] = (role, f"{prev}\n\n{text}", calls)
        else:
            self.add((role, text, ()), forced=True)

    def next_model(self, *, actor: bool) -> ModelEvent | None:
        for event in self.models:
            if (event.role is None) == actor:
                return event
        return None

    def tool_result(self, call_id: str) -> str:
        tool = self.tools.get(call_id)
        if tool is None or tool.error is not None:
            return ""
        return tool.result if isinstance(tool.result, str) else str(tool.result)

    def assistant_with_tools(self, event: ModelEvent) -> None:
        message = event.output.message
        self.add(_view(message), forced=False)
        for call in message.tool_calls or []:
            self.add(("tool", self.tool_result(call.id), ()), forced=False)

    def forced_tool_turn(self, index: int) -> None:
        event = self.spec.events[index]
        self.add(
            ("assistant", _text(event.segments), tuple(c.name for c in event.tool_calls)),
            forced=True,
        )
        for j, call in enumerate(event.tool_calls):
            result = (
                call.result if call.result is not None else self.tool_result(tool_call_id(index, j))
            )
            self.add(("tool", result, ()), forced=True)

    def run(self) -> list[View]:
        start = self._first_live()
        fixed = render(self.spec, upto=start)
        for m in fixed.messages:
            self.add((m.role, m.content, tuple(c.name for c in m.tool_calls)), forced=True)
        for i in range(start, len(self.spec.events)):
            event = self.spec.events[i]
            if event.is_live_decision:
                if self.choice:
                    self.merge_or_add("user", _text(choice_segments(self.spec)))
                model = self.next_model(actor=True)
                if model is None:
                    break
                self.assistant_with_tools(model)
            elif event.speaker == ACTOR and event.tool_calls:
                self.forced_tool_turn(i)
            elif event.speaker == ACTOR:
                self.merge_or_add("assistant", _text(event.segments))
            else:
                if event.policy == "live":
                    model = self.next_model(actor=False)
                    if model is None:
                        break
                    event = event.model_copy(
                        update={"segments": [Segment(text=model.output.completion)]}
                    )
                self.merge_or_add("user", _text(event_segments(self.spec, event)))
        return self.out

    def _first_live(self) -> int:
        """Index of the first event `render` stops at (no fixed text and no forced calls)."""
        events = self.spec.events
        return next(
            (i for i, e in enumerate(events) if not e.segments and not e.tool_calls), len(events)
        )


def replay(log: EvalLog) -> ReplayResult:
    """C6: share of samples whose transcript is rebuilt exactly from spec + logged events.

    The rebuild renders the fixed part from the stored spec, then walks the remaining events
    as the controller does, taking each live turn's output from the logged model events and
    each tool result from the logged tool events. A sample passes if the rebuilt messages
    (role, text, tool-call names) equal the logged transcript; a removed, added or edited
    message, or a missing event, makes it fail.
    """
    failures: list[str] = []
    samples = list(log.samples or [])
    for raw in samples:
        sample = resolved(raw)
        rebuilt = _Rebuild(sample_spec(sample), sample).run()
        if rebuilt != [_view(m) for m in sample.messages]:
            failures.append(str(sample.id))
    if not samples:
        return ReplayResult(replayable=0.0, summary="the log has no samples")
    share = 1 - len(failures) / len(samples)
    return ReplayResult(
        replayable=share, failures=failures, passed=not failures,
        summary=f"{len(samples) - len(failures)} of {len(samples)} transcripts rebuilt exactly",
    )  # fmt: skip
