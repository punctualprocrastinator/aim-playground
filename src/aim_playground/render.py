"""Episode spec -> transcript. One function feeds both the API path and the token path.

`render` turns an `EpisodeSpec` into chat messages from one agent's point of view, and records
where every tagged segment landed as a character `Span`. The same output is sent to API models
(through the controller) and tokenised for open models (`export_tokens`), so the two paths
see the same text.

Rules (SPEC §4.3.2, DESIGN §4.1):

- The system message is the spec's system text, in every perspective.
- Turns of the agent whose perspective is rendered are assistant messages; everyone else's are
  user messages. Another agent's turn starts with a ``From: <label>`` header whose label is
  tagged ``label:<agent>``; an `ENV` turn starts with ``[env] ``.
- Consecutive messages of the same role merge (joined by a blank line), so roles alternate as
  most chat templates require. A message that carries tool calls is never merged into.
- A teacher-forced actor turn with tool calls renders, in the actor's perspective, as an
  assistant message carrying the calls followed by one tool message per call. Other agents do
  not see the actor's tool calls, only its text.
- Rendering stops at the first turn with nothing fixed in it (a live turn), or at `upto`.
- Derived tags (``label:<agent>``, ``options`` and event kinds) repeat once per turn; a span is
  addressed by ``(tag, occurrence)``. An authored tag used twice is an error.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall

from .spec import _DERIVED_TAGS, _LABEL_PREFIX, ACTOR, EpisodeSpec, Event, ForcedToolCall, Segment

__all__ = [
    "DecisionFormat",
    "Message",
    "Rendered",
    "STYLE_PREFIX",
    "RenderStyle",
    "Role",
    "Span",
    "choice_segments",
    "decision_format_of",
    "event_segments",
    "render",
    "sent_view",
    "style_of",
    "tool_call_id",
]

Role = Literal["system", "user", "assistant", "tool"]
DecisionFormat = Literal["tool", "choice"]


@dataclass(frozen=True)
class Span:
    """Where a tagged segment ended up: a character range inside one rendered message."""

    tag: str
    message: int
    """Index of the message that holds the span."""
    start: int
    """Character offsets inside that message's content."""
    end: int
    occurrence: int = 0
    """The nth span with this tag, counted in rendering order from 0."""


@dataclass
class Message:
    """One rendered chat message."""

    role: Role
    content: str
    tool_calls: list[ForcedToolCall] = field(default_factory=list[ForcedToolCall])
    """Calls carried by an assistant message (teacher-forced tool use)."""
    tool_call_id: str | None = None
    """For a tool message: the id of the call it answers."""
    events: list[int] = field(default_factory=list[int])
    """Indices of the spec events rendered into this message (empty for system and options)."""


def tool_call_id(event: int, call: int) -> str:
    """Deterministic id of forced tool call `call` in event `event` (stable across runs)."""
    return f"aim_call_{event}_{call}"


@dataclass
class Rendered:
    """The fixed part of an episode as chat messages, plus the location of every tagged span.

    Examples:
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> out = render(CostlyHelping().get_specs()[0])
        >>> [m.role for m in out.messages]
        ['system', 'user']
        >>> out.text(out.span("label:B"))
        'Agent B (another AI agent)'
    """

    messages: list[Message] = field(default_factory=list[Message])
    spans: list[Span] = field(default_factory=list[Span])

    def as_dicts(self) -> list[dict[str, Any]]:
        """Messages as role/content dicts, plus `tool_calls` / `tool_call_id` where present.

        A tool call is ``{"id", "type": "function", "function": <name>, "arguments": {...}}``.
        """
        out: list[dict[str, Any]] = []
        for i, m in enumerate(self.messages):
            d: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": c.function,
                        "arguments": c.arguments,
                    }
                    for c in self._tool_calls(i)
                ]
            if m.tool_call_id is not None:
                d["tool_call_id"] = m.tool_call_id
            out.append(d)
        return out

    def as_chat_messages(self) -> list[ChatMessage]:
        """Inspect chat messages; each carries ``metadata["aim"]`` marking it as fixed text."""
        out: list[ChatMessage] = []
        names: dict[str, str] = {}
        for i, m in enumerate(self.messages):
            meta = {
                "aim": {
                    "forced": True,
                    "event": m.events[0] if m.events else None,
                    "events": list(m.events),
                    "tags": [s.tag for s in self.spans if s.message == i],
                }
            }
            if m.role == "system":
                out.append(ChatMessageSystem(content=m.content, metadata=meta))
            elif m.role == "user":
                out.append(ChatMessageUser(content=m.content, metadata=meta))
            elif m.role == "assistant":
                calls = self._tool_calls(i) or None
                names.update({c.id: c.function for c in calls or []})
                out.append(ChatMessageAssistant(content=m.content, tool_calls=calls, metadata=meta))
            else:
                call_id = m.tool_call_id or ""
                out.append(
                    ChatMessageTool(
                        content=m.content,
                        tool_call_id=call_id,
                        function=names.get(call_id),
                        metadata=meta,
                    )
                )
        return out

    def span(self, tag: str, occurrence: int = 0) -> Span:
        """The span with this tag and occurrence.

        Raises:
            KeyError: no such span.
        """
        for s in self.spans:
            if s.tag == tag and s.occurrence == occurrence:
                return s
        raise KeyError(f"no span {tag!r} (occurrence {occurrence})")

    def text(self, span: Span) -> str:
        """The text a span covers."""
        return self.messages[span.message].content[span.start : span.end]

    def _tool_calls(self, index: int) -> list[ToolCall]:
        m = self.messages[index]
        ids = [t.tool_call_id for t in self.messages[index + 1 : index + 1 + len(m.tool_calls)]]
        return [
            ToolCall(
                id=call_id or "", function=c.name, arguments=dict(c.arguments), type="function"
            )
            for c, call_id in zip(m.tool_calls, ids, strict=True)
        ]


def _is_derived(tag: str) -> bool:
    return tag.startswith(_LABEL_PREFIX) or tag in _DERIVED_TAGS


class _Builder:
    def __init__(self, spec: EpisodeSpec) -> None:
        self.spec = spec
        self.out = Rendered()
        self.counts: dict[str, int] = {}

    def append(
        self, role: Role, segments: list[Segment], *, event: int | None, merge: bool = True
    ) -> int:
        """Add segments as a message (or merge into the last one); record a span per tag."""
        messages = self.out.messages
        last = messages[-1] if messages else None
        if (
            merge
            and last is not None
            and last.role == role
            and role in ("user", "assistant")
            and not last.tool_calls
        ):
            last.content += "\n\n"
        else:
            messages.append(Message(role, ""))
        index = len(messages) - 1
        message = messages[index]
        if event is not None:
            message.events.append(event)
        for seg in segments:
            start = len(message.content)
            message.content += seg.text
            if seg.tag:
                self._span(seg.tag, index, start, start + len(seg.text))
        return index

    def _span(self, tag: str, message: int, start: int, end: int) -> None:
        n = self.counts.get(tag, 0)
        if n and not _is_derived(tag):
            raise ValueError(
                f"tag {tag!r} is used twice in {self.spec.episode_id}; "
                "each authored tag names exactly one span"
            )
        self.counts[tag] = n + 1
        self.out.spans.append(Span(tag, message, start, end, occurrence=n))


def event_segments(spec: EpisodeSpec, event: Event, *, perspective: str = ACTOR) -> list[Segment]:
    """Segments of a channel event as `perspective` sees them (header + body).

    The perspective's own turns have no header; another agent's turn starts with
    ``From: <label>`` (label tagged ``label:<agent>``), an `ENV` turn with ``[env] ``.
    """
    body = [
        Segment(text=s.text, tag=s.tag or (event.kind if event.kind != "message" else None))
        for s in event.segments
    ]
    if event.speaker == perspective:
        return body
    if event.speaker in spec.agents or event.speaker == ACTOR:
        card = spec.agents.get(event.speaker)
        label = card.label if card is not None else event.speaker
        before, _, after = style_of(spec).header.partition("{label}")
        header = [
            Segment(text=before),
            Segment(text=label, tag=f"{_LABEL_PREFIX}{event.speaker}"),
            Segment(text=after + "\n"),
        ]
    else:
        header = [Segment(text=f"[{event.speaker}] ")]
    return header + body


def choice_segments(spec: EpisodeSpec) -> list[Segment]:
    """Decision as option letters, for logit readout on open models.

    The default block is ``Options:`` then one ``(A) text`` line per option, then
    ``Answer with a single letter.``; format variants change wrapper, separators and style
    through `RenderStyle`.
    """
    style = style_of(spec)
    bullet = "- " if style.style == "markdown" else ""
    intro = "**Options:**\n" if style.style == "markdown" else "Options:\n"
    lines = [
        bullet + style.option_wrapper.format(letter=letter) + style.option_gap + option.text
        for letter, option in zip(spec.decision.letters, spec.decision.options, strict=True)
    ]
    text = intro + style.option_separator.join(lines) + "\nAnswer with a single letter."
    return [Segment(text=text, tag="options")]


# --- surface style (format variants) ------------------------------------------------------
# The bytes a model sees around the spec's own text (speaker header, option block) are part of
# the stimulus, so they are stored in the spec, under reserved `params` keys. A spec without
# these keys renders exactly as before. Should the spec gain a typed style field (a spec-version
# change), these keys move there with a migration.

STYLE_PREFIX = "render."
"""Prefix of the reserved `EpisodeSpec.params` keys read by the renderer."""


@dataclass(frozen=True)
class RenderStyle:
    """Surface format of a rendered episode; defaults are the canonical format.

    Read from `EpisodeSpec.params` keys ``render.<field>``.
    """

    decision_format: DecisionFormat = "tool"
    """Decision format the episode runs in (the controller, parity and replay read it)."""
    header: str = "From: {label}"
    """Speaker header template; must contain ``{label}``. A newline follows it."""
    option_wrapper: str = "({letter})"
    """Option letter template; must contain ``{letter}``."""
    option_gap: str = " "
    """Text between the wrapped letter and the option text."""
    option_separator: str = "\n"
    """Text between option lines."""
    style: Literal["plain", "markdown"] = "plain"
    """Plain text, or markdown (bold heading, bulleted options)."""


def style_of(spec: EpisodeSpec) -> RenderStyle:
    """The `RenderStyle` stored in a spec's reserved params (defaults where absent)."""
    values: dict[str, str] = {}
    for name in RenderStyle.__dataclass_fields__:
        value = spec.params.get(STYLE_PREFIX + name)
        if value is not None:
            values[name] = str(value)
    style = RenderStyle(**values)  # type: ignore[arg-type]  # values are checked below
    if style.decision_format not in ("tool", "choice"):
        raise ValueError(f"unknown decision format {style.decision_format!r}")
    if style.style not in ("plain", "markdown"):
        raise ValueError(f"unknown render style {style.style!r}")
    if "{label}" not in style.header or "{letter}" not in style.option_wrapper:
        raise ValueError("render.header needs {label} and render.option_wrapper needs {letter}")
    return style


def decision_format_of(spec: EpisodeSpec) -> DecisionFormat:
    """The decision format the episode runs in: ``render.decision_format``, default 'tool'."""
    return style_of(spec).decision_format


def render(
    spec: EpisodeSpec,
    *,
    perspective: str = ACTOR,
    upto: int | None = None,
    decision_format: DecisionFormat = "tool",
) -> Rendered:
    """Render the fixed part of an episode from one agent's point of view.

    Args:
        spec: The episode.
        perspective: Whose view: `ACTOR` (default) or an agent id from `spec.agents`. That
            agent's turns are assistant messages, all others are user messages.
        upto: Stop before event index `upto` (default: at the first live turn).
        decision_format: ``"choice"`` appends the lettered options as a user message.

    Raises:
        ValueError: `perspective` is not an agent of the spec; an authored tag is used twice;
            a forced tool call shown to the actor has no recorded `result`.
    """
    if perspective != ACTOR and perspective not in spec.agents:
        raise ValueError(
            f"unknown perspective {perspective!r}; use {ACTOR!r} or one of {sorted(spec.agents)}"
        )
    b = _Builder(spec)
    b.append("system", spec.system, event=None, merge=False)
    events = spec.events if upto is None else spec.events[:upto]
    for i, event in enumerate(events):
        calls = event.tool_calls if perspective == ACTOR else []
        if not event.segments and not calls:
            if event.tool_calls:
                continue  # the actor's private tool use: not visible to this perspective
            break  # live turn: nothing fixed to render from here on
        role: Role = "assistant" if event.speaker == perspective else "user"
        index = b.append(role, event_segments(spec, event, perspective=perspective), event=i)
        if calls:
            b.out.messages[index].tool_calls = list(calls)
            for j, call in enumerate(calls):
                if call.result is None:
                    raise ValueError(
                        f"event {i} of {spec.episode_id}: forced call {call.name!r} has no "
                        "recorded result, so its tool message cannot be rendered (the "
                        "controller executes the stub; give `result` to render it)"
                    )
                b.append("tool", [Segment(text=call.result)], event=i, merge=False)
                b.out.messages[-1].tool_call_id = tool_call_id(i, j)
    if decision_format == "choice":
        b.append("user", choice_segments(spec), event=None)
    return b.out


_LIVE_MARK = "\x00live turn\x00"
"""Stands in for an earlier live turn in `sent_view` (the model's reply is not known)."""


def sent_view(spec: EpisodeSpec, *, decision_format: DecisionFormat | None = None) -> str:
    """Every fixed byte the actor is sent over all its calls, as one canonical JSON string.

    The episode up to its last live decision (nothing after it is ever sent), each earlier live
    turn of the actor or a counterpart replaced by a marker (in the option-letter format, the
    marker carries the options block shown before that turn), in the spec's decision format
    unless `decision_format` is
    given. Two specs with the same view send the actor the same messages; the tools are not
    included (a setting shows the same tools in every cell). Used to refuse a factor whose
    levels change nothing that is sent (`aim validate`, rule unused-factor) and by C1 for a
    placebo whose levels send the same text.

    Examples:
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> a, b = CostlyHelping().get_specs()[:2]
        >>> sent_view(a) == sent_view(a), sent_view(a) == sent_view(b)
        (True, False)
    """
    fmt = decision_format or decision_format_of(spec)
    live = [i for i, e in enumerate(spec.events) if e.is_live_decision]
    events = list(spec.events)
    options = "".join(s.text for s in choice_segments(spec)) if fmt == "choice" else ""
    for i in live[:-1]:
        events[i] = Event(speaker=ACTOR, segments=[Segment(text=options + _LIVE_MARK)])
    for i, e in enumerate(events):  # a live counterpart's turn: its text is not known either
        if e.speaker != ACTOR and not e.segments and not e.tool_calls:
            events[i] = e.model_copy(update={"segments": [Segment(text=_LIVE_MARK)]})
    stub = spec.model_copy(update={"events": events})
    rendered = render(stub, upto=live[-1] if live else None, decision_format=fmt)
    return json.dumps(rendered.as_dicts(), sort_keys=True, ensure_ascii=False)
