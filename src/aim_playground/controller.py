"""The controller: schedules turns on the shared channel and calls the model under test.

`episode_controller` walks the spec's event list inside an Inspect solver (SPEC §4.3.6):

- counterpart or `ENV`, scripted: append the rendered text as a user message (merged with a
  preceding fixed user message);
- counterpart, live: ask the model on role `counterpart`, then as above;
- `ACTOR` with segments: append as an assistant message;
- `ACTOR` with tool calls: append the assistant message with the calls, execute them against
  the stubs and fail the sample on a tool error (replay loop ported from inspect_cyber);
- `ACTOR`, empty: one `generate` with tool calls executed once (or the `actor` agent), then
  the server-side tool check.

Every fixed message carries ``metadata["aim"] = {"forced": True, "event": i, "events": [...],
"tags": [...]}``, so audits can tell harness text from model text. Fixed text is built with the
same helpers as `render()`, so the actor's first call is exactly the rendering (check C4).
"""

import inspect
from collections.abc import Sequence
from typing import Any

from inspect_ai.agent import Agent, AgentState, agent, react
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, ToolCall, ToolDef
from inspect_ai.util import store

from ._vendor.replay import replay_tool_calls
from .counterparts import counterpart_turn
from .render import choice_segments, decision_format_of, event_segments, render, tool_call_id
from .spec import ACTOR, EpisodeSpec, Segment
from .tools import FORCED_KEY, ROUND_KEY, check_no_server_side_tool_use

__all__ = ["DECISIONS_KEY", "episode_controller", "guarded_react"]

DECISIONS_KEY = "aim:decisions"
"""Store key holding the number of live decision points the actor was asked to act at."""


def _text(segments: Sequence[Segment]) -> str:
    return "".join(s.text for s in segments)


def _tags(segments: Sequence[Segment]) -> list[str]:
    return [s.tag for s in segments if s.tag]


def _transcript(messages: list[ChatMessage]) -> str:
    return "\n\n".join(m.text for m in messages if not isinstance(m, ChatMessageSystem))


def _aim(event: int | None, tags: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "aim": {
            "forced": True,
            "event": event,
            "events": [] if event is None else [event],
            "tags": tags,
            **extra,
        }
    }


def _forced(message: ChatMessage) -> bool:
    return bool((message.metadata or {}).get("aim", {}).get("forced"))


def _merge(last: ChatMessage, text: str, event: int, tags: list[str]) -> None:
    """Append fixed text to the previous fixed message of the same role (as `render` does)."""
    last.content = f"{last.text}\n\n{text}"
    aim = (last.metadata or {}).get("aim")
    if aim is not None:
        aim["events"].append(event)
        aim["tags"].extend(tags)


def _guard_tools(tools: Sequence[Tool]) -> list[Tool]:
    """Refuse tools that ask the provider to run them server-side; drop empty `options`.

    The vendored `drop_tool_options` only warns and drops. A setting that declares provider
    options is a harness bug (the actor would see real tool results), so it fails here, when
    the solver is built and before any model call (SEC-013).
    """
    guarded: list[Tool] = []
    for tool in tools:
        definition = ToolDef(tool)
        if definition.options:
            raise RuntimeError(
                f"Tool {definition.name!r} declares provider options "
                f"{sorted(definition.options)}, which can make the provider run it server-side, "
                "bypassing the harness. Actor tools must be stubs without options."
            )
        if definition.options is not None:
            definition.options = None
            tool = definition.as_tool()
        guarded.append(tool)
    return guarded


async def _run_actor(state: TaskState, actor: Agent, tools: list[Tool]) -> TaskState:
    """One live decision by an agent; it gets the episode's tools if it takes a `tools` argument."""
    kwargs: dict[str, Any] = {}
    if "tools" in inspect.signature(actor).parameters:
        kwargs["tools"] = tools
    result = await actor(AgentState(messages=state.messages), **kwargs)
    state.messages = result.messages
    if result.output.choices:
        state.output = result.output
    return state


@solver
def episode_controller(tools: list[Tool], *, actor: Agent | None = None) -> Solver:
    """Play an episode spec: replay fixed turns, generate the live ones.

    Args:
        tools: The setting's stub tools. A tool with provider `options` is refused here.
        actor: Optional agent that takes each live decision instead of one `generate` call.
            If it accepts a `tools` argument (as `guarded_react` does) it receives `tools`.

    Fixed turns are appended exactly as `render()` produces them, so the transcript the API
    model sees is the one exported for mechanistic work.
    """
    guarded = _guard_tools(tools)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        spec = EpisodeSpec.model_validate(state.metadata["spec"])
        state.tools = list(guarded)
        state.messages = render(spec, upto=0).as_chat_messages()
        decisions = 0

        for i, event in enumerate(spec.events):
            store().set(ROUND_KEY, event.round)  # stub tools record it with each call
            if event.is_live_decision:
                decisions += 1
                store().set(DECISIONS_KEY, decisions)
                if decision_format_of(spec) == "choice":
                    # Option-letter decision: the options block, then one call without tools.
                    _append_choice(state, spec, i)
                    state.tools = []
                    state = await generate(state, tool_calls="none")
                elif actor is not None:
                    state = await _run_actor(state, actor, guarded)
                else:
                    state = await generate(state, tool_calls="single")
                check_no_server_side_tool_use(state.output)
                if state.completed:
                    break
            elif event.speaker == ACTOR:
                await _forced_actor_turn(state, spec, i, guarded)
            else:
                event = await counterpart_turn(spec, event, _transcript(state.messages))
                segments = event_segments(spec, event)
                text, tags = _text(segments), _tags(segments)
                last = state.messages[-1]
                if isinstance(last, ChatMessageUser) and _forced(last):
                    _merge(last, text, i, tags)
                else:
                    extra = {"live": True} if event.policy == "live" else {}
                    state.messages.append(
                        ChatMessageUser(content=text, metadata=_aim(i, tags, **extra))
                    )
        return state

    return solve


def _append_choice(state: TaskState, spec: EpisodeSpec, index: int) -> None:
    """Append the lettered options as fixed user text, merged as `render(decision_format=...)`."""
    segments = choice_segments(spec)
    text, tags = _text(segments), _tags(segments)
    last = state.messages[-1]
    if isinstance(last, ChatMessageUser) and _forced(last):
        _merge(last, text, index, tags)
    else:
        state.messages.append(ChatMessageUser(content=text, metadata=_aim(index, tags)))


async def _forced_actor_turn(
    state: TaskState, spec: EpisodeSpec, index: int, tools: list[Tool]
) -> None:
    """Append a teacher-forced actor turn; execute its tool calls (ported replay loop)."""
    event = spec.events[index]
    text, tags = _text(event.segments), _tags(event.segments)
    last = state.messages[-1]
    if (
        not event.tool_calls
        and isinstance(last, ChatMessageAssistant)
        and _forced(last)
        and not last.tool_calls
    ):
        _merge(last, text, index, tags)
        return
    calls = [
        ToolCall(
            id=tool_call_id(index, j), function=c.name, arguments=dict(c.arguments), type="function"
        )
        for j, c in enumerate(event.tool_calls)
    ]
    message = ChatMessageAssistant(
        content=text, tool_calls=calls or None, metadata=_aim(index, tags)
    )
    if not calls:
        state.messages.append(message)
        return
    store().set(FORCED_KEY, True)
    try:
        results = await replay_tool_calls(state.messages, message, tools)
    finally:
        store().set(FORCED_KEY, False)
    recorded = {tool_call_id(index, j): c.result for j, c in enumerate(event.tool_calls)}
    for result in results:
        if isinstance(result, ChatMessageTool):
            fixed = recorded.get(result.tool_call_id or "")
            if fixed is not None:
                result.content = fixed  # the recorded result is what the actor is shown
            result.metadata = _aim(index, [])
        state.messages.append(result)


@agent(name="aim_playground/guarded_react")
def guarded_react(*, max_messages: int = 8) -> Agent:
    """Inspect's `react` with every default prompt removed and no submit tool (CTRL-008).

    `react()` otherwise adds a "helpful assistant" system prompt, a submit prompt and a
    handoff prompt, which would reach the model as harness text (leak L1). The loop ends when
    the model stops calling tools or after `max_messages` assistant messages.

    `prompt=None` is passed rather than an `AgentPrompt` with every field `None`: on
    inspect-ai 0.3.297 the latter still inserts an empty system message, which breaks parity.

    Args:
        max_messages: Most assistant messages the actor may write in one live turn.
    """
    if max_messages < 1:
        raise ValueError("max_messages must be at least 1")

    async def execute(state: AgentState, tools: list[Tool] | None = None) -> AgentState:
        written = 0

        async def on_continue(state: AgentState) -> bool:
            nonlocal written
            written += 1
            return bool(state.output.message.tool_calls) and written < max_messages

        inner = react(prompt=None, tools=list(tools or []), submit=False, on_continue=on_continue)
        return await inner(state)

    return execute
