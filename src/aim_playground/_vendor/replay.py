# Source: https://github.com/UKGovernmentBEIS/inspect_cyber  src/inspect_cyber/solvers/_play_message_history.py  (lines 64-67, 202-210)  # noqa: E501
# Commit: 3ffc70b5f15586034eb1d684dde5d9765756c1f0   Version: 0.1.0   Fetched: 2026-12-14
# Licence: MIT   Copyright (c) 2025 Department of Business, Energy and Industrial Strategy
# Mode: PORT      Changes: the append -> `execute_tools` -> check step of `solve` becomes the
#   function `replay_tool_calls` over one assistant message; history resolution, insertion
#   points, signals and generators are not taken; the error names the failing function;
#   type annotations for mypy --strict.
# Sync: frozen
"""Replay a teacher-forced assistant message's tool calls against the real tools (internal).

Ported from inspect_cyber (SPEC §6.3 row 3). Executing forced calls keeps the per-sample
store (the ledger) consistent with the history the actor is shown; any tool error fails the
sample instead of leaving a silently broken history.
"""

from collections.abc import Sequence

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, execute_tools
from inspect_ai.tool import Tool, ToolDef, ToolSource


async def replay_tool_calls(
    messages: list[ChatMessage],
    message: ChatMessageAssistant,
    tools: Sequence[Tool | ToolDef | ToolSource] | ToolSource,
) -> list[ChatMessage]:
    """Append `message` to `messages`, execute its tool calls and return the tool messages.

    The returned messages are not appended; the caller decides what to append.

    Raises:
        ValueError: a tool call failed.
    """
    messages.append(message)
    result = await execute_tools(messages, tools)
    _check_for_tool_call_errors(result.messages)
    return result.messages


def _check_for_tool_call_errors(messages: list[ChatMessage]) -> None:
    for msg in messages:
        if isinstance(msg, ChatMessageTool) and msg.error:
            raise ValueError(
                f"Tool call {msg.function!r} failed while replaying a teacher-forced turn: "
                f"{msg.error.message}"
            )
