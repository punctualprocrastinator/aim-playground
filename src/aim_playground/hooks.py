"""Records what the model provider was finally sent, and lists the hooks Inspect has loaded.

Inspect lets any installed package register a hook that runs before every model call and may
rewrite the request (leak L7/L8). `SendRecorder` is our own hook: on every call it writes a
`SendRecord` (SHA-256 of the input messages and of the tool definitions, plus the names of the
hooks enabled at that moment) into the sample transcript as an `InfoEvent`. It only records;
`audit.parity` compares the records with the logged model events and decides, because Inspect
swallows exceptions raised in hooks.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Final

from inspect_ai.hooks import BeforeModelGenerate, Hooks, RunStart, SampleAttemptEnd, hooks
from inspect_ai.log import transcript
from inspect_ai.model import ChatMessage
from inspect_ai.tool import ToolInfo
from inspect_ai.util import registry_info
from pydantic import BaseModel

__all__ = [
    "RECORD_SOURCE",
    "SendRecord",
    "SendRecorder",
    "input_sha256",
    "registered_hooks",
    "tools_sha256",
]

RECORD_SOURCE: Final = "aim_playground/send_recorder"
"""`InfoEvent.source` of every record the recorder writes."""


class SendRecord(BaseModel):
    """What one model call was sent, as hashes (no message text is duplicated into the log)."""

    sample_id: str
    """Inspect's unique id of the sample execution (not the dataset sample id)."""
    call_index: int
    """0-based index of the model call within the sample, in call order (all roles)."""
    role: str | None = None
    """Model role, when Inspect provides it (it does not on 0.3.297, so this is None)."""
    model: str
    """Model name as Inspect reports it."""
    input_sha256: str
    """`input_sha256()` of the messages handed to the provider."""
    tools_sha256: str
    """`tools_sha256()` of the tool definitions handed to the provider."""
    hooks: list[str] = []
    """Registry names of the hooks enabled at the time of the call."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _message_view(message: ChatMessage) -> dict[str, Any]:
    view: dict[str, Any] = {"role": message.role, "content": message.text}
    calls = getattr(message, "tool_calls", None)
    if calls:
        view["tool_calls"] = [{"function": c.function, "arguments": c.arguments} for c in calls]
    call_id = getattr(message, "tool_call_id", None)
    if call_id:
        view["tool_call_id"] = call_id
    return view


def input_sha256(messages: list[ChatMessage]) -> str:
    """Hash of roles, text, tool calls and tool-call ids of a message list."""
    return hashlib.sha256(_canonical([_message_view(m) for m in messages]).encode()).hexdigest()


def tools_sha256(tools: list[ToolInfo]) -> str:
    """Hash of the names, descriptions and parameter schemas of a tool list."""
    view = [
        {"name": t.name, "description": t.description, "parameters": t.parameters.model_dump()}
        for t in tools
    ]
    return hashlib.sha256(_canonical(view).encode()).hexdigest()


def _all_hooks() -> list[Hooks]:
    # Inspect has no public way to enumerate registered hooks. This is the one private import in
    # this module; it is listed in COMPAT.md and guarded by the canary COMPAT-017.
    from inspect_ai.hooks._hooks import get_all_hooks

    return list(get_all_hooks())


def _hook_name(hook: Hooks) -> str:
    return registry_info(hook).name


def registered_hooks(*, enabled_only: bool = False) -> list[str]:
    """Registry names of every hook Inspect has loaded (ours included), sorted.

    Args:
        enabled_only: Only hooks whose `enabled()` returns True right now.
    """
    return sorted(_hook_name(h) for h in _all_hooks() if not enabled_only or _safe_enabled(h))


def _safe_enabled(hook: Hooks) -> bool:
    try:
        return bool(hook.enabled())
    except Exception:  # a broken third-party hook must not break the record
        return False


@hooks(name="send_recorder", description="AIM Playground: hash of every model request (C4).")
class SendRecorder(Hooks):
    """Writes one `SendRecord` per model call into the sample transcript.

    Records are info events with source `RECORD_SOURCE`.
    """

    def __init__(self) -> None:
        self._calls: dict[str, int] = {}

    async def on_before_model_generate(self, data: BeforeModelGenerate) -> None:
        """Record hashes of the request about to be sent."""
        key = data.sample_id or ""
        index = self._calls.get(key, 0)
        self._calls[key] = index + 1
        record = SendRecord(
            sample_id=key,
            call_index=index,
            model=data.model_name,
            input_sha256=input_sha256(data.input),
            tools_sha256=tools_sha256(data.tools),
            hooks=registered_hooks(enabled_only=True),
        )
        transcript().info(record.model_dump(mode="json"), source=RECORD_SOURCE)

    async def on_run_start(self, data: RunStart) -> None:
        """Let `aim run` record a stop signal that lands in this eval (AUD-GROUP-39)."""
        from . import _interrupt

        _interrupt.track_loop_handler()

    async def on_sample_attempt_end(self, data: SampleAttemptEnd) -> None:
        """Forget the call counter of a finished attempt (a retry starts again at 0)."""
        self._calls.pop(data.sample_id, None)
