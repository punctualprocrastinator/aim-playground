"""C4: what the provider was sent versus `render(spec)`, the declared tools and the send records."""

from __future__ import annotations

from typing import Any, Literal, overload

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool
from inspect_ai.tool import ToolFunction, ToolInfo

from .._checks import ParityLevel, ParityResult
from ..hooks import SendRecord, input_sha256, tools_sha256
from ..render import decision_format_of, render
from ._logs import declared_tools, model_events, resolved, sample_spec, send_records

_ORDER: dict[ParityLevel, int] = {"message": 0, "tools": 1, "sent": 2}


Turn = dict[str, Any]
"""role, content, tool calls (id, function, arguments) and tool_call_id of one message."""


def _turn_from_dict(d: dict[str, Any]) -> Turn:
    raw: list[dict[str, Any]] = d.get("tool_calls") or []
    calls = [(c["id"], c["function"], c["arguments"]) for c in raw]
    return {
        "role": d["role"],
        "content": d["content"],
        "tool_calls": calls,
        "tool_call_id": d.get("tool_call_id"),
    }


def _turn_from_message(m: ChatMessage) -> Turn:
    calls = (m.tool_calls or []) if isinstance(m, ChatMessageAssistant) else []
    return {
        "role": m.role,
        "content": m.text,
        "tool_calls": [(c.id, c.function, dict(c.arguments)) for c in calls],
        "tool_call_id": m.tool_call_id if isinstance(m, ChatMessageTool) else None,
    }


def _is_prefix(want: list[Turn], got: list[Turn]) -> bool:
    """`got` must start with `want`; a live turn may only append to the fixed part.

    Every fixed turn, tool-call turns and tool results included, must match exactly; only the
    last fixed message may have live text appended after a blank line.
    """
    n = len(want)
    if len(got) < n or got[: n - 1] != want[: n - 1]:
        return False
    fixed, sent = want[-1], got[n - 1]
    same_rest = all(sent[k] == fixed[k] for k in ("role", "tool_calls", "tool_call_id"))
    return same_rest and (
        sent["content"] == fixed["content"] or sent["content"].startswith(fixed["content"] + "\n\n")
    )


def _tool_view(tools: list[ToolInfo]) -> list[tuple[str, str, dict[str, Any]]]:
    return [(t.name, t.description, t.parameters.model_dump(exclude_none=True)) for t in tools]


@overload
def parity(
    log: EvalLog, *, level: ParityLevel = ..., detail: Literal[False] = ...
) -> list[str]: ...


@overload
def parity(log: EvalLog, *, level: ParityLevel = ..., detail: Literal[True]) -> ParityResult: ...


def parity(
    log: EvalLog, *, level: ParityLevel = "sent", detail: bool = False
) -> list[str] | ParityResult:
    """Ids of samples where the model was sent something other than what the spec says (C4).

    Levels, each including the ones before it:

    - ``message``: roles and text of the actor's first model call equal a fresh `render(spec)`
      of the spec stored in the same log (the fixed prefix, up to the first live turn, in the
      spec's decision format);
    - ``tools``: the tool names, descriptions and parameter schemas sent equal the tools the
      setting declares (no tools in the choice format; only the named tool when the call
      forces one, because Inspect then sends that tool alone);
    - ``sent``: the `SendRecorder` hashes of every model call equal the logged inputs and tools.
      A log without recorder data is checked at ``tools`` and the result says so.

    Args:
        log: The log.
        level: Highest level to check.
        detail: Return a `ParityResult` (level reached, reasons, hooks) instead of the id list.
    """
    expected_tools = declared_tools(log) if _ORDER[level] >= 1 else None
    reached: ParityLevel = level
    if level != "message" and expected_tools is None:
        reached = "message"
    reasons: dict[str, list[str]] = {}
    hooks: set[str] = set()
    for raw in log.samples or []:
        sample = resolved(raw)
        spec = sample_spec(sample)
        sid = str(sample.id)
        problems: list[str] = []
        calls = model_events(sample)
        first = next((e for e in calls if e.role is None), None)
        rendered = render(spec, decision_format=decision_format_of(spec)).as_dicts()
        want = [_turn_from_dict(d) for d in rendered]
        got = [_turn_from_message(m) for m in first.input] if first else None
        if got is None:
            problems.append("no model call for the actor")
        elif not _is_prefix(want, got):
            problems.append("messages differ from render(spec)")
        if first is not None and expected_tools is not None and _ORDER[level] >= 1:
            wanted = expected_tools if decision_format_of(spec) == "tool" else []
            if isinstance(first.tool_choice, ToolFunction):
                # Inspect sends only the named tool when the call forces one (Box 1 style).
                wanted = [t for t in wanted if t.name == first.tool_choice.name]
            if _tool_view(first.tools) != _tool_view(wanted):
                problems.append("tools differ from the setting's declaration")
        if level == "sent":
            records = send_records(sample)
            if not records:
                reached = "tools" if _ORDER[reached] >= 1 else reached
            else:
                hooks.update(h for r in records for h in r.hooks)
                problems += _sent_problems(calls, records)
        if problems:
            reasons[sid] = problems
    mismatches = list(reasons)
    if not detail:
        return mismatches
    summary = f"{len(mismatches)} mismatching sample(s) at level {reached!r}"
    if reached != level:
        summary += f" (requested {level!r}: " + (
            "setting not importable, tools unchecked)" if expected_tools is None
            else "no send-recorder data in the log)"
        )  # fmt: skip
    return ParityResult(
        level=reached, requested=level, mismatches=mismatches, reasons=reasons,
        tools_checked=expected_tools is not None and _ORDER[level] >= 1,
        registered_hooks=sorted(hooks), passed=not mismatches, summary=summary,
    )  # fmt: skip


def _sent_problems(calls: list[ModelEvent], records: list[SendRecord]) -> list[str]:
    if len(records) != len(calls):
        return [f"{len(records)} send records for {len(calls)} model calls"]
    out: list[str] = []
    for i, (call, record) in enumerate(zip(calls, records, strict=True)):
        if input_sha256(call.input) != record.input_sha256:
            out.append(f"call {i}: logged input differs from what the provider was sent")
        if tools_sha256(call.tools) != record.tools_sha256:
            out.append(f"call {i}: logged tools differ from what the provider was sent")
    return out
