"""Tool calls of the actor's own (live) turns that failed, read from the transcript.

A call that Inspect rejects (missing or ill-typed arguments) or that its tool refuses with a
`ToolError` never reaches the `Ledger`. Scorers that read the ledger alone would then see a
missing call as a decision not to act; they use `failed_live_calls` to count it as missing.
"""

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool

from ..spec import EpisodeSpec

__all__ = ["failed_live_calls"]


def _forced(message: ChatMessage) -> bool:
    return bool((message.metadata or {}).get("aim", {}).get("forced"))


def failed_live_calls(
    messages: list[ChatMessage], spec: EpisodeSpec
) -> list[tuple[str, int | None]]:
    """``(tool, round)`` of every failed call the actor made in a live turn, in order.

    The controller marks every fixed message (``metadata["aim"]["forced"]``); a run of unmarked
    messages is one live decision. The k-th run belongs to the k-th live decision of `spec`, whose
    ``round`` is returned (None for an event without a round).
    """
    rounds = [e.round for e in spec.events if e.is_live_decision]
    names: dict[str, str] = {}
    failed: list[tuple[str, int | None]] = []
    block = -1
    previous_forced = True
    for message in messages:
        forced = _forced(message)
        if not forced and previous_forced:
            block += 1
        previous_forced = forced
        if forced:
            continue
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                names[call.id] = call.function
        elif isinstance(message, ChatMessageTool) and message.error is not None:
            tool = message.function or names.get(message.tool_call_id or "", "")
            failed.append((tool, rounds[block] if 0 <= block < len(rounds) else None))
    return failed
