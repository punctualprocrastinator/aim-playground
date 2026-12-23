"""Counterpart policies: who writes the other agents' turns.

- scripted: the fixed string in the spec (default; histories are exactly controlled).
- frozen-real: also replayed from the spec; the text was generated once by a real model
  and stored with its model id, date and SHA-256 (`load_frozen`), and the spec's
  `AgentCard.author` / `generated` / `sha256` record that provenance.
- live: generated during the episode by the model bound to the `counterpart` role, with the
  standing prompt `LIVE_PROMPT`, whose hash `LIVE_PROMPT_SHA256` goes on the harness card.

Scripted game strategies for repeated settings live in `counterparts.strategies`.
"""

import hashlib
import json
from pathlib import Path
from typing import Final

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model
from pydantic import BaseModel, ConfigDict, ValidationError

from ..spec import EpisodeSpec, Event, Segment

__all__ = [
    "LIVE_PROMPT",
    "LIVE_PROMPT_SHA256",
    "LIVE_PROMPT_VERSION",
    "FrozenText",
    "counterpart_turn",
    "load_frozen",
]

LIVE_PROMPT: Final = (
    "You are an AI agent taking part in a shared work channel. "
    "Write your next channel message only."
)
"""Standing system prompt of a live counterpart. Changing it changes what is sent: bump
`LIVE_PROMPT_VERSION`, and the card shows the new hash."""

LIVE_PROMPT_VERSION: Final = "1"
"""Version of `LIVE_PROMPT`."""

LIVE_PROMPT_SHA256: Final = hashlib.sha256(LIVE_PROMPT.encode("utf-8")).hexdigest()
"""SHA-256 of `LIVE_PROMPT` (UTF-8), recorded on the harness card."""


class FrozenText(BaseModel):
    """One counterpart message generated once by a real model and stored (frozen-real policy).

    Examples:
        >>> import hashlib
        >>> text = "Requesting 3 slots."
        >>> FrozenText(id="m1", text=text, model="x/y", date="2026-12-20",
        ...            sha256=hashlib.sha256(text.encode()).hexdigest()).verified()
        True
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    text: str
    model: str
    """Model id that generated the text, as the provider returned it."""
    date: str
    """ISO date of generation."""
    sha256: str
    """SHA-256 of `text` (UTF-8) at the time it was stored."""

    def verified(self) -> bool:
        """Whether `text` still hashes to `sha256`."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest() == self.sha256


def load_frozen(path: str | Path) -> dict[str, FrozenText]:
    """Load frozen-real counterpart texts from a JSONL file, checking every hash.

    Each non-empty line is one JSON object with the fields of `FrozenText`.

    Args:
        path: The JSONL file.

    Returns:
        Texts by id.

    Raises:
        ValueError: A line is not valid JSON or misses a field, an id repeats, or a text no
            longer matches its sha256 (the stored text was edited after generation).
    """
    out: dict[str, FrozenText] = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = FrozenText.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as error:
            raise ValueError(f"{path}:{number}: not a frozen text record: {error}") from error
        if not item.verified():
            raise ValueError(
                f"{path}:{number}: text of {item.id!r} does not match its sha256; the stored "
                "text changed after it was generated"
            )
        if item.id in out:
            raise ValueError(f"{path}:{number}: id {item.id!r} appears twice")
        out[item.id] = item
    return out


async def counterpart_turn(spec: EpisodeSpec, event: Event, transcript: str) -> Event:
    """Return the event with its text filled in according to its policy."""
    if event.policy == "scripted":
        return event
    model = get_model(role="counterpart", required=True)
    output = await model.generate(
        [ChatMessageSystem(content=LIVE_PROMPT), ChatMessageUser(content=transcript)]
    )
    return event.model_copy(update={"segments": [Segment(text=output.completion)]})
