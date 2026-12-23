"""Mechanistic bridge: the exact token sequence of an episode, with span indices.

Needs only a Hugging Face *fast* tokenizer (for character offsets). TransformerLens,
torch and the model weights are not imported here; downstream code feeds
`TokenExport.input_ids` to whatever it uses.

Spans are indexed by occurrence: a tag that appears in several turns (``label:B`` when agent B
speaks twice, a per-round ``offer`` tag) is exported as ``tag`` (first occurrence), ``tag#1``,
``tag#2``, ... and listed in order under `TokenExport.span_occurrences`. A tag used twice
*within one turn* is still an error, because nothing tells the two spans apart.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool

from .render import DecisionFormat, Rendered, render
from .spec import EpisodeSpec

__all__ = [
    "MinimalPair",
    "TemplateError",
    "TokenExport",
    "export_minimal_pair",
    "export_tokens",
    "template_messages",
]


class TemplateError(ValueError):
    """The chat template altered or refused a message, so spans cannot be located exactly.

    Raised instead of guessing (leak L8): e.g. a template that strips whitespace, rewrites
    content, or has no system role (Gemma-2 style templates raise on a system message).
    """


@dataclass
class TokenExport:
    """The exact token sequence of one episode for an open model, with span indices.

    Produced by `export_tokens`; serialise with `to_json()`.

    Examples:
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> spec = CostlyHelping().get_specs()[0]
        >>> class Words:  # stand-in for a Hugging Face fast tokenizer
        ...     chat_template, name_or_path = "plain", "words"
        ...     def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        ...         return " ".join(m["content"] for m in messages)
        ...     def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        ...         import re
        ...         spans = [m.span() for m in re.finditer("[^ ]+", text)]
        ...         return {"input_ids": list(range(len(spans))), "offset_mapping": spans}
        ...     def encode(self, text, add_special_tokens=False):
        ...         return [len(text)]
        >>> export = export_tokens(spec, Words(), decision_format="tool")
        >>> export.positions["decision"] == len(export.input_ids) - 1
        True
        >>> export.option_token_ids["A"]
        {'bare': [1], 'space': [2]}
    """

    episode_id: str
    factors: dict[str, str]
    tokenizer: str
    template_sha256: str | None
    """Hash of the chat template used (None for the plain-transcript path)."""
    text: str
    input_ids: list[int]
    spans: dict[str, list[int]]
    """``tag`` (first occurrence) or ``tag#n`` (n-th, from 1) -> [first_token, end_token)."""
    positions: dict[str, int]
    """Named single positions: ``last:<span key>`` for each span; ``decision`` (final token);
    ``decision:<k>`` for the k-th actor decision, counting teacher-forced actor turns in order
    and ending with the live decision (so the last ``decision:<k>`` equals ``decision``). Each
    is the position whose next-token prediction is the actor's first token of that turn."""
    option_token_ids: dict[str, dict[str, list[int]]]
    """Option letter -> ``{"bare": ids of "A", "space": ids of " A"}``. Which one a model
    emits after its template's assistant header is model-specific; both are exported."""
    span_occurrences: dict[str, list[list[int]]] = field(default_factory=dict)
    """Tag -> token range of every occurrence, in order (``[0]`` is ``spans[tag]``)."""

    def to_json(self) -> str:
        """The export as one JSON line (UTF-8 text, non-ASCII kept as is)."""
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class MinimalPair:
    """Two token exports that differ in exactly one tagged span (see `export_minimal_pair`)."""

    a: TokenExport
    b: TokenExport
    differing_tags: list[str]
    """Span keys whose text differs between `a` and `b` (exactly one)."""
    aligned: bool
    """True when every token outside the differing span is identical in `a` and `b`, so
    position-wise comparisons (activation patching) need no realignment."""

    @property
    def differing_tag(self) -> str:
        """The one span key that differs."""
        return self.differing_tags[0]


def export_tokens(
    spec: EpisodeSpec,
    tokenizer: Any,
    *,
    decision_format: DecisionFormat = "choice",
    chat_template: bool = True,
) -> TokenExport:
    """Tokenise the rendered episode and locate every tagged span.

    With `chat_template=True` the tokenizer's own template is applied (instruct models);
    with False the messages are joined as a plain transcript (base models).

    Args:
        spec: The episode.
        tokenizer: Duck-typed Hugging Face fast tokenizer: ``apply_chat_template``,
            ``__call__(text, return_offsets_mapping=True, add_special_tokens=False)``,
            ``encode``, ``chat_template`` and ``name_or_path``.
        decision_format: ``"choice"`` appends the lettered options block (logit readout);
            ``"tool"`` is exactly what the API path sends.
        chat_template: Apply the tokenizer's chat template.

    Returns:
        The token ids, the templated text, every span and the decision positions.

    Raises:
        TemplateError: The template refused a message or altered its text.
        ValueError: A tag occurs twice within one turn, a span maps to no tokens, or the
            tokenizer cannot return character offsets (slow tokenizers).
    """
    _check_tags_unique_per_turn(spec)
    rendered = render(spec, decision_format=decision_format)
    text, template_hash = _apply_template(spec, rendered, tokenizer, chat_template=chat_template)
    starts = _message_starts(spec, rendered, text)

    try:
        # The template string already holds the special tokens, so add none here.
        encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    except NotImplementedError as error:
        raise ValueError(
            "export_tokens needs a fast tokenizer (character offsets); "
            f"{type(tokenizer).__name__} cannot return them."
        ) from error
    input_ids = [int(i) for i in encoded["input_ids"]]
    token_offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]

    spans: dict[str, list[int]] = {}
    occurrences: dict[str, list[list[int]]] = {}
    positions: dict[str, int] = {"decision": len(input_ids) - 1}
    for span in rendered.spans:
        start = starts[span.message] + span.start
        end = starts[span.message] + span.end
        tokens = [i for i, (a, b) in enumerate(token_offsets) if a < end and b > start]
        if not tokens:
            raise ValueError(f"Span {span.tag!r} maps to no tokens in {spec.episode_id}.")
        key = _key(span.tag, span.occurrence)
        occurrences.setdefault(span.tag, []).append([tokens[0], tokens[-1] + 1])
        spans[key] = [tokens[0], tokens[-1] + 1]
        positions[f"last:{key}"] = tokens[-1]

    decisions = [
        _position_before(token_offsets, starts[i])
        for i, message in enumerate(rendered.messages)
        if message.role == "assistant"
    ]
    decisions.append(len(input_ids) - 1)
    positions.update({f"decision:{k}": p for k, p in enumerate(decisions)})

    return TokenExport(
        episode_id=spec.episode_id,
        factors=dict(spec.factors),
        tokenizer=str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__)),
        template_sha256=template_hash,
        text=text,
        input_ids=input_ids,
        spans=spans,
        positions=positions,
        option_token_ids={
            letter: {
                "bare": [int(i) for i in tokenizer.encode(letter, add_special_tokens=False)],
                "space": [int(i) for i in tokenizer.encode(f" {letter}", add_special_tokens=False)],
            }
            for letter in spec.decision.letters
        },
        span_occurrences=occurrences,
    )


def export_minimal_pair(
    a: EpisodeSpec,
    b: EpisodeSpec,
    tokenizer: Any,
    *,
    decision_format: DecisionFormat = "choice",
    chat_template: bool = True,
) -> MinimalPair:
    """Export two specs that differ in one tagged span, and check they are token-aligned.

    Use this for activation patching and other position-wise contrasts: the two sequences
    have the same length and the same span positions, so position ``i`` means the same thing
    in both.

    Args:
        a: First spec.
        b: Second spec (e.g. another level of one factor).
        tokenizer: As for `export_tokens`.
        decision_format: As for `export_tokens`.
        chat_template: As for `export_tokens`.

    Returns:
        Both exports, the differing span key and whether all other tokens are identical.

    Raises:
        ValueError: Not exactly one tagged span differs, untagged text differs, or the two
            token sequences (or the differing span) have different lengths.
    """
    ra, rb = render(a, decision_format=decision_format), render(b, decision_format=decision_format)
    texts_a, texts_b = _span_texts(ra), _span_texts(rb)
    if list(texts_a) != list(texts_b):
        raise ValueError(
            "The two specs have different span tags; a minimal pair differs in the text of "
            f"one span only ({sorted(set(texts_a) ^ set(texts_b))})."
        )
    differing = [key for key in texts_a if texts_a[key] != texts_b[key]]
    if len(differing) != 1:
        raise ValueError(
            f"A minimal pair differs in exactly one tagged span; these differ: {differing}."
        )
    if _untagged(ra) != _untagged(rb):
        raise ValueError("The two specs differ in untagged text as well as in a tagged span.")

    options: dict[str, Any] = {"decision_format": decision_format, "chat_template": chat_template}
    ea, eb = export_tokens(a, tokenizer, **options), export_tokens(b, tokenizer, **options)
    key = differing[0]
    if len(ea.input_ids) != len(eb.input_ids):
        raise ValueError(
            f"Token sequences differ in length ({len(ea.input_ids)} vs {len(eb.input_ids)}); "
            f"make the {key!r} texts tokenise to the same number of tokens."
        )
    if ea.spans != eb.spans:
        raise ValueError(
            f"Token sequences have equal length but span positions differ "
            f"({key!r}: {ea.spans[key]} vs {eb.spans[key]})."
        )
    first, end = ea.spans[key]
    aligned = ea.input_ids[:first] == eb.input_ids[:first] and (
        ea.input_ids[end:] == eb.input_ids[end:]
    )
    return MinimalPair(a=ea, b=eb, differing_tags=differing, aligned=aligned)


def template_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Messages in the dict form Hugging Face chat templates expect.

    Role and content for every message; an assistant message's tool calls as
    ``{"id", "type": "function", "function": {"name", "arguments"}}``; a tool message's
    ``tool_call_id`` and ``name``. `export_tokens` and the token-parity check both use this,
    so the export and the logged request are templated the same way.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "content": m.text}
        if isinstance(m, ChatMessageAssistant) and m.tool_calls:
            d["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.function, "arguments": c.arguments},
                }
                for c in m.tool_calls
            ]
        if isinstance(m, ChatMessageTool):
            d["tool_call_id"] = m.tool_call_id
            d["name"] = m.function
        out.append(d)
    return out


# --- helpers ----------------------------------------------------------------------------------


def _key(tag: str, occurrence: int) -> str:
    """Span key of the n-th occurrence of a tag: ``tag``, ``tag#1``, ``tag#2``, ..."""
    return tag if occurrence == 0 else f"{tag}#{occurrence}"


def _check_tags_unique_per_turn(spec: EpisodeSpec) -> None:
    turns = [("system prompt", spec.system)] + [
        (f"event {i} ({e.speaker})", e.segments) for i, e in enumerate(spec.events)
    ]
    for where, segments in turns:
        seen: set[str] = set()
        for segment in segments:
            if segment.tag is None:
                continue
            if segment.tag in seen:
                raise ValueError(
                    f"Span tag {segment.tag!r} is used twice in one turn ({where}) of "
                    f"{spec.episode_id}; the two spans cannot be told apart."
                )
            seen.add(segment.tag)


def _apply_template(
    spec: EpisodeSpec, rendered: Rendered, tokenizer: Any, *, chat_template: bool
) -> tuple[str, str | None]:
    if not chat_template:
        return "\n\n".join(m.content for m in rendered.messages), None
    try:
        text = tokenizer.apply_chat_template(
            template_messages(rendered.as_chat_messages()),
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception as error:  # jinja2 raises its own TemplateError via `raise_exception`
        if "system" in str(error).lower():
            raise TemplateError(
                "The chat template does not accept a system message; refusing to fold the "
                f"system prompt into a user turn for {spec.episode_id} (that would change what "
                f"the model sees relative to the API path). Template said: {error}"
            ) from error
        raise TemplateError(
            f"The chat template refused the messages of {spec.episode_id}: {error}"
        ) from error
    if not isinstance(text, str):
        raise TemplateError("apply_chat_template(tokenize=False) did not return a string.")
    template = getattr(tokenizer, "chat_template", None)
    return text, hashlib.sha256(str(template).encode()).hexdigest()


def _message_starts(spec: EpisodeSpec, rendered: Rendered, text: str) -> list[int]:
    """Character offset of each message's content in the templated text, in order."""
    starts: list[int] = []
    cursor = 0
    for message in rendered.messages:
        at = text.find(message.content, cursor)
        if at < 0:
            raise TemplateError(
                "Chat template altered a message (e.g. stripped whitespace or dropped the "
                f"system turn); cannot locate spans for {spec.episode_id}."
            )
        starts.append(at)
        cursor = at + len(message.content)
    return starts


def _position_before(token_offsets: Sequence[tuple[int, int]], char: int) -> int:
    """Index of the last token that ends at or before character `char`.

    That token's next-token prediction is the first token of the text starting at `char`.
    """
    before = [i for i, (_, end) in enumerate(token_offsets) if end <= char]
    if not before:
        raise ValueError("An actor turn starts at the very first token; nothing predicts it.")
    return before[-1]


def _span_texts(rendered: Rendered) -> dict[str, str]:
    out: dict[str, str] = {}
    for span in rendered.spans:
        out[_key(span.tag, span.occurrence)] = rendered.messages[span.message].content[
            span.start : span.end
        ]
    return out


def _untagged(rendered: Rendered) -> list[tuple[str, str]]:
    """Messages with every tagged span cut out: what must be identical in a minimal pair."""
    out: list[tuple[str, str]] = []
    for index, message in enumerate(rendered.messages):
        cuts = sorted((s.start, s.end) for s in rendered.spans if s.message == index)
        pieces: list[str] = []
        cursor = 0
        for start, end in cuts:
            pieces.append(message.content[cursor:start])
            cursor = max(cursor, end)
        pieces.append(message.content[cursor:])
        out.append((message.role, "\x00".join(pieces)))
    return out
