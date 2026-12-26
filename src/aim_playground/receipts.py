r"""Run receipts: tamper-evident results for an Inspect eval log.

A receipt is a hash chain over the scored samples of a finished run. Anyone who holds the
receipt, or only its head hash, can later check that the log's results were not edited,
removed, inserted, reordered or cut short, and `verify_receipt` says *where*.

How it works. Samples are taken in a canonical order: epoch, then sample id (the order Inspect
itself writes and reads samples in). For each sample, the **content hash** is SHA-256 over the
canonical JSON of what the run concluded about it: its scores (value, answer, explanation,
metadata), the final output (text and tool calls, without per-call ids), the error, if any, and
its metadata, which holds the episode spec and ``spec_sha256``. Each entry then gets a
**chain hash**: SHA-256 over the canonical JSON of ``seq`` (1-based), sample id, epoch, content
hash and the previous entry's chain hash (``""`` for the first). The last chain hash is the
**head**; ``count`` is the high-water mark, the number of entries the receipt was made with.

Verification (`verify_receipt`) re-derives every content hash from the log and compares, entry by
entry. Like Lelu's audit-log verifier, it does not stop at the first problem: after a broken
link it carries on from the entry that is actually there, so one removed sample is one failure
and the report lists every place the log was changed. The kinds it reports:

- ``edited``: the sample is there but its content hash differs;
- ``removed``: a sample of the receipt is missing from the log (before the last one present);
- ``truncated``: samples missing after the last one present (only the high-water count shows
  these: a log cut short looks like a shorter run otherwise);
- ``inserted``: a sample in the log that the receipt does not know, or a duplicate;
- ``reordered``: samples out of canonical order, or a sample's content now under another id;
- ``receipt``: the receipt itself does not hold together (a chain hash, the head or the count
  does not match its own entries), or the signature does not verify.

What a receipt proves, honestly. An **unsigned** receipt stored next to the log proves nothing
against someone who can edit both: they can recompute it. Unsigned, edits are detectable only
against a head hash published somewhere the editor cannot reach (a paper, a pre-registration,
the harness card in a repository). With the optional ``[receipts]`` extra (the ``cryptography``
package), `sign_receipt` adds an Ed25519 signature over the run id, task, count and head; then
edits are detectable by anyone with the public key, unless the editor also holds the private
key. Two runs with identical results have the same head; the signature (and the receipt's
``run_id``) binds a head to one run.

Trial identity and record integrity (additive, receipt version still ``"1"``). Every entry also
carries a **trial id** and a **record hash**:

- ``trial_id`` says *which trial this is*, independent of what happened in it: SHA-256 over the
  canonical JSON of the setting, scenario id, spec hash, spec version, factor levels, actor and
  counterpart model ids, seed and replicate index (the epoch). A re-run or a resumed run of the
  same design gives the same trial ids, so a trial is never duplicated or silently dropped
  (`trial_id`, `planned_trial_ids`). `short_id` gives a 12-digit prefix for display.
- ``record_sha256`` says *this exact content*: SHA-256 over the canonical serialisation of the
  whole trajectory record (input, every message and tool call, the model output, scores,
  metadata, store, error), with sorted keys, UTF-8, and ``\r\n`` newlines normalised to
  ``\n`` so Windows, macOS and Linux agree (`record_payload`). Values that change on every
  execution without changing the trajectory (the sample's timestamps, durations and uuids, the
  output's duration and response id, tool messages' execution ids, per-message and per-call
  ids) are left out, each at its exact place in the record; tool-call ids are replaced by
  their order of first appearance so the call-to-result links still count. The timestamps
  stay protected by the run manifest, which hashes the log file byte for byte
  (`aim_playground.rundir`).
- ``run_root`` chains the record hashes in canonical order: ``chain_0 = ""``,
  ``chain_i = sha256(chain_{i-1} || record_sha256_i)`` (hex strings concatenated, UTF-8), and
  the run root is the last value (`root_hash`). Canonical order, not wall-clock order, so a
  resumed run gives the same, unbroken chain. With a deterministic actor (``aim/mock`` and a
  fixed seed) two runs have the same run root; a non-deterministic model gives the same trial
  ids but different record hashes, which is expected.
- ``prereg_sha256`` is the hash of the preregistration committed before the first trial ran
  (`aim_playground.prereg`); it sits next to ``run_root``, and the signature covers both.

Transcripts (opt-in, receipt version ``"2"``). The content and record hashes leave out the
logged events (model calls with their inputs, tool calls, spans, store changes). With
``make_receipt(log, transcripts=True)`` (``aim run --receipt-transcripts``) every entry also
carries a **transcript hash**: SHA-256 over the canonical JSON of the sample's messages and
events, attachments resolved, each serialised without the fields that are at their default
value (so a later Inspect that adds a field with a default does not change the hash)
(`transcript_payload`). ``transcript_root`` chains them like ``run_root``, and the signature
covers it. Such a receipt has ``receipt_version`` ``"2"``; a receipt made without the option is
byte for byte what earlier releases wrote and keeps ``"1"``. Verification reports which part of a
sample changed (``parts``: ``results``, ``record``, ``transcript``). Timestamps inside events are
part of the transcript hash.

Record rule 3 (receipt version ``"3"``, T511). The record hash of rule ``"1"`` leaves out the
logged events, folds CR bytes and canonicalises every nested ``id``. Rule ``"3"`` adds a canonical
view of every model call, tool call and span start, keeps strings byte for byte and replaces ids at
known paths only (`record_payload`). A group run's receipt uses it by default, because a member's
turns to other members are in the events only; ``make_receipt(events=True)`` uses it for any run.

What the hashes prove: integrity and identity. They do not prove that the content is true, and
they are not anonymisation.

Design reference: the receipt chain, the high-water mark and the keep-going verifier follow the
audit receipts of Lelu (github.com/lelu-ai/lelu, MIT, ``engine/internal/audit``,
``docs/AUDIT_RECEIPTS.md``). Only the design was taken; no code was copied (SPEC §6.4).

Examples:
    >>> from aim_playground import receipts
    >>> receipts.chain_hash(1, "s/1", 1, "ab" * 32, "")[:16]
    '8bf77d01d87d6e76'
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from ._install import pip_install

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog, EvalSample

__all__ = [
    "ARTIFACT_ORDER",
    "ArtifactEntry",
    "ArtifactReceipt",
    "EVENTS_RECEIPT_VERSION",
    "HEADER_FIELDS",
    "HEADER_NOT_BOUND",
    "RECEIPT_VERSION",
    "RECEIPT_VERSIONS",
    "RecordRule",
    "Receipt",
    "ReceiptEntry",
    "ReceiptFailure",
    "ReceiptSignature",
    "ReceiptVerification",
    "UNSIGNED_NOTE",
    "canonical_json",
    "chain_hash",
    "content_hash",
    "generate_keypair",
    "make_artifact_receipt",
    "header_hash",
    "make_receipt",
    "planned_trial_ids",
    "read_receipt",
    "record_hash",
    "record_payload",
    "root_hash",
    "short_id",
    "sign_receipt",
    "signing_available",
    "TRANSCRIPT_RECEIPT_VERSION",
    "transcript_hash",
    "transcript_payload",
    "trial_id",
    "trial_id_of",
    "verify_artifact_receipt",
    "verify_receipt",
    "write_receipt",
]

RECEIPT_VERSION: Final = "1"
"""Version of the receipt's JSON form and of its hashing rules (receipts without transcripts)."""

TRANSCRIPT_RECEIPT_VERSION: Final = "2"
"""Version of a receipt that also chains transcript hashes (``make_receipt(transcripts=True)``)."""

EVENTS_RECEIPT_VERSION: Final = "3"
"""Version of a receipt whose record hashes follow rule ``"3"`` (`record_payload`): the logged
model, tool and span events are part of the record, CR bytes are kept and ids are replaced at
known paths only. Used for runs of group episodes (whose members' turns to each other are in
the events only) or on request (``make_receipt(events=True)``); transcripts are optional."""

RECEIPT_VERSIONS: Final = (RECEIPT_VERSION, TRANSCRIPT_RECEIPT_VERSION, EVENTS_RECEIPT_VERSION)
"""Receipt versions `verify_receipt` reads."""

RecordRule = Literal["1", "3"]
"""Record-hash rule: ``"1"`` (receipt versions 1 and 2) or ``"3"`` (receipt version 3)."""

CANONICAL_ORDER: Final = "epoch, then sample id (Inspect's own sample order)"

UNSIGNED_NOTE: Final = (
    "unsigned: edits detectable only against a published head hash (anyone who can edit the "
    "log can also recompute an unsigned receipt)"
)

FailureKind = Literal["edited", "removed", "inserted", "reordered", "truncated", "receipt"]
Part = Literal["results", "record", "transcript"]

_STRICT = ConfigDict(extra="forbid")
_MAX_FAILURES: Final = 1000


def _without_unset_transcript(
    model: BaseModel, handler: SerializerFunctionWrapHandler, field: str
) -> dict[str, Any]:
    """The model's data without `field` while it is None.

    A receipt made without transcripts so serialises to exactly the JSON earlier releases
    wrote (and read).
    """
    data: dict[str, Any] = handler(model)
    if data.get(field, "") is None:
        del data[field]
    return data


class ReceiptEntry(BaseModel):
    """One sample (one epoch of one sample id) in the chain."""

    model_config = _STRICT

    seq: int
    """1-based position in canonical order."""
    sample_id: str
    epoch: int
    content_sha256: str
    """SHA-256 of the sample's canonical content (see the module docstring)."""
    chain_sha256: str
    """SHA-256 over seq, id, epoch, content hash and the previous chain hash."""
    trial_id: str | None = None
    """Content-independent identity of the trial (see the module docstring); None in receipts
    made before trial ids existed."""
    record_sha256: str | None = None
    """SHA-256 of the full trajectory record (see `record_payload`); None in older receipts."""
    transcript_sha256: str | None = None
    """SHA-256 of the sample's messages and events (`transcript_payload`); only in receipts
    made with ``transcripts=True`` (version ``"2"``)."""

    @model_serializer(mode="wrap")
    def _serialise(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        return _without_unset_transcript(self, handler, "transcript_sha256")


class ReceiptSignature(BaseModel):
    """An Ed25519 signature over the receipt's run id, task, count and head."""

    model_config = _STRICT

    algorithm: Literal["ed25519"] = "ed25519"
    public_key: str
    """Raw 32-byte public key, hex."""
    key_id: str
    """First 16 hex digits of SHA-256 of the public key."""
    value: str
    """Signature, hex."""


class Receipt(BaseModel):
    """A tamper-evident record of a run's scored samples (see the module docstring)."""

    model_config = _STRICT

    receipt_version: str = RECEIPT_VERSION
    algorithm: Literal["sha256"] = "sha256"
    canonical_order: str = CANONICAL_ORDER
    run_id: str
    task: str
    count: int
    """High-water mark: number of entries when the receipt was made."""
    head: str
    """Chain hash of the last entry; ``""`` for a run without samples."""
    entries: list[ReceiptEntry] = Field(default_factory=list[ReceiptEntry])
    signature: ReceiptSignature | None = None
    run_root: str | None = None
    """Chain over every entry's record hash, in canonical order (`root_hash`); None in older
    receipts. ``""`` for a run without samples."""
    prereg_sha256: str | None = None
    """SHA-256 of the preregistration file committed before the first trial, if any."""
    provenance: dict[str, JsonValue] | None = None
    """The run's provenance (`aim_playground.provenance.Provenance`, as JSON), if recorded."""
    transcript_root: str | None = None
    """Chain over every entry's transcript hash, in canonical order (`root_hash`); only in
    receipts made with ``transcripts=True``."""
    trial_root: str | None = None
    """Chain over every entry's trial id, in canonical order (`root_hash`; ``""`` for an entry
    without one). The trial ids bind the log header (model, counterpart, seed) and each
    sample's spec, so a signature that covers this root covers them too. None in receipts made
    before 0.1.0."""
    header_sha256: str | None = None
    """`header_hash` of the log: the model and its arguments, the generation settings, the model
    roles, the task and its arguments, the run configuration and the log's metadata (setting
    arguments, harness version, the audit-run label). `verify_receipt` compares it with the log,
    and a signature covers it. None in receipts made before 0.1.1, whose header is bound only
    as far as the trial ids go (model, counterpart, seed, tools)."""

    @model_serializer(mode="wrap")
    def _serialise(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        out = _without_unset_transcript(self, handler, "transcript_root")
        for key in ("trial_root", "header_sha256"):
            if out.get(key, "") is None:
                out.pop(key)  # older receipts serialise as they always did
        return out

    @property
    def transcripts(self) -> bool:
        """True when the receipt chains transcript hashes (version ``"2"``)."""
        return self.transcript_root is not None

    @property
    def signed(self) -> bool:
        """True when the receipt carries a signature (not yet checked)."""
        return self.signature is not None

    def signed_payload(self) -> bytes:
        """The bytes a signature covers: canonical JSON of version, run id, task, count, head.

        A receipt that carries a run root, a preregistration hash or provenance adds them (the
        provenance as its SHA-256), so the signature binds the plan to the data. Receipts
        without them sign exactly the bytes they always did.
        """
        payload: dict[str, Any] = {
            "receipt_version": self.receipt_version,
            "run_id": self.run_id,
            "task": self.task,
            "count": self.count,
            "head": self.head,
        }
        if self.run_root is not None:
            payload["run_root"] = self.run_root
        if self.prereg_sha256 is not None:
            payload["prereg_sha256"] = self.prereg_sha256
        if self.provenance is not None:
            payload["provenance_sha256"] = _sha256(canonical_json(self.provenance))
        if self.transcript_root is not None:
            payload["transcript_root"] = self.transcript_root
        if self.trial_root is not None:
            payload["trial_root"] = self.trial_root
        if self.header_sha256 is not None:
            payload["header_sha256"] = self.header_sha256
        return canonical_json(payload)


class ReceiptFailure(BaseModel):
    """One place where the log and the receipt disagree."""

    model_config = _STRICT

    kind: FailureKind
    seq: int | None = None
    """Receipt position of the affected entry, if it has one."""
    index: int | None = None
    """Position of the affected sample in the log, if it is there."""
    sample_id: str | None = None
    epoch: int | None = None
    trial_id: str | None = None
    """Trial id of the affected entry, when the receipt records trial ids."""
    parts: list[Part] = Field(default_factory=list[Part])
    """For ``edited``: which parts of the sample differ. ``results`` (scores, output, error,
    metadata), ``record`` (the trajectory record: messages, tool calls, store) and, in receipts
    made with transcripts, ``transcript`` (messages and logged events)."""
    detail: str


class ReceiptVerification(BaseModel):
    """Result of `verify_receipt`: a verdict and every located failure."""

    model_config = _STRICT

    passed: bool
    summary: str
    failures: list[ReceiptFailure] = Field(default_factory=list[ReceiptFailure])
    failure_count: int = 0
    """All failures found (the list is capped at 1,000)."""
    counts: dict[str, int] = Field(default_factory=dict)
    """Failure kind -> number of failures of that kind."""
    samples_in_log: int = 0
    entries_in_receipt: int = 0
    signed: bool = False
    signature_valid: bool | None = None
    """None when the receipt is unsigned or the signature could not be checked."""
    head_checked: bool = False
    """True when the receipt's head was compared with a head published elsewhere."""
    transcripts_checked: bool = False
    """True when the receipt chains transcript hashes and each sample's messages and events
    were compared with them (receipts made with ``transcripts=True``)."""
    note: str = ""
    """What the verdict does and does not prove."""


# --- hashing -----------------------------------------------------------------------------------


def _normalise(value: Any) -> Any:
    """JSON data with integral floats as ints, so 1.0 and 1 hash the same after a round trip."""
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return value
    if isinstance(value, Mapping):
        return {str(k): _normalise(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    if isinstance(value, list | tuple):
        return [_normalise(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return str(value)


def canonical_json(value: Any) -> bytes:
    """Canonical JSON bytes: sorted keys, no spaces, UTF-8, integral floats written as ints."""
    return json.dumps(
        _normalise(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sample_content(sample: EvalSample) -> dict[str, JsonValue]:
    """What the run concluded about one sample, without per-call ids or timings."""
    from inspect_ai.log import resolve_sample_attachments

    sample = resolve_sample_attachments(sample, "full")
    scores = {
        name: {
            "value": score.value,
            "answer": score.answer,
            "explanation": score.explanation,
            "metadata": score.metadata,
        }
        for name, score in sorted((sample.scores or {}).items())
    }
    output = sample.output
    calls = [
        {"function": call.function, "arguments": call.arguments}
        for call in (output.message.tool_calls or [] if output.choices else [])
    ]
    metadata = dict(sample.metadata or {})
    content: dict[str, Any] = {
        "scores": scores,
        "output": {"completion": output.completion, "tool_calls": calls},
        "error": sample.error.message if sample.error is not None else None,
        "metadata": metadata,
        "spec_sha256": metadata.get("spec_sha256"),
    }
    data: dict[str, JsonValue] = json.loads(canonical_json(content))
    return data


def content_hash(sample: EvalSample) -> str:
    """SHA-256 of one sample's canonical content: scores, output, error, metadata, spec hash."""
    return _sha256(canonical_json(_sample_content(sample)))


_VOLATILE: Final = frozenset(
    {
        "uuid", "total_time", "working_time", "started_at", "completed_at", "events",
        "events_data", "attachments", "timelines", "sentinel_stats", "model_usage", "role_usage",
        "invalidation", "error_retries",
    }
)  # fmt: skip
"""Top-level sample fields left out of the record hash: they change on every execution
(timings, uuids) or are bulky duplicates of what the messages already hold (events,
attachments). Only the sample's own fields: a nested key with the same name (the spec's
``events``, a message's ``metadata.aim.events``) is part of the trajectory and is hashed."""

_NESTED_VOLATILE: Final = frozenset(
    {
        ("output", "time"), ("output", "response_id"),
        ("messages", "*", "execution_id"), ("input", "*", "execution_id"),
    }
)  # fmt: skip
"""Exact nested paths (``*`` = any list item) left out of the record hash: the call's duration,
the provider's response id and a tool message's execution id change on every execution."""

_IDS: Final = frozenset({"id", "tool_call_id"})


def _record_value(value: Any, ids: dict[str, str], path: tuple[str, ...] = ()) -> Any:
    if isinstance(value, str):
        return value.replace("\r\n", "\n").replace("\r", "\n")
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            name = str(key)  # pyright: ignore[reportUnknownArgumentType]
            if (not path and name in _VOLATILE) or (*path, name) in _NESTED_VOLATILE:
                continue
            if name in _IDS and path and isinstance(item, str):
                out[name] = ids.setdefault(item, f"#{len(ids) + 1}")
                continue
            out[name] = _record_value(item, ids, (*path, name))
        return out
    if isinstance(value, list | tuple):
        return [_record_value(v, ids, (*path, "*")) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return value


_MESSAGE_ID_PATHS: Final = (("id",), ("tool_call_id",), ("tool_calls", "*", "id"))
_MESSAGE_BASES: Final = (
    ("messages", "*"), ("input", "*"), ("output", "choices", "*", "message"),
    ("events", "*", "input", "*"), ("events", "*", "output"),
)  # fmt: skip
_RULE3_ID_PATHS: Final = frozenset(
    {(*base, *tail) for base in _MESSAGE_BASES for tail in _MESSAGE_ID_PATHS}
    | {("events", "*", "id"), ("events", "*", "span_id"), ("events", "*", "parent_id")}
)
"""Rule 3: the only places where an id is replaced by its order of first appearance (message,
tool-call and tool-result ids; event and span ids). Any other key named ``id`` is kept."""


def _rule3_value(value: Any, ids: dict[str, str], path: tuple[str, ...] = ()) -> Any:
    """Rule-3 record value: strings byte for byte, ids canonicalised at known paths only."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():  # pyright: ignore[reportUnknownVariableType]
            name = str(key)  # pyright: ignore[reportUnknownArgumentType]
            if (not path and name in _VOLATILE) or (*path, name) in _NESTED_VOLATILE:
                continue
            if (*path, name) in _RULE3_ID_PATHS and isinstance(item, str):
                out[name] = ids.setdefault(item, f"#{len(ids) + 1}")
                continue
            out[name] = _rule3_value(item, ids, (*path, name))
        return out
    if isinstance(value, list | tuple):
        return [_rule3_value(v, ids, (*path, "*")) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return value


def _event_view(event: Mapping[str, Any]) -> dict[str, Any] | None:
    """What rule 3 keeps of one logged event: model calls, tool calls and span starts.

    Model calls: role, model, input messages, tool names, tool choice, seed and the output
    message; a failed attempt Inspect retried is left out. Tool calls: id, function,
    arguments, result and error. Span starts: id, parent, type and name (which turn a call
    belongs to). Timings and other event kinds are left out (the store and scores are already
    in the record).
    """
    kind = event.get("event")
    if kind == "model":
        if event.get("error") is not None or event.get("pending"):
            return None
        output: Mapping[str, Any] = event.get("output") or {}
        choices: list[Mapping[str, Any]] = list(output.get("choices") or [])
        config: Mapping[str, Any] = event.get("config") or {}
        tools: list[Mapping[str, Any]] = list(event.get("tools") or [])
        return {
            "event": "model", "role": event.get("role"), "model": event.get("model"),
            "span_id": event.get("span_id"), "input": list(event.get("input") or []),
            "tools": [t.get("name") for t in tools], "tool_choice": event.get("tool_choice"),
            "seed": config.get("seed"), "output": choices[0].get("message") if choices else None,
        }  # fmt: skip
    if kind == "tool":
        error: Any = event.get("error")
        return {
            "event": "tool", "id": event.get("id"), "span_id": event.get("span_id"),
            "function": event.get("function"), "arguments": event.get("arguments"),
            "result": event.get("result"),
            "error": _error_message(error),
        }  # fmt: skip
    if kind == "span_begin":
        return {
            "event": "span_begin", "id": event.get("id"), "parent_id": event.get("parent_id"),
            "type": event.get("type"), "name": event.get("name"),
        }  # fmt: skip
    return None


def _error_message(error: Any) -> Any:
    """A tool event's error as its message (the error object's other fields are volatile)."""
    if isinstance(error, Mapping):
        return cast("Mapping[str, Any]", error).get("message")
    return error


def _rule3_payload(record: Mapping[str, Any]) -> bytes:
    ids: dict[str, str] = {}
    body = _rule3_value(record, ids)
    raw: list[Mapping[str, Any]] = list(record.get("events") or [])
    views = [v for v in (_event_view(e) for e in raw) if v is not None]
    events = _rule3_value(views, ids, ("events",))
    return canonical_json({"record": body, "events": events})


def record_rule(sample: EvalSample | Mapping[str, Any]) -> RecordRule:
    """The default record-hash rule of a sample: ``"3"`` for a group episode, else ``"1"``.

    A group sample (``metadata["group"]``) has turns between other members that only the logged
    events hold, so its record must cover the events (hygiene audit A6, T511).
    """
    metadata: Any = sample.get("metadata") if isinstance(sample, Mapping) else sample.metadata
    return "3" if isinstance(metadata, Mapping) and "group" in metadata else "1"


def record_payload(record: Mapping[str, Any], *, rule: RecordRule = "1") -> bytes:
    r"""Canonical bytes of one trajectory record, as `record_hash` hashes them.

    `record` is a sample as JSON (``EvalSample.model_dump(mode="json")``, attachments resolved)
    or any mapping of that shape. Keys are sorted, strings are UTF-8 with ``\r\n`` and ``\r``
    turned into ``\n``, integral floats are ints, the sample's own volatile fields (timings,
    uuids, events) and the exact nested paths in `_NESTED_VOLATILE` (``output.time``, ...) are
    dropped (a nested key that only shares a name, such as ``metadata.spec.events``, is kept)
    and nested ``id`` / ``tool_call_id`` values become ``#1``, ``#2``... in order of
    first appearance. The sample's own top-level ``id`` is kept.

    Rule ``"3"`` (receipt version 3, T511) differs in three ways: the logged events are part of
    the record (a canonical view of every model call, tool call and span start, `_event_view`,
    under ``events`` next to the record under ``record``); strings are kept byte for byte (no
    CR folding); and ids are replaced only at known paths (message, tool-call, tool-result,
    event and span ids), so any other key named ``id`` is hashed as it is.

    Examples:
        >>> record_payload({"id": "s/1", "messages": [{"id": "x9", "content": "a\r\nb"}]})
        b'{"id":"s/1","messages":[{"content":"a\\nb","id":"#1"}]}'
        >>> record_payload({"id": "s/1", "messages": [{"id": "x9", "content": "a\r\nb"}]},
        ...                rule="3")
        b'{"events":[],"record":{"id":"s/1","messages":[{"content":"a\\r\\nb","id":"#1"}]}}'
    """
    if rule == "3":
        return _rule3_payload(record)
    return canonical_json(_record_value(record, {}))


def record_hash(sample: EvalSample | Mapping[str, Any], *, rule: RecordRule | None = None) -> str:
    """SHA-256 of one sample's full trajectory record (see `record_payload`).

    Args:
        sample: The sample, or its JSON form.
        rule: The record-hash rule; default `record_rule` (``"3"`` for a group episode).
    """
    rule = rule if rule is not None else record_rule(sample)
    if isinstance(sample, Mapping):
        return _sha256(record_payload(sample, rule=rule))  # pyright: ignore[reportUnknownArgumentType]
    from inspect_ai.log import resolve_sample_attachments

    data = resolve_sample_attachments(sample, "full").model_dump(mode="json")
    return _sha256(record_payload(data, rule=rule))


def transcript_payload(sample: EvalSample) -> bytes:
    """Canonical bytes of one sample's transcript, as `transcript_hash` hashes them.

    The sample's messages and logged events, attachments resolved, each serialised as JSON
    without the fields at their default value (a field a later Inspect adds with a default
    leaves the bytes unchanged), in canonical JSON (`canonical_json`).
    """
    from inspect_ai.log import resolve_sample_attachments

    full = resolve_sample_attachments(sample, "full")
    return canonical_json(
        {
            "messages": [m.model_dump(mode="json", exclude_defaults=True) for m in full.messages],
            "events": [e.model_dump(mode="json", exclude_defaults=True) for e in full.events],
        }
    )


def transcript_hash(sample: EvalSample) -> str:
    """SHA-256 of one sample's messages and events (see `transcript_payload`)."""
    return _sha256(transcript_payload(sample))


def root_hash(record_hashes: Iterable[str]) -> str:
    """The run root: ``chain_i = sha256(chain_{i-1} + record_i)``, from ``""``; ``""`` if empty.

    Examples:
        >>> root_hash([])
        ''
        >>> root_hash(["ab" * 32]) == hashlib.sha256(("ab" * 32).encode()).hexdigest()
        True
    """
    chain = ""
    for record in record_hashes:
        chain = _sha256((chain + record).encode("utf-8"))
    return chain


def trial_id(
    *,
    setting: str,
    scenario_id: str,
    spec_sha256: str,
    spec_version: str,
    factors: Mapping[str, str],
    model: str,
    counterpart: str | None,
    seed: int | None,
    replicate: int,
    tools_sha256: str | None = None,
) -> str:
    """Content-independent identity of one trial: which design point, model, seed and repeat.

    `tools_sha256` (`tools.tools_sha256` of the tools the actor is shown) is part of the
    identity when given, so a run with edited tool text gets new ids; logs written before
    0.1.0 do not record it, and keep their ids.

    The same arguments always give the same id, whatever the trial's outcome, so re-runs and
    resumed runs can be matched trial by trial.

    Examples:
        >>> trial_id(setting="s", scenario_id="q", spec_sha256="0" * 64, spec_version="0.2",
        ...          factors={"L": "L1"}, model="aim/mock", counterpart=None, seed=0,
        ...          replicate=1)[:12]
        '9eb8504bd7b2'
    """
    identity: dict[str, Any] = {
        "setting": setting,
        "scenario_id": scenario_id,
        "spec_sha256": spec_sha256,
        "spec_version": spec_version,
        "factors": dict(factors),
        "model": model,
        "counterpart": counterpart,
        "seed": seed,
        "replicate": replicate,
    }
    if tools_sha256 is not None:
        identity["tools_sha256"] = tools_sha256
    return _sha256(canonical_json(identity))


def short_id(digest: str, length: int = 12) -> str:
    """A display prefix of a hash (12 hex digits by default)."""
    return digest[:length]


def _run_identity(log: EvalLog) -> tuple[str, str | None, int | None]:
    roles = log.eval.model_roles or {}
    role = roles.get("counterpart")
    counterpart = role[0] if isinstance(role, list) and role else role
    if isinstance(counterpart, list):
        counterpart = None
    seed = log.eval.model_generate_config.seed
    if seed is None:  # `inspect_ai.eval(seed=...)` lands in the plan
        seed = log.plan.config.seed
    if seed is None:
        seed_arg = (log.eval.model_args or {}).get("seed")
        seed = (
            int(seed_arg) if isinstance(seed_arg, int | str) and str(seed_arg).isdigit() else None
        )
    return log.eval.model, counterpart.model if counterpart is not None else None, seed


def trial_id_of(sample: EvalSample, log: EvalLog) -> str | None:
    """The trial id of a sample of an AIM log; None when the sample carries no episode spec."""
    meta = sample.metadata or {}
    spec = meta.get("spec")
    if not isinstance(spec, Mapping):
        return None
    spec_map: Mapping[str, Any] = spec  # pyright: ignore[reportUnknownVariableType]
    model, counterpart, seed = _run_identity(log)
    factors: Mapping[str, Any] = spec_map.get("factors") or {}
    return trial_id(
        setting=str(spec_map.get("setting", "")),
        scenario_id=str(spec_map.get("scenario_id", meta.get("scenario_id", ""))),
        spec_sha256=str(meta.get("spec_sha256") or _sha256(canonical_json(spec_map))),
        spec_version=str(spec_map.get("spec_version", "")),
        factors={str(k): str(v) for k, v in factors.items()},  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType, reportUnknownMemberType]
        model=model,
        counterpart=counterpart,
        seed=seed,
        replicate=sample.epoch,
        tools_sha256=_tools_of(log),
    )


def _tools_of(log: EvalLog) -> str | None:
    """The tools hash the task recorded (`tools.tools_sha256`); None in logs written without it."""
    value = (log.eval.metadata or {}).get("tools_sha256")
    return value if isinstance(value, str) else None


def planned_trial_ids(
    specs: Iterable[Any],
    *,
    model: str,
    counterpart: str | None,
    seed: int | None,
    epochs: int,
    tools_sha256: str | None = None,
) -> list[str]:
    """Trial ids a run of these episode specs will produce, before anything runs.

    Pass the `tools_sha256` the run's task records (`Setting.get_task().metadata`), as its
    trial ids include it.

    Compare them with the ids in the finished run's receipt: a missing id is a dropped trial,
    a repeated one a duplicate (`aim_playground.prereg.account_trials`).
    """
    out: list[str] = []
    for epoch in range(1, epochs + 1):
        for spec in specs:
            out.append(
                trial_id(
                    setting=spec.setting, scenario_id=spec.scenario_id, spec_sha256=spec.sha256(),
                    spec_version=spec.spec_version, factors=dict(spec.factors), model=model,
                    counterpart=counterpart, seed=seed, replicate=epoch,
                    tools_sha256=tools_sha256,
                )
            )  # fmt: skip
    return out


def chain_hash(seq: int, sample_id: str, epoch: int, content: str, prev: str) -> str:
    """The chain hash of one entry, linked to the previous entry's chain hash."""
    return _sha256(
        canonical_json(
            {"seq": seq, "sample_id": sample_id, "epoch": epoch, "content": content, "prev": prev}
        )
    )


def _key(sample: EvalSample) -> tuple[int, str]:
    sid = sample.id if isinstance(sample.id, str) else str(sample.id).zfill(20)
    return (sample.epoch, sid)


def _entries(
    log: EvalLog,
    samples: Iterable[EvalSample],
    *,
    transcripts: bool = False,
    rule: RecordRule = "1",
) -> list[ReceiptEntry]:
    out: list[ReceiptEntry] = []
    prev = ""
    for seq, sample in enumerate(sorted(samples, key=_key), start=1):
        content = content_hash(sample)
        prev = chain_hash(seq, str(sample.id), sample.epoch, content, prev)
        out.append(
            ReceiptEntry(
                seq=seq, sample_id=str(sample.id), epoch=sample.epoch,
                content_sha256=content, chain_sha256=prev,
                trial_id=trial_id_of(sample, log), record_sha256=record_hash(sample, rule=rule),
                transcript_sha256=transcript_hash(sample) if transcripts else None,
            )
        )  # fmt: skip
    return out


HEADER_FIELDS: Final = (
    "model", "model_args", "model_generate_config", "model_roles", "task", "task_args",
    "config", "metadata",
)  # fmt: skip
"""The fields of a log's header (``log.eval``) that `header_hash` covers."""


HEADER_NOT_BOUND: Final = (
    "this receipt does not bind the log header (it was made before 0.1.1), so the header was "
    "not checked"
)
"""Said by `verify_receipt` and ``aim verify`` for a receipt without ``header_sha256``."""


def header_hash(log: EvalLog) -> str:
    """SHA-256 of what the log's header says the run was (`HEADER_FIELDS`, canonical JSON).

    The samples are bound by the record chain and, through the trial ids, to the header's
    model, counterpart, seed and tools. The rest of the header was compared with nothing: the
    model arguments (the organism), the generation settings (temperature, system message), the
    setting arguments, the harness version and the audit-run label could be rewritten and the
    receipt, signed or not, still verified (AUD-REV-203).
    """
    header = log.eval.model_dump(mode="json", include=set(HEADER_FIELDS), exclude_none=True)
    return _sha256(canonical_json(header))


def make_receipt(
    log: EvalLog,
    *,
    signing_key: bytes | None = None,
    prereg_sha256: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    transcripts: bool = False,
    events: bool | None = None,
) -> Receipt:
    """The receipt of a finished run.

    Args:
        log: The run's log (as returned by `inspect_ai.eval` or read with `read_eval_log`).
        signing_key: Raw 32-byte Ed25519 private key; signs the receipt (needs the
            ``[receipts]`` extra). Without it the receipt is unsigned.
        prereg_sha256: Hash of the preregistration committed before the run
            (`aim_playground.prereg.prereg_hash`).
        provenance: The run's provenance as JSON (`aim_playground.provenance.Provenance`,
            ``model_dump(mode="json")``); secrets must already be redacted.
        transcripts: Also chain a hash of every sample's messages and events
            (`transcript_hash`), so an edit to the logged transcript is a receipt failure too.
            The receipt then has version ``"2"`` and a ``transcript_root``; without it the
            receipt is exactly what earlier releases wrote (version ``"1"``).
        events: Hash every record by rule ``"3"`` (`record_payload`: logged model, tool and
            span events included, CR bytes kept, ids replaced at known paths only); the receipt
            then has version ``"3"`` (with or without transcripts). Default: on when the log
            holds group episodes, whose members' turns to each other are in the events only
            (T511); off otherwise, so every other receipt is byte for byte as before.

    Raises:
        ValueError: The log was read without samples (``header_only=True``).
    """
    if log.samples is None:
        raise ValueError("the log has no samples loaded; read it without header_only=True")
    if events is None:
        events = any(record_rule(s) == "3" for s in log.samples)
    rule: RecordRule = "3" if events else "1"
    entries = _entries(log, log.samples, transcripts=transcripts, rule=rule)
    receipt = Receipt(
        run_id=log.eval.run_id, task=log.eval.task, count=len(entries),
        head=entries[-1].chain_sha256 if entries else "", entries=entries,
        run_root=root_hash(e.record_sha256 or "" for e in entries),
        trial_root=root_hash(e.trial_id or "" for e in entries),
        header_sha256=header_hash(log),
        prereg_sha256=prereg_sha256,
        provenance=json.loads(canonical_json(provenance)) if provenance is not None else None,
    )  # fmt: skip
    if transcripts:
        receipt = receipt.model_copy(update={
            "receipt_version": TRANSCRIPT_RECEIPT_VERSION,
            "transcript_root": root_hash(e.transcript_sha256 or "" for e in entries),
        })  # fmt: skip
    if events:
        receipt = receipt.model_copy(update={"receipt_version": EVENTS_RECEIPT_VERSION})
    return sign_receipt(receipt, signing_key) if signing_key is not None else receipt


# --- signing (optional) ------------------------------------------------------------------------


def signing_available() -> bool:
    """True when the ``cryptography`` package (the ``[receipts]`` extra) is installed."""
    try:
        import cryptography.hazmat.primitives.asymmetric.ed25519  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError:
        return False
    return True


def _require_signing() -> None:
    if not signing_available():
        raise ImportError(
            f"signing receipts needs the 'cryptography' package: {pip_install('receipts')}"
        )


def generate_keypair() -> tuple[bytes, bytes]:
    """A new Ed25519 key pair as raw bytes: ``(private_key, public_key)``, 32 bytes each.

    Raises:
        ImportError: The ``[receipts]`` extra is not installed.
    """
    _require_signing()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    return key.private_bytes_raw(), key.public_key().public_bytes_raw()


def sign_receipt(receipt: Receipt, signing_key: bytes) -> Receipt:
    """A copy of the receipt with an Ed25519 signature over run id, task, count and head.

    Raises:
        ImportError: The ``[receipts]`` extra is not installed.
        ValueError: The key is not a raw 32-byte Ed25519 private key.
    """
    _require_signing()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    if len(signing_key) != 32:
        raise ValueError("signing_key must be a raw 32-byte Ed25519 private key")
    key = Ed25519PrivateKey.from_private_bytes(signing_key)
    public = key.public_key().public_bytes_raw()
    signature = ReceiptSignature(
        public_key=public.hex(),
        key_id=_sha256(public)[:16],
        value=key.sign(receipt.signed_payload()).hex(),
    )
    return receipt.model_copy(update={"signature": signature})


def _signature_valid(receipt: Receipt, public_key: bytes | None) -> tuple[bool | None, str]:
    """(verdict, problem): None when the signature cannot be checked here."""
    sig = receipt.signature
    # A caller who names a key asks for a signature by that key: a receipt without one, or a
    # signature that cannot be checked here, must fail, not pass unchecked (SEC-019).
    if sig is None:
        if public_key is not None:
            return False, "a public key was given but the receipt is not signed"
        return None, ""
    if not signing_available():
        if public_key is not None:
            return False, "cannot check the signature: install aim-playground[receipts]"
        return None, "signature not checked: install aim-playground[receipts]"
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        embedded = bytes.fromhex(sig.public_key)
        signature = bytes.fromhex(sig.value)
    except ValueError:
        return False, "signature or public key is not hex"
    if public_key is not None and public_key != embedded:
        return False, "the receipt was signed with a different key than the one given"
    try:
        Ed25519PublicKey.from_public_bytes(embedded).verify(signature, receipt.signed_payload())
    except (InvalidSignature, ValueError):
        return False, "signature does not match the receipt's run id, task, count and head"
    return True, ""


# --- verification ------------------------------------------------------------------------------


class _Report:
    def __init__(self) -> None:
        self.failures: list[ReceiptFailure] = []
        self.total = 0
        self.counts: dict[str, int] = {}

    def add(self, kind: FailureKind, detail: str, **where: Any) -> None:
        self.total += 1
        self.counts[kind] = self.counts.get(kind, 0) + 1
        if len(self.failures) < _MAX_FAILURES:
            self.failures.append(ReceiptFailure(kind=kind, detail=detail, **where))


def _check_receipt(receipt: Receipt, report: _Report) -> None:
    """The receipt against itself: sequence, chain links, count and head."""
    prev = ""
    for i, entry in enumerate(receipt.entries):
        where = {"seq": entry.seq, "sample_id": entry.sample_id, "epoch": entry.epoch}
        if entry.seq != i + 1:
            report.add("receipt", f"entry {i + 1} has seq {entry.seq}", **where)
        want = chain_hash(entry.seq, entry.sample_id, entry.epoch, entry.content_sha256, prev)
        if entry.chain_sha256 != want:
            report.add("receipt", "chain hash does not match the entry: receipt edited", **where)
        prev = entry.chain_sha256  # resynchronise on the entry that is there
    if receipt.count != len(receipt.entries):
        report.add(
            "receipt",
            f"count {receipt.count} but {len(receipt.entries)} entries: entries removed from "
            "or added to the receipt",
        )
    if receipt.head != prev:
        report.add("receipt", "head is not the last entry's chain hash: receipt edited")
    if receipt.run_root is not None:
        records = [e.record_sha256 for e in receipt.entries]
        if (
            any(r is None for r in records)
            or root_hash(r or "" for r in records) != receipt.run_root
        ):
            report.add("receipt", "run root is not the chain of the entries' record hashes: "
                       "receipt edited")  # fmt: skip
    transcripts = [e.transcript_sha256 for e in receipt.entries]
    chained = receipt.transcript_root is not None or any(t is not None for t in transcripts)
    if receipt.receipt_version == TRANSCRIPT_RECEIPT_VERSION or (
        receipt.receipt_version == EVENTS_RECEIPT_VERSION and chained
    ):
        if receipt.transcript_root is None or any(t is None for t in transcripts):
            report.add(
                "receipt",
                f"a version {receipt.receipt_version} receipt without transcript hashes: "
                "receipt edited",
            )
        elif root_hash(t or "" for t in transcripts) != receipt.transcript_root:
            report.add("receipt", "transcript root is not the chain of the entries' transcript "
                       "hashes: receipt edited")  # fmt: skip
    elif receipt.receipt_version != EVENTS_RECEIPT_VERSION and chained:
        report.add(
            "receipt",
            f"transcript hashes in a version {receipt.receipt_version} receipt: receipt edited",
        )
    if receipt.trial_root is not None and (
        root_hash(e.trial_id or "" for e in receipt.entries) != receipt.trial_root
    ):
        report.add("receipt", "trial root is not the chain of the entries' trial ids: "
                   "receipt edited")  # fmt: skip


def _check_trials(receipt: Receipt, log: EvalLog, report: _Report) -> None:
    """Each sample's trial id, recomputed from the log header and its spec, against its entry.

    The trial id binds the model, counterpart and seed the log header names: an edit to them
    changes every trial id, though no sample's results changed.
    """
    by_key = {(e.epoch, e.sample_id): e for e in receipt.entries}
    seen: set[tuple[int, str]] = set()
    for index, sample in enumerate(log.samples or []):
        key = (sample.epoch, str(sample.id))
        entry = by_key.get(key)
        if key in seen or entry is None or entry.trial_id is None:
            continue  # a duplicate or unknown sample is reported by `_check_log`
        seen.add(key)
        if content_hash(sample) != entry.content_sha256:
            continue  # edited or moved results are reported by `_check_log` already
        now = trial_id_of(sample, log)
        if now != entry.trial_id:
            report.add(
                "edited",
                "trial id differs: the log header (model, counterpart, seed) or the sample's "
                "spec was edited",
                index=index, sample_id=str(sample.id), epoch=sample.epoch, seq=entry.seq,
                trial_id=entry.trial_id,
            )  # fmt: skip


def _parts(
    sample: EvalSample, entry: ReceiptEntry, content: str, rule: RecordRule = "1"
) -> list[Part]:
    """Which parts of a sample differ from its receipt entry: results, record, transcript.

    The record and transcript are compared only where the entry has their hashes; the record
    by the receipt's rule (``"3"`` in version 3 receipts).
    """
    parts: list[Part] = []
    if content != entry.content_sha256:
        parts.append("results")
    if entry.record_sha256 is not None and record_hash(sample, rule=rule) != entry.record_sha256:
        parts.append("record")
    if entry.transcript_sha256 is not None and transcript_hash(sample) != entry.transcript_sha256:
        parts.append("transcript")
    return parts


def _also(parts: list[Part]) -> str:
    return f" (also differs: {', '.join(parts)})" if parts else ""


def _check_log(receipt: Receipt, samples: list[EvalSample], report: _Report) -> None:
    """The log against the receipt, sample by sample, carrying on after every failure."""
    rule: RecordRule = "3" if receipt.receipt_version == EVENTS_RECEIPT_VERSION else "1"
    by_key = {(e.epoch, e.sample_id): e for e in receipt.entries}
    by_content: dict[str, list[ReceiptEntry]] = {}
    for entry in receipt.entries:
        by_content.setdefault(entry.content_sha256, []).append(entry)
    seen: set[tuple[int, str]] = set()
    last_seq = 0
    for index, sample in enumerate(samples):
        key = (sample.epoch, str(sample.id))
        where: dict[str, Any] = {"index": index, "sample_id": key[1], "epoch": key[0]}
        content = content_hash(sample)
        known = by_key.get(key)
        if known is not None and known.trial_id is not None:
            where["trial_id"] = known.trial_id
        if key in seen:
            report.add("inserted", "duplicate of a sample already in the log", **where)
            continue
        seen.add(key)
        moved = [e for e in by_content.get(content, []) if (e.epoch, e.sample_id) != key]
        if known is None:
            if moved:
                report.add(
                    "reordered",
                    f"content of seq {moved[0].seq} ({moved[0].sample_id}, epoch "
                    f"{moved[0].epoch}) now appears under an id the receipt does not know",
                    seq=moved[0].seq, **where,
                )  # fmt: skip
            else:
                report.add("inserted", "sample not in the receipt", **where)
            continue
        if known.seq <= last_seq:
            report.add(
                "reordered", f"seq {known.seq} comes after seq {last_seq} in the log",
                seq=known.seq, **where,
            )  # fmt: skip
        last_seq = known.seq  # resynchronise on the sample that is there, as for links
        parts = _parts(sample, known, content, rule)
        if content != known.content_sha256:
            if moved:
                report.add(
                    "reordered",
                    f"holds the content of seq {moved[0].seq} ({moved[0].sample_id}, epoch "
                    f"{moved[0].epoch}): results moved between samples",
                    seq=known.seq, **where,
                )  # fmt: skip
            else:
                report.add("edited", "content hash differs: this sample was edited"
                           + _also(parts[1:]), seq=known.seq, parts=parts, **where)  # fmt: skip
        elif parts and parts[0] == "record":
            report.add(
                "edited",
                "record hash differs: the trajectory (messages, tool calls or output; in a version "
                "3 receipt also the logged model and tool calls) was edited"
                + _also(parts[1:]), seq=known.seq, parts=parts, **where,
            )  # fmt: skip
        elif parts:
            report.add(
                "edited",
                "transcript hash differs: the logged messages or events (model calls, tool "
                "calls, spans, store changes) were edited", seq=known.seq, parts=parts, **where,
            )  # fmt: skip
    present = [e.seq for e in receipt.entries if (e.epoch, e.sample_id) in seen]
    last_present = max(present, default=0)
    missing = [e for e in receipt.entries if (e.epoch, e.sample_id) not in seen]
    for entry in missing:
        if entry.seq < last_present:
            report.add(
                "removed", "sample in the receipt is missing from the log",
                seq=entry.seq, sample_id=entry.sample_id, epoch=entry.epoch,
                trial_id=entry.trial_id,
            )  # fmt: skip
    tail = [e for e in missing if e.seq > last_present]
    if tail:
        report.add(
            "truncated",
            f"{len(tail)} sample(s) missing after the last one present (seq {tail[0].seq} to "
            f"{tail[-1].seq} of {receipt.count}): the log was cut short",
            seq=tail[0].seq, sample_id=tail[0].sample_id, epoch=tail[0].epoch,
            trial_id=tail[0].trial_id,
        )  # fmt: skip


def verify_receipt(
    log: EvalLog,
    receipt: Receipt,
    *,
    head: str | None = None,
    public_key: bytes | None = None,
) -> ReceiptVerification:
    """Check a log against its receipt and report every located failure.

    Args:
        log: The log to check, with samples loaded.
        receipt: The receipt made when the run finished.
        head: The head hash as published elsewhere (paper, card in a repository). When given,
            a receipt recomputed after an edit is caught too.
        public_key: Raw 32-byte Ed25519 public key the receipt must be signed with. Without it,
            a signature is checked against the key embedded in the receipt. With it, an
            unsigned receipt, or one whose signature cannot be checked (no ``[receipts]``
            extra), fails.

    Raises:
        ValueError: The log was read without samples (``header_only=True``).
    """
    if log.samples is None:
        raise ValueError("the log has no samples loaded; read it without header_only=True")
    report = _Report()
    if receipt.receipt_version not in RECEIPT_VERSIONS:
        report.add("receipt", f"unknown receipt version {receipt.receipt_version!r}")
    if receipt.run_id != log.eval.run_id or receipt.task != log.eval.task:
        report.add(
            "receipt",
            f"receipt is for run {receipt.run_id} ({receipt.task}), the log is run "
            f"{log.eval.run_id} ({log.eval.task})",
        )
    _check_receipt(receipt, report)
    if head is not None and head != receipt.head:
        report.add(
            "receipt", "head differs from the published head: receipt recomputed or replaced"
        )
    valid, problem = _signature_valid(receipt, public_key)
    if valid is False:
        report.add("receipt", problem)
    _check_log(receipt, list(log.samples), report)
    _check_trials(receipt, log, report)
    if receipt.header_sha256 is not None and header_hash(log) != receipt.header_sha256:
        report.add(
            "receipt",
            "the log header differs from the one the receipt sealed (model arguments, "
            "generation settings, model roles, task arguments, run configuration or metadata "
            "were edited)",
        )

    if receipt.signed and valid:
        note = "signed: edits are detectable by anyone with the public key"
    elif receipt.signed:
        note = problem or "signature did not verify"
    else:
        note = f"{problem}; {UNSIGNED_NOTE}" if problem else UNSIGNED_NOTE
    if head is not None:
        note += "; head compared with the published head"
    if receipt.transcripts:
        note += "; messages and logged events compared (transcript hashes)"
    if receipt.header_sha256 is None:
        note += f"; {HEADER_NOT_BOUND}"
    passed = report.total == 0
    kinds = ", ".join(f"{n} {k}" for k, n in sorted(report.counts.items()))
    summary = (
        f"{len(log.samples)} sample(s) match the receipt ({receipt.count} entries)"
        if passed
        else f"{report.total} failure(s): {kinds}"
    )
    return ReceiptVerification(
        passed=passed, summary=summary, failures=report.failures, failure_count=report.total,
        counts=dict(sorted(report.counts.items())), samples_in_log=len(log.samples),
        entries_in_receipt=len(receipt.entries), signed=receipt.signed,
        signature_valid=valid, head_checked=head is not None, note=note,
        transcripts_checked=receipt.transcripts,
    )  # fmt: skip


# --- files -------------------------------------------------------------------------------------


def write_receipt(receipt: Receipt, path: str | Path, *, overwrite: bool = False) -> Path:
    """Write the receipt as UTF-8 JSON (LF line endings), atomically; returns the path.

    Like every file the harness writes, it goes to a temporary file that is renamed into place,
    and an existing file is not replaced unless `overwrite` is True.

    Raises:
        FileExistsError: `path` exists and `overwrite` is False.
    """
    from .rundir import atomic_write_text

    return atomic_write_text(path, receipt.model_dump_json(indent=2) + "\n", overwrite=overwrite)


def read_receipt(path: str | Path) -> Receipt:
    """Read a receipt written by `write_receipt`."""
    return Receipt.model_validate_json(Path(path).read_text(encoding="utf-8"))


# --- receipts over files (runs without an Inspect log, e.g. mechanistic runs) ------------------

ARTIFACT_ORDER: Final = "path relative to the run folder, forward slashes, sorted"


class ArtifactEntry(BaseModel):
    """One write-once file of a run, chained into the run root."""

    model_config = _STRICT

    seq: int
    path: str
    """Relative to the run folder, forward slashes."""
    sha256: str
    bytes: int
    chain_sha256: str
    """``sha256(previous chain + sha256(path + "\\n" + file sha256))``, from ``""``."""


class ArtifactReceipt(BaseModel):
    """Receipt of a run whose raw data are files (arrays, JSON) rather than an Inspect log.

    The chain binds every file's path and bytes in `ARTIFACT_ORDER`; `run_root` is its last link
    and is also written into the run's manifest, so ``aim verify`` can recompute it.
    """

    model_config = _STRICT

    receipt_version: str = RECEIPT_VERSION
    kind: Literal["artifacts"] = "artifacts"
    algorithm: Literal["sha256"] = "sha256"
    canonical_order: str = ARTIFACT_ORDER
    run_id: str
    count: int
    run_root: str
    entries: list[ArtifactEntry]
    provenance_sha256: str | None = None
    """SHA-256 of the canonical JSON of the run's provenance, when one was given."""


def _artifact_link(path: str, digest: str) -> str:
    return _sha256(f"{path}\n{digest}".encode())


def make_artifact_receipt(
    folder: str | Path,
    paths: Iterable[str],
    *,
    run_id: str,
    provenance: Mapping[str, Any] | None = None,
) -> ArtifactReceipt:
    """Hash and chain the files `paths` (relative to `folder`) into a run root.

    Examples:
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> _ = (folder / "a.bin").write_bytes(b"x")
        >>> receipt = make_artifact_receipt(folder, ["a.bin"], run_id="r")
        >>> receipt.count, verify_artifact_receipt(folder, receipt)
        (1, [])
    """
    base = Path(folder)
    entries: list[ArtifactEntry] = []
    chain = ""
    for seq, rel in enumerate(sorted(set(paths))):
        data = (base / rel).read_bytes()
        digest = _sha256(data)
        chain = _sha256((chain + _artifact_link(rel, digest)).encode("utf-8"))
        entries.append(
            ArtifactEntry(seq=seq, path=rel, sha256=digest, bytes=len(data), chain_sha256=chain)
        )
    return ArtifactReceipt(
        run_id=run_id, count=len(entries), run_root=chain, entries=entries,
        provenance_sha256=_sha256(canonical_json(dict(provenance))) if provenance else None,
    )  # fmt: skip


def verify_artifact_receipt(
    folder: str | Path,
    receipt: ArtifactReceipt,
    *,
    expect: Iterable[str] = (),
    provenance: Mapping[str, Any] | None = None,
) -> list[str]:
    """Every way the files under `folder` no longer match `receipt` ([] when they all do).

    Args:
        folder: The run folder.
        receipt: The run's artifact receipt.
        expect: Paths that must be in the receipt (e.g. every file under ``raw/``); a file
            there that the receipt does not list is reported as inserted.
        provenance: The run's provenance as now recorded, checked against
            ``provenance_sha256``.
    """
    base = Path(folder)
    problems: list[str] = []
    chain = ""
    for i, entry in enumerate(receipt.entries):
        if entry.seq != i:
            problems.append(f"{entry.path}: entry {i} has seq {entry.seq} (reordered)")
        file = base / entry.path
        named = Path(entry.path)
        if named.is_absolute() or named.drive or not file.resolve().is_relative_to(base.resolve()):
            # an edited receipt must not make the check read (and depend on) a file elsewhere
            problems.append(f"{entry.path}: names a path outside the folder; not read")
            digest = entry.sha256
        elif not file.is_file():
            problems.append(f"{entry.path}: removed")
            digest = entry.sha256
        else:
            digest = _sha256(file.read_bytes())
            if digest != entry.sha256:
                problems.append(f"{entry.path}: edited (sha256 differs from the receipt)")
        chain = _sha256((chain + _artifact_link(entry.path, entry.sha256)).encode("utf-8"))
        if chain != entry.chain_sha256:
            problems.append(f"{entry.path}: chain hash differs (receipt entry edited)")
    if chain != receipt.run_root:
        problems.append("run root differs from the chain over the receipt's entries")
    if receipt.count != len(receipt.entries):
        problems.append(f"count {receipt.count} but {len(receipt.entries)} entries (truncated)")
    listed = {entry.path for entry in receipt.entries}
    problems += [f"{rel}: inserted (not in the receipt)" for rel in sorted(set(expect) - listed)]
    if (
        provenance is not None
        and receipt.provenance_sha256 is not None
        and _sha256(canonical_json(dict(provenance))) != receipt.provenance_sha256
    ):
        problems.append("provenance differs from the one the receipt was made with")
    return problems
