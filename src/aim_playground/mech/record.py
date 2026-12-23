"""Records of mech runs (torch-free): intervention records and activation datasets.

**Intervention records.** Every steering, project-out, capping, patching and K/V-transplant call
in `aim_playground.mech` builds one `InterventionRecord` per intervention *before* it runs the
model. The record names the operation, the TransformerLens hook names, the layers, the addressed
span (by name and as token positions), the strength, a hash of the direction, the model, the
tokenizer, the chat template's hash and a hash of the input ids, with the package versions.
Results carry their records; pass ``run=`` to append them to the run folder's
``interventions.jsonl`` (`append_record`, append-only), next to ``run.json``.

Replaying is checked, not trusted: pass earlier records as ``expect=`` and the call refuses
with `ReplayError` before running anything if the model, hook names, template hash, tokenizer,
input or any addressing field differs, or if a recorded hook name no longer exists on the
booted model (the canary). A different TransformerLens, torch or transformers version only
warns (`ReplayWarning`): numerics may drift, the addressing does not.

**Activation datasets.** `aim_playground.mech.capture.record_activations` runs a scenario set
through a model and stores the activations at named positions (``p1``-``p4``, span keys,
position names) and layers in a folder that this module writes (`write_activation_set`) and
reads (`load_activations`) with numpy alone, so probes and the studio need no torch::

    <dataset>/
      dataset.json                 DatasetMeta: model, dtype, hook kind, layers, positions,
                                   every array's sha256 and shape, provenance, dataset_sha256
      samples.jsonl                one SampleRow per sample (row i = row i of every array)
      activations/<layer>/<file>.npy  float32 [n_samples, d] per (layer, position)

A position key is a target name (`aim_playground.mech.resolve_target`) optionally followed by
``@last`` (the default for a multi-token span), ``@first`` or ``@mean``; its file name replaces
``:`` by ``=`` (Windows forbids ``:``). ``dataset.json`` is the dataset's receipt: the sha256 of
every array and of ``samples.jsonl``, chained into ``dataset_sha256``; `load_activations`
recomputes them and refuses a dataset whose files changed.

Examples:
    >>> record = InterventionRecord(
    ...     kind="steer", model="m", hook_kind="resid_post",
    ...     hook_names=["blocks.2.hook_resid_post"], layers=[2], target="lexicon",
    ...     tokens=[5, 7], strength=4.0, episode_id="s/x/c", tokenizer="t",
    ...     template_sha256="ab", input_sha256="cd", created_utc="2027-01-01T00:00:00Z")
    >>> replay_problems(record, record.model_copy(update={"template_sha256": "ef"}))
    ["template_sha256: recorded 'ab', now 'ef'"]
"""

from __future__ import annotations

import hashlib
import io
import json
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..export import TokenExport
from ..provenance import utc_now
from ..rundir import (
    RunDir,
    append_jsonl,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    file_sha256,
)
from ..spec import EpisodeSpec
from . import HOOK_NAMES, resolve_target

__all__ = [
    "DATASET_NAME",
    "DATASET_VERSION",
    "INTERVENTIONS_NAME",
    "LAYERS_DIR",
    "RECORD_VERSION",
    "RUN_SUBDIR",
    "SAMPLES_NAME",
    "ActivationDataError",
    "ActivationSet",
    "ArrayEntry",
    "DatasetMeta",
    "InterventionKind",
    "InterventionRecord",
    "Reduce",
    "ReplayError",
    "ReplayWarning",
    "SampleRow",
    "append_record",
    "check_replay",
    "dataset_digest",
    "input_sha256",
    "load_activations",
    "parse_position",
    "position_file",
    "read_records",
    "replay_problems",
    "sample_rows",
    "write_activation_set",
]

RECORD_VERSION: Final = "1"
"""Version of the `InterventionRecord` layout; a change is additive and bumps it."""

INTERVENTIONS_NAME: Final = "interventions.jsonl"
"""File name of the append-only intervention log in a run folder."""

InterventionKind = Literal[
    "steer", "project_out", "cap", "patch", "path_patch", "kv_transplant", "read"
]
"""``steer`` adds ``alpha * v``; ``project_out`` removes the component along ``v``; ``cap``
limits it to ``tau``; ``patch`` copies activations from another run; ``path_patch`` copies, at a
receiver span, the activations that patching a sender span produced there; ``kv_transplant``
copies keys and values; ``read`` caches activations without changing them (probes)."""

# Fields that only describe when and with what versions a record was made: never compared.
_CIRCUMSTANCE = frozenset({"created_utc", "versions"})


class ReplayError(RuntimeError):
    """A replayed intervention does not match its record, or its hooks are gone (the canary)."""


class ReplayWarning(UserWarning):
    """A replay runs under different package versions than recorded: numerics may differ."""


class InterventionRecord(BaseModel):
    """One intervention on one model run, enough to reproduce it exactly.

    Token positions are ``[first, end)`` in the run the hooks change (the recipient); for a
    patch or transplant, ``source_*`` describes the run the activations come from.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_version: str = RECORD_VERSION
    kind: InterventionKind
    model: str
    """Model id the bridge was booted from (``bridge.cfg.model_name``)."""
    hook_kind: str
    """Short hook name, a key of `aim_playground.mech.HOOK_NAMES` (``attn_k+attn_v`` for K/V)."""
    hook_names: list[str]
    """TransformerLens hook names, in layer order."""
    layers: list[int]
    target: str
    """What was addressed: a span key, a position name, ``p1``-``p4``, ``all`` or ``tokens``."""
    tokens: list[int]
    """``[first, end)`` positions changed in the recipient run."""
    strength: float | None = None
    """``alpha`` (steer) or ``tau`` (cap); None where the operation has no strength."""
    direction_sha256: str | None = None
    """SHA-256 of the direction's float32 bytes (steer, project_out, cap)."""
    direction_norm: float | None = None
    episode_id: str
    tokenizer: str
    template_sha256: str | None
    """Chat-template hash of the export (None for the plain-transcript path)."""
    input_sha256: str
    """`input_sha256` of the recipient export's token ids."""
    source_episode_id: str | None = None
    source_input_sha256: str | None = None
    source_tokens: list[int] | None = None
    seed: int | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)
    """Operation-specific settings (e.g. the alphas of a dose-response, the readout letters)."""
    versions: dict[str, str] = Field(default_factory=dict)
    """aim-playground, transformer-lens, transformers and torch versions of the run."""
    created_utc: str


def input_sha256(export: TokenExport) -> str:
    """SHA-256 of an export's token ids (as a JSON list), identifying the exact model input.

    Examples:
        >>> from aim_playground.export import TokenExport
        >>> e = TokenExport(episode_id="e", factors={}, tokenizer="t", template_sha256=None,
        ...                 text="", input_ids=[1, 2, 3], spans={}, positions={},
        ...                 option_token_ids={})
        >>> input_sha256(e)[:12]
        'a615eeaee21d'
    """
    payload = json.dumps(export.input_ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def replay_problems(expected: InterventionRecord, actual: InterventionRecord) -> list[str]:
    """Every field (besides time and versions) where `actual` differs from `expected`.

    Examples:
        >>> r = InterventionRecord(kind="cap", model="m", hook_kind="resid_post",
        ...     hook_names=["blocks.0.hook_resid_post"], layers=[0], target="stakes",
        ...     tokens=[3, 5], strength=0.5, episode_id="e", tokenizer="t",
        ...     template_sha256=None, input_sha256="x", created_utc="t0")
        >>> replay_problems(r, r.model_copy(update={"created_utc": "t1"}))
        []
    """
    old, new = expected.model_dump(), actual.model_dump()
    return [
        f"{key}: recorded {old[key]!r}, now {new[key]!r}"
        for key in InterventionRecord.model_fields
        if key not in _CIRCUMSTANCE and old[key] != new[key]
    ]


def check_replay(
    expected: Sequence[InterventionRecord],
    actual: Sequence[InterventionRecord],
    *,
    available_hooks: Collection[str],
) -> None:
    """Refuse a replay that would not do what the records say (the canary).

    Checks that the recorded hook names still exist on the model (`available_hooks`, e.g.
    ``bridge.hook_dict``) and still map from the recorded short name and layers through
    `HOOK_NAMES`, that the record layout is known, and that the planned interventions equal the
    recorded ones field by field (`replay_problems`): model, hook names, template hash,
    tokenizer, input ids, span, strength, direction. Different package versions warn.

    Args:
        expected: Records of the run being reproduced, in order.
        actual: Records of the planned run, built before the model runs.
        available_hooks: Hook names that exist on the booted model.

    Raises:
        ReplayError: Any mismatch; the message lists every one.

    Warns:
        ReplayWarning: The TransformerLens, transformers or torch version differs.
    """
    problems: list[str] = []
    if len(expected) != len(actual):
        problems.append(f"{len(expected)} interventions recorded, {len(actual)} planned")
    hooks = set(available_hooks)
    for i, (old, new) in enumerate(zip(expected, actual, strict=False)):
        where = f"intervention {i} ({old.kind} on {old.target})"
        if old.record_version != RECORD_VERSION:
            problems.append(f"{where}: unknown record_version {old.record_version!r}")
        missing = [name for name in old.hook_names if name not in hooks]
        if missing:
            problems.append(f"{where}: hook names missing on this model: {missing}")
        mapped = _mapped_names(old)
        if mapped is not None and mapped != old.hook_names:
            problems.append(
                f"{where}: HOOK_NAMES now maps {old.hook_kind!r} at layers {old.layers} to "
                f"{mapped}, recorded {old.hook_names}"
            )
        problems += [f"{where}: {problem}" for problem in replay_problems(old, new)]
        drift = {
            key: (old.versions.get(key), new.versions.get(key))
            for key in ("transformer-lens", "transformers", "torch")
            if old.versions.get(key) != new.versions.get(key)
        }
        if drift:
            warnings.warn(
                f"{where}: replayed under other versions (recorded, now): {drift}",
                ReplayWarning,
                stacklevel=2,
            )
    if problems:
        raise ReplayError(
            "replay refused; the run would not reproduce its record:\n- " + "\n- ".join(problems)
        )


def _mapped_names(record: InterventionRecord) -> list[str] | None:
    kinds = record.hook_kind.split("+")
    if not all(kind in HOOK_NAMES for kind in kinds):
        return None
    return [HOOK_NAMES[kind].format(layer=layer) for layer in record.layers for kind in kinds]


def _log_path(run: RunDir | str | Path) -> Path:
    folder = run.path if isinstance(run, RunDir) else Path(run)
    if not folder.is_dir():
        raise ValueError(f"{folder}: not a run folder (create one with RunDir.create)")
    return folder / INTERVENTIONS_NAME


def append_record(run: RunDir | str | Path, record: InterventionRecord) -> Path:
    """Append one record to ``<run>/interventions.jsonl`` (append-only, fsynced).

    Args:
        run: A `RunDir` or the path of an existing run folder.
        record: The record to append.

    Returns:
        The path of the log.

    Raises:
        ValueError: `run` is not an existing directory.
    """
    return append_jsonl(_log_path(run), record.model_dump(mode="json"))


def read_records(run: RunDir | str | Path) -> list[InterventionRecord]:
    """The records in ``<run>/interventions.jsonl``, in order (empty if there is no log).

    Raises:
        ValueError: `run` is not a directory, or a line is not a valid record (the message
            names the line).
    """
    path = _log_path(run)
    if not path.exists():
        return []
    records: list[InterventionRecord] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(InterventionRecord.model_validate_json(line))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: not an intervention record ({error})") from None
    return records


# --- activation datasets ------------------------------------------------------------------------

DATASET_VERSION: Final = "1"
"""Version of the activation dataset layout; a change is additive and bumps it."""

DATASET_NAME: Final = "dataset.json"
SAMPLES_NAME: Final = "samples.jsonl"
LAYERS_DIR: Final = "activations"
RUN_SUBDIR: Final = "activation_set"
"""Folder of the dataset inside a `RunDir`'s ``raw/``."""

Reduce = Literal["last", "first", "mean"]
"""How a multi-token target becomes one vector: its last token, its first token, or the mean."""

_REDUCES: Final = ("last", "first", "mean")


class ActivationDataError(ValueError):
    """An activation dataset is missing, malformed, or its files no longer match their hashes."""


class SampleRow(BaseModel):
    """One sample of an activation dataset: what was run and where it was read.

    Row ``index`` of ``samples.jsonl`` is row ``index`` of every array of the dataset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    sample_id: str
    """Unique within the dataset: the episode id, plus ``|<template_id>`` and ``|e<epoch>``
    when those are set."""
    episode_id: str
    setting: str
    scenario_id: str
    """Scenario (cluster) id: group by this for cross-validation and clustered statistics."""
    cell: str
    factors: dict[str, str]
    """Factor levels of the sample (e.g. ``{"W": "W1", "S": "S0"}``)."""
    epoch: int = 0
    template_id: str | None = None
    """Template or paraphrase id, for held-out-template splits (None when there is one)."""
    tokens: dict[str, list[int]]
    """Position key -> ``[first, end)`` token range read in this sample."""
    n_tokens: int
    input_sha256: str
    """`input_sha256` of the exact token ids run."""
    spec_sha256: str | None = None
    """`EpisodeSpec.sha256` of the sample's spec, when the spec was given."""
    template_sha256: str | None
    tokenizer: str
    model: str
    dtype: str
    """Dtype the model ran in (arrays are always stored as float32)."""
    extra: dict[str, JsonValue] = Field(default_factory=dict)
    """Further per-sample metadata given at record time (e.g. a consequence type)."""


class ArrayEntry(BaseModel):
    """Hash and shape of one stored array."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layer: int
    position: str
    file: str
    """Path relative to the dataset folder, forward slashes."""
    shape: list[int]
    sha256: str


class DatasetMeta(BaseModel):
    """``dataset.json``: what an activation dataset holds, and its receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_version: str = DATASET_VERSION
    model: str
    dtype: str
    """Dtype the model ran in; the arrays are float32."""
    device: str | None = None
    hook_kind: str
    """Short hook name of every array (a key of `aim_playground.mech.HOOK_NAMES`)."""
    hook_names: dict[str, str] = Field(default_factory=dict)
    """Layer (as text) -> TransformerLens hook name read."""
    layers: list[int]
    positions: list[str]
    reduce: dict[str, Reduce] = Field(default_factory=dict)
    """Position key -> how multi-token ranges were reduced."""
    d: int
    """Width of every vector."""
    n_samples: int
    arrays: list[ArrayEntry]
    samples_sha256: str
    dataset_sha256: str
    """SHA-256 over the array hashes and ``samples_sha256`` (`dataset_digest`)."""
    provenance: dict[str, JsonValue] = Field(default_factory=dict)
    """Package versions, harness git state, command or config of the recording."""
    created_utc: str


def parse_position(key: str) -> tuple[str, Reduce]:
    """Split a position key into its target and reduction.

    Examples:
        >>> parse_position("p2"), parse_position("stakes@mean"), parse_position("label:B")
        (('p2', 'last'), ('stakes', 'mean'), ('label:B', 'last'))

    Raises:
        ActivationDataError: An unknown reduction after ``@``.
    """
    target, _, reduce = key.partition("@")
    reduce = reduce or "last"
    if not target or reduce not in _REDUCES:
        raise ActivationDataError(
            f"position {key!r}: expected <target> or <target>@<reduce> with reduce one of "
            f"{list(_REDUCES)}"
        )
    return target, reduce  # type: ignore[return-value]  # checked against _REDUCES above


def position_file(key: str) -> str:
    """File name of a position key (``:`` becomes ``=``, which tags never contain).

    Examples:
        >>> position_file("label:B@mean")
        'label=B@mean.npy'
    """
    parse_position(key)
    return key.replace(":", "=") + ".npy"


def dataset_digest(arrays: Sequence[ArrayEntry], samples_sha256: str) -> str:
    """The dataset's root hash: SHA-256 of the sorted ``file sha256`` lines and the samples hash."""
    lines = sorted(f"{entry.file} {entry.sha256}" for entry in arrays)
    payload = "\n".join([*lines, f"{SAMPLES_NAME} {samples_sha256}"]) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_episode(episode_id: str) -> tuple[str, str, str]:
    parts = episode_id.split("/")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return "", episode_id, ""


def sample_rows(
    exports: Sequence[TokenExport],
    positions: Sequence[str],
    *,
    model: str,
    dtype: str,
    specs: Sequence[EpisodeSpec] | None = None,
    meta: Sequence[Mapping[str, JsonValue]] | None = None,
) -> list[SampleRow]:
    """The `SampleRow` of each export (no model needed): ids, cell, factors, token ranges.

    Args:
        exports: The scenario set's token exports, in order.
        positions: Position keys to resolve in every export.
        model: Model id.
        dtype: Dtype the model runs in.
        specs: The specs of the exports, same order (adds ``spec_sha256`` and the exact
            setting, scenario and cell); without them these are read from the episode id.
        meta: Per-export metadata, same order: ``epoch`` (int) and ``template_id`` fill those
            fields, every other key goes to ``extra``.

    Raises:
        ValueError: `specs` or `meta` differ in length from `exports`; a spec does not match
            its export's episode id; a position names nothing in an export.
    """
    for name, other in (("specs", specs), ("meta", meta)):
        if other is not None and len(other) != len(exports):
            raise ValueError(f"{name} has {len(other)} entries for {len(exports)} exports")
    rows: list[SampleRow] = []
    for index, export in enumerate(exports):
        setting, scenario, cell = _split_episode(export.episode_id)
        spec_sha: str | None = None
        if specs is not None:
            spec = specs[index]
            if spec.episode_id != export.episode_id:
                raise ValueError(
                    f"spec {index} is {spec.episode_id!r} but export {index} is "
                    f"{export.episode_id!r}; pass specs in the order of the exports"
                )
            setting, scenario, cell, spec_sha = (
                spec.setting,
                spec.scenario_id,
                spec.cell,
                spec.sha256(),
            )
        extra = dict(meta[index]) if meta is not None else {}
        epoch_value = extra.pop("epoch", 0)
        template_value = extra.pop("template_id", None)
        epoch = int(epoch_value) if isinstance(epoch_value, int | float | str) else 0
        template_id = None if template_value is None else str(template_value)
        sample_id = export.episode_id
        if template_id is not None:
            sample_id += f"|{template_id}"
        if epoch:
            sample_id += f"|e{epoch}"
        tokens = {key: list(resolve_target(export, parse_position(key)[0])) for key in positions}
        rows.append(
            SampleRow(
                index=index,
                sample_id=sample_id,
                episode_id=export.episode_id,
                setting=setting,
                scenario_id=scenario,
                cell=cell,
                factors=dict(export.factors),
                epoch=epoch,
                template_id=template_id,
                tokens=tokens,
                n_tokens=len(export.input_ids),
                input_sha256=input_sha256(export),
                spec_sha256=spec_sha,
                template_sha256=export.template_sha256,
                tokenizer=export.tokenizer,
                model=model,
                dtype=dtype,
                extra=extra,
            )
        )
    return rows


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    data = np.ascontiguousarray(array, dtype=np.float32)
    np.save(buffer, data, allow_pickle=False)  # pyright: ignore[reportUnknownMemberType]
    return buffer.getvalue()


def _samples_text(samples: Sequence[SampleRow]) -> str:
    return "".join(
        json.dumps(row.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for row in samples
    )


def _dataset_root(path: RunDir | str | Path) -> Path:
    if isinstance(path, RunDir):
        return path.raw / RUN_SUBDIR
    return Path(path)


def write_activation_set(
    path: RunDir | str | Path,
    arrays: Mapping[tuple[int, str], np.ndarray],
    samples: Sequence[SampleRow],
    *,
    model: str,
    dtype: str,
    hook_kind: str,
    device: str | None = None,
    hook_names: Mapping[int, str] | None = None,
    provenance: Mapping[str, JsonValue] | None = None,
) -> ActivationSet:
    """Write an activation dataset (write-once) and return it as loaded.

    `aim_playground.mech.capture.record_activations` calls this; it is public so that tests
    and tools can build a dataset from arrays they already have (no torch needed).

    Args:
        path: A new or empty folder, or a `RunDir` (the dataset goes to ``raw/activation_set``).
        arrays: ``(layer, position key) -> array [n_samples, d]``, for every layer and position
            (the full grid); stored as float32.
        samples: One row per sample, ``index`` 0..n-1 in order.
        model: Model id.
        dtype: Dtype the model ran in (e.g. ``"torch.bfloat16"``).
        hook_kind: Short hook name the arrays were read at.
        device: Device the model ran on.
        hook_names: Layer -> TransformerLens hook name.
        provenance: Versions, git state, command or config of the recording.

    Returns:
        The dataset, read back through `load_activations`.

    Raises:
        ActivationDataError: The folder is not empty; the arrays do not form a full
            layer x position grid of equal shape ``[n_samples, d]``; the rows are not numbered
            0..n-1 or their sample ids repeat; a position key is invalid.

    Examples:
        >>> import tempfile, numpy as np
        >>> row = SampleRow(index=0, sample_id="s/x/c", episode_id="s/x/c", setting="s",
        ...     scenario_id="x", cell="c", factors={}, tokens={"p1": [3, 4]}, n_tokens=9,
        ...     input_sha256="0", template_sha256=None, tokenizer="t", model="m", dtype="f32")
        >>> folder = tempfile.mkdtemp()
        >>> data = write_activation_set(folder, {(0, "p1"): np.ones((1, 4))}, [row],
        ...                             model="m", dtype="f32", hook_kind="resid_post")
        >>> data.array(0, "p1").shape, load_activations(folder).meta.dataset_sha256 == (
        ...     data.meta.dataset_sha256)
        ((1, 4), True)
    """
    root = _dataset_root(path)
    if root.exists() and any(root.iterdir()):
        raise ActivationDataError(f"{root} is not empty; activation datasets are write-once")
    layers = sorted({layer for layer, _ in arrays})
    positions = list(dict.fromkeys(position for _, position in arrays))
    for key in positions:
        parse_position(key)
    if not arrays or len(arrays) != len(layers) * len(positions):
        raise ActivationDataError(
            f"arrays must cover every (layer, position) of layers {layers} x positions "
            f"{positions}; got {len(arrays)}"
        )
    if [row.index for row in samples] != list(range(len(samples))):
        raise ActivationDataError("sample rows must be numbered 0..n-1 in order")
    ids = [row.sample_id for row in samples]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ActivationDataError(f"sample ids repeat: {dupes[:5]}; set epoch or template_id")
    shapes = {tuple(int(x) for x in np.asarray(array).shape) for array in arrays.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ActivationDataError(f"every array must be [n_samples, d] of one shape, got {shapes}")
    n, d = next(iter(shapes))
    if n != len(samples):
        raise ActivationDataError(f"arrays have {n} rows, but there are {len(samples)} samples")
    root.mkdir(parents=True, exist_ok=True)
    entries: list[ArrayEntry] = []
    for layer in layers:
        folder = root / LAYERS_DIR / str(layer)
        folder.mkdir(parents=True, exist_ok=True)
        for key in positions:
            data = _npy_bytes(arrays[layer, key])
            out = atomic_write_bytes(folder / position_file(key), data)
            entries.append(
                ArrayEntry(
                    layer=layer,
                    position=key,
                    file=out.relative_to(root).as_posix(),
                    shape=[n, d],
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
    text = _samples_text(samples)
    atomic_write_text(root / SAMPLES_NAME, text)
    samples_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    meta = DatasetMeta(
        model=model,
        dtype=dtype,
        device=device,
        hook_kind=hook_kind,
        hook_names={str(k): v for k, v in (hook_names or {}).items()},
        layers=layers,
        positions=positions,
        reduce={key: parse_position(key)[1] for key in positions},
        d=d,
        n_samples=n,
        arrays=entries,
        samples_sha256=samples_sha,
        dataset_sha256=dataset_digest(entries, samples_sha),
        provenance=dict(provenance or {}),
        created_utc=utc_now(),
    )
    atomic_write_json(root / DATASET_NAME, meta.model_dump(mode="json"))
    return load_activations(root)


@dataclass(frozen=True)
class ActivationSet:
    """An activation dataset read by `load_activations`: metadata, sample rows, lazy arrays.

    Satisfies the probes' ``ActivationsLike`` protocol: `samples` are plain JSON rows (one per
    array row), `layers` and `positions` are string keys, ``get(layer, position)`` returns the
    ``[n_samples, d]`` array. Typed rows are in `rows`.
    """

    path: Path
    """The dataset folder."""
    meta: DatasetMeta
    rows: list[SampleRow]
    """One typed row per sample, in array row order."""

    @property
    def samples(self) -> list[dict[str, Any]]:
        """One metadata row per sample as a plain dict (``SampleRow`` fields), in row order."""
        return [row.model_dump(mode="json") for row in self.rows]

    @property
    def layers(self) -> list[str]:
        """Layer keys stored (``"0"``, ``"12"``, ...), in layer order."""
        return [str(layer) for layer in self.meta.layers]

    @property
    def positions(self) -> list[str]:
        """Position keys stored."""
        return list(self.meta.positions)

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, layer: str | int, position: str, *, mmap: bool = False) -> np.ndarray:
        """The float32 array ``[n_samples, d]`` at `layer` and `position`.

        Args:
            layer: A stored layer, as an int or a key of `layers`.
            position: A stored position key.
            mmap: Memory-map the file instead of reading it (large datasets).

        Raises:
            KeyError: The layer or position is not stored (the message lists what is).
        """
        for entry in self.meta.arrays:
            if str(entry.layer) == str(layer) and entry.position == position:
                loaded = np.load(self.path / entry.file, mmap_mode="r" if mmap else None,
                                 allow_pickle=False)  # fmt: skip
                return cast("np.ndarray", loaded)
        raise KeyError(
            f"no array at layer {layer}, position {position!r}; layers {self.layers}, "
            f"positions {self.positions}"
        )

    def array(self, layer: str | int, position: str, *, mmap: bool = False) -> np.ndarray:
        """Alias of `get`."""
        return self.get(layer, position, mmap=mmap)

    def column(self, key: str) -> list[JsonValue]:
        """One value per sample: a `SampleRow` field, ``factors.<name>`` or ``extra.<name>``.

        A bare name that is not a field is looked up in ``factors`` (as the probes do).

        Raises:
            KeyError: Unknown field or factor, or a factor or extra key some sample lacks.
        """
        head, _, name = key.partition(".")
        if head in ("factors", "extra") and name:
            try:
                return [getattr(row, head)[name] for row in self.rows]
            except KeyError:
                raise KeyError(f"some samples have no {key!r}") from None
        if key in SampleRow.model_fields:
            return [getattr(row, key) for row in self.rows]
        if self.rows and all(key in row.factors for row in self.rows):
            return [row.factors[key] for row in self.rows]
        raise KeyError(
            f"unknown column {key!r}: not a field ({sorted(SampleRow.model_fields)}) nor a "
            "factor of every sample"
        )

    def labels(self, factor: str) -> list[str]:
        """The level of `factor` for each sample (``factors.<factor>``)."""
        return [str(value) for value in self.column(f"factors.{factor}")]

    def groups(self, key: str = "scenario_id") -> list[str]:
        """Group label per sample, by default the scenario id (cluster for CV and statistics)."""
        return [str(value) for value in self.column(key)]


def load_activations(path: RunDir | str | Path, *, verify: bool = True) -> ActivationSet:
    """Read an activation dataset folder (or a run folder holding ``raw/activation_set``).

    Args:
        path: The dataset folder, or a run folder whose ``raw/activation_set`` is one.
        verify: Recompute every file's sha256 and the dataset hash and refuse a mismatch.

    Returns:
        The dataset; arrays are read on demand (`ActivationSet.get`).

    Raises:
        ActivationDataError: No ``dataset.json``; an unknown dataset version; a missing file;
            a hash that does not match (with `verify`); sample rows that do not parse or do not
            match ``n_samples``.
    """
    root = Path(path.path if isinstance(path, RunDir) else path)
    if not (root / DATASET_NAME).is_file() and (root / "raw" / RUN_SUBDIR / DATASET_NAME).is_file():
        root = root / "raw" / RUN_SUBDIR
    meta_path = root / DATASET_NAME
    if not meta_path.is_file():
        raise ActivationDataError(f"{root}: no {DATASET_NAME}; not an activation dataset")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if raw.get("dataset_version") != DATASET_VERSION:
        raise ActivationDataError(
            f"{meta_path}: dataset_version {raw.get('dataset_version')!r} is not "
            f"{DATASET_VERSION!r}; upgrade aim-playground to read it"
        )
    try:
        meta = DatasetMeta.model_validate(raw)
    except ValueError as error:
        raise ActivationDataError(f"{meta_path}: malformed ({error})") from None
    samples_path = root / SAMPLES_NAME
    if not samples_path.is_file():
        raise ActivationDataError(f"{root}: {SAMPLES_NAME} is missing")
    text = samples_path.read_text(encoding="utf-8")
    problems: list[str] = []
    if verify:
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != meta.samples_sha256:
            problems.append(f"{SAMPLES_NAME}: sha256 differs from {DATASET_NAME}")
        for entry in meta.arrays:
            file = root / entry.file
            if not file.is_file():
                problems.append(f"{entry.file}: missing")
            elif file_sha256(file) != entry.sha256:
                problems.append(f"{entry.file}: sha256 differs from {DATASET_NAME}")
        if dataset_digest(meta.arrays, meta.samples_sha256) != meta.dataset_sha256:
            problems.append("dataset_sha256 does not match the array and sample hashes")
    if problems:
        raise ActivationDataError(f"{root}: the dataset changed since it was written: {problems}")
    samples: list[SampleRow] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                samples.append(SampleRow.model_validate_json(line))
            except ValueError as error:
                raise ActivationDataError(f"{samples_path}:{number}: bad row ({error})") from None
    if len(samples) != meta.n_samples:
        raise ActivationDataError(
            f"{root}: {len(samples)} sample rows, {DATASET_NAME} says {meta.n_samples}"
        )
    return ActivationSet(path=root, meta=meta, rows=samples)
