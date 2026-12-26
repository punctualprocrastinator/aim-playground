"""Immutable mech run folders: one per ``aim mech`` command (torch-free).

Each command writes a run folder like ``aim run`` does (`aim_playground.rundir`): created
exclusively, every raw file written once, ``run.json`` with the provenance
(`aim_playground.provenance`), an artifact receipt that chains the hash of every raw file into
a run root (`aim_playground.receipts.make_artifact_receipt`), and ``manifest.json`` written last,
carrying that run root. ``aim verify`` re-hashes the files and recomputes the chain.

Layout::

    <run>/run.json                     run_type "mech", command, status, identity, inputs,
                                       config, checks, provenance
    <run>/raw/config.toml              the config file as given
    <run>/raw/scenario<.ext>           the scenario file as given
    <run>/raw/group_log<.ext>          or: the group run's log the member views come from
    <run>/raw/...                      the command's data (arrays, JSON), write-once
    <run>/derived/artifact_receipt.json
    <run>/derived/...                  regenerable views (the report's card section)
    <run>/manifest.json

Commands that read earlier runs (probe, steer, report) take them by folder, check them with
`aim_playground.rundir.verify_run` first and refuse a changed run (`MechInputError`), and
record each input's run id and run root in ``run.json``.
"""

from __future__ import annotations

import io
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from ..._checks import CheckResult
from ...provenance import Provenance, collect_provenance, redact_text, shareable_text, utc_now
from ...receipts import make_artifact_receipt
from ...rundir import (
    ARTIFACT_RECEIPT,
    RunDir,
    append_index,
    atomic_write_bytes,
    atomic_write_json,
    default_root,
    verify_run,
    write_manifest,
)
from .config import MechConfig

__all__ = [
    "COMMANDS",
    "InputRun",
    "MECH_RUN_VERSION",
    "MechInputError",
    "MechRun",
    "MechRunWriter",
    "RUN_TYPE",
    "open_input",
]

MECH_RUN_VERSION: Final = "1"
"""Version of a mech run folder's layout and ``run.json`` keys."""

ERROR_CHARS: Final = 2000
"""A failed run's error is clipped to this many characters in ``run.json`` (500 in the index)."""

RUN_TYPE: Final = "mech"
"""``run.json["run_type"]`` of a mech run (behavioural runs have none)."""

Command = Literal["record", "probe", "steer", "patch", "transplant", "report"]
COMMANDS: Final[tuple[Command, ...]] = ("record", "probe", "steer", "patch", "transplant", "report")


class MechInputError(ValueError):
    """An input run that cannot be used.

    It is missing, changed since it was sealed, of the wrong kind, or made from another model,
    template or stimulus set than this command.
    """


@dataclass
class MechRun:
    """A finished (sealed) mech run folder."""

    path: Path
    run_id: str
    command: str
    status: str
    run_root: str | None
    checks: dict[str, CheckResult] = field(default_factory=dict[str, CheckResult])
    known_limits: list[dict[str, str]] = field(default_factory=list[dict[str, str]])

    @property
    def passed(self) -> bool:
        """True when the run completed and no sanity check failed."""
        return self.status == "completed" and all(
            c.passed is not False for c in self.checks.values()
        )


@dataclass
class InputRun:
    """A verified, sealed mech run read as input by a later command."""

    path: Path
    run_id: str
    command: str
    run_root: str | None
    record: dict[str, Any]

    def ref(self, base: Path | None = None) -> dict[str, Any]:
        """What ``run.json["inputs"]`` records about this input.

        The path is relative to `base` (the new run's folder) when it can be, else written with
        the home folder as ``~``: a run is shared with its data, and an absolute path names a
        person's machine (AUD-MECH-09).
        """
        return {"run_id": self.run_id, "command": self.command, "run_root": self.run_root,
                "path": portable_path(self.path, base)}  # fmt: skip

    def json(self, rel: str) -> Any:
        """A JSON file of the input run, by path relative to its folder."""
        return json.loads((self.path / rel).read_text(encoding="utf-8"))

    def array(self, rel: str) -> NDArray[Any]:
        """A ``.npy`` file of the input run (no pickle)."""
        value: NDArray[Any] = np.load(self.path / rel, allow_pickle=False)
        return value


def portable_path(path: str | Path, base: Path | None = None) -> str:
    """`path` relative to `base` (POSIX), or with the home folder as ``~`` when it cannot be.

    Examples:
        >>> portable_path("/r/runs/a", Path("/r/runs/b"))
        '../a'
    """
    target = Path(path)
    if base is not None:
        try:
            return Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()
        except ValueError:  # another drive on Windows
            pass
    return shareable_text(str(target))


def open_input(path: str | Path, *, commands: Sequence[str]) -> InputRun:
    """Verify a sealed mech run and read its ``run.json``.

    Raises:
        MechInputError: Not a sealed run, changed since sealing (each problem listed), not a
            mech run, not completed, or made by another command than `commands`.
    """
    folder = Path(path)
    try:
        result = verify_run(folder)
    except FileNotFoundError as error:
        raise MechInputError(str(error)) from None
    if not result.passed:
        details = "; ".join(f"{p.kind} {p.path or ''}: {p.detail}" for p in result.problems[:5])
        raise MechInputError(f"{folder} changed since it was sealed ({result.summary}): {details}")
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if record.get("run_type") != RUN_TYPE:
        raise MechInputError(f"{folder} is not a mech run (no run_type 'mech' in run.json)")
    command = str(record.get("command"))
    if command not in commands:
        raise MechInputError(f"{folder} is an `aim mech {command}` run; need {list(commands)}")
    if record.get("status") != "completed":
        raise MechInputError(f"{folder} did not complete (status {record.get('status')!r})")
    return InputRun(
        path=folder, run_id=str(record["run_id"]), command=command,
        run_root=result.run_root, record=record,
    )  # fmt: skip


SAME_KEYS: Final = ("model", "model_revision", "template_sha256", "hook", "spec_digest")
"""Identity keys an input run must share with the command that reads it."""


def check_same_stimuli(
    identity: Mapping[str, Any], inputs: Sequence[InputRun], *, keys: Sequence[str] = SAME_KEYS
) -> None:
    """Refuse inputs made from another model, weights revision, template, hook or stimulus set.

    Raises:
        MechInputError: The first input whose value of one of `keys` differs (keys absent from
            `identity` are not compared).
    """
    for run in inputs:
        theirs: Mapping[str, Any] = run.record.get("identity") or {}
        for key in keys:
            if key in identity and theirs.get(key) != identity[key]:
                raise MechInputError(
                    f"{portable_path(run.path)} was made with {key} {theirs.get(key)!r}, this run "
                    f"uses {identity[key]!r}: runs of different models, weights, templates, hooks "
                    "or stimuli are never mixed"
                )


class MechRunWriter:
    """Creates a mech run folder, takes its raw files, and seals it.

    Args:
        config: The experiment config.
        command: The ``aim mech`` command.
        out: Write into exactly this folder (new or empty; ``--out``).
        root: Without `out`, create a new run folder under this output root (default: the
            config's ``out``, else `aim_playground.rundir.default_root`).
        force: Write into a non-empty `out` (never into a folder that holds a run).
        argv: The command line, for the provenance.
    """

    def __init__(
        self,
        config: MechConfig,
        command: Command,
        *,
        out: str | Path | None = None,
        root: str | Path | None = None,
        force: bool = False,
        argv: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.command = command
        if out is not None:
            self.run = RunDir.at(out, force=force)
        else:
            if root is None:
                root = config.resolve(config.out) if config.out else default_root()
            self.run = RunDir.create(root, f"mech-{command}-{config.name}")
        self.inputs: list[InputRun] = []
        self.identity: dict[str, Any] = {}
        self.details: dict[str, Any] = {}
        self.checks: dict[str, CheckResult] = {}
        self.known_limits: list[dict[str, str]] = []
        scenario = config.stimulus_file
        setting = config.scenario_setting()
        group = config.scenario.log is not None
        self.provenance: Provenance = collect_provenance(
            run_id=self.run.run_id, model=config.model.id, setting=setting.get_name(),
            setting_version=setting.version, command=["aim", "mech", command, *argv],
            model_args={"revision": config.model.revision, "dtype": config.model.dtype,
                        "device": config.model.device},
            config=config.model_dump(mode="json"), seeds=config.seeds,
            scenario_file=scenario, scenario_format=None if group else 1,
        )  # fmt: skip
        if config.path is not None:
            self.copy(config.path, "config.toml")
        if group:  # the group run's log the member views were rebuilt from
            self.copy(scenario, f"group_log{scenario.suffix or '.eval'}")
        else:
            self.copy(scenario, f"scenario{scenario.suffix or '.yaml'}")
        append_index(self.run, "started", command=f"mech {command}",
                     model=shareable_text(config.model.id))  # fmt: skip

    @property
    def raw(self) -> Path:
        """The run's ``raw/`` folder."""
        return self.run.raw

    def copy(self, source: Path, rel: str) -> Path:
        """Copy a file into ``raw/`` (write-once)."""
        return atomic_write_bytes(self.raw / rel, source.read_bytes())

    def array(self, rel: str, value: NDArray[Any]) -> Path:
        """Write a float32 ``.npy`` array into ``raw/`` (write-once)."""
        path = self.raw / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        return atomic_write_bytes(path, _npy(np.asarray(value, dtype=np.float32)))

    def json_lines(self, rel: str, lines: Sequence[str]) -> Path:
        """Write a JSON-lines file into ``raw/`` (one already-serialised value per line)."""
        path = self.raw / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        return atomic_write_bytes(path, "".join(f"{line}\n" for line in lines).encode("utf-8"))

    def json(self, rel: str, value: Any) -> Path:
        """Write a JSON file into ``raw/`` (write-once)."""
        path = self.raw / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        return atomic_write_json(path, value)

    def derived(self, rel: str, text: str) -> Path:
        """Write a regenerable view into ``derived/`` (UTF-8, LF)."""
        path = self.run.derived / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        return atomic_write_bytes(path, text.encode("utf-8"))

    def use(self, run: InputRun) -> InputRun:
        """Record an input run."""
        self.inputs.append(run)
        return run

    def limit(self, check: str, reason: str) -> None:
        """Record a known limit of this run (carried to the card)."""
        self.known_limits.append({"check": check, "reason": reason})

    def finish(self, *, error: str | None = None, models_returned: Sequence[str] = ()) -> MechRun:
        """Write ``run.json``, the artifact receipt and the manifest (the run is then sealed)."""
        status = "failed" if error else "completed"
        if error:  # a model error can quote a token or a home folder (AUD-MECH-09, DATA-10)
            error = shareable_text(redact_text(error))
            error = error if len(error) <= ERROR_CHARS else error[: ERROR_CHARS - 1] + "…"
        provenance = self.provenance.model_copy(
            update={"ended_utc": utc_now(), "models_returned": list(models_returned)}
        ).model_dump(mode="json")
        raw = [self.run.rel(p) for p in self.run.files() if p.is_relative_to(self.run.raw)]
        receipt = make_artifact_receipt(
            self.run.path, raw, run_id=self.run.run_id, provenance=provenance
        )
        record = {
            "run_type": RUN_TYPE,
            "mech_run_version": MECH_RUN_VERSION,
            "run_id": self.run.run_id,
            "command": self.command,
            "status": status,
            "error": error,
            "name": self.config.name,
            "identity": self.identity,
            "inputs": [run.ref(self.run.path) for run in self.inputs],
            "config_sha256": self.config.sha256,
            "config": self.config.model_dump(mode="json"),
            "details": self.details,
            "checks": {k: v.model_dump(mode="json") for k, v in self.checks.items()},
            "known_limits": self.known_limits,
            "run_root": receipt.run_root,
            "provenance": provenance,
        }
        atomic_write_json(self.run.run_json, record)
        atomic_write_json(self.run.path / ARTIFACT_RECEIPT, receipt.model_dump(mode="json"))
        write_manifest(self.run, run_root=receipt.run_root)
        append_index(self.run, status, command=f"mech {self.command}",
                     error=error[:500] if error else error)  # fmt: skip
        return MechRun(
            path=self.run.path, run_id=self.run.run_id, command=self.command, status=status,
            run_root=receipt.run_root, checks=dict(self.checks),
            known_limits=list(self.known_limits),
        )  # fmt: skip

    def discard_if_empty(self) -> None:  # pragma: no cover - only on an internal error
        """Remove the folder if nothing was written (used when setup itself fails)."""
        if not any(self.raw.iterdir()):
            shutil.rmtree(self.run.path, ignore_errors=True)


def _npy(array: NDArray[Any]) -> bytes:
    """The ``.npy`` bytes of `array` (no pickle)."""
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)  # pyright: ignore[reportUnknownMemberType]
    return buffer.getvalue()
