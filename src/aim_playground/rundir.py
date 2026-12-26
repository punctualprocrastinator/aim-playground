"""Run directories: one immutable folder per run, a manifest, verification and a lab notebook.

Layout of a run folder (what `aim run` writes; `RunDir` for Python users)::

    <root>/
      index.jsonl                 append-only run index (lab notebook): every run, also failed
      <run_id>/
        run.json                  provenance, research mode, planned and completed trials
        raw/                      write-once: Inspect logs (.eval), the preregistration copy
        derived/                  regenerable from raw/ by code: card, receipt, trial table
        deviations.jsonl          append-only deviations from the preregistration (if any)
        manifest.json             sha256 and size of every file above; written last

Rules. A run id is collision-free (UTC time, a readable name and 8 random hex digits) and the
folder is created exclusively, so two runs never share one. Every file the harness writes goes
through `atomic_write_bytes`: a temporary file in the same folder, flushed and fsynced, then
renamed into place, so a crash never leaves half a file; an existing file is never replaced
unless the caller passes ``overwrite=True``. Analysis reads ``raw/`` and never writes to it.
`write_manifest` seals the folder; `verify_run` (``aim verify RUN``) re-hashes every file and
reports each one that changed, went missing or appeared, and checks the receipt against the
raw log trial by trial.

Examples:
    >>> rid = new_run_id("costly helping")
    >>> rid.count("-") >= 2 and "costly-helping" in rid
    True
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .provenance import harness_source, utc_now

__all__ = [
    "ARTIFACT_RECEIPT",
    "DEFAULT_ROOT",
    "FileProblem",
    "INDEX_NAME",
    "IndexEntry",
    "MANIFEST_NAME",
    "MANIFEST_VERSION",
    "Manifest",
    "ManifestFile",
    "RUNS_ENV",
    "RUN_NAME",
    "RunDir",
    "RunVerification",
    "append_index",
    "append_jsonl",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "default_root",
    "file_sha256",
    "inside_source_tree",
    "new_run_id",
    "read_index",
    "read_manifest",
    "verify_run",
    "write_manifest",
]

MANIFEST_VERSION: Final = "1"
MANIFEST_NAME: Final = "manifest.json"
RUN_NAME: Final = "run.json"
INDEX_NAME: Final = "index.jsonl"
ARTIFACT_RECEIPT: Final = "derived/artifact_receipt.json"
"""Receipt of a run whose raw data are files (`receipts.ArtifactReceipt`), e.g. a mech run."""
RUNS_ENV: Final = "AIM_RUNS_DIR"
"""Environment variable naming the default output root."""
DEFAULT_ROOT: Final = "aim-runs"
"""Default output root, relative to the working directory, when `RUNS_ENV` is not set."""

_UNSAFE = r"[^A-Za-z0-9._-]+"


# --- ids and paths ------------------------------------------------------------------------------


def new_run_id(name: str = "run") -> str:
    """A collision-free run id: ``<UTC yyyymmddThhmmssZ>-<name>-<8 random hex digits>``.

    The name is reduced to letters, digits, ``.``, ``_`` and ``-`` so the id is a valid
    folder name on every OS.
    """
    safe = re.sub(_UNSAFE, "-", name).strip("-.")[:60] or "run"
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{safe}-{secrets.token_hex(4)}"


def inside_source_tree(path: str | Path) -> bool:
    """True when `path` lies inside the aim-playground source checkout this code runs from."""
    source = harness_source()
    if source is None:
        return False
    return Path(path).resolve().is_relative_to(source.resolve())


def default_root() -> Path:
    """Where runs go when no folder is given: ``$AIM_RUNS_DIR``, else ``./aim-runs``.

    Raises:
        ValueError: The root would be inside the aim-playground source tree (outputs must
            never land in the code repository by default).
    """
    env = os.environ.get(RUNS_ENV)
    root = Path(env) if env else Path.cwd() / DEFAULT_ROOT
    if inside_source_tree(root):
        raise ValueError(
            f"the default output folder {root} is inside the aim-playground source tree; "
            f"run from another folder, set {RUNS_ENV}, or pass an explicit --out"
        )
    return root


# --- atomic, no-overwrite writes ----------------------------------------------------------------


_ATOMIC_TEMP: Final = r"\..+\.[^.]+\.tmp"
"""Names of `atomic_write_bytes`' own temp files (``.<name>.<random>.tmp``), the only ``.tmp`` files
a run's manifest leaves out: any other file, ``x.tmp`` included, is part of the run."""


_UMASK_LOCK: Final = threading.Lock()


@functools.cache
def _file_mode() -> int:
    """The mode a newly created file gets under the current umask (``0o666 & ~umask``).

    Read on first use, not at import: from ``/proc/self/status`` where there is one (Linux),
    which leaves the umask alone; elsewhere ``os.umask`` can only be read by setting it, so it
    is set and restored at once, under a lock.
    """
    if os.name == "nt":  # pragma: no cover - Windows has no umask-style file modes
        return 0o666
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return 0o666 & ~int(line.split()[1], 8)
    with _UMASK_LOCK:  # pragma: no cover - macOS and BSDs; Linux has /proc
        current = os.umask(0)
        os.umask(current)
    return 0o666 & ~current  # pragma: no cover


def atomic_write_bytes(path: str | Path, data: bytes, *, overwrite: bool = False) -> Path:
    """Write `data` to `path` atomically: temp file, flush, fsync, rename.

    Args:
        path: Destination; its folder must exist.
        data: The bytes.
        overwrite: Replace an existing file. Off by default: research data is never replaced
            by accident.

    Raises:
        FileExistsError: `path` exists and `overwrite` is False.
    """
    out = Path(path)
    if out.exists() and not overwrite:
        raise FileExistsError(
            f"{out} already exists; refusing to overwrite research data "
            "(pass overwrite=True, or --force on the command line, to replace it)"
        )
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # mkstemp creates 0600; give the file the mode any other new file gets (0644 usually)
        os.chmod(tmp, _file_mode())
        if overwrite:
            os.replace(tmp, out)
        else:
            _link_no_replace(Path(tmp), out)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return out


def _link_no_replace(tmp: Path, out: Path) -> None:
    """Move tmp to out, failing if out appeared meanwhile (no silent replace on any OS)."""
    try:
        os.link(tmp, out)  # fails with FileExistsError if out exists
    except FileExistsError:
        raise FileExistsError(f"{out} appeared while writing; refusing to overwrite it") from None
    except OSError:  # pragma: no cover - file systems without hard links
        if out.exists():
            raise FileExistsError(f"{out} already exists; refusing to overwrite it") from None
        os.replace(tmp, out)
        return
    os.unlink(tmp)


def atomic_write_text(path: str | Path, text: str, *, overwrite: bool = False) -> Path:
    """`atomic_write_bytes` for text: UTF-8, LF line endings on every OS."""
    return atomic_write_bytes(path, text.replace("\r\n", "\n").encode("utf-8"), overwrite=overwrite)


def atomic_write_json(path: str | Path, value: Any, *, overwrite: bool = False) -> Path:
    """`atomic_write_text` of indented JSON with sorted keys and a final newline."""
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(path, text, overwrite=overwrite)


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Append one JSON line to an append-only log, flushed and fsynced. Never rewrites.

    Raises:
        OSError: `path` is a symbolic link (it is not followed).
    """
    out = Path(path)
    line = json.dumps(dict(record), sort_keys=True, ensure_ascii=False) + "\n"
    if out.is_symlink():  # the index sits next to --out: never append through a planted link
        raise OSError(f"{out} is a symbolic link; refusing to append to it")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(out, flags, 0o666)
    with open(fd, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    return out


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- the run folder -----------------------------------------------------------------------------


def _refuse_inside_a_run(path: Path, what: str) -> None:
    """Raise if `path` is a run folder or inside one."""
    resolved = path.resolve()
    for folder in (resolved, *resolved.parents):
        if (folder / MANIFEST_NAME).is_file() or (folder / RUN_NAME).is_file():
            raise FileExistsError(
                f"{what} is inside the run folder {folder}; runs are immutable. Choose a "
                "folder outside it"
            )


class RunDir:
    """One run's folder: created exclusively, with ``raw/`` and ``derived/`` inside.

    Examples:
        >>> import tempfile
        >>> run = RunDir.create(tempfile.mkdtemp(), "demo")
        >>> sorted(p.name for p in run.path.iterdir())
        ['derived', 'raw']
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def run_id(self) -> str:
        """The run id: the folder's name."""
        return self.path.name

    @property
    def root(self) -> Path:
        """The output root that holds the run index."""
        return self.path.parent

    @property
    def raw(self) -> Path:
        """Write-once raw outputs (Inspect logs, the preregistration copy)."""
        return self.path / "raw"

    @property
    def derived(self) -> Path:
        """Outputs regenerable from raw/ by code (card, receipt, trial table)."""
        return self.path / "derived"

    @property
    def run_json(self) -> Path:
        """The run record: provenance, mode, planned and completed trials."""
        return self.path / RUN_NAME

    @property
    def manifest(self) -> Path:
        """The manifest that seals the run."""
        return self.path / MANIFEST_NAME

    @property
    def deviations(self) -> Path:
        """The append-only log of deviations from the preregistration."""
        return self.path / "deviations.jsonl"

    @classmethod
    def create(cls, root: str | Path, name: str = "run") -> RunDir:
        """A new run folder under `root` with a fresh run id (never an existing folder).

        Raises:
            FileExistsError: `root` is a run folder or inside one (a run added to it would
                break its `aim verify`).
        """
        base = Path(root)
        _refuse_inside_a_run(base, f"the runs folder {base}")
        base.mkdir(parents=True, exist_ok=True)
        for _ in range(16):
            path = base / new_run_id(name)
            try:
                path.mkdir()
            except FileExistsError:  # pragma: no cover - 32 random bits in the same second
                continue
            run = cls(path)
            run.raw.mkdir()
            run.derived.mkdir()
            return run
        raise FileExistsError(f"could not find a free run id under {base}")  # pragma: no cover

    @classmethod
    def at(cls, path: str | Path, *, force: bool = False) -> RunDir:
        """A run folder at exactly `path` (``aim run --out``): it must be new or empty.

        Raises:
            FileExistsError: `path` holds files and `force` is False (an earlier run is never
                written over), `path` holds a sealed run (never reused, even with force), or
                `path` is inside another run's folder (a nested run would add files to it and
                break its `aim verify`).
        """
        out = Path(path).resolve()  # `--out .` names the current folder, not an empty run id
        for parent in out.parents:
            if (parent / MANIFEST_NAME).is_file() or (parent / RUN_NAME).is_file():
                raise FileExistsError(
                    f"{out} is inside the run folder {parent}; runs are immutable. Choose an --out "
                    "folder outside it"
                )
        if out.exists() and any(out.iterdir()):
            if (out / MANIFEST_NAME).exists() or (out / RUN_NAME).exists():
                raise FileExistsError(
                    f"{out} already holds a run; runs are immutable. Choose a new --out folder"
                )
            if not force:
                raise FileExistsError(
                    f"{out} is not empty; choose a new --out folder, or pass --force to write "
                    "into it anyway"
                )
            # --force allows other files, never leftovers of an earlier run: the manifest
            # seals every file under the folder, so a stale log or deviation would become
            # part of this run (and a stale deviations.jsonl would be appended to).
            stale = [
                name
                for name in ("raw", "derived", "deviations.jsonl")
                if (out / name).is_file() or ((out / name).is_dir() and any((out / name).iterdir()))
            ]
            if stale:
                raise FileExistsError(
                    f"{out} holds {', '.join(stale)} from an earlier run; --force writes into a "
                    "non-empty folder only without them. Choose a new --out folder"
                )
            # the other files are sealed with the run: one that `aim verify` reports in any
            # sealed run (a link, a leftover temp file of an interrupted write) would make
            # the run fail its own check from the start
            for found in sorted(out.rglob("*")):
                what = (
                    "a symbolic link" if found.is_symlink()
                    else "a leftover temp file" if re.fullmatch(_ATOMIC_TEMP, found.name)
                    else "an empty folder"
                    if found.is_dir() and found.name not in ("raw", "derived")
                    and not any(found.iterdir())
                    else "a pipe, socket or device" if not (found.is_dir() or found.is_file())
                    else None
                )  # fmt: skip
                if what is not None:
                    raise FileExistsError(
                        f"{out} holds {found.relative_to(out).as_posix()}, {what}: a sealed run "
                        "holds none, so aim verify would report it. Remove it, or choose a new "
                        "--out folder"
                    )
        out.mkdir(parents=True, exist_ok=True)
        run = cls(out)
        run.raw.mkdir(exist_ok=True)
        run.derived.mkdir(exist_ok=True)
        return run

    def claim(self) -> None:
        """Take the folder for one run: create ``run.json`` exclusively (status ``running``).

        `at` checks and then creates, so two runs started at once could both pass its check;
        only one of them can create the file.

        Raises:
            FileExistsError: Another run holds the folder.
        """
        try:
            handle = os.open(self.run_json, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            raise FileExistsError(
                f"{self.path} already holds a run; runs are immutable. Choose a new --out folder"
            ) from None
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write('{"status": "running"}\n')

    def files(self, *, temp: bool = False) -> Iterator[Path]:
        """Every file of the run except the manifest itself, in sorted order.

        Args:
            temp: Include leftover temp files of `atomic_write_bytes` too. Off while a run is
                written and sealed (a write in flight is not part of the run); on when a sealed
                run is checked, where any such file is out of place.
        """
        for path in sorted(self.path.rglob("*")):
            if (
                path.is_file()
                and path != self.manifest
                and (temp or not re.fullmatch(_ATOMIC_TEMP, path.name))
            ):
                yield path

    def rel(self, path: Path) -> str:
        """`path` relative to the run folder, with forward slashes on every OS."""
        return path.relative_to(self.path).as_posix()


# --- manifest -----------------------------------------------------------------------------------


class ManifestFile(BaseModel):
    """Hash and size of one file of a run."""

    model_config = ConfigDict(extra="forbid")

    sha256: str
    bytes: int


class Manifest(BaseModel):
    """sha256 and size of every file in a run folder (``manifest.json``)."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: str = MANIFEST_VERSION
    run_id: str
    algorithm: Literal["sha256"] = "sha256"
    created_utc: str
    files: dict[str, ManifestFile]
    """Path relative to the run folder (forward slashes) -> hash and size."""
    run_root: str | None = None
    """The receipt's run root (chain over every trial's record hash), when there is one."""
    trials: dict[str, str] = Field(default_factory=dict)
    """Trial id -> record hash of every trial in the base run, in canonical order."""


def write_manifest(
    run: RunDir,
    *,
    run_root: str | None = None,
    trials: Mapping[str, str] | None = None,
) -> Manifest:
    """Hash every file of the run and write ``manifest.json`` (once: it seals the run).

    Raises:
        FileExistsError: The run already has a manifest.
    """
    files = {
        run.rel(p): ManifestFile(sha256=file_sha256(p), bytes=p.stat().st_size) for p in run.files()
    }
    manifest = Manifest(
        run_id=run.run_id, created_utc=utc_now(), files=files, run_root=run_root,
        trials=dict(trials or {}),
    )  # fmt: skip
    atomic_write_json(run.manifest, manifest.model_dump(mode="json"))
    return manifest


def read_manifest(run: RunDir | str | Path) -> Manifest:
    """Read a run's ``manifest.json``."""
    folder = run if isinstance(run, RunDir) else RunDir(run)
    return Manifest.model_validate_json(folder.manifest.read_text(encoding="utf-8"))


class FileProblem(BaseModel):
    """One file or trial of a run that does not match its manifest or receipt."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["changed", "missing", "unlisted", "receipt", "run"]
    path: str | None = None
    trial_id: str | None = None
    parts: list[str] = Field(default_factory=list[str])
    """For an edited trial: which parts of it differ from the receipt (``results``,
    ``record``, ``transcript``; see `aim_playground.receipts.ReceiptFailure.parts`)."""
    detail: str


class RunVerification(BaseModel):
    """Result of `verify_run`: a verdict and every problem found."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    passed: bool
    summary: str
    files_checked: int = 0
    problems: list[FileProblem] = Field(default_factory=list[FileProblem])
    receipt_checked: bool = False
    transcripts_checked: bool = False
    """True when the receipt chains transcript hashes and they were compared with the log."""
    run_root: str | None = None
    trials: dict[str, int] = Field(default_factory=dict)
    """Trial counts from ``run.json``: planned, run, failed, excluded."""
    note: str = ""
    """A remark that is not a problem: a receipt made before 0.1.1 does not bind the log header,
    so the header was not checked (`receipts.HEADER_NOT_BOUND`)."""
    header_sha256: str | None = None
    """The hash of the base log's header that the receipt records (`receipts.header_hash`) and
    that was compared with the log, when the receipt carries one. The run root does not cover
    it: publish it with the run root."""
    prereg_sha256: str | None = None
    """The preregistration hash the receipt records (compared with run.json and the copy in
    ``raw/``), when the receipt was checked. The run root does not cover it: publish both."""


def verify_run(path: str | Path) -> RunVerification:
    """Check a sealed run folder against its manifest, and its receipt against the raw log.

    Reports every file that changed (size or hash), is missing, or is not in the manifest, and,
    through `aim_playground.receipts.verify_receipt`, every trial whose record was edited,
    deleted, reordered or inserted, by trial id.

    Raises:
        FileNotFoundError: `path` is not a run folder with a manifest.
    """
    run = RunDir(path)
    if not run.manifest.is_file():
        raise FileNotFoundError(f"{run.path} is not a sealed run folder: no {MANIFEST_NAME}"
                                f"{_unfinished(run)}")  # fmt: skip
    try:
        manifest = read_manifest(run)
    except ValueError as error:  # corrupt JSON or fields: a failed check, not a crash
        problem = FileProblem(kind="changed", path=MANIFEST_NAME,
                              detail=f"cannot be read: {_first_line(error)}")  # fmt: skip
        return RunVerification(run_id=run.run_id, passed=False, problems=[problem],
                               summary=f"1 problem(s): {MANIFEST_NAME} cannot be read")  # fmt: skip
    problems: list[FileProblem] = []
    if manifest.manifest_version != MANIFEST_VERSION:
        problems.append(FileProblem(
            kind="changed", path=MANIFEST_NAME,
            detail=f"unknown manifest version {manifest.manifest_version!r} (this release reads "
            f"{MANIFEST_VERSION!r})",
        ))  # fmt: skip
    for link in sorted(q for q in run.path.rglob("*") if q.is_symlink()):
        # a sealed run holds no links: a linked folder's files would not be listed or hashed
        problems.append(FileProblem(kind="unlisted", path=run.rel(link),
                                    detail="symbolic link: a sealed run holds none"))  # fmt: skip
    present = {run.rel(p): p for p in run.files(temp=True)}
    # Entries that are not regular files are not in `present`: a named pipe (any reader of
    # raw/*.eval blocks on one) or a folder that no file of the run is in (AUD-REV-204).
    folders = {"raw", "derived"}
    for rel in [*manifest.files, *present]:
        folders.update(parent.as_posix() for parent in Path(rel).parents)
    for entry in sorted(run.path.rglob("*")):
        if entry.is_symlink() or entry.is_file():
            continue
        rel = run.rel(entry)
        if not entry.is_dir():
            detail = "not a regular file (a pipe, socket or device): a sealed run holds none"
            problems.append(FileProblem(kind="unlisted", path=rel, detail=detail))
        elif rel not in folders:
            detail = "folder that holds no file of the run"
            problems.append(FileProblem(kind="unlisted", path=rel, detail=detail))
    for rel, want in sorted(manifest.files.items()):
        found = present.get(rel)
        if found is None:
            problems.append(FileProblem(kind="missing", path=rel, detail="file listed in the "
                                        "manifest is missing"))  # fmt: skip
            continue
        size = found.stat().st_size
        if size != want.bytes or file_sha256(found) != want.sha256:
            problems.append(FileProblem(kind="changed", path=rel, detail=f"sha256 differs from "
                                        f"the manifest ({want.bytes} -> {size} b)"))  # fmt: skip
    for rel in sorted(set(present) - set(manifest.files)):
        detail = (
            "leftover temp file of an interrupted write: a sealed run holds none"
            if re.fullmatch(_ATOMIC_TEMP, Path(rel).name)
            else "file not in the manifest"
        )
        problems.append(FileProblem(kind="unlisted", path=rel, detail=detail))
    record: dict[str, Any] = {}
    if run.run_json.is_file():
        loaded: object
        try:
            loaded = json.loads(run.run_json.read_text(encoding="utf-8"))
        except ValueError as error:
            loaded = None
            detail = f"cannot be read: {_first_line(error)}"
            problems.append(FileProblem(kind="run", path=RUN_NAME, detail=detail))
        if isinstance(loaded, dict):
            record = cast("dict[str, Any]", loaded)
        elif loaded is not None:
            problems.append(FileProblem(kind="run", path=RUN_NAME, detail="not a JSON object"))
    for key in ("trials", "logs", "provenance"):
        # an edited run.json with a list or text where an object belongs is a changed run,
        # reported like any other, never a crash of the check
        if record.get(key) is not None and not isinstance(record[key], dict):
            problems.append(FileProblem(kind="run", path=RUN_NAME,
                                        detail=f"{key} is not a JSON object"))  # fmt: skip
            record = {**record, key: None}
    counts: Mapping[str, Any] = record.get("trials") or {}
    trials = {str(k): int(v) for k, v in counts.items() if isinstance(v, int)}
    try:
        receipt_checked, transcripts = _verify_receipt(run, record, problems, manifest)
    except (OSError, ValueError) as error:
        # a path run.json names that the file system refuses (a NUL, a name too long), or a
        # file that cannot be read: the receipt could not be checked
        receipt_checked, transcripts = False, False
        detail = f"could not be checked: {_first_line(error)}"
        problems.append(FileProblem(kind="run", path=RUN_NAME, detail=detail))
    passed = not problems
    covered = " (results, records and transcripts)" if transcripts else ""
    summary = (
        f"{len(manifest.files)} file(s) match the manifest"
        + (f"; the receipt matches the raw log{covered}" if receipt_checked else "")
        if passed
        else f"{len(problems)} problem(s): "
        + ", ".join(f"{n} {k}" for k, n in sorted(Counter(p.kind for p in problems).items()))
    )
    return RunVerification(
        run_id=manifest.run_id, passed=passed, summary=summary, files_checked=len(manifest.files),
        problems=problems, receipt_checked=receipt_checked, transcripts_checked=transcripts,
        # only a run root that was compared with the receipt and the log is reported
        run_root=manifest.run_root if receipt_checked else None,
        trials=trials,
        prereg_sha256=_text_or_none(record.get("prereg_sha256")) if receipt_checked else None,
        header_sha256=_header_of(run) if receipt_checked else None,
        note=_header_note(run) if receipt_checked else "",
    )  # fmt: skip


def _header_of(run: RunDir) -> str | None:
    """The header hash in the run's receipt (it was compared with the log when checked)."""
    try:
        data = json.loads((run.derived / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return _text_or_none(cast("dict[str, object]", data).get("header_sha256"))


def _header_note(run: RunDir) -> str:
    """The note for a log receipt without a header hash ("" when it has one, or is not one)."""
    from .receipts import HEADER_NOT_BOUND

    if (run.path / ARTIFACT_RECEIPT).is_file() or not (run.derived / "receipt.json").is_file():
        return ""
    return "" if _header_of(run) is not None else HEADER_NOT_BOUND


def _text_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _first_line(error: Exception) -> str:
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__


def _inside(run: RunDir, rel: str) -> bool:
    """True when `rel` names a path inside the run folder (relative, no escape by `..` or links)."""
    if Path(rel).is_absolute() or Path(rel).drive:
        return False
    return (run.path / rel).resolve().is_relative_to(run.path.resolve())


def _verify_receipt(
    run: RunDir, record: Mapping[str, Any], problems: list[FileProblem], manifest: Manifest
) -> tuple[bool, bool]:
    """Check derived/receipt.json against the base log named in run.json.

    Returns (checked, transcripts): whether the receipt was checked, and whether it chains
    transcript hashes that were compared too.

    The manifest's own ``run_root`` and ``trials`` are compared with the receipt too: the
    manifest is not hashed by anything, so without this an edited run root would be reported
    by `verify_run` (and printed by ``aim verify``) as if it had been checked.
    """
    if (run.path / ARTIFACT_RECEIPT).is_file():
        return _verify_artifacts(run, record, problems, manifest), False
    logs: Mapping[str, Any] = record.get("logs") or {}
    base = logs.get("base")
    receipt_path = run.derived / "receipt.json"
    if isinstance(base, str) and not _inside(run, base):
        # an edited run.json must not point the check at a log the manifest does not cover
        detail = "run.json names a base log outside the run folder; the receipt was not checked"
        problems.append(FileProblem(kind="run", path=base, detail=detail))
        return False, False
    if not isinstance(base, str) or not receipt_path.is_file() or not (run.path / base).is_file():
        # A run that was sealed with a run root (or says it completed) must still have its
        # receipt and base log: without them the run root cannot be checked, and a folder whose
        # log was replaced and whose receipt was deleted would otherwise read as intact.
        sealed = (
            manifest.run_root is not None
            or bool(manifest.trials)
            or record.get("status") == "completed"
            or record.get("run_root") is not None
        )
        if sealed:
            missing = [
                what
                for what, ok in (
                    ("the base log named in run.json", isinstance(base, str)
                     and (run.path / base).is_file()),
                    ("derived/receipt.json", receipt_path.is_file()),
                )
                if not ok
            ]  # fmt: skip
            problems.append(
                FileProblem(
                    kind="receipt", path=base if isinstance(base, str) else RUN_NAME,
                    detail=f"{' and '.join(missing)} missing: the run root and the trial "
                    "records cannot be checked",
                )
            )  # fmt: skip
        return False, False
    from inspect_ai.log import read_eval_log

    from .receipts import read_receipt, verify_receipt

    try:
        receipt = read_receipt(receipt_path)
        log = read_eval_log(str(run.path / base))
    except Exception as error:  # a corrupted file must be reported, not crash the check
        problems.append(FileProblem(kind="receipt", detail=f"could not read: {error}"))
        return False, False  # nothing was compared: the run root is not reported as checked
    if manifest.run_root != receipt.run_root:
        problems.append(
            FileProblem(
                kind="run", path=MANIFEST_NAME,
                detail=f"run root {manifest.run_root} differs from the receipt's "
                f"{receipt.run_root}",
            )
        )  # fmt: skip
    if manifest.trials:  # manifests written before trial records carry none
        sealed = {e.trial_id or f"{e.sample_id}@{e.epoch}": e.record_sha256 or ""
                  for e in receipt.entries}  # fmt: skip
        for trial in sorted(set(manifest.trials) | set(sealed)):
            if manifest.trials.get(trial) != sealed.get(trial):
                problems.append(
                    FileProblem(
                        kind="run", path=MANIFEST_NAME, trial_id=trial,
                        detail="trial record hash in the manifest differs from the receipt's",
                    )
                )  # fmt: skip
    _cross_check(run, record, receipt, problems)
    result = verify_receipt(log, receipt)
    for failure in result.failures:
        problems.append(
            FileProblem(
                kind="receipt", path=base, trial_id=failure.trial_id, parts=list(failure.parts),
                detail=f"{failure.kind}: {failure.detail} (seq {failure.seq}, "
                f"sample {failure.sample_id}, epoch {failure.epoch})",
            )
        )  # fmt: skip
    return True, receipt.transcripts


def _cross_check(
    run: RunDir, record: Mapping[str, Any], receipt: Any, problems: list[FileProblem]
) -> None:
    """run.json and the preregistration copy against what the receipt sealed.

    The receipt carries the run's provenance and preregistration hash so that a signature (or a
    published run root) covers them; run.json and ``raw/prereg.*`` must say the same.
    """
    recorded = record.get("provenance")
    if receipt.provenance is not None and recorded is not None and recorded != receipt.provenance:
        changed = sorted(
            k
            for k in set(recorded) | set(receipt.provenance)
            if recorded.get(k) != receipt.provenance.get(k)
        )
        problems.append(
            FileProblem(
                kind="run", path=RUN_NAME,
                detail=f"provenance differs from the receipt's ({', '.join(changed)})",
            )
        )  # fmt: skip
    if "prereg_sha256" in record and record.get("prereg_sha256") != receipt.prereg_sha256:
        problems.append(
            FileProblem(
                kind="run", path=RUN_NAME,
                detail="prereg_sha256 differs from the receipt's",
            )
        )  # fmt: skip
    if record.get("run_root") is not None and record.get("run_root") != receipt.run_root:
        problems.append(
            FileProblem(kind="run", path=RUN_NAME, detail="run_root differs from the receipt's")
        )
    copies = sorted(p for p in run.raw.glob("prereg.*") if p.is_file()) if run.raw.is_dir() else []
    for copy in copies:
        if hashlib.sha256(copy.read_bytes()).hexdigest() != receipt.prereg_sha256:
            problems.append(
                FileProblem(
                    kind="receipt", path=run.rel(copy),
                    detail="the preregistration copy does not have the receipt's prereg_sha256",
                )
            )  # fmt: skip
    if receipt.prereg_sha256 is not None and not copies:
        problems.append(
            FileProblem(
                kind="missing", path="raw/prereg.*",
                detail="the receipt records a preregistration but raw/ holds no copy",
            )
        )  # fmt: skip


def _verify_artifacts(
    run: RunDir, record: Mapping[str, Any], problems: list[FileProblem], manifest: Manifest
) -> bool:
    """Check ``derived/artifact_receipt.json`` (runs whose raw data are files, e.g. mech runs).

    Every file under ``raw/`` must be in the receipt with its hash, the chain must give the
    receipt's run root, and that root must be the manifest's.
    """
    from .receipts import ArtifactReceipt, verify_artifact_receipt

    try:
        receipt = ArtifactReceipt.model_validate_json(
            (run.path / ARTIFACT_RECEIPT).read_text(encoding="utf-8")
        )
    except Exception as error:  # a corrupted receipt must be reported, not crash the check
        problems.append(FileProblem(kind="receipt", path=ARTIFACT_RECEIPT,
                                    detail=f"could not read: {error}"))  # fmt: skip
        return True
    if manifest.run_root != receipt.run_root:
        problems.append(
            FileProblem(
                kind="run", path=MANIFEST_NAME,
                detail=f"run root {manifest.run_root} differs from the receipt's "
                f"{receipt.run_root}",
            )
        )  # fmt: skip
    raw = [run.rel(p) for p in run.files() if p.is_relative_to(run.raw)]
    recorded: object = record.get("provenance")
    provenance = cast("Mapping[str, Any]", recorded) if isinstance(recorded, Mapping) else None
    for detail in verify_artifact_receipt(run.path, receipt, expect=raw, provenance=provenance):
        problems.append(FileProblem(kind="receipt", path=ARTIFACT_RECEIPT, detail=detail))
    return True


# --- the run index (lab notebook) ---------------------------------------------------------------


class IndexEntry(BaseModel):
    """One line of ``index.jsonl``: a run started, finished, failed or was aborted."""

    model_config = ConfigDict(extra="allow")

    utc: str
    event: Literal["started", "completed", "failed", "aborted"]
    run_id: str
    path: str
    """Run folder relative to the index, forward slashes."""
    details: dict[str, JsonValue] = Field(default_factory=dict)


def check_index(root: str | Path) -> None:
    """Refuse an output root whose ``index.jsonl`` a run could not append to.

    Raises:
        ValueError: The index is a folder or a symbolic link, or cannot be opened for appending.
    """
    path = Path(root) / INDEX_NAME
    why = None
    if path.is_symlink():
        why = "it is a symbolic link"
    elif path.exists() and not path.is_file():
        why = "it is not a file"
    elif path.exists():
        try:
            with path.open("ab"):
                pass
        except OSError as error:
            why = _first_line(error)
    elif Path(root).is_dir() and not os.access(root, os.W_OK):
        why = "its folder is not writable"
    if why is not None:
        raise ValueError(
            f"the index of runs {path} cannot be written ({why}), and every run is listed "
            "there when it starts. Choose an --out folder whose parent folder you can write to"
        )


def append_index(run: RunDir, event: str, **details: Any) -> Path:
    """Append one event of `run` to ``index.jsonl`` in its output root (never rewritten)."""
    entry = IndexEntry.model_validate(
        {"utc": utc_now(), "event": event, "run_id": run.run_id,
         "path": run.path.name, "details": json.loads(json.dumps(details, default=str))}
    )  # fmt: skip
    return append_jsonl(run.root / INDEX_NAME, entry.model_dump(mode="json"))


def read_index(root: str | Path) -> list[IndexEntry]:
    """Every entry of an output root's ``index.jsonl``, oldest first ([] if there is none)."""
    path = Path(root) / INDEX_NAME
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [IndexEntry.model_validate_json(line) for line in lines if line.strip()]


def _unfinished(run: RunDir) -> str:
    """Why a run folder without a manifest has none: its run.json status and error, if any."""
    import json

    record = run.path / "run.json"
    try:
        loaded: object = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(loaded, dict):
        return ""
    data = cast("dict[str, object]", loaded)
    status = data.get("status")
    if status not in ("failed", "aborted"):
        return ""
    reason = str(data.get("error") or data.get("stop_reason") or "").splitlines()
    first = reason[0].rstrip(".") if reason else ""
    told = f": {first[:500]}{'...' if len(first) > 500 else ''}" if first else ""
    return f" (the run did not finish: {status}{told}; start it again with aim run)"
