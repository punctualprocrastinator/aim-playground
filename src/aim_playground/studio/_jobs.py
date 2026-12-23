"""Jobs: ``aim`` commands the studio runs for the user, each in its own interpreter.

A job is a subprocess started with an argument list (never a shell, never ``fork``), running
``python -m aim_playground.studio._aim <command>``, which is the ``aim`` command itself. Its
output is kept in memory, line by line, with secrets removed; progress is the number of
evaluation logs that have appeared in the run's ``raw/`` folder out of the runs ``aim run``
planned. Browsers follow a job through server-sent events (`Job.events_since`).

One job runs at a time: runs are CPU- and memory-heavy, and a second one would only slow both.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from ..provenance import REDACTED, redact_text

__all__ = [
    "MAX_LINES",
    "Job",
    "JobBusyError",
    "JobManager",
    "JobState",
    "aim_argv",
    "parse_plan",
    "scrub",
]

MAX_LINES: Final = 5000
PLAN_LINES: Final = 6
"""How many first lines of output may hold the plan `aim run` prints."""
READER_DRAIN_SECONDS: Final = 30.0
"""How long the watcher waits for the output reader after the process ends."""
JobState = Literal["running", "succeeded", "checks_failed", "problem", "failed", "stopped"]
"""``checks_failed``: `aim run` exit 1 (a validity check failed). ``problem``: `aim mech` exit 1 (an
invalid config, or a check of the run did not pass)."""

_PLAN = re.compile(
    r"^(?P<name>\S+): (?P<episodes>\d+) episodes × (?P<epochs>\d+) epochs in (?P<runs>\d+) "
    r"runs? \((?P<list>.*)\)\.$"
)
_CALLS = re.compile(
    r"^This makes (?P<calls>\d+) model calls to (?P<model>\S+) \((?P<samples>\d+) samples\); "
    r"DV (?P<dv>.+)\.$"
)


def parse_plan(lines: Sequence[str]) -> dict[str, Any] | None:
    """The plan ``aim run`` prints before it runs anything (``--dry-run`` prints only that).

    Returns:
        ``{"setting", "episodes", "epochs", "runs", "run_names", "calls", "samples", "dv"}``,
        or None when the lines hold no plan.
    """
    plan: dict[str, Any] = {}
    for line in lines:
        found = _PLAN.match(line.strip())
        if found:
            plan.update(
                setting=found["name"], episodes=int(found["episodes"]),
                epochs=int(found["epochs"]), runs=int(found["runs"]),
                run_names=[n.strip() for n in found["list"].split(",") if n.strip()],
            )  # fmt: skip
            continue
        found = _CALLS.match(line.strip())
        if found:
            plan.update(calls=int(found["calls"]), samples=int(found["samples"]), dv=found["dv"])
    return plan if "runs" in plan and "calls" in plan else None


class JobBusyError(RuntimeError):
    """Another job is still running."""


def aim_argv(args: Sequence[str]) -> list[str]:
    """The argument list that runs ``aim ARGS`` in a fresh interpreter."""
    return [sys.executable, "-m", "aim_playground.studio._aim", *args]


def scrub(line: str, secrets: Sequence[str]) -> str:
    """`line` with every secret value and anything that looks like a credential removed."""
    for value in secrets:
        if value:
            line = line.replace(value, REDACTED)
    return redact_text(line)


@dataclass
class Job:
    """One running or finished ``aim`` command."""

    id: str
    kind: str
    title: str
    args: list[str]
    """The ``aim`` arguments, as shown to the user (no secrets: keys never go on a command line)."""
    run_id: str | None
    out: Path | None
    state: JobState = "running"
    exit_code: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    plan: dict[str, Any] | None = None
    progress: dict[str, Any] = field(default_factory=lambda: {"done": 0, "total": None})
    events: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    stop_requested: bool = field(default=False, repr=False)
    _seq: int = field(default=0, repr=False)
    cleanup: list[Path] = field(default_factory=list[Path], repr=False)
    """Files to delete when the job ends (a mech job's config snapshot; the run keeps a copy)."""
    """Last sequence number given out: monotonic, so it keeps counting after old events are
    trimmed (a position in the list would restart and freeze the live log)."""

    def emit(self, kind: str, data: Any) -> None:
        """Append one event (``line``, ``progress`` or ``state``)."""
        with self._lock:
            self._seq += 1
            self.events.append({"seq": self._seq, "type": kind, "data": data})
            if len(self.events) > MAX_LINES * 2:
                del self.events[: len(self.events) - MAX_LINES]

    def events_since(self, seq: int) -> list[dict[str, Any]]:
        """Events after sequence number `seq` (for server-sent events and their reconnects).

        When events after `seq` were already trimmed, a ``line`` event saying how many were
        skipped comes first, so a slow or reconnecting client sees the gap.
        """
        with self._lock:
            newer = [e for e in self.events if e["seq"] > seq]
            first = self.events[0]["seq"] if self.events else seq + 1
        skipped = first - 1 - max(seq, 0)
        if skipped > 0:
            note = f"... {skipped} earlier line(s) skipped: the live log keeps the last {MAX_LINES}"
            newer.insert(0, {"seq": first - 1, "type": "line", "data": note})
        return newer

    @property
    def finished(self) -> bool:
        """Whether the process has ended."""
        return self.state != "running"

    def public(self) -> dict[str, Any]:
        """What the browser sees of the job."""
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "args": self.args,
            "run_id": self.run_id, "state": self.state, "exit_code": self.exit_code,
            "started": self.started, "ended": self.ended, "plan": self.plan,
            "progress": dict(self.progress),
            "lines": [e["data"] for e in self.events if e["type"] == "line"][-200:],
        }  # fmt: skip


class JobManager:
    """Starts, follows and stops the studio's jobs (one at a time)."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def running(self) -> Job | None:
        """The job that is still running, if any."""
        return next((j for j in self.jobs.values() if not j.finished), None)

    def get(self, job_id: str) -> Job:
        """A job by id.

        Raises:
            KeyError: No such job.
        """
        return self.jobs[job_id]

    def start(
        self,
        *,
        kind: str,
        title: str,
        args: Sequence[str],
        env: dict[str, str],
        secrets: Sequence[str],
        cwd: Path,
        run_id: str | None = None,
        out: Path | None = None,
        cleanup: Sequence[Path] = (),
    ) -> Job:
        """Start ``aim ARGS`` in a new interpreter.

        Raises:
            JobBusyError: A job is still running.
        """
        with self._lock:
            busy = self.running()
            if busy is not None:
                raise JobBusyError(f"a job is still running ({busy.title}); stop it or wait")
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, title=title, args=list(args),
                      run_id=run_id, out=out, cleanup=list(cleanup))  # fmt: skip
            # Windows: a process group of its own, so Ctrl-Break reaches the job only.
            flags: int = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            )
            job.proc = subprocess.Popen(  # noqa: S603 - argument list, our own interpreter
                aim_argv(args), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1, creationflags=flags,
            )  # fmt: skip
            self.jobs[job.id] = job
        job.emit("state", {"state": "running"})
        reader = threading.Thread(target=self._read, args=(job, list(secrets)), daemon=True)
        reader.start()
        threading.Thread(target=self._watch, args=(job, reader), daemon=True).start()
        return job

    def _read(self, job: Job, secrets: list[str]) -> None:
        proc = job.proc
        if proc is None or proc.stdout is None:  # pragma: no cover - set before the thread starts
            return
        head: list[str] = []  # `aim run` prints its plan first: look for it in the first lines only
        for raw in proc.stdout:
            line = scrub(raw.rstrip("\r\n"), secrets)
            job.emit("line", line)
            if job.plan is None and len(head) < PLAN_LINES:
                head.append(line)
                job.plan = parse_plan(head)
                if job.plan is not None:
                    job.progress["total"] = job.plan["runs"]
                    job.emit("progress", dict(job.progress))

    def _count_logs(self, job: Job) -> int:
        if job.out is None or not (job.out / "raw").is_dir():
            return 0
        return sum(1 for p in (job.out / "raw").iterdir() if p.suffix == ".eval")

    def _watch(self, job: Job, reader: threading.Thread) -> None:
        proc = job.proc
        if proc is None:  # pragma: no cover - set before the thread starts
            return
        while True:
            try:
                code = proc.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                done = self._count_logs(job)
                if done != job.progress["done"]:
                    job.progress["done"] = done
                    job.emit("progress", dict(job.progress))
        reader.join(timeout=READER_DRAIN_SECONDS)  # every line before the final state event
        job.progress["done"] = self._count_logs(job)
        job.exit_code = code
        job.ended = time.time()
        if job.stop_requested:
            job.state = "stopped"
        else:
            ended: dict[int, JobState] = {
                0: "succeeded",
                1: "problem" if job.kind == "mech" else "checks_failed",
            }
            job.state = ended.get(code, "failed")
        for path in job.cleanup:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        job.emit("progress", dict(job.progress))
        job.emit("state", {"state": job.state, "exit_code": code, "run_id": job.run_id})

    def stop(self, job_id: str, *, grace: float = 10.0) -> Job:
        """Ask a job to stop (Ctrl-C, so ``aim run`` records the run as aborted), then end it."""
        job = self.get(job_id)
        proc = job.proc
        if job.finished or proc is None:
            return job
        job.stop_requested = True
        job.emit("line", "Stopping: asking the run to stop and record what it has ...")
        try:
            interrupt: int = (
                getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT) if os.name == "nt"
                else signal.SIGINT
            )  # fmt: skip
            proc.send_signal(interrupt)
        except OSError:  # pragma: no cover - the process ended meanwhile
            return job

        def finish() -> None:
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:  # pragma: no cover - a process that hangs
                    proc.kill()

        threading.Thread(target=finish, daemon=True).start()
        return job

    def shutdown(self) -> None:
        """Stop every running job (when the server exits)."""
        for job in list(self.jobs.values()):
            if not job.finished and job.proc is not None:
                job.proc.terminate()
