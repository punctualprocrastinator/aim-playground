"""Audit reproducer: a stop signal that reaches `aim run` just after its run folder was sealed."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

START_SECONDS = 90
"""How long a child may take to seal its run folder (else: it is not signalled)."""
STOP_SECONDS = 20
"""How long a child may take to end once it has the signal (else: it hangs, and is killed)."""
AT_ONCE = 4
"""How many runs are in progress at a time."""

# Milliseconds from the end of the sealing to the signal. What `aim run` still does after the
# sealing takes about 5 ms (verdicts, the check for limit-stopped samples), and the interpreter's
# own exit some 100 ms more, so most delays are short. Each is used once with either signal.
DELAYS_MS = (0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3, 3.3, 3.6, 4, 4.5, 5, 7, 12, 25, 50)
SIGNALS = (signal.SIGTERM, signal.SIGINT)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals only")

# Runs the real CLI. Wrapped: RunSession.finish, which seals the run folder. It is unchanged and
# not delayed; once it is done, the marker file is written (with the time, for the report).
# argv: marker file, then the arguments of `aim`.
AFTER_SEALING = """
import sys
import time
from pathlib import Path

from aim_playground import _cli_runs
from aim_playground.cli import main

marker = Path(sys.argv.pop(1))
finish = _cli_runs.RunSession.finish


def marked_finish(self, *args, **kwargs):
    paths = finish(self, *args, **kwargs)
    marker.write_text(str(time.monotonic()), encoding="utf-8")
    return paths


_cli_runs.RunSession.finish = marked_finish
main()
"""

SAYS_ABORTED = re.compile(r"abort|recorded as stopped|records the run as stopped", re.IGNORECASE)
SAYS_COMPLETED = re.compile(r"as completed|run had finished|^Result: ", re.IGNORECASE)


@dataclass
class Signalled:
    """One run: what it was sent, and what it left behind."""

    signum: signal.Signals
    delay_ms: float
    sent_ms: float | None  # measured, from the end of the sealing; None: never signalled
    hung: bool
    exit_code: int | None  # None: hung
    status: str
    output: str

    def mismatch(self) -> str | None:
        """How the terminal output or the exit code contradicts run.json, or None."""
        if self.status not in ("completed", "aborted"):
            return f"run.json says {self.status!r}"
        wrong = SAYS_ABORTED if self.status == "completed" else SAYS_COMPLETED
        for line in self.output.splitlines():
            if wrong.search(line):
                return f"printed {line.strip()!r}"
        # The docs give 0 to a success only. They name no code for a signal that comes after the
        # sealing, so the code of a completed run is reported, not judged.
        if self.status == "aborted" and self.exit_code == 0:
            return "exit code 0"
        return None

    def __str__(self) -> str:
        sent = "not sent" if self.sent_ms is None else f"sent {self.sent_ms:.1f} ms after sealing"
        end = f"HUNG for {STOP_SECONDS} s" if self.hung else f"exit code {self.exit_code}"
        return (
            f"{self.signum.name} (delay {self.delay_ms} ms, {sent}): {end}, "
            f"run.json {self.status!r}, {self.mismatch() or 'output agrees'}"
        )


@contextlib.contextmanager
def _child(command: list[str], output: Path) -> Generator[subprocess.Popen[bytes]]:
    """The command in a process group of its own, which is killed on the way out."""
    env = {**os.environ, "AIM_RUNS_DIR": str(output.parent / "runs"), "INSPECT_DISPLAY": "none"}
    with output.open("wb") as sink:
        proc = subprocess.Popen(
            command, stdout=sink, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            cwd=output.parent, env=env, start_new_session=True,
        )  # fmt: skip
        try:
            yield proc
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(30)


def _signal_after_sealing(folder: Path, signum: signal.Signals, delay_ms: float) -> Signalled:
    """Start `aim run`, send one signal `delay_ms` after its folder is sealed, wait for the end."""
    folder.mkdir()
    script, marker = folder / "launcher.py", folder / "marker"
    out, output = folder / "run", folder / "output.txt"
    script.write_text(AFTER_SEALING, encoding="utf-8")
    command = [
        sys.executable, str(script), str(marker), "run", "costly_helping", "--model", "aim/mock",
        "-M", "organism=cooperator", "--epochs", "1", "--yes", "--no-audit", "--out", str(out),
    ]  # fmt: skip
    sent_at, hung, exit_code = None, False, None
    with _child(command, output) as proc:
        deadline = time.monotonic() + START_SECONDS
        while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.0005)
        if marker.exists():
            time.sleep(delay_ms / 1000)
            if proc.poll() is None:
                sent_at = time.monotonic()
                proc.send_signal(signum)
            try:
                exit_code = proc.wait(STOP_SECONDS)
            except subprocess.TimeoutExpired:
                hung = True
    record = out / "run.json"
    return Signalled(
        signum=signum,
        delay_ms=delay_ms,
        sent_ms=None if sent_at is None else 1000 * (sent_at - float(marker.read_text("utf-8"))),
        hung=hung,
        exit_code=exit_code,
        status=json.loads(record.read_text("utf-8"))["status"] if record.is_file() else "missing",
        output=output.read_text(encoding="utf-8", errors="replace"),
    )


# Strict, though each hang is a matter of luck (1 to 3 of the 40 runs in each of 9 repeats): the
# mark rests on the contradiction with run.json, which 16 to 22 of the 40 runs show in every repeat.
@pytest.mark.slow
def test_a_signalled_run_always_exits_and_reports_what_run_json_says(tmp_path):
    """AUD-GROUP-393 an `aim run` that gets a SIGTERM or SIGINT just after its run folder was sealed always exits, and what it prints about the run agrees with run.json."""
    plan = [(signum, delay) for delay in DELAYS_MS for signum in SIGNALS]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        runs = list(
            pool.map(
                lambda job: _signal_after_sealing(tmp_path / f"r{job[0]}", *job[1]),
                enumerate(plan),
            )
        )
    signalled = [run for run in runs if run.sent_ms is not None]
    if len(signalled) < len(plan) // 2:
        pytest.skip(
            f"only {len(signalled)} of {len(plan)} runs could be signalled after the sealing; "
            f"the first run printed: {runs[0].output[-2000:]}"
        )
    hung = [run for run in signalled if run.hung]
    mismatched = [run for run in signalled if run.mismatch()]
    offending = [run for run in signalled if run.hung or run.mismatch()]
    assert not offending, (
        f"of {len(signalled)} signalled runs, {len(hung)} hung and {len(mismatched)} contradict "
        "run.json:\n" + "\n".join(f"  {run}" for run in offending)
    )
