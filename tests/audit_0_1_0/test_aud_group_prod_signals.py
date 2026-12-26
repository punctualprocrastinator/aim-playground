"""Audit reproducers: a SIGTERM that reaches `aim run` between two sub-runs, or while it seals."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

START_SECONDS = 90
"""How long the child may take to reach the point where the signal is sent (else: skipped)."""
STOP_SECONDS = 90
"""How long the child may take to end once it has the signal (else: a plain failure)."""

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX signals only")

# Both launchers run the real CLI on the offline `aim/mock` actor. Each only widens a window that
# exists anyway, so that the signal lands in it every time, and says when the window is open by
# writing the marker file. argv: marker file, then the arguments of `aim`.

BETWEEN_SUB_RUNS = """
import sys
import time
from pathlib import Path

from inspect_ai._control.server import ControlServer

from aim_playground.cli import main

marker = Path(sys.argv.pop(1))
stop = ControlServer.stop
stopped = []


# Wrapped: the stop of Inspect's control server, one of the last steps of an eval, after the
# sub-run's log is written and before eval() returns to the audit. Nothing of the product is
# wrapped. The second sub-run (the first after the base run) enters it 1.5 s late; it is
# otherwise unchanged, and the other sub-runs are left alone.
# Why here: during an eval that server has the SIGTERM handler, and it passes the signal on to
# the handler of `aim run` only once it has closed. A signal that comes in the last 30 ms or so
# of an eval is therefore passed on when the eval has nothing left to wait for, so the
# cancellation has no effect. The pause blocks (time.sleep) as Inspect's own work in that time
# does: at an awaited sleep the cancellation would be noticed.
async def slow_stop(self):
    stopped.append(self)
    if len(stopped) == 2:
        marker.write_text("open", encoding="utf-8")
        time.sleep(1.5)
    await stop(self)


ControlServer.stop = slow_stop
main()
"""

WHILE_SEALING = """
import sys
import time
from pathlib import Path

from aim_playground import _cli_runs
from aim_playground.cli import main

marker = Path(sys.argv.pop(1))
finish = _cli_runs.RunSession.finish


# Wrapped: RunSession.finish, which writes the card, receipt, trials and manifest once every
# sub-run is done. It starts 2 s late and is otherwise unchanged. (It is wrapped rather than its
# caller, so that the pause is inside whatever handling the caller has around the sealing.)
def slow_finish(self, *args, **kwargs):
    marker.write_text("open", encoding="utf-8")
    time.sleep(2)
    return finish(self, *args, **kwargs)


_cli_runs.RunSession.finish = slow_finish
main()
"""


@dataclass
class Stopped:
    """What a run left behind after the SIGTERM."""

    exit_code: int
    status: str
    sealed: bool
    logs_at_signal: int
    logs: int
    output: str


def _status(out: Path) -> str:
    return json.loads((out / "run.json").read_text(encoding="utf-8"))["status"]


def _logs(out: Path) -> int:
    return len(list((out / "raw").rglob("*.eval")))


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


def _sigterm_at_marker(tmp_path: Path, launcher: str, *options: str) -> Stopped:
    """Start `aim run`, send one SIGTERM when the launcher's marker appears, wait for the end."""
    script, marker = tmp_path / "launcher.py", tmp_path / "marker"
    out, output = tmp_path / "run", tmp_path / "output.txt"
    script.write_text(launcher, encoding="utf-8")
    command = [
        sys.executable, str(script), str(marker), "run", "costly_helping", "--model", "aim/mock",
        "-M", "organism=cooperator", "--epochs", "1", "--yes", "--out", str(out), *options,
    ]  # fmt: skip
    with _child(command, output) as proc:
        deadline = time.monotonic() + START_SECONDS
        while not marker.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                text = output.read_text(encoding="utf-8", errors="replace")[-2000:]
                pytest.skip(f"the run never reached the point to signal: {text}")
            time.sleep(0.02)
        time.sleep(0.2)  # well inside the window of 1.5 s or more
        before, logs = _status(out), _logs(out)
        if proc.poll() is not None or before != "running":
            pytest.skip(f"the run was over before the signal (status {before!r})")
        proc.send_signal(signal.SIGTERM)
        try:
            exit_code = proc.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            pytest.fail(f"still running {STOP_SECONDS} s after SIGTERM")
    return Stopped(
        exit_code=exit_code,
        status=_status(out),
        sealed=(out / "manifest.json").is_file(),
        logs_at_signal=logs,
        logs=_logs(out),
        output=output.read_text(encoding="utf-8", errors="replace")[-2000:],
    )


@pytest.mark.slow
def test_sigterm_just_after_a_sub_run_stops_the_whole_run(tmp_path):
    """AUD-GROUP-391 a SIGTERM that arrives just after one sub-run of an audited `aim run` has ended stops the run: no further sub-run is played, the exit code is not 0 and run.json says aborted."""
    run = _sigterm_at_marker(tmp_path, BETWEEN_SUB_RUNS)
    assert (run.exit_code != 0, run.status) == (True, "aborted"), run
    # one more log is allowed: the next sub-run may have opened its log before it was cancelled
    assert run.logs <= run.logs_at_signal + 1, run


@pytest.mark.slow
def test_sigterm_while_sealing_does_not_leave_the_run_running(tmp_path):
    """AUD-GROUP-392 a SIGTERM that arrives while `aim run` seals the run folder after its last sub-run leaves run.json at aborted, or at completed with the manifest written, never at running."""
    run = _sigterm_at_marker(tmp_path, WHILE_SEALING, "--no-audit")
    assert run.status == "aborted" or (run.status == "completed" and run.sealed), run
