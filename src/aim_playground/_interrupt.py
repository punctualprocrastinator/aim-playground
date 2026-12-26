"""Remember a stop signal during `aim run`, so a run Inspect let finish still ends as stopped.

AUD-GROUP-39. Inside an eval, asyncio answers SIGINT by cancelling the eval's main task. A
signal that lands just after a run has written its log can be absorbed there: the eval returns
its log as a success, and the next run would start as if nothing happened. While `aim run`
holds the stop scope (`scope`), every stop signal is recorded here:

- SIGTERM, SIGHUP and SIGQUIT are recorded and re-sent as SIGINT (Ctrl-C's path);
- inside an eval, SendRecorder's ``on_run_start`` wraps asyncio's own SIGINT handler with
  `track_loop_handler`, so the signal is recorded and asyncio still cancels the eval cleanly;
- `before_run` (before each run) and `raise_if_requested` (before the run is reported as a
  success) turn a recorded signal into the KeyboardInterrupt that records the run as aborted;
- `deferred` holds every stop signal while a run folder is sealed: sealing finishes, so
  run.json never stays "running" and complete data is never marked aborted halfway;
- when `aim` is the process's own program (`own_program`), a stop signal that arrives after the
  scope ended, while the process exits, prints one neutral line and ends the process with a
  fixed exit code (`arm_late`), and the process ends as soon as its exit handlers have run
  (`ending`): the interpreter's own teardown, which takes a few hundred milliseconds and in
  which a signal ends the process without a word, is not waited for.

Outside the scope (library use of `run_task`) nothing here changes any signal handling.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import signal
import sys
import threading
from collections.abc import Callable, Generator
from types import FrameType
from typing import Any

__all__ = [
    "arm_late",
    "before_run",
    "ending",
    "own_program",
    "release_worker_threads",
    "deferred",
    "raise_if_requested",
    "requested",
    "scope",
    "signal_name",
    "track_loop_handler",
]

_FORWARDED = ("SIGTERM", "SIGHUP", "SIGQUIT", "SIGBREAK")
"""Signals handled like SIGTERM: recorded, then re-sent as SIGINT (where the platform has them).

SIGBREAK is Windows' Ctrl-Break, which `aim studio` sends to stop a job it started.
"""

_active = False
_requested: int | None = None
_deferring = False


def requested() -> int | None:
    """The first stop signal received in the current scope, or None."""
    return _requested


def signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


def _record(signum: int) -> None:
    global _requested
    if _requested is None:
        _requested = signum


def raise_if_requested(where: str) -> None:
    """Raise KeyboardInterrupt if a stop signal was received in the current scope."""
    if _active and _requested is not None:
        raise KeyboardInterrupt(f"{signal_name(_requested)} received {where}")


def _cancels_a_live_eval(handler: Callable[[int, Any], Any]) -> bool:
    """True if `handler` is asyncio's and its eval is still running (it would cancel it).

    Once the eval's main task is done asyncio's handler raises KeyboardInterrupt, which in the
    loop's shutdown can leave a worker thread behind and hang the process at exit.
    """
    if asyncio._get_running_loop() is None:  # pyright: ignore[reportPrivateUsage]
        return False
    # asyncio.Runner installs functools.partial(self._on_sigint, main_task=task): the task is
    # in the partial's keywords (the bound method has no `_main_task`; AUD-GROUP-393)
    keywords = getattr(handler, "keywords", None)
    task = keywords.get("main_task") if isinstance(keywords, dict) else None
    if task is None:
        owner = getattr(getattr(handler, "func", handler), "__self__", None)
        task = getattr(owner, "_main_task", None)
    done = getattr(task, "done", None)
    return not (callable(done) and done())


def _tracked(handler: Callable[[int, Any], Any]) -> Callable[[int, Any], Any]:
    def tracked(signum: int, frame: Any) -> Any:
        _record(signum)
        if not _deferring and _cancels_a_live_eval(handler):
            return handler(signum, frame)  # asyncio's: cancel the eval cleanly
        # the eval is over (or ending): recorded, and raised at the next safe point
        # (`before_run`, `raise_if_requested`), never in the middle of the loop's shutdown
        return None

    tracked.aim_tracked = True  # type: ignore[attr-defined]
    return tracked


def track_loop_handler() -> None:
    """Wrap the SIGINT handler an eval's event loop installed, so the signal is recorded.

    Called from inside the loop at the start of each run (SendRecorder's ``on_run_start``).
    A no-op outside the scope, off the main thread, or when the handler is already wrapped.
    """
    if not _active or threading.current_thread() is not threading.main_thread():
        return
    current = signal.getsignal(signal.SIGINT)
    if not callable(current) or getattr(current, "aim_tracked", False):
        return
    signal.signal(signal.SIGINT, _tracked(current))


def before_run(name: str) -> None:
    """Before a run starts: stop if a signal was recorded, else let asyncio handle SIGINT again.

    The wrapped handler of the previous run stays installed after its loop ends (asyncio
    restores only its own); the default handler is put back so the next eval's loop installs
    its own Ctrl-C handling.
    """
    if not _active:
        return
    raise_if_requested(f"before run {name!r} started")
    if getattr(signal.getsignal(signal.SIGINT), "aim_tracked", False):
        signal.signal(signal.SIGINT, signal.default_int_handler)


@contextlib.contextmanager
def scope() -> Generator[None, None, None]:
    """While a run is in progress: record every stop signal and stop as Ctrl-C does.

    Without a handler SIGTERM, SIGHUP and SIGQUIT just end the process and run.json keeps
    saying "running". Only in the main thread; a signal the platform lacks is skipped.
    """
    global _active, _requested
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def forward(signum: int, frame: object) -> None:
        _record(signum)
        if _deferring:
            return
        # Re-sent as SIGINT: inside Inspect's event loop, asyncio turns SIGINT into a clean
        # cancellation and then a KeyboardInterrupt (Ctrl-C's path); raising here would tear
        # the loop down mid-task instead. On Windows os.kill(pid, SIGINT) ends the process
        # outright (TerminateProcess), so the signal is raised in-process there.
        if os.name == "nt":
            signal.raise_signal(signal.SIGINT)
        else:
            os.kill(os.getpid(), signal.SIGINT)

    previous: dict[int, Any] = {}
    for name in _FORWARDED:
        number = getattr(signal, name, None)
        if number is not None:
            previous[number] = signal.signal(number, forward)
    # A process started in the background of a script ignores SIGINT; asyncio then installs no
    # Ctrl-C handling, and the forwarded signal would do nothing. Restore the default for the run.
    previous_int = signal.getsignal(signal.SIGINT)
    if previous_int is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    _active, _requested = True, None
    try:
        yield
    finally:
        _active, _requested = False, None
        release_worker_threads()
        for number, handler in previous.items():
            signal.signal(number, handler)
        current = signal.getsignal(signal.SIGINT)
        if previous_int is signal.SIG_IGN or getattr(current, "aim_tracked", False):
            signal.signal(
                signal.SIGINT,
                previous_int if previous_int is signal.SIG_IGN else signal.default_int_handler,
            )
        if _late_message is not None:
            _arm()


# --- a stop signal while the process exits ----------------------------------------------------

_PROGRAM_MODULES = ("__main__", "runpy", "click.core")
"""Modules whose frames may be above `aim`'s entry when `aim` is the process's own program."""

_late_message: str | None = None
_late_code = 1
_late_armed = False
_exit_code: int | None = None
_exit_handlers_started = False


def own_program(frame: FrameType | None) -> bool:
    """Whether the command was called as the process's program, not from other Python code.

    True when every caller of `frame` is the ``__main__`` module (the console script,
    ``python -m``) or click's own call: the process ends when the command does. A test runner
    or an application that calls the command in-process goes on afterwards, so nothing may be
    left armed for it.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    while frame is not None:
        if frame.f_globals.get("__name__") not in _PROGRAM_MODULES:
            return False
        frame = frame.f_back
    return True


def arm_late(message: str, code: int) -> None:
    """Say what a stop signal prints, and the exit code it gives, once a stop scope has ended.

    Call it only when `own_program` is true. Nothing is installed here: the handlers are
    installed when a stop scope (`scope`) ends, so only a command that had one is affected.
    """
    global _late_message, _late_code
    _late_message, _late_code = message, code


def _stop_signals() -> list[int]:
    names = ("SIGINT", *_FORWARDED)
    return [int(getattr(signal, name)) for name in names if hasattr(signal, name)]


def _run_exit_handlers() -> None:
    """Run the registered exit handlers once (logging, coverage, temp files), then flush."""
    global _exit_handlers_started
    if not _exit_handlers_started:
        _exit_handlers_started = True
        run: Callable[[], None] | None = getattr(atexit, "_run_exitfuncs", None)
        if run is not None:
            with contextlib.suppress(BaseException):
                run()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()


def _late(signum: int, frame: object) -> None:
    """A stop signal after the command's work ended: one neutral line, a fixed exit code."""
    for number in _stop_signals():
        signal.signal(number, signal.SIG_IGN)  # a further signal must not cut this short
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    with contextlib.suppress(OSError):
        os.write(2, f"\n{_late_message}\n".encode())
    _run_exit_handlers()
    os._exit(_exit_code or _late_code)


def _arm() -> None:
    global _late_armed
    for number in _stop_signals():
        if signal.getsignal(number) is not signal.SIG_IGN:  # an ignored signal stays ignored
            signal.signal(number, _late)
    _late_armed = True


def _end_process() -> None:
    """Exit handler: run the other exit handlers, then end the process with the command's code."""
    if _exit_handlers_started or _exit_code is None:
        return
    _run_exit_handlers()
    os._exit(_exit_code)


def ending(code: int) -> None:
    """The command is about to exit with `code`: a no-op unless the late handlers are armed.

    When they are, the process ends as soon as the exit handlers have run, without the
    interpreter's teardown: in it Python's signal handlers no longer run, so for some hundred
    milliseconds a stop signal would end the process with no message (or be dropped).
    """
    global _exit_code
    if not _late_armed or _exit_code is not None:
        return
    _exit_code = code
    atexit.register(_end_process)


WORKER_JOIN_SECONDS = 5.0
"""How long `release_worker_threads` waits for each leftover worker thread to end."""


def release_worker_threads(timeout: float = WORKER_JOIN_SECONDS) -> list[str]:
    """Stop the AnyIO worker threads an interrupted eval left behind; names of those still alive.

    AnyIO stops its worker threads from a callback of the eval's root task. When a stop lands
    while the loop shuts down, that callback can be lost, and the idle worker (not a daemon)
    then keeps the process alive at exit until it is killed (AUD-GROUP-39: 9 of 284 signalled
    runs). Each one gets its stop item (``None`` on its queue, as AnyIO's own ``stop``) and is
    joined for at most `timeout` seconds.
    """
    left: list[str] = []
    for thread in threading.enumerate():
        queue = getattr(thread, "queue", None)
        if (
            thread is threading.current_thread() or thread.daemon or not thread.is_alive()
            or type(thread).__module__.split(".")[0] != "anyio"
            or not callable(getattr(queue, "put_nowait", None))
        ):  # fmt: skip
            continue
        with contextlib.suppress(Exception):  # a full queue: it is busy and will look again
            thread.stopping = True  # type: ignore[attr-defined]
            queue.put_nowait(None)  # type: ignore[union-attr]
        thread.join(timeout)
        if thread.is_alive():
            left.append(thread.name)
    return left


@contextlib.contextmanager
def deferred() -> Generator[None, None, None]:
    """Hold every stop signal while a run folder is sealed; it is still recorded.

    The caller checks `requested` afterwards. Outside the scope or off the main thread this
    does nothing.
    """
    global _deferring
    if not _active or threading.current_thread() is not threading.main_thread():
        yield
        return
    saved = signal.getsignal(signal.SIGINT)

    def hold(signum: int, frame: object) -> None:
        _record(signum)

    signal.signal(signal.SIGINT, hold)
    _deferring = True
    try:
        yield
    finally:
        _deferring = False
        signal.signal(signal.SIGINT, saved)
