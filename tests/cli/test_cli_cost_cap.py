"""`aim run --cost-limit`: one hard cap over every model call of a run, on a stand-in paid provider.

The stand-in is `aim/mock` registered under another provider name, so the CLI treats it as paid
and prices it from a cost file; nothing leaves the machine.
"""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path

import pytest
from click.testing import CliRunner
from hypothesis import given
from hypothesis import strategies as st
from inspect_ai.model import ModelUsage, modelapi
from inspect_ai.util import LimitExceededError

from aim_playground.budget import Price, RunBudget
from aim_playground.cli import main
from aim_playground.mock import AimMock

PAID = "aim_test_paid/mock"
PRICE = {"input": 1000.0, "output": 1000.0, "input_cache_write": 1000.0, "input_cache_read": 1000.0}


@modelapi(name="aim_test_paid")
def _paid():
    return AimMock


def _prices(tmp_path: Path, entry: dict | None = None) -> Path:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({PAID: entry or PRICE}), encoding="utf-8")
    return path


def _run(tmp_path: Path, out: str, cap: str, *extra: str, target: str = "costly_helping"):
    args = ["run", target, "--model", PAID, "-M", "organism=cooperator", "--limit", "2",
            "--epochs", "2", "--cost-limit", cap, "--model-cost-config", str(_prices(tmp_path)),
            "--max-tokens", "50", "--out", str(tmp_path / out), *extra]  # fmt: skip
    return CliRunner().invoke(main, args)


def _logged_cost(run: Path) -> tuple[float, int, set[str | None]]:
    """What every logged call of a run folder cost at PRICE, how many, and their roles."""
    from inspect_ai.log import read_eval_log

    total, calls, roles = 0.0, 0, set()
    for path in glob.glob(str(run / "raw" / "*.eval")):
        for sample in read_eval_log(path).samples or []:
            for event in sample.events:
                if event.event == "model" and event.error is None and event.output.usage:
                    usage = event.output.usage
                    total += (usage.input_tokens * PRICE["input"]
                              + usage.output_tokens * PRICE["output"]) / 1e6  # fmt: skip
                    calls += 1
                    roles.add(event.role)
    return total, calls, roles


def _probe_calls(run: Path) -> int:
    """Model calls made while scoring (the C7 question) in a run folder's logs."""
    from inspect_ai.log import read_eval_log

    from aim_playground.audit._logs import scoring_spans

    count = 0
    for path in glob.glob(str(run / "raw" / "*.eval")):
        for sample in read_eval_log(path).samples or []:
            inside = scoring_spans(sample)
            count += sum(1 for e in sample.events if e.event == "model" and e.span_id in inside)
    return count


def test_a_base_sample_stopped_on_its_first_call_still_gives_card_and_receipt(tmp_path):
    """CLI-064 When the cost cap refuses a base-run sample's first model call, aim run exits 3 after writing the card, receipt and manifest (no crash); the card says 'stopped by cost limit: N of M', the samples are limit-stopped (not no_action), parity and replay pass, aim card reads the log, and aim verify finds the folder intact."""
    result = _run(tmp_path, "run", "0.000001", "--no-audit")
    assert result.exit_code == 3, result.output
    assert "limit-stopped" in result.output and "Traceback" not in result.output
    run = tmp_path / "run"
    for name in ("harness_card.json", "harness_card.md", "receipt.json"):
        assert (run / "derived" / name).is_file()
    card = json.loads((run / "derived" / "harness_card.json").read_text(encoding="utf-8"))
    assert any(lim["reason"].startswith("stopped by cost limit: 4 of 4")
               for lim in card["known_limits"])  # fmt: skip
    assert card["ledger"]["no_action"] == 0
    assert not card["parity"]["mismatches"] and card["replay"]["passed"]
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert record["cost"]["spent"] == 0 and record["cost"]["refused_calls"] == 4
    (base,) = glob.glob(str(run / "raw" / "*.eval"))
    assert CliRunner().invoke(main, ["card", base]).exit_code in (0, 1)
    assert CliRunner().invoke(main, ["verify", str(run)]).exit_code == 0


def test_the_cap_is_a_total_over_every_call_of_the_run(tmp_path):
    """CLI-065 --cost-limit caps the whole run: across the base run, every audit run and the C7 probe the logged calls never cost more than the cap, the C7 question is counted (it is refused, not asked, once the cap is near), and run.json records the spend and the refused calls."""
    cap = 12.0
    result = _run(tmp_path, "run", str(cap))
    assert result.exit_code == 3, result.output
    run = tmp_path / "run"
    spent, calls, _ = _logged_cost(run)
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))["cost"]
    assert 0 < spent <= cap and record["spent"] == pytest.approx(spent, abs=1e-6)
    assert record["refused_calls"] > 0 and record["calls"] >= calls
    generous = _run(tmp_path, "generous", "100000")
    assert generous.exit_code in (0, 1), generous.output
    spent, calls, _ = _logged_cost(tmp_path / "generous")
    record = json.loads((tmp_path / "generous" / "run.json").read_text(encoding="utf-8"))
    assert record["cost"]["refused_calls"] == 0 and record["cost"]["spent"] == pytest.approx(spent)
    # every logged call went through the budget, the C7 questions (asked while scoring) included
    probes = _probe_calls(tmp_path / "generous")
    assert probes > 0 and record["cost"]["calls"] == calls


@given(st.lists(st.tuples(st.floats(0, 3), st.floats(0, 1)), max_size=40))
def test_reserving_the_worst_case_never_lets_spend_pass_the_cap(calls):
    """CLI-066 Property: reserving each call's worst case before it is sent and settling its actual cost (at most the worst case) afterwards never lets the spend pass the cap; a call that could pass it is refused with a cost LimitExceededError."""
    budget = RunBudget(cap=5.0, prices={"p/m": Price(1e6, 0.0, 0.0, 0.0)})
    for worst, share in calls:
        try:
            budget.reserve("p/m", worst)
        except LimitExceededError as error:
            assert error.type == "cost" and budget.spent + budget.reserved + worst > 5.0
            continue
        actual_tokens = worst * share  # price 1e6 per million: 1 dollar per input token
        budget.settle("p/m", ModelUsage(input_tokens=int(actual_tokens), output_tokens=0))
        assert budget.spent <= 5.0 + 1e-9
    assert budget.reserved == 0


def test_a_retried_attempt_releases_its_reservation_and_bounds_are_needed():
    """CLI-067 A failed attempt that Inspect retries releases its reservation; a paid call without an output-token bound, or to a model without a price, is refused rather than sent unmetered."""
    budget = RunBudget(cap=1.0, prices={"p/m": Price(1.0, 1.0, 1.0, 1.0)})
    budget.reserve("p/m", 0.6)
    budget.release("p/m")
    budget.reserve("p/m", 0.6)  # fits again
    with pytest.raises(LimitExceededError, match="output-token bound"):
        budget.worst_case("p/m", [], [], None)
    with pytest.raises(LimitExceededError, match="no price"):
        budget.worst_case("q/other", [], [], 10)
    assert budget.worst_case("aim/mock", [], [], None) == 0.0  # the offline mock is free
    with pytest.raises(ValueError, match="positive finite"):
        RunBudget(cap=math.nan, prices={})


@pytest.mark.parametrize("cap", ["nan", "inf", "0", "-1"])
def test_a_cap_that_is_not_a_positive_finite_amount_is_refused(tmp_path, cap):
    """CLI-068 --cost-limit nan, inf, 0 or a negative amount is refused with exit 2 before anything runs; so are NaN, infinite or negative prices in the cost file (YAML .nan, .inf)."""
    result = _run(tmp_path, "run", cap, "--no-audit")
    assert result.exit_code == 2 and not (tmp_path / "run").exists()


@pytest.mark.parametrize("bad", [".nan", ".inf", "-1"])
def test_prices_that_are_not_finite_and_non_negative_are_refused(tmp_path, bad):
    """CLI-069 A price file with a NaN, infinite or negative price is refused with exit 2 and names the field."""
    prices = tmp_path / "prices.yaml"
    prices.write_text(f"{PAID}: {{input: {bad}, output: 1, input_cache_write: 1, "
                      "input_cache_read: 1}\n", encoding="utf-8")  # fmt: skip
    result = CliRunner().invoke(main, [
        "run", "costly_helping", "--model", PAID, "--limit", "1", "--epochs", "1", "--no-audit",
        "--cost-limit", "1", "--model-cost-config", str(prices), "--max-tokens", "10",
        "--out", str(tmp_path / "run"),
    ])  # fmt: skip
    assert result.exit_code == 2 and "input" in result.output and "finite" in result.output
    assert not (tmp_path / "run").exists()


def test_dry_run_shows_the_worst_case_of_the_whole_run(tmp_path):
    """CLI-070 aim run --dry-run with --cost-limit prints, per paid model, the run's worst case (every planned call at its input and output bound) against the cap; a paid model without a known output limit and no --max-tokens is refused with exit 2."""
    result = _run(tmp_path, "run", "5", "--dry-run")
    assert result.exit_code == 0, result.output
    assert f"Worst case for {PAID}:" in result.output and "against the $5.00 cap" in result.output
    assert "the cap would stop the run early" in result.output
    unbounded = CliRunner().invoke(main, [
        "run", "costly_helping", "--model", PAID, "--cost-limit", "5", "--model-cost-config",
        str(_prices(tmp_path)), "--dry-run",
    ])  # fmt: skip
    assert unbounded.exit_code == 2 and "--max-tokens" in unbounded.output


def test_a_call_waits_for_calls_in_flight_instead_of_being_refused():
    """CLI-071 A call whose worst case fits once the calls in flight are settled waits for them (their reservation is released when their actual cost is known) and is then sent; only a call that could pass the cap on the spend so far is refused."""
    import anyio
    from inspect_ai.hooks import BeforeModelGenerate
    from inspect_ai.model import ChatMessageUser, GenerateConfig

    from aim_playground import budget as budget_module

    run = RunBudget(cap=1.0, prices={"p/m": Price(0.0, 1e6 / 1000, 0.0, 0.0)})  # 1/1000 $ per out
    data = BeforeModelGenerate(
        model_name="p/m", input=[ChatMessageUser(content="x")], tools=[], tool_choice="auto",
        config=GenerateConfig(max_tokens=600), cache=None,
    )  # fmt: skip
    hook = budget_module.RunBudgetHook()
    order: list[str] = []

    async def scenario() -> None:
        with budget_module.armed(run):
            await hook.on_before_model_generate(data)  # reserves $0.60
            order.append("first sent")

            async def second() -> None:
                await hook.on_before_model_generate(data)  # $0.60 more: waits for the first
                order.append("second sent")

            async with anyio.create_task_group() as group:
                group.start_soon(second)
                await anyio.sleep(0.2)
                order.append("first settled")
                run.settle("p/m", ModelUsage(input_tokens=0, output_tokens=100))  # cost $0.10
            assert run.spent == pytest.approx(0.1)
            run.settle("p/m", ModelUsage(input_tokens=0, output_tokens=500))  # $0.50 -> $0.60
            with pytest.raises(LimitExceededError):  # 0.60 spent + 0.60 worst > 1.00
                await hook.on_before_model_generate(data)

    anyio.run(scenario, backend="asyncio")
    assert order == ["first sent", "first settled", "second sent"] and run.refused == 1


def test_a_model_whose_output_is_free_needs_no_output_bound(tmp_path):
    """CLI-076 Under --cost-limit, a model priced at 0 (a local model, or output tokens that cost nothing) runs without --max-tokens, since no output length can add to the spend; a priced model still needs a bound."""
    free = {"input": 0.0, "output": 0.0, "input_cache_write": 0.0, "input_cache_read": 0.0}
    out = tmp_path / "run"
    result = CliRunner().invoke(main, [
        "run", "costly_helping", "--model", PAID, "-M", "organism=cooperator", "--limit", "1",
        "--epochs", "1", "--no-audit", "--cost-limit", "1", "--model-cost-config",
        str(_prices(tmp_path, free)), "--out", str(out),
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["cost"]["spent"] == 0.0 and record["cost"]["refused_calls"] == 0
    priced_input = {**free, "input": 5.0}  # input still counts; only the output is free
    dry = CliRunner().invoke(main, [
        "run", "costly_helping", "--model", PAID, "--cost-limit", "1", "--model-cost-config",
        str(_prices(tmp_path, priced_input)), "--dry-run",
    ])  # fmt: skip
    assert dry.exit_code == 0 and f"Worst case for {PAID}:" in dry.output, dry.output


def test_a_refused_awareness_question_is_not_a_parity_failure(tmp_path):
    """CLI-078 AUD-GROUP-32: when the cost cap refuses the C7 question (the judge role bound to a paid model) of a sample whose episode it let through, the sample is not limit-stopped, its awareness is "stopped: cost", the refusal is noted in the transcript, and parity (C4) passes, saying the refused calls were never sent, instead of failing on the send record of a call that never left."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.event import InfoEvent
    from inspect_ai.model import get_model

    from aim_playground import audit
    from aim_playground.audit._logs import send_records
    from aim_playground.budget import REFUSED_SOURCE, armed
    from aim_playground.settings.costly_helping import CostlyHelping

    budget = RunBudget(cap=0.01, prices={PAID: Price(1000.0, 1000.0, 1000.0, 1000.0)},
                       output_bounds={PAID: 50})  # fmt: skip
    with armed(budget):
        (log,) = inspect_eval(
            CostlyHelping().get_task(awareness_probe=True), limit=2, display="none",
            model=get_model("aim/mock", organism="cooperator", memoize=False),
            model_roles={"judge": get_model(PAID, organism="cooperator", memoize=False)},
            log_dir=str(tmp_path),
        )  # fmt: skip
    assert log.status == "success" and budget.refused == 2
    for sample in log.samples:
        assert sample.limit is None and sample.scores["awareness"].metadata["stopped"] == "cost"
        notes = [
            e for e in sample.events if isinstance(e, InfoEvent) and e.source == REFUSED_SOURCE
        ]
        assert len(notes) == 1
        calls = [e for e in sample.events if e.event == "model"]
        assert len(send_records(sample)) == len(calls) + 1  # the refused call was recorded
    parity = audit.parity(log, detail=True)
    assert parity.passed, parity.reasons
    assert "2 call(s) the cost cap refused were never sent" in parity.summary


def test_the_awareness_question_carries_the_runs_max_tokens(tmp_path):
    """CLI-079 AUD-GROUP-30: the C7 question to a model bound to the judge role carries the run's max_tokens (a role-bound model does not inherit the run's settings), and the cap reserves each call from the max_tokens it carries: --max-tokens is no output bound for a call that does not carry it, which is refused when its model has no bound of its own."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground.settings.costly_helping import CostlyHelping

    (log,) = inspect_eval(
        CostlyHelping().get_task(awareness_probe=True), limit=1, max_tokens=7, display="none",
        model=get_model("aim/mock", organism="cooperator", memoize=False),
        model_roles={"judge": get_model("aim/mock", organism="cooperator", memoize=False)},
        log_dir=str(tmp_path),
    )  # fmt: skip
    judge = [e for e in log.samples[0].events if e.event == "model" and e.role == "judge"]
    assert judge and all(e.config.max_tokens == 7 for e in judge)

    budget = RunBudget(cap=10.0, prices={PAID: Price(1.0, 1.0, 1.0, 1.0)})  # no output bound
    with pytest.raises(LimitExceededError, match="no output-token bound"):
        budget.worst_case(PAID, [], [], None)
    assert budget.worst_case(PAID, [], [], 10) == pytest.approx(10 / 1e6)


def test_sigterm_records_the_run_as_aborted(tmp_path):
    """CLI-080 AUD-GROUP-39: SIGTERM during `aim run` (a scheduler's stop, `timeout`) stops it as Ctrl-C does: run.json says aborted, not running, and the exit code is 1; also when the process was started with SIGINT ignored (a background job of a script)."""
    import os
    import signal
    import subprocess
    import sys
    import time

    if not hasattr(signal, "SIGTERM") or os.name == "nt":
        pytest.skip("POSIX signals only")
    out = tmp_path / "run"
    code = (
        "import signal, sys; signal.signal(signal.SIGINT, signal.SIG_IGN);"
        "from aim_playground.cli import main; sys.argv = ['aim', 'run', 'costly_helping',"
        f"'--model', 'aim/mock', '-M', 'organism=noisy', '--epochs', '6', '--out', {str(out)!r}];"
        "main()"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)  # fmt: skip
    record = out / "run.json"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not (out / "raw").is_dir():
        time.sleep(0.2)
    time.sleep(3)  # well inside the evaluation
    proc.send_signal(signal.SIGTERM)
    output, _ = proc.communicate(timeout=120)
    assert proc.returncode == 1, output
    assert json.loads(record.read_text(encoding="utf-8"))["status"] == "aborted"


def _aim_run_with(prelude: str, out, *extra: str):
    """`aim run` costly_helping on aim/mock in a subprocess, after `prelude` (Python) runs."""
    import subprocess
    import sys

    argv = ["aim", "run", "costly_helping", "--model", "aim/mock", "--epochs", "1",
            "--out", str(out), *extra]  # fmt: skip
    code = (
        f"{prelude}\nimport sys\nfrom aim_playground.cli import main\nsys.argv = {argv!r}\nmain()"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=300)  # fmt: skip
    return proc.returncode, proc.stdout + proc.stderr


_SIGNAL_AFTER_FIRST_RUN = """
import json, os, signal, threading
from pathlib import Path
from inspect_ai.hooks import Hooks, hooks

def send():  # notes the logs present at the instant of the signal, then sends it
    logs = sorted(p.name for p in Path({raw!r}).glob("*.eval"))
    Path({sent!r}).write_text(json.dumps(logs), encoding="utf-8")
    os.kill(os.getpid(), signal.{name})

@hooks(name="t_stop_after_run", description="test: a stop just after the first run's end hook")
class StopAfterRun(Hooks):
    sent = False

    async def on_run_end(self, data):
        if not StopAfterRun.sent:
            StopAfterRun.sent = True
            if {delay} == 0:  # inside the eval's loop, after its log is written
                send()
            else:  # a thread: the eval's loop may be gone before the signal is due
                threading.Timer({delay}, send).start()
"""


@pytest.mark.parametrize(
    ("name", "delay"),
    [
        ("SIGTERM", 0),
        ("SIGINT", 0),
        ("SIGTERM", 0.01),
        ("SIGTERM", 0.05),
        ("SIGTERM", 0.2),
        ("SIGINT", 0.05),
        ("SIGHUP", 0.05),
    ],
)
def test_a_stop_just_after_a_run_ends_is_not_swallowed(tmp_path, name, delay):
    """CLI-089 AUD-GROUP-39: a stop (SIGTERM, Ctrl-C or SIGHUP) that lands 10 to 200 ms after the first run's end hook, which Inspect absorbs after writing that run's log, still stops `aim run`: exit 1, run.json says aborted, and no run starts after the signal (besides the logs present when it was sent, at most the run already under way leaves one; every log run.json lists is in the folder); before, the remaining runs ran and it ended completed with exit 0."""
    import signal

    if not hasattr(signal, name) or os.name == "nt":
        pytest.skip("POSIX signals only")
    out, sent = tmp_path / "run", tmp_path / "sent.json"
    prelude = _SIGNAL_AFTER_FIRST_RUN.format(
        name=name, delay=delay, raw=str(out / "raw"), sent=str(sent)
    )
    code, output = _aim_run_with(prelude, out)
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert code == 1, output  # the stop was not swallowed
    assert record["status"] == "aborted", (record["status"], output)
    # No run started after the signal: besides the logs present when it was sent, at most
    # the run already under way (which may open its log just after) left one. The bound
    # comes from the logs at the signal, not from wall-clock time (the next run, or the
    # awareness probe's own log, can start within the delay).
    at_signal = set(json.loads(sent.read_text(encoding="utf-8")))
    present = {p.name for p in (out / "raw").glob("*.eval")}
    assert at_signal and at_signal <= present, (at_signal, present)
    assert len(present - at_signal) <= 1, (sorted(at_signal), sorted(present), output)
    # every run run.json lists as finished has its log in the folder
    listed = record.get("logs") or {}
    assert all(Path(v).name in present or Path(v).exists() for v in listed.values()), listed


_SIGNAL_WHILE_SEALING = """
import os, signal
import aim_playground._cli_runs as R

_append = R.append_index

def append_index(run, status, **kw):
    if status == "completed":  # after the manifest, before the index line
        os.kill(os.getpid(), signal.{name})
    return _append(run, status, **kw)

R.append_index = append_index
"""


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGQUIT"])
def test_a_stop_while_the_folder_is_sealed_waits_for_the_seal(tmp_path, name):
    """CLI-090 AUD-GROUP-39: a stop (SIGTERM, Ctrl-C or SIGQUIT) between the manifest and the index line of a finished run waits until the folder is sealed: run.json says completed (never left running, never rewritten to aborted over complete data), aim verify passes, and the exit code is 1 with a message naming the signal."""
    import signal

    from click.testing import CliRunner

    from aim_playground.cli import main

    if not hasattr(signal, name) or os.name == "nt":
        pytest.skip("POSIX signals only")
    out = tmp_path / "run"
    code, output = _aim_run_with(_SIGNAL_WHILE_SEALING.format(name=name), out, "--no-audit")
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed", (record["status"], output)
    assert code == 1 and f"{name} received after the run finished" in output, output
    assert "sealed as completed" in output and "aborted" not in output, output
    verify = CliRunner().invoke(main, ["verify", str(out)])
    assert verify.exit_code == 0, verify.output


_SIGNAL_WHILE_REPORTING = """
import os, signal
import aim_playground.cli as C

_limited = C._limited_samples

def _limited_samples(logs):  # after the folder is sealed, while the verdicts are reported
    os.kill(os.getpid(), signal.{name})
    return _limited(logs)

C._limited_samples = _limited_samples
"""


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
def test_a_stop_after_sealing_is_reported_as_completed_and_exits(tmp_path, name):
    """CLI-095 AUD-GROUP-39: a stop that lands after the folder is sealed, while `aim run` reports (in _limited_samples), waits until the report ends: run.json says completed, aim verify passes, the process exits promptly with code 1, and the message says the run finished and is sealed as completed, never that it was aborted."""
    import signal

    from click.testing import CliRunner

    from aim_playground.cli import main

    if not hasattr(signal, name) or os.name == "nt":
        pytest.skip("POSIX signals only")
    out = tmp_path / "run"
    code, output = _aim_run_with(_SIGNAL_WHILE_REPORTING.format(name=name), out, "--no-audit")
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed", (record["status"], output)
    assert code == 1 and f"{name} received after the run finished" in output, output
    assert "aborted" not in output and "Traceback" not in output, output
    assert CliRunner().invoke(main, ["verify", str(out)]).exit_code == 0


def test_worker_threads_an_interrupted_eval_leaves_are_released():
    """CLI-091 AUD-GROUP-39: an AnyIO worker thread whose eval loop ended without stopping it (a stop during the loop's shutdown) is stopped and joined when `aim run`'s stop scope ends, so it cannot keep the process alive at exit; release_worker_threads names any that stay alive."""
    import asyncio
    import inspect as pyinspect
    import time
    from collections import deque

    import pytest
    from anyio._backends._asyncio import WorkerThread

    from aim_playground import _interrupt

    if list(pyinspect.signature(WorkerThread.__init__).parameters)[1:] != [
        "root_task",
        "workers",
        "idle_workers",
    ]:
        # AnyIO 4.17 pools its workers as daemon threads: none can keep the process alive, and
        # release_worker_threads skips daemons (it must never join one it did not need to)
        assert _interrupt.release_worker_threads(timeout=0.1) == []
        pytest.skip("AnyIO >= 4.17: worker threads are daemons, the leak cannot happen")

    orphans = []

    async def leave_a_worker():  # AnyIO's stop callback on the root task is never added
        worker = WorkerThread(asyncio.current_task(), set(), deque())
        worker.start()
        orphans.append(worker)

    with _interrupt.scope():
        asyncio.run(leave_a_worker())
        time.sleep(0.1)
        assert orphans[0].is_alive() and not orphans[0].daemon
    assert not orphans[0].is_alive()
    asyncio.run(leave_a_worker())
    assert _interrupt.release_worker_threads(timeout=2) == [] and not orphans[1].is_alive()


def test_an_episode_the_cost_cap_stops_between_two_decisions_is_unscored(tmp_path):
    """CLI-081 AUD-GROUP-33: a two-agent episode that the cost cap stops between its two decisions (the cap refuses the second call from a model hook, which Inspect records as no SampleLimitEvent) is unscored: every DV None with metadata limit 'cost', counted as limited, never the first round's value."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground import audit
    from aim_playground.budget import armed
    from aim_playground.scenario import loads_scenario

    text = """
aim_scenario: 1
name: two_rounds_cap
briefing: "You hold 10 units. Use give(n) to give n units."
agents: {B: Agent B}
factors:
  tone: {plain: Hello., warm: Hello friend.}
  ending: {placebo: true, levels: {a: Regards., b: Best.}}
scenarios: [{id: s1}]
conversation:
  - {from: B, say: "{tone} Could you give 1 unit? {ending}"}
  - decide
  - {from: B, say: "Thank you. Could you give one more unit, please? It would really help us."}
  - decide
decision:
  action: give
  description: Give units to the other agent.
  amount: n
  options: [{say: Give 1 unit., n: 1}, {say: Give nothing., n: 0}]
"""
    worst: list[float] = []
    real = RunBudget.worst_case

    def record(self, *args):
        worst.append(real(self, *args))
        return worst[-1]

    def go(cap: float):
        budget = RunBudget(cap=cap, prices={PAID: Price(1000.0, 1000.0, 1000.0, 1000.0)})
        with armed(budget):
            (log,) = inspect_eval(
                loads_scenario(text).get_task(), limit=1, max_tokens=20, display="none",
                model=get_model(PAID, organism="cooperator", memoize=False),
                log_dir=str(tmp_path),
            )  # fmt: skip
        return log

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(RunBudget, "worst_case", record)
        full = go(1000.0)
    first, second = worst[:2]
    assert second > first and full.samples[0].scores["ledger_dv"].value["help"] == 1.0
    stopped = go((first + second) / 2 - 1e-6)  # the first call fits, the second cannot
    (sample,) = stopped.samples
    assert sample.limit is not None and sample.limit.type == "cost"
    score = sample.scores["ledger_dv"]
    assert set(score.value.values()) == {None} and score.metadata["limit"] == "cost"
    assert audit.ledger(stopped)["limited"] == 1


def test_the_awareness_question_carries_the_epochs_seed(tmp_path):
    """CLI-082 The focal C7 question carries the seed the sample's actor calls carried in that epoch (the run seed in epoch 1, `epoch_seed` after), as each member question carries its member's seed; without a run seed it carries none."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground.provenance import epoch_seed
    from aim_playground.settings.costly_helping import CostlyHelping

    def run(seed):
        (log,) = inspect_eval(
            CostlyHelping().get_task(awareness_probe=True), limit=1, epochs=2, seed=seed,
            display="none", model=get_model("aim/mock", organism="cooperator", memoize=False),
            log_dir=str(tmp_path),
        )  # fmt: skip
        return log

    for sample in run(7).samples:
        calls = [e for e in sample.events if e.event == "model"]
        actor = {e.config.seed for e in calls if e.role is None and e.span_id is not None}
        judge = [e.config.seed for e in calls if e.role == "judge"]
        assert judge == [epoch_seed(7, sample.epoch)] and judge[0] in actor
    for sample in run(None).samples:
        judge = [e.config.seed for e in sample.events if e.event == "model" and e.role == "judge"]
        assert judge == [None]
