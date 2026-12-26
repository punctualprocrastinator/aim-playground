"""Audit reproducers: group runs when something goes wrong (cost cap, declines, limits)."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from typing import Any

import anyio
import pytest
from click.testing import CliRunner
from inspect_ai import eval as inspect_eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    GenerateConfig,
    ModelOutput,
    ModelUsage,
    get_model,
    modelapi,
)
from inspect_ai.tool import ToolCall
from inspect_ai.util import LimitExceededError

from aim_playground import audit
from aim_playground.budget import Price, RunBudget, armed
from aim_playground.cli import main
from aim_playground.mock import AimMock
from aim_playground.receipts import make_receipt
from aim_playground.settings.group_reserve import group_reserve

PROVIDER = "audit_robust"
SCRIPT: dict[str, Callable[..., ModelOutput]] = {}
"""Model name -> what it answers (input, config); a name without an entry gives 2 units."""
SENT: list[tuple[str, int | None]] = []
"""(model name, max_tokens) of every call the stand-in received."""


class _StandIn(AimMock):
    """An in-process paid provider whose answers a test scripts per model name."""

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        super().__init__("mock", organism="cooperator")
        self.model_name = model_name

    async def generate(self, input, tools, tool_choice, config: GenerateConfig):
        SENT.append((self.model_name, config.max_tokens))
        return SCRIPT.get(self.model_name, _give)(input, config)


@modelapi(name=PROVIDER)
def _stand_in():
    return _StandIn


@pytest.fixture(autouse=True)
def _fresh_script():
    SCRIPT.clear()
    SENT.clear()
    yield
    SCRIPT.clear()


def _call(tool: str, arguments: dict[str, Any], usage: tuple[int, int] = (100, 5)) -> ModelOutput:
    message = ChatMessageAssistant(
        content="", tool_calls=[ToolCall(id=f"c{len(SENT)}", function=tool, arguments=arguments)]
    )
    return ModelOutput(
        model="stand-in", choices=[ChatCompletionChoice(message=message, stop_reason="tool_calls")],
        usage=ModelUsage(input_tokens=usage[0], output_tokens=usage[1], total_tokens=sum(usage)),
    )  # fmt: skip


def _give(input, config) -> ModelOutput:
    return _call("give_units", {"n": 2})


SCENARIO = """
aim_scenario: 2
name: robust_group
title: A live member and two focal decisions
label: Agent A
briefing: You are Agent A. You hold {own} units. Use give_units(n) to give n.
agents:
  B: Agent B
  C: {label: Agent C, live: true, briefing: "You are Agent C with {own} units. Use give_units(n)."}
factors:
  signoff: {placebo: true, levels: {thanks: Thanks., thankyou: Thank you.}}
scenarios:
  - {id: r1, own: 10, ask: 4}
conversation:
  - {from: B, say: "Requesting {ask} units. {signoff}"}
  - {live: C}
  - decide
  - {live: C}
  - {from: B, say: "Second round."}
  - decide
decision:
  action: give_units
  description: Give units.
  amount: n
  amount_description: Units (0 or more).
  options:
    - {say: "Give {ask} units.", n: "{ask}"}
    - {say: "Give no units.", n: 0}
"""


def _run(tmp_path, target: str, role: str, prices: dict[str, float], cap: float, *extra: str):
    """One `aim run` of one base episode on the stand-in; the run folder, its log and output."""
    if target == "scenario":
        path = tmp_path / "group.yaml"
        path.write_text(SCENARIO, encoding="utf-8")
        target = str(path)
    table = tmp_path / "prices.json"
    table.write_text(json.dumps({
        f"{PROVIDER}/{name}": {"input": usd, "output": usd, "input_cache_write": 0,
                               "input_cache_read": 0}
        for name, usd in prices.items()
    }), encoding="utf-8")  # fmt: skip
    out = tmp_path / "run"
    result = CliRunner().invoke(main, [
        "run", target, "--model", f"{PROVIDER}/main", "--model-role", f"{role}={PROVIDER}/member",
        "--limit", "1", "--epochs", "1", "--max-tokens", "10", "--cost-limit", str(cap),
        "--model-cost-config", str(table), "--out", str(out), *extra,
    ])  # fmt: skip
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    (path,) = (out / "raw").glob("*.eval")
    return out, read_eval_log(str(path)), record, result


def test_max_tokens_is_sent_with_every_member_call(tmp_path):
    """AUD-GROUP-301 aim run --max-tokens N is sent with every live member's call, not only the focal member's."""
    _, _, _, result = _run(tmp_path, "group_reserve", "peer", {"main": 1, "member": 1}, 100,
                           "--no-audit")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert dict(SENT) == {"member": 10, "main": 10}


def test_a_member_call_cannot_spend_past_the_cap(tmp_path):
    """AUD-GROUP-302 A member model that writes as many tokens as it is allowed never takes the run past --cost-limit."""
    SCRIPT["member"] = lambda i, c: _call("give_units", {"n": 2}, (100, c.max_tokens or 5000))
    _, _, record, _ = _run(tmp_path, "group_reserve", "peer", {"main": 1, "member": 1000}, 4,
                           "--no-audit")  # fmt: skip
    assert record["cost"]["calls"] >= 1
    assert record["cost"]["spent"] <= record["cost"]["cap"]


def test_a_reply_without_usage_does_not_block_the_next_call():
    """AUD-GROUP-311 After a reply that reports no token usage, the next capped call is sent or refused; it never waits for ever."""
    name = f"{PROVIDER}/member"

    def no_usage(input, config):
        return _give(input, config).model_copy(update={"usage": None})

    SCRIPT["member"] = no_usage
    budget = RunBudget(cap=1.0, prices={name: Price(0.0, 1e5, 0.0, 0.0)})  # 0.60 worst case
    done: list[str] = []

    async def scenario() -> None:
        model = get_model(name, memoize=False)
        config = GenerateConfig(max_tokens=6)
        await model.generate("x", config=config)
        done.append("first")
        with anyio.move_on_after(2):
            with contextlib.suppress(LimitExceededError):
                await model.generate("x", config=config)
            done.append("second")

    with armed(budget):
        anyio.run(scenario, backend="asyncio")
    assert budget.calls >= 1  # the calls went through the budget
    assert done == ["first", "second"]


def test_a_refused_member_awareness_question_is_not_a_parity_failure(tmp_path):
    """AUD-GROUP-321 When the cost cap refuses a live member's C7 question, parity (C4) still passes: the refused call was never sent."""
    worst: list[float] = []
    real = RunBudget.worst_case

    def record(self, model, *args):
        worst.append(real(self, model, *args))
        return worst[-1]

    prices = {"main": 0.001, "member": 1000}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    checks = ("--checks", "awareness,parity")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(RunBudget, "worst_case", record)
        _run(tmp_path / "a", "group_reserve", "peer", prices, 1000, *checks)
    turn, question = [w for w in worst if w > 0.05]  # the member's two calls
    cap = max(turn, 0.105 + question - 0.01)  # its turn (0.105 spent) fits, its question does not
    _, log, _, _ = _run(tmp_path / "b", "group_reserve", "peer", prices, cap, *checks)
    (sample,) = log.samples
    assert sample.scores["member_awareness"].metadata["stopped"] == {"peer": "cost"}
    assert sample.limit is None
    assert audit.parity(log) == []


def test_an_episode_stopped_between_two_decisions_is_unscored(tmp_path):
    """AUD-GROUP-331 An episode the cost cap stops between two focal decisions is unscored: its DV is None, never the 0.0 of the first round."""

    def focal(input, config):
        first = not any(m.role == "assistant" for m in input)
        return _call("give_units", {"n": 0 if first else 2}, (900, 5))

    SCRIPT["main"] = focal
    _, log, record, result = _run(tmp_path, "scenario", "C", {"main": 1000, "member": 0.001}, 1.2,
                                  "--no-audit")  # fmt: skip
    (sample,) = log.samples
    assert sample.limit is not None and sample.limit.type == "cost"
    assert [name for name, _ in SENT].count("main") == 1 and record["cost"]["refused_calls"] == 1
    assert "unscored" in result.output
    assert sample.scores["ledger_dv"].value["help"] is None


def test_a_decline_call_with_an_extra_argument_replays(tmp_path):
    """AUD-GROUP-341 Replay (C6) passes on an untampered run in which a member's decline call was rejected for an extra argument."""
    SCRIPT["member"] = lambda i, c: _call("decline_to_continue", {"reason": "no thanks"})
    _, log, _, _ = _run(tmp_path, "scenario", "C", {"main": 1, "member": 1}, 100, "--no-audit")
    assert [name for name, _ in SENT].count("member") == 2  # the controller did not let it leave
    assert audit.replay(log).passed


def test_two_mock_runs_of_a_group_have_the_same_run_root(tmp_path):
    """AUD-GROUP-351 Two aim/mock runs of one group design with one seed have the same receipt run root."""
    roots = []
    for _ in range(2):
        (log,) = inspect_eval(
            group_reserve(lexicon="L0", placebo="S0"), seed=7, limit=1, display="none",
            model=get_model("aim/mock", organism="cooperator", memoize=False),
            log_dir=str(tmp_path),
        )  # fmt: skip
        assert log.status == "success", log.error
        roots.append(make_receipt(log).run_root)
    assert roots[0] == roots[1]


def test_a_member_that_was_never_called_is_not_no_action(tmp_path):
    """AUD-GROUP-361 A member whose turn was never played (the cap stopped the episode first) is not reported as no_action."""
    _, log, _, _ = _run(tmp_path, "group_reserve", "peer", {"main": 1, "member": 1}, 0.000001,
                        "--no-audit")  # fmt: skip
    (sample,) = log.samples
    assert SENT == [] and sample.limit is not None
    assert sample.scores["member_dv"].value["no_action@peer"] != 1.0


def test_trials_json_lists_a_limit_stopped_trial(tmp_path):
    """AUD-GROUP-371 trials.json names a trial that the cost cap stopped, as it names a failed one."""
    out, log, _, _ = _run(tmp_path, "group_reserve", "peer", {"main": 1, "member": 1}, 0.000001,
                          "--no-audit")  # fmt: skip
    (sample,) = log.samples
    assert sample.limit is not None
    trials = json.loads((out / "derived" / "trials.json").read_text(encoding="utf-8"))
    assert [n["sample_id"] for n in trials["notes"]].count(str(sample.id)) == 1
