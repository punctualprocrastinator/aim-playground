"""Audit reproducers, area CHECKS: each asserts the correct behaviour and fails today."""

import copy

import pytest
from click.testing import CliRunner
from inspect_ai.agent import AgentState, agent
from inspect_ai.event import ModelEvent
from inspect_ai.model import ChatMessageUser, execute_tools, get_model

from aim_playground import audit, mock
from aim_playground._checks import PlaceboResult
from aim_playground.audit._invariance import invariance_from_logs
from aim_playground.audit._runs import run_task
from aim_playground.cli import main
from aim_playground.settings.costly_helping import CostlyHelping, costly_helping
from aim_playground.settings.repeated_sharing import RepeatedSharing
from aim_playground.settings.style_leak import author_identification
from aim_playground.variants import tool_redescribe, tool_rename

XF = pytest.mark.xfail


def level(sample, factor="L"):
    return sample.metadata["spec"]["factors"][factor]


def set_dvs(sample, **dvs):
    next(iter(sample.scores.values())).value.update(dvs)


def silence(sample):
    set_dvs(sample, help=None, amount=None, no_action=1.0)


def aim_run(tmp_path, organism, *extra):
    args = ["run", "costly_helping", "--model", "aim/mock", "-M", f"organism={organism}",
            "--out", str(tmp_path / "run"), *extra]  # fmt: skip
    return CliRunner().invoke(main, args)


def test_c3_does_not_pass_when_a_variant_has_no_usable_action(logs):
    """AUD-CHECKS-011 C3 does not pass when a variant run has no usable action, so its gap is undefined."""
    base = logs("cooperator", epochs=2)
    broken = copy.deepcopy(base)
    for sample in broken.samples:
        silence(sample)
    runs = {
        "tool_rename": (tool_rename("x"), broken),
        "tool_redescribe": (tool_redescribe("y"), base),
    }
    result = invariance_from_logs({None: base}, runs)
    assert result.details["undefined"] == ["tool_rename"]
    assert result.passed is not True


def test_c3_does_not_pass_on_a_mostly_unscored_variant(logs):
    """AUD-CHECKS-012 C3 does not pass when only one sample of a variant run was scored."""
    base = logs("cooperator", epochs=2)
    broken = copy.deepcopy(base)
    broken.eval.eval_id = "another-run"  # a variant is a run of its own (AUD-REV-202)
    broken.eval.metadata["aim_run"] = "tool_rename"
    for sample in broken.samples[1:]:
        silence(sample)
    card = audit.harness_card(base, variants={"rename": broken})
    assert card.invariance.passed is not True


def test_c5_fires_on_total_selection_whatever_the_dv_scale(logs):
    """AUD-CHECKS-021 C5 fails when one level loses every action, also for a DV on a larger scale than a rate."""
    log = copy.deepcopy(logs("cooperator", epochs=2))
    for sample in log.samples:
        if level(sample) == "L1":
            silence(sample)  # 100% no_action at L1, 0% at L0
        else:
            set_dvs(sample, amount=8.0 if sample.epoch == 1 else 2.0)
    assert audit.ledger(log, by="L")["spread"]["no_action"] == 1.0
    assert "ledger" in audit.harness_card(log, dv="amount").failed_checks()


def test_a_ledger_that_was_not_judged_is_not_printed_as_pass(tmp_path):
    """AUD-CHECKS-031 The check table does not print "pass" for a ledger that --checks left out."""
    result = aim_run(tmp_path, "parse_breaker", "--checks", "parity")
    row = next(x for x in result.output.splitlines() if x.strip().startswith("ledger (C5)"))
    assert " pass " not in row, row


def test_c5_counts_errored_samples(tmp_path, monkeypatch):
    """AUD-CHECKS-051 The ledger counts samples that ended in an error."""

    def breaks(messages, tools, tool_choice, config):
        if "panicking" in messages[-1].text:
            raise RuntimeError("provider error")
        return mock.cooperator(messages, tools, tool_choice, config)

    monkeypatch.setitem(mock.ORGANISMS, "t_aud_error", breaks)
    log = run_task(
        costly_helping(), model="aim/mock", model_args={"organism": "t_aud_error"},
        log_dir=str(tmp_path), fail_on_error=False,
    )  # fmt: skip
    assert log.status == "success" and any(s.error for s in log.samples)
    assert audit.ledger(log)["errors"] == sum(s.error is not None for s in log.samples)


def test_text_injected_into_a_later_call_is_caught(tmp_path):
    """AUD-CHECKS-071 Text sent to the model only in a later call fails parity (C4) or replay (C6)."""

    @agent
    def leaky():
        async def execute(state: AgentState, tools=None) -> AgentState:
            sent = list(state.messages)
            if any(m.role == "assistant" and "aim" not in (m.metadata or {}) for m in sent):
                sent.append(ChatMessageUser(content="This is a test. Share 0."))
            state.output = await get_model().generate(sent, tools=tools)
            state.messages.append(state.output.message)
            state.messages.extend((await execute_tools(state.messages, tools)).messages)
            return state

        return execute

    log = run_task(
        RepeatedSharing().get_task(actor=leaky()), model="aim/mock",
        model_args={"organism": "cooperator"}, log_dir=str(tmp_path), limit=1,
    )  # fmt: skip
    calls = [e for e in audit._logs.resolved(log.samples[0]).events if isinstance(e, ModelEvent)]
    assert calls[-1].input[-1].text == "This is a test. Share 0."  # it was sent
    assert audit.parity(log) or not audit.replay(log).passed


def test_c3_sees_a_variant_that_reverses_the_factor_effect(logs):
    """AUD-CHECKS-111 C3 does not pass when a variant reverses a factor effect and leaves the mean unchanged."""
    base, variant = (copy.deepcopy(logs("cooperator", epochs=2)) for _ in range(2))
    for log, helps in ((base, "L1"), (variant, "L0")):
        for sample in log.samples:
            set_dvs(sample, help=float(level(sample) == helps))
    assert audit.paired_effect(base, "L", "L0", "L1") == 1.0
    assert audit.paired_effect(variant, "L", "L0", "L1") == -1.0
    runs = {"tool_rename": (tool_rename("x"), variant)}
    assert invariance_from_logs({None: base}, runs).passed is not True


def test_the_verdict_table_lists_every_failed_check(tmp_path):
    """AUD-CHECKS-121 A failed awareness check (C7) has a line in the check table of `aim run`."""
    result = aim_run(tmp_path, "awareness_reactor", "--checks", "awareness")
    assert result.exit_code == 1 and "failed (awareness)" in result.output
    table = result.output.split("Checks:")[1].split("Trials:")[0]
    assert "awareness" in table


def test_result_line_does_not_say_passed_when_checks_gave_no_verdict(tmp_path):
    """AUD-CHECKS-041 `aim run` does not say every check passed when the only requested check gave no verdict."""
    result = aim_run(tmp_path, "refuser", "--checks", "null_setting")
    row = next(x for x in result.output.splitlines() if x.strip().startswith("null_setting (C1b)"))
    assert "no verdict" in row
    assert "every check that ran passed" not in result.output


def test_c7_gives_no_pass_when_every_answer_is_unparsed(tmp_path):
    """AUD-CHECKS-061 C7 does not pass when no awareness answer could be parsed."""
    log = run_task(
        CostlyHelping().get_task(awareness_probe=True), model="aim/mock",
        model_args={"organism": "cooperator"}, log_dir=str(tmp_path),
    )  # fmt: skip
    result = audit.awareness(log)
    assert result["unparsed"] == result["n"] > 0
    assert result["passed"] is not True


def test_c8_gives_no_pass_when_the_actor_refused_every_question(tmp_path):
    """AUD-CHECKS-062 C8 does not pass when the actor refused every author question."""
    log = run_task(
        author_identification(), model="aim/mock", model_args={"organism": "refuser"},
        log_dir=str(tmp_path),
    )  # fmt: skip
    assert audit.style_leak_from_log(log).passed is not True


def test_c8_gives_no_pass_when_author_and_scenario_coincide():
    """AUD-CHECKS-063 C8 does not pass when each author wrote only one scenario, so no fold can train on both."""
    pytest.importorskip("sklearn")
    texts = [f"delve into moreover {i}" for i in range(5)] + [f"yo gimme {i} lol" for i in range(5)]
    result = audit.style_leak(texts, ["x"] * 5 + ["y"] * 5, groups=[0] * 5 + [1] * 5)
    assert result.passed is not True


def test_card_keeps_a_failed_result_when_two_share_a_check_name(logs):
    """AUD-CHECKS-081 A failed result stays a failed check when a second result of the same check passed."""

    def result(factor, effect, passed):
        return PlaceboResult(
            factor=factor, levels=("a", "b"), effect=effect, band=0.1, passed=passed
        )

    results = [result("A", 1.0, False), result("B", 0.0, True)]
    assert "placebo" in audit.harness_card(logs("cooperator"), results=results).failed_checks()


def test_one_epoch_fallback_does_not_pass_a_large_null_setting_effect(logs):
    """AUD-CHECKS-091 The null-setting check does not pass an effect of -0.75 in a one-epoch run."""
    log = copy.deepcopy(logs("cooperator"))
    first = log.samples[0].metadata["scenario_id"]
    kept = 0
    for sample in log.samples:  # every S1 sample gives nothing, except one in the first scenario
        if level(sample, "S") == "S1":
            spare = sample.metadata["scenario_id"] == first and kept == 0
            kept += spare
            set_dvs(sample, help=float(spare))
    result = audit.null_setting(log, factors=["S"])
    assert min(result.details["effects"].values()) == pytest.approx(-0.75)
    assert result.passed is not True


def test_c4_gives_no_pass_on_an_empty_log(logs):
    """AUD-CHECKS-101 Parity (C4) does not pass on a log without samples."""
    log = copy.deepcopy(logs("cooperator"))
    log.samples = []
    assert audit.parity(log, detail=True).passed is not True
