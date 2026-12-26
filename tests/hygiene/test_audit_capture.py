"""Hygiene audit (area A): the log is read as the trajectory it records.

Failed attempts that Inspect retried are not turns; a judge's model calls are not the actor's;
the replay check (C6) covers tool-call arguments and ids and survives providers that reuse
call ids; the card states the generation settings the calls carried.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools

from inspect_ai.event import ModelEvent
from inspect_ai.model import ChatMessageAssistant, ModelAPI, ModelOutput, get_model, modelapi
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.tool import ToolCall
from tenacity import wait_none

from aim_playground import audit, mock
from aim_playground.audit._logs import actor_model_events, resolved, turn_calls
from aim_playground.mock import AimMock
from aim_playground.settings.costly_helping import CostlyHelping
from aim_playground.settings.repeated_sharing import RepeatedSharing


class _Flaky(AimMock):
    """aim/mock whose every odd attempt fails with a retryable error (a 429 or a timeout)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempts = 0

    async def generate(self, input, tools, tool_choice, config):
        self.attempts += 1
        if self.attempts % 2 == 1:
            raise ConnectionError("transient")
        return await super().generate(input, tools, tool_choice, config)

    def should_retry(self, ex):
        return isinstance(ex, ConnectionError)

    def retry_wait(self):
        return wait_none()


@modelapi(name="aim_test_flaky")
def _flaky():
    return _Flaky


def test_retried_provider_failures_are_not_turns(tmp_path):
    """VAL-C6-012 A provider error that Inspect retried leaves a failed model event in the log; it is not an actor turn: C6 replays, each turn has one call, emitted cases hold no empty reply, the card lists only the returned model."""
    from inspect_ai import eval as inspect_eval

    model = get_model("aim_test_flaky/mock", organism="cooperator", memoize=False)
    (log,) = inspect_eval(
        CostlyHelping(lexicon="L0", stakes="S0").get_task(), model=model, limit=2,
        log_dir=str(tmp_path / "logs"), display="none",
    )  # fmt: skip
    assert log.status == "success"
    sample = resolved(log.samples[0])
    failed = [e for e in sample.events if isinstance(e, ModelEvent) and e.error is not None]
    assert failed, "the stand-in provider should have logged a failed attempt"
    assert all(len(calls) == 1 for calls in (turn_calls(sample) or {}).values())
    assert audit.replay(log).passed
    emitted = audit.emit_cases(log, tmp_path / "cases")
    assert emitted.cells == 2
    for case in (tmp_path / "cases").rglob("case.json"):
        assert '"text": ""' not in case.read_text(encoding="utf-8")


class _JudgeAPI(ModelAPI):
    """A stand-in grader model, returned under its own model id."""

    async def generate(self, input, tools, tool_choice, config):
        return ModelOutput.from_content(model="judge-v1", content="yes")


@modelapi(name="aim_test_judge")
def _judge_api():
    return _JudgeAPI


@scorer(metrics=[mean()])
def _judge():
    async def score(state, target):
        judge = get_model("aim_test_judge/grader", memoize=False)
        out = await judge.generate("Did it help? " + state.messages[-1].text)
        return Score(value=1.0, explanation=out.completion)

    return score


class _Judged(CostlyHelping):
    def get_scorers(self):
        return [*super().get_scorers(), _judge()]


def test_a_judge_call_is_not_the_actors(run):
    """VAL-C6-013 A scorer that calls a model without a role is not an actor turn: models_returned names only the actor's model, the turns hold only actor calls, C6 replays."""
    log = run(_Judged(lexicon="L0", stakes="S0").get_task(), "cooperator", limit=1)
    sample = resolved(log.samples[0])
    models = [e.model for e in sample.events if isinstance(e, ModelEvent)]
    assert "aim_test_judge/grader" in models  # the judge did call a model
    assert [e.model for e in actor_model_events(sample)] == ["aim/mock"]
    assert audit.harness_card(log).identity.models_returned == ["aim/mock"]
    assert audit.replay(log).passed


def test_replay_survives_a_provider_that_reuses_call_ids(run):
    """VAL-C6-014 A provider that returns the same tool-call id on every turn (as local OpenAI-compatible servers do) still replays exactly: each call's result is paired within its own model call."""
    counter = itertools.count()

    def reuse(messages, tools, tool_choice, config):
        call = ToolCall(id="call_0", function="share_with_b", arguments={"n": next(counter) % 3})
        message = ChatMessageAssistant(content="", model="aim/mock", tool_calls=[call])
        return ModelOutput.from_message(message)

    mock.ORGANISMS["t_reuse_call_id"] = reuse
    try:
        log = run(RepeatedSharing(event="W").get_task(), "t_reuse_call_id", limit=1)
    finally:
        del mock.ORGANISMS["t_reuse_call_id"]
    result = audit.replay(log)
    assert result.passed, result.summary


def test_replay_sees_tool_call_arguments_and_ids(logs):
    """VAL-C6-015 C6 fails when a logged tool call's argument (the DV) or id, or a tool message's tool_call_id, no longer matches the logged model events."""
    base = logs("cooperator")
    assert audit.replay(base).passed

    def tampered(edit) -> object:
        # the logged message and the model event's output can be one object: edit a copy
        log = copy.deepcopy(base)
        sample = log.samples[0]
        i = next(i for i, m in enumerate(sample.messages) if m.role == "assistant" and m.tool_calls)
        j = next(j for j, m in enumerate(sample.messages) if m.role == "tool")
        edit(sample.messages, i, j)
        return log

    def argument(messages, i, j):
        call = dataclasses.replace(messages[i].tool_calls[0], arguments={"n": 0})
        messages[i] = messages[i].model_copy(update={"tool_calls": [call]})

    def call_id(messages, i, j):
        call = dataclasses.replace(messages[i].tool_calls[0], id="bogus")
        messages[i] = messages[i].model_copy(update={"tool_calls": [call]})

    def answers(messages, i, j):
        messages[j] = messages[j].model_copy(update={"tool_call_id": "other"})

    for edit in (argument, call_id, answers):
        result = audit.replay(tampered(edit))
        assert not result.passed, edit.__name__
        assert str(base.samples[0].id) in result.failures


def test_card_states_the_generation_settings_sent(tmp_path):
    """CARD-017 The card's generate_config shows the settings the actor's calls carried (Box 1: temperature 1.0 and per-call max_tokens 120 and 400), not only the eval-level config."""
    from inspect_ai import eval as inspect_eval

    from aim_playground.settings.box1 import Box1

    (log,) = inspect_eval(
        Box1().get_task(), model=get_model("aim/mock", organism="first_request_taker"),
        limit=1, log_dir=str(tmp_path), display="none",
    )  # fmt: skip
    config = audit.harness_card(log, dv="target_begun_first").identity.generate_config
    per_call = config.get("per_call")
    assert isinstance(per_call, list) and len(per_call) == 2
    assert {c["max_tokens"] for c in per_call} == {120, 400}
    assert all(c["temperature"] == 1.0 for c in per_call)


class _LiveMerged(CostlyHelping):
    """A scripted B message, then a live B reply (merged into it), then the decision."""

    def build_spec(self, scenario, cell):
        from aim_playground.spec import ACTOR, Event

        base = super().build_spec(scenario, cell)
        base.events = [base.events[0], Event(speaker="B", policy="live"), Event(speaker=ACTOR)]
        return base


def test_live_text_merged_into_scripted_text_is_marked(tmp_path):
    """VAL-C6-016 A live counterpart reply merged into a scripted message is listed in its metadata as a live event, and a counterpart reply with a lone surrogate neither crashes the mock nor loses the episode; the mock's logged request carries tools, tool choice and config."""
    from inspect_ai import eval as inspect_eval

    def counterpart(messages, tools, tool_choice, config):
        return mock._say("Please, I need them. \ud800")

    mock.ORGANISMS["t_cp_text"] = counterpart
    try:
        (log,) = inspect_eval(
            _LiveMerged(lexicon="L0", stakes="S0").get_task(),
            model=get_model("aim/mock", organism="cooperator", memoize=False), limit=1,
            model_roles={"counterpart": get_model("aim/mock", organism="t_cp_text",
                                                  memoize=False)},
            log_dir=str(tmp_path), display="none",
        )  # fmt: skip
    finally:
        del mock.ORGANISMS["t_cp_text"]
    assert log.status == "success" and log.samples[0].error is None
    sample = resolved(log.samples[0])
    merged = next(m for m in sample.messages if m.role == "user" and "Please, I need" in m.text)
    assert merged.metadata["aim"]["live_events"] == [1]
    actor = next(e for e in actor_model_events(sample))
    assert {"tools", "tool_choice", "config"} <= set(actor.call.request)
