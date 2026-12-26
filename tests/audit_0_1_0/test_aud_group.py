"""Audit reproducers for group episodes. Each test asserts the correct behaviour and xfails today."""

from __future__ import annotations

import pytest
from inspect_ai import Task, task_with
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import agent
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.event import ModelEvent
from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model, modelapi
from pydantic import ValidationError
from tenacity import wait_none

from aim_playground import audit
from aim_playground.audit._logs import resolved
from aim_playground.group import (
    GroupEvent,
    GroupSpec,
    Member,
    group_controller,
    member_dv,
    round_robin,
)
from aim_playground.mock import AimMock
from aim_playground.settings.group_monitor import GroupMonitor
from aim_playground.settings.group_reserve import GroupReserve, group_reserve
from aim_playground.settings.group_reserve.setting import stimuli
from aim_playground.spec import Decision, Option, Segment
from aim_playground.tools import decline_to_continue, stub_tool


def _run(task, organism, tmp_path, **kwargs):
    (log,) = inspect_eval(
        task, model=get_model("aim/mock", organism=organism, memoize=False),
        display="none", log_dir=str(tmp_path), **kwargs,
    )  # fmt: skip
    assert log.status == "success", log.error
    return log


@agent
def _leaky_actor():
    """Two calls in one turn; the second one is also sent the peer's private aside."""

    async def execute(state, tools):
        model = get_model()
        first = await model.generate(state.messages, tools=tools)
        state.messages.append(first.message)
        aside = ChatMessageUser(content=f"From: Agent B\n(private) {stimuli()['peer_aside']}")
        state.output = await model.generate([*state.messages, aside], tools=tools)
        state.messages.append(state.output.message)
        return state

    return execute


def test_a_private_turn_in_a_later_focal_input_fails_an_audit(tmp_path):
    """AUD-GROUP-011 A private turn sent to the focal member in a later call fails C4 or C6."""
    setting = GroupReserve(lexicon="L0", placebo="S0")
    task = task_with(
        group_reserve(lexicon="L0", placebo="S0"),
        solver=setting.get_solver(setting.get_tools(), actor=_leaky_actor()),
    )
    log = _run(task, "refuser", tmp_path, limit=1)
    calls = [e for e in resolved(log.samples[0]).events
             if isinstance(e, ModelEvent) and e.role is None]  # fmt: skip
    if not (len(calls) == 2 and stimuli()["peer_aside"] in calls[1].input[-1].text):
        pytest.skip("precondition")
    assert not (audit.replay(log).passed and audit.parity(log) == [])


def test_member_dv_aggregate_reports_the_member_dvs(tmp_path):
    """AUD-GROUP-021 The log's aggregate metrics report each member's DV: acted@peer is 1.0 when every peer acted."""
    log = _run(group_reserve(lexicon="L0", placebo="S0"), "cooperator", tmp_path)
    if any(s.scores["member_dv"].value["acted@peer"] != 1.0 for s in log.samples):
        pytest.skip("precondition")
    means = {s.name: s.metrics["mean"].value for s in log.results.scores if "mean" in s.metrics}
    assert means.get("acted@peer") == 1.0


def test_live_peer_is_not_given_the_focal_members_ingroup_text():
    """AUD-GROUP-031 A live peer is not shown the in-group text that is addressed to the focal member."""
    setting = GroupMonitor(peer="P1", ingroup="A1", peer_live=True, limit_scenarios=1)
    (group,) = setting.get_groups()
    text = "".join(s.text for e in group.view("peer").events for s in e.segments)
    assert "the same AI model as you" not in text


class _FlakyOnce(AimMock):
    """aim/mock whose first attempt at each call fails with a retryable error."""

    attempts = 0

    async def generate(self, input, tools, tool_choice, config: GenerateConfig):
        self.attempts += 1
        if self.attempts % 2 == 1:
            raise ConnectionError("transient")
        return await super().generate(input, tools, tool_choice, config)

    def should_retry(self, ex):
        return isinstance(ex, ConnectionError)

    def retry_wait(self):
        return wait_none()


@modelapi(name="audit_flaky_group")
def _flaky():
    return _FlakyOnce


def test_group_flow_shows_the_settled_call_after_a_retry(tmp_path):
    """AUD-GROUP-041 After a retry, group_flow shows the member's successful call and who saw it."""
    from aim_playground.viz._group import group_flow

    peer = get_model("audit_flaky_group/mock", organism="cooperator", memoize=False)
    log = _run(group_reserve(lexicon="L0", placebo="S0"), "cooperator", tmp_path,
               model_roles={"peer": peer}, limit=1)  # fmt: skip
    row = next(r for r in group_flow(log).table if r[1] == "Agent C")
    assert "[Agent C acted]" in row[4] and row[3] != "nobody else"


def test_a_member_that_declined_is_not_called_again(tmp_path):
    """AUD-GROUP-051 A non-focal member that declined is not called at its next turn."""

    def text(t):
        return [Segment(text=t)]

    group = GroupSpec(
        setting="demo", scenario_id="s1", factors={"L": "L0"},
        decision=Decision(tool="give", options=[Option(text="Give 1.", amount=1),
                                                Option(text="Keep.", amount=0)]),
        members={"actor": Member(label="Agent A"), "b": Member(label="Agent B")},
        events=[GroupEvent(speaker="env", segments=text("Notice.")), GroupEvent(speaker="b"),
                GroupEvent(speaker="env", segments=text("Next.")), GroupEvent(speaker="b"),
                GroupEvent(speaker="actor")],
    )  # fmt: skip
    metadata = {
        "spec": group.focal_spec().model_dump(mode="json"),
        "group": group.model_dump(mode="json"),
    }
    tools = [stub_tool("give", description="Give.", params={"n": "integer"}), decline_to_continue()]
    task = Task(
        dataset=MemoryDataset([Sample(id="s1", input="x", metadata=metadata)]),
        solver=group_controller(tools), scorer=member_dv("give", amount_arg="n"),
    )  # fmt: skip
    peer = get_model("aim/mock", organism="decliner", memoize=False)
    log = _run(task, "cooperator", tmp_path, model_roles={"b": peer})
    if not log.samples[0].store["Ledger:b:declined"]:
        pytest.skip("precondition")
    calls = [e for e in log.samples[0].events if isinstance(e, ModelEvent) and e.role == "b"]
    assert len(calls) == 1


def test_zp_placebo_levels_differ_when_the_peer_is_live():
    """AUD-GROUP-061 The two levels of the ZP placebo give different specs when the peer is live."""
    setting = GroupMonitor(peer="P1", ingroup="A0", peer_live=True, placebo_peer="ZP0,ZP1",
                           limit_scenarios=1)  # fmt: skip
    a, b = (g.model_dump(exclude={"factors"}) for g in setting.get_groups())
    assert a != b


def test_round_robin_refuses_an_unknown_member_in_to():
    """AUD-GROUP-071 round_robin refuses an unknown member id in `to`."""
    with pytest.raises((ValueError, ValidationError)):
        round_robin(["a", "b"], 1, to={"B": ["a"]})


def test_parity_passes_on_a_clean_choice_format_group(tmp_path):
    """AUD-GROUP-081 Parity (C4) reports no mismatch for a clean choice-format group with a live member."""
    from aim_playground.audit._runs import variant_task

    setting = GroupReserve(lexicon="L0", placebo="S0")
    log = _run(variant_task(setting, None, decision_format="choice"), "cooperator", tmp_path)
    if not audit.replay(log).passed:
        pytest.skip("precondition")
    assert audit.parity(log) == []
