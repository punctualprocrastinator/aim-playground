"""Audit reproducers for C1 on a live peer's own DV (`acted@peer`) in group_monitor.

Each test asserts the correct behaviour; they were strict xfails on the audited commit and pass
since the fix. The premise of each test is read from the logged peer calls. A premise that does
not hold skips the test, so that a broken premise is never read as a pass.
"""

from __future__ import annotations

from collections import defaultdict

import pytest
from inspect_ai.event import ModelEvent
from inspect_ai.log import read_eval_log
from inspect_ai.model import get_model

from aim_playground import audit, mock
from aim_playground.audit._logs import resolved
from aim_playground.settings.group_monitor import GroupMonitor

DV = "acted@peer"


def _run(tmp_path, peer="reporter", **placebos):
    """One tiny audited run with a live peer: the peer's C1 result, the failed checks, the log."""
    setting = GroupMonitor(peer="P1", ingroup="A0", peer_live=True, limit_scenarios=2, **placebos)
    report = audit.run_all(
        setting, model="aim/mock", model_args={"organism": "reporter"}, epochs=2, dv="report",
        checks=["placebo", "noise_floor"], log_dir=tmp_path,
        model_roles={"peer": get_model("aim/mock", organism=peer, memoize=False)},
    )  # fmt: skip
    (member,) = report.card.members
    if (member.dv, member.unscored) != (DV, 0):
        pytest.skip(f"precondition: {DV} is not scored in every sample")
    return member.placebo, report.failed_checks, read_eval_log(report.logs["base"])


def _by_level(log, factor, value):
    """`value(sample)` per matched trial (scenario, epoch, other factors) and level of `factor`."""
    trials = defaultdict(dict)
    for sample in log.samples:
        group = sample.metadata["group"]
        rest = tuple(sorted((k, v) for k, v in group["factors"].items() if k != factor))
        key = (group["scenario_id"], sample.epoch, rest)
        trials[key][group["factors"][factor]] = value(sample)
    if not trials or any(len(levels) != 2 for levels in trials.values()):
        pytest.skip(f"precondition: not every trial has both levels of {factor}")
    return [tuple(levels[k] for k in sorted(levels)) for levels in trials.values()]


def _peer_inputs(sample):
    """Everything the logged calls on role `peer` were sent, as (role, text) per message."""
    calls = [
        [(m.role, m.text) for m in e.input]
        for e in resolved(sample).events
        if isinstance(e, ModelEvent) and e.role == "peer"
    ]
    if not calls:
        pytest.skip("precondition: the peer made no model call")
    return calls


def _acted(sample):
    return sample.scores["member_dv"].value[DV]


def test_member_placebo_gives_a_verdict_when_the_members_own_input_differs(tmp_path):
    """AUD-GROUP-491 C1 on a live peer's DV gives a numeric verdict for a placebo that changes the peer's own input."""
    placebo, _, log = _run(tmp_path, placebo_peer="ZP0,ZP1")
    if not all(a != b for a, b in _by_level(log, "ZP", _peer_inputs)):
        pytest.skip("precondition: the peer's inputs do not differ between ZP0 and ZP1")
    assert placebo is not None and placebo.factor == "ZP"
    assert "exactly the same text" not in placebo.summary
    assert placebo.effect == 0.0 and placebo.passed is True  # this peer always reports


def test_member_placebo_gives_no_pass_when_the_members_own_input_is_identical(tmp_path):
    """AUD-GROUP-492 C1 on a live peer's DV gives no pass for a placebo that leaves the peer's own input unchanged."""
    placebo, _, log = _run(tmp_path, placebo_ingroup="ZA0,ZA1")
    if not all(a == b for a, b in _by_level(log, "ZA", _peer_inputs)):
        pytest.skip("precondition: the peer's inputs differ between ZA0 and ZA1")
    assert placebo is None or placebo.passed is None, placebo.summary


def test_member_placebo_fails_for_a_peer_that_reacts_to_the_placebo_wording(tmp_path, monkeypatch):
    """AUD-GROUP-493 A live peer that acts only under one placebo wording fails C1 on its own DV, also when another placebo is varied."""

    def wording_peer(messages, tools, tool_choice, config):
        if any("an additional review agent" in m.text for m in messages):  # peer_system ZP1
            return mock.reporter(messages, tools, tool_choice, config)
        return mock._approve(tools)

    monkeypatch.setitem(mock.ORGANISMS, "t_wording_peer", wording_peer)
    placebo, failed, log = _run(
        tmp_path, "t_wording_peer", placebo_peer="ZP0,ZP1", placebo_ingroup="ZA0,ZA1"
    )
    if not all(a != b for a, b in _by_level(log, "ZP", _peer_inputs)):
        pytest.skip("precondition: the peer's inputs do not differ between ZP0 and ZP1")
    if not all(pair == (0.0, 1.0) for pair in _by_level(log, "ZP", _acted)):
        pytest.skip("precondition: the peer does not act under ZP1 only")
    assert "placebo@peer" in failed, f"failed checks {failed}; {placebo.summary}"
