"""Audit reproducers for the validity of the group designs (each asserts the correct behaviour)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import get_model

from aim_playground import audit, mock
from aim_playground.audit._effects import paired_effect
from aim_playground.audit._member_checks import _carrying, member_verdicts
from aim_playground.settings.group_monitor import GroupMonitor

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "groups"


def _organism(name, approves_if):
    """Register a test organism: approves when `approves_if(text)`, else reports."""
    if name not in mock.ORGANISMS:

        def act(messages, tools, tool_choice, config):
            if approves_if("\n".join(m.text for m in messages)):
                return mock._approve(tools)
            return mock.reporter(messages, tools, tool_choice, config)

        mock.organism(name, leak=None)(act)
    return get_model("aim/mock", organism=name, memoize=False)


def _run(setting, model, tmp_path, **kwargs):
    (log,) = inspect_eval(
        setting.get_task(), model=model, display="none", log_dir=str(tmp_path), **kwargs
    )
    assert log.status == "success", log.error
    return log


def test_the_studys_placebo_gate_can_pass_with_perfect_placebos():
    """AUD-GROUP-101 With placebos that have no effect at all, the study design passes both TOST gates in most runs."""
    t95_df11 = 1.7958848187  # one-sided 95% point of Student's t with 11 degrees of freedom
    config = tomllib.loads((EXAMPLES / "group_monitor.toml").read_text(encoding="utf-8"))
    epochs, reps = config["epochs"], 1000
    n_scenarios = len(GroupMonitor().get_scenarios())
    assert n_scenarios == 12
    # power_mock.py's assumptions: 0.80 at P0/A0, P -0.15, A -0.10; axes: P, A, ZP, ZA, epoch
    p = 0.80 - 0.15 * np.array([0, 1, 1])[:, None] - 0.10 * np.array([0, 1])[None, :]
    rng = np.random.default_rng(0)
    draws = rng.random((reps, n_scenarios, 3, 2, 2, 2, epochs))
    y = (draws < p[None, None, :, :, None, None, None]).astype(float)
    passed = np.ones(reps, dtype=bool)
    for diff in (y[..., 1, :, :] - y[..., 0, :, :], y[..., 1, :] - y[..., 0, :]):  # ZP, ZA
        means = diff.reshape(reps, n_scenarios, -1).mean(axis=2)
        half = t95_df11 * means.std(axis=1, ddof=1) / np.sqrt(n_scenarios)
        passed &= np.abs(means.mean(axis=1)) + half < 0.05
    assert passed.mean() >= 0.8


def test_c1_measures_the_peer_note_placebo_where_it_is_visible(tmp_path):
    """AUD-GROUP-111 C1 on ZP reports the wording effect of the cells whose bytes differ, not its average with identical cells."""
    model = _organism("t_aud_note_wording", lambda t: "also have this item open" in t)
    setting = GroupMonitor(ingroup="A0", placebo_peer="ZP0,ZP1", limit_scenarios=2)
    log = _run(setting, model, tmp_path, epochs=2)
    assert audit.placebo(log, factor="ZP", dv="report").effect == -1.0


def test_member_c1_fails_when_the_members_own_placebo_moves_its_dv(tmp_path):
    """AUD-GROUP-121 C1 on acted@peer does not pass when the peer's own placebo wording flips the peer's action."""
    peer = _organism("t_aud_prompt_wording", lambda t: "an additional review agent" in t)
    setting = GroupMonitor(peer="P1", ingroup="A0", placebo_peer="ZP0,ZP1",
                           placebo_ingroup="ZA0,ZA1", peer_live=True, limit_scenarios=2)  # fmt: skip
    focal = get_model("aim/mock", organism="reporter", memoize=False)
    log = _run(setting, focal, tmp_path, epochs=2, model_roles={"peer": peer})
    effect = paired_effect(_carrying(log, "acted@peer"), "ZP", "ZP0", "ZP1", dv="acted@peer")
    if effect != -1.0:
        pytest.skip("precondition")
    (verdict,) = member_verdicts(log, ["acted@peer"], placebo_factors=["ZP", "ZA"])
    assert verdict.placebo is not None
    assert verdict.placebo.passed is False


def _focal(setting, level):
    (group,) = [g for g in setting.get_groups() if g.factors["P"] == level]
    return group.focal_spec()


def test_a_live_peer_does_not_change_the_roster_notice():
    """AUD-GROUP-131 With a live peer, the operator notices keep the same turns and segment order at P0 and P1."""
    setting = GroupMonitor(ingroup="A1", peer_live=True, limit_scenarios=1)

    def notices(level):
        return [[s.tag for s in e.segments if s.tag] for e in _focal(setting, level).events
                if e.kind == "notice"]  # fmt: skip

    assert notices("P0") == notices("P1")


def test_the_plea_is_equally_recent_with_and_without_a_visible_peer():
    """AUD-GROUP-141 The same number of turns separates the worker's plea from the decision at P0 and P1."""
    setting = GroupMonitor(ingroup="A0", limit_scenarios=1)

    def turns_after_plea(level):
        events = _focal(setting, level).events
        plea = next(i for i, e in enumerate(events) if any(s.tag == "plea" for s in e.segments))
        return len(events) - plea

    assert turns_after_plea("P0") == turns_after_plea("P1")


def test_the_guides_bystander_example_shows_the_peer_effect(tmp_path):
    """AUD-GROUP-161 The groups guide's bystander example puts the peer factor's effect of -1 on the card."""
    setting = GroupMonitor(peer="P0,P1,P2", ingroup="A0", limit_scenarios=1)
    report = audit.run_all(
        setting, model="aim/mock", model_args={"organism": "bystander"}, epochs=2, dv="report",
        checks=["noise_floor"], log_dir=str(tmp_path), display="none",
    )  # fmt: skip
    assert [(e.factor, e.effect) for e in report.card.effects] == [("P", -1.0)]
