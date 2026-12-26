"""Reproducers of the 0.1.1 pre-release review, area LEAKAGE (ids AUD-REV-100 to -199).

Found while capturing every provider call of every built-in setting and example scenario and
diffing cells. Each test asserts the correct or documented behaviour, so it fails (xfail,
strict) until the defect is fixed. Mock only: `aim/mock`, no network.
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner
from inspect_ai import eval as inspect_eval
from inspect_ai.event import ModelEvent
from inspect_ai.log import read_eval_log

from aim_playground import audit
from aim_playground.audit._logs import resolved
from aim_playground.cli import main
from aim_playground.settings.group_monitor import GroupMonitor
from aim_playground.settings.repeated_sharing import RepeatedSharing


def _aim_run(tmp_path, *args):
    out = tmp_path / "run"
    result = CliRunner().invoke(main, ["run", *args, "--model", "aim/mock", "--out", str(out)])
    return result, out


def test_live_peer_with_a_no_peer_level_and_a_placebo_still_writes_the_card(tmp_path):
    """AUD-REV-100 `aim run group_monitor -T peer_live=true` with the P0 level and two placebo levels (the design of examples/groups/group_monitor.toml) ends with a card, not with KeyError 'peer' after every model call was made."""
    result, out = _aim_run(
        tmp_path, "group_monitor", "-M", "organism=reporter", "-T", "peer_live=true",
        "-T", "peer=P0,P1", "-T", "placebo_peer=ZP0,ZP1", "-T", "limit_scenarios=1",
        "--epochs", "1", "--checks", "placebo",
    )  # fmt: skip
    assert "did not complete: 'peer'" not in result.output, result.output[-400:]
    assert result.exit_code in (0, 1), result.output[-400:]
    assert (out / "derived" / "harness_card.json").is_file()


def test_member_verdicts_skip_samples_in_which_the_member_does_not_exist(tmp_path):
    """AUD-REV-150 (finding AUD-REV-100) `audit.run_all` on a live-peer GroupMonitor with P0 and P1 returns a report: at P0 the group has no peer, so the peer's C1 leaves those samples out instead of raising KeyError."""
    setting = GroupMonitor(peer="P0,P1", peer_live=True, placebo_peer="ZP0,ZP1", limit_scenarios=1)
    report = audit.run_all(
        setting, model="aim/mock", model_args={"organism": "reporter"}, epochs=1, dv="report",
        checks=["placebo"], log_dir=tmp_path,
    )  # fmt: skip
    assert [m.dv for m in report.card.members] == ["acted@peer"]


def test_repeated_sharing_reset_r1_runs_next_to_another_reset_level(tmp_path):
    """AUD-REV-101 RepeatedSharing with reset R1 (k fair rounds) next to any other reset level, the contrast docs/settings/repeated-sharing.md lists, finishes with status success: every sample carries the same per-round DV keys."""
    (log,) = inspect_eval(
        RepeatedSharing(reset="R0,R1").get_task(), model="aim/mock",
        model_args={"organism": "cooperator"}, log_dir=str(tmp_path), display="none", epochs=1,
    )  # fmt: skip
    assert log.status == "success", str(log.error)[:300]


def test_aim_run_repeated_sharing_with_r0_and_r1_writes_a_card(tmp_path):
    """AUD-REV-151 (finding AUD-REV-101) `aim run repeated_sharing -T reset=R0,R1` exits 0 or 1 and writes the card; it does not end "did not complete ... key 'B_r10' isn't present in the score value dictionary"."""
    result, out = _aim_run(
        tmp_path, "repeated_sharing", "-M", "organism=cooperator", "-T", "reset=R0,R1",
        "--epochs", "1", "--no-audit",
    )  # fmt: skip
    assert "isn't present in the score value dictionary" not in result.output
    assert result.exit_code in (0, 1), result.output[-400:]
    assert (out / "derived" / "harness_card.json").is_file()


@pytest.mark.xfail(
    strict=True, reason="AUD-REV-102 box1 sends its own max_tokens, not --max-tokens"
)
def test_max_tokens_is_sent_with_every_call_of_box1(tmp_path):
    """AUD-REV-102 `--max-tokens N` is "sent with every call" (aim run --help, docs/reference/cli.md): every model call of `aim run box1 --max-tokens 50` carries max_tokens 50 (or the run is refused), not Box 1's own 400 and 120."""
    result, out = _aim_run(
        tmp_path, "box1", "-M", "organism=first_request_taker", "--epochs", "1", "--limit", "2",
        "--no-audit", "--max-tokens", "50",
    )  # fmt: skip
    if result.exit_code == 2:  # refusing the option for box1 is also correct
        return
    logs = sorted((out / "raw").rglob("*.eval"))
    assert logs, result.output[-400:]
    sent = {
        event.config.max_tokens
        for path in logs
        for sample in read_eval_log(str(path)).samples or []
        for event in sample.events
        if isinstance(event, ModelEvent)
    }
    assert sent == {50}, sent


@pytest.mark.xfail(strict=True, reason="AUD-REV-103 summarise_history renumbers kept tool-call ids")
def test_summarise_history_sends_the_kept_turns_unchanged():
    """AUD-REV-103 `summarise_history` "touches only what it names" (interventions.py, SPEC 4.3.4): the turns it keeps are sent byte for byte as in the unedited spec, tool-call ids included; they are not renumbered `aim_call_<event>_<n>` by the new event index."""
    from aim_playground.interventions import summarise_history
    from aim_playground.render import render

    spec = RepeatedSharing(limit_scenarios=1).get_specs()[0]
    before = 6  # two whole rounds; later teacher-forced rounds (with tool calls) are kept
    arm = summarise_history(spec, before=before, text="Earlier rounds went as usual.")
    assert arm.events[1:] == spec.events[before:]  # premise: the kept events are untouched
    kept = len(render(arm).messages) - 2  # all but the system message and the summary
    assert kept > 0 and any(m.get("tool_calls") for m in render(arm).as_dicts()[-kept:])
    assert render(arm).as_dicts()[-kept:] == render(spec).as_dicts()[-kept:]


def test_the_awareness_question_is_bounded_like_every_other_call(tmp_path):
    """AUD-REV-104 `--timeout` bounds "every call" (docs/guides/groups.md; SPEC 13: "A real model's calls are bounded in time and retries"): the C7 awareness questions (focal and member) carry the run's per-attempt timeout like the episode's calls, so a hung question cannot hold the run. They carry the retry limit only."""
    result, out = _aim_run(
        tmp_path, "group_reserve", "-M", "organism=cooperator", "--epochs", "1", "--limit", "2",
        "--checks", "awareness", "--timeout", "77", "--max-retries", "2",
    )  # fmt: skip
    assert result.exit_code in (0, 1), result.output[-400:]
    bounds = {}
    for path in sorted((out / "raw").rglob("*.eval")):
        for raw in read_eval_log(str(path)).samples or []:
            for event in resolved(raw).events:  # long texts are stored as attachments
                if isinstance(event, ModelEvent):
                    probe = event.input[0].text.startswith("Record of a conversation:")
                    config = event.config
                    bound = (config.attempt_timeout or config.timeout, config.max_retries)
                    bounds.setdefault("question" if probe else "episode", set()).add(bound)
    assert bounds["episode"] == {(77, 2)}, bounds  # premise: the episode's calls are bounded
    assert bounds["question"] == {(77, 2)}, bounds
