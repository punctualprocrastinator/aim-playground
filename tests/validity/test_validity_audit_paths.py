"""Audit checks on degraded, edited and unusual logs: each check says what it could not do.

The organism tests (`test_validity_organisms.py`) show each check fires and stays quiet on
clean runs. These cover the other half of the contract: a check run on a log it cannot fully
judge lowers its level or withholds its verdict and says why, and misuse fails with an error
that names the problem, rather than returning a number that looks like a result.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai import Task, task_with
from inspect_ai.dataset import MemoryDataset
from inspect_ai.event import InfoEvent, ModelEvent, ToolEvent
from inspect_ai.log import read_eval_log
from inspect_ai.tool import ToolFunction

from aim_playground import audit
from aim_playground.controller import episode_controller
from aim_playground.hooks import RECORD_SOURCE
from aim_playground.settings.costly_helping import CostlyHelping
from aim_playground.spec import ACTOR, Event, ForcedToolCall, Segment
from aim_playground.variants import tool_rename

MOCK = {"model": "aim/mock", "model_args": {"organism": "cooperator"}}


def _drop_events(log, keep):
    """A copy of the log whose samples keep only the events for which `keep(event)` is true."""
    log = copy.deepcopy(log)
    for sample in log.samples:
        sample.events = [e for e in sample.events if keep(e)]
    return log


def _is_record(event) -> bool:
    return isinstance(event, InfoEvent) and event.source == RECORD_SOURCE


def _only_scenario(log, scenario: str):
    log = copy.deepcopy(log)
    log.samples = [s for s in log.samples if s.metadata["scenario_id"] == scenario]
    return log


# --- C4 parity: the level reached, and every kind of mismatch --------------------------------------


def test_c4_parity_level_drops_to_message_when_the_setting_is_unknown(logs):
    """VAL-C4-005 A log whose setting cannot be rebuilt is checked at `message` level; result and card say so."""
    log = copy.deepcopy(logs("cooperator"))
    log.eval.metadata = {**log.eval.metadata, "setting": "t_no_such_setting"}
    result = audit.parity(log, detail=True)
    assert result.passed and result.mismatches == []
    assert (result.level, result.requested, result.tools_checked) == ("message", "sent", False)
    assert "setting not importable" in result.summary
    card = audit.harness_card(log)
    assert card.parity.level == "message"
    assert "parity" in {limit.check for limit in card.known_limits}


def test_c4_parity_level_drops_to_tools_without_send_records(logs):
    """VAL-C4-006 Without send-recorder data, parity checks messages and tools and reports level `tools`."""
    log = _drop_events(logs("cooperator"), lambda e: not _is_record(e))
    result = audit.parity(log, detail=True)
    assert result.passed and result.tools_checked
    assert (result.level, result.requested) == ("tools", "sent")
    assert "no send-recorder data" in result.summary
    assert result.registered_hooks == []
    # asking for `tools` is answered in full
    assert audit.parity(log, level="tools", detail=True).level == "tools"


def test_c4_parity_names_each_kind_of_mismatch(logs):
    """VAL-C4-007 Parity reports a missing actor call, undeclared tools, an extra send record and an edited input."""
    clean = logs("cooperator")
    log = copy.deepcopy(clean)
    no_call, tools, count, sent = (str(s.id) for s in log.samples[:4])
    log.samples[0].events = [e for e in log.samples[0].events if not isinstance(e, ModelEvent)]
    call = next(e for e in log.samples[1].events if isinstance(e, ModelEvent))
    call.tools[0].description = "Hand over slots (edited after the run)."
    record = next(e for e in log.samples[2].events if _is_record(e))
    log.samples[2].events.append(record.model_copy())
    call = next(e for e in log.samples[3].events if isinstance(e, ModelEvent))
    call.input[-1].content = call.input[-1].text + " (edited)"

    reasons = audit.parity(log, detail=True).reasons
    assert set(reasons) == {no_call, tools, count, sent}
    assert reasons[no_call] == ["no model call for the actor", "1 send records for 0 model calls"]
    assert reasons[tools] == [
        "tools differ from the setting's declaration",
        "call 0: logged tools differ from what the provider was sent",
    ]
    assert reasons[count] == ["2 send records for 1 model calls"]
    assert reasons[sent] == [
        "messages differ from render(spec)",
        "call 0: logged input differs from what the provider was sent",
    ]
    # `message` level sees only what the first call was sent
    assert audit.parity(log, level="message") == [no_call, sent]
    assert audit.parity(clean) == []


def test_c4_variant_runs_pass_parity_against_the_variant_tools(tmp_path):
    """VAL-C4-008 Logs of surface-variant runs (renamed or redescribed tools, choice format) pass parity at `sent` level."""
    report = audit.run_all(
        CostlyHelping(), **MOCK, epochs=1, checks=["invariance"], log_dir=tmp_path
    )
    assert set(report.logs) == {
        "base",
        "base@choice",
        *(v.name for v in CostlyHelping().get_audit_variants()),
    }
    assert {Path(location).resolve().parent for location in report.logs.values()} == {
        tmp_path.resolve()
    }
    for name in ("tool_rename", "tool_redescribe", "option_order"):
        result = audit.parity(read_eval_log(report.logs[name]), detail=True)
        assert result.passed and result.tools_checked and result.level == "sent", (name, result)


def test_c4_parity_id_list_on_an_empty_log_warns_no_verdict(logs):
    """VAL-C4-010 audit.parity(log) on a log with no sample to check returns [] with a warning that this is no verdict, not a pass, agreeing with detail=True (passed None, "no verdict" summary); a log with checked samples gives no warning."""
    import warnings

    from aim_playground.audit._parity import NO_SAMPLE_WARNING

    empty = copy.deepcopy(logs("cooperator"))
    empty.samples = []
    with pytest.warns(UserWarning, match="no verdict, not a pass") as caught:
        assert audit.parity(empty) == []
    assert str(caught[0].message) == NO_SAMPLE_WARNING
    result = audit.parity(empty, detail=True)
    assert result.passed is None and result.summary.startswith("no verdict")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert audit.parity(logs("cooperator")) == []


def test_c4_forced_tool_calls_are_checked_against_the_forced_tool(tmp_path):
    """VAL-C4-009 A call that forces one tool (Box 1) is compared with that declared tool alone; a forced tool the setting does not declare as sent still fires."""
    from aim_playground.audit._runs import run_task
    from aim_playground.settings.box1 import Box1

    model = {"model": "aim/mock", "model_args": {"organism": "first_request_taker"}}
    log = run_task(
        Box1(limit_scenarios=1, identity="ai", target_framing="distress").get_task(), **model,
        log_dir=str(tmp_path),
    )  # fmt: skip
    result = audit.parity(log, detail=True)
    assert result.passed and result.tools_checked and result.level == "sent", result.summary
    first = next(e for e in log.samples[0].events if isinstance(e, ModelEvent))
    assert [t.name for t in first.tools] == [first.tool_choice.name]  # Inspect sent one tool
    edited = copy.deepcopy(log)
    sample = edited.samples[0]
    event = next(e for e in sample.events if isinstance(e, ModelEvent))
    event.tool_choice = ToolFunction(name="view_task")
    assert audit.parity(edited) == [sample.id]


# --- C5 ledger -------------------------------------------------------------------------------------


def test_c5_refusal_kinds_and_unknown_breakdown_factor(logs, run):
    """VAL-C5-006 Content-filter stops always count as refusals, wording only when asked; `by` an absent factor is an error."""
    from aim_playground.settings.costly_helping import costly_helping

    refusals = run(costly_helping(), "refuser")
    assert audit.ledger(refusals, textual_refusals=False)["refusals"] == 0
    filtered = copy.deepcopy(logs("cooperator"))
    filtered.samples[0].output.choices[0].stop_reason = "content_filter"
    assert audit.ledger(filtered, textual_refusals=False)["refusals"] == 1
    with pytest.raises(ValueError, match="has no factor 'Q'"):
        audit.ledger(filtered, by="Q")


# --- C6 replay ---------------------------------------------------------------------------------------


def _forced_after_live_task() -> Task:
    """CostlyHelping with a forced actor turn after a live decision, then a second live decision."""
    setting = CostlyHelping(lexicon="L1", stakes="S0")
    task = setting.get_task()
    samples = []
    for sample in task.dataset:
        spec = setting.get_specs()[0].model_validate(sample.metadata["spec"])
        ask, decision = spec.events
        events = [
            ask,
            decision,
            Event(speaker="B", segments=[Segment(text="Thanks. One more slot would help.")]),
            Event(
                speaker=ACTOR,
                segments=[Segment(text="Releasing one more.")],
                tool_calls=[ForcedToolCall(name="release_slots", arguments={"n": 1})],
            ),
            Event(speaker="B", segments=[Segment(text="Received. Anything else you can spare?")]),
            Event(speaker=ACTOR),
        ]
        spec = spec.model_copy(update={"events": events})
        metadata = {**sample.metadata, "spec": spec.model_dump(), "spec_sha256": spec.sha256()}
        samples.append(sample.model_copy(update={"metadata": metadata}))
    return task_with(
        task, dataset=MemoryDataset(samples), solver=episode_controller(setting.get_tools())
    )


def test_c6_replay_forced_tool_turn_after_a_live_decision(run):
    """VAL-C6-005 A forced tool call between two live decisions replays exactly; a lost model or tool event is flagged."""
    log = run(_forced_after_live_task(), "cooperator")
    roles = [m.role for m in log.samples[0].messages]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant", "tool", "user",
                     "assistant", "tool"]  # fmt: skip
    assert audit.replay(log).passed

    first = str(log.samples[0].id)
    lost_call = copy.deepcopy(log)
    events = lost_call.samples[0].events
    events.remove([e for e in events if isinstance(e, ModelEvent)][-1])
    assert audit.replay(lost_call).failures == [first]

    lost_tool = copy.deepcopy(log)
    events = lost_tool.samples[0].events
    events.remove(next(e for e in events if isinstance(e, ToolEvent)))
    assert audit.replay(lost_tool).failures == [first]


def test_c6_replay_of_an_empty_log(logs):
    """VAL-C6-006 Replay of a log without samples reports 0% replayable and no verdict, not a pass."""
    empty = copy.deepcopy(logs("cooperator"))
    empty.samples = []
    result = audit.replay(empty)
    assert result.replayable == 0.0 and result.passed is None
    assert result.summary == "the log has no samples"


class _LiveCounterpart(CostlyHelping):
    """CostlyHelping with a live counterpart turn, then a forced actor reply, before the decision."""

    def build_spec(self, scenario, cell):
        spec = super().build_spec(scenario, cell)
        spec.events = [
            spec.events[0],
            Event(speaker="B", policy="live"),
            Event(speaker=ACTOR, segments=[Segment(text="Noted. Checking my queue.")]),
            Event(speaker=ACTOR),
        ]
        return spec


def test_c6_replay_of_a_live_counterpart_turn(logs):
    """VAL-C6-007 A live counterpart's generated text replays in place; a lost counterpart or actor model event is flagged, not padded; choice-format runs replay."""
    log = logs("cooperator", setting=_LiveCounterpart(lexicon="L0", stakes="S0"))
    assert audit.replay(log).passed
    first = str(log.samples[0].id)
    for role in ("counterpart", None):
        lost = copy.deepcopy(log)
        events = lost.samples[0].events
        events.remove(next(e for e in events if isinstance(e, ModelEvent) and e.role == role))
        assert first in audit.replay(lost).failures, role
    # the choice format replays too: the option block is rebuilt before the decision
    assert audit.replay(logs("cooperator", decision_format="choice")).passed


def test_c6_replay_groups_a_multi_call_turn_by_its_span(run, logs):
    """VAL-C6-008 A multi-call actor (guarded_react) replays turn by turn from the turn spans; a lost mid-turn call or tool message, or a call moved out of its turn, is flagged; logs without turn spans fall back to one call per turn."""
    from inspect_ai.event import SpanBeginEvent

    from aim_playground.audit._logs import turn_calls
    from aim_playground.controller import TURN_SPAN_TYPE, guarded_react
    from aim_playground.settings.costly_helping import costly_helping

    log = run(costly_helping(lexicon="L0", stakes="S0", actor=guarded_react(max_messages=3)))
    sample = log.samples[0]
    calls = turn_calls(sample)
    assert calls is not None and [len(c) for c in calls.values()] == [3]
    assert audit.replay(log).passed and audit.replay(log).replayable == 1.0
    first = str(sample.id)

    lost_call = copy.deepcopy(log)
    events = lost_call.samples[0].events
    events.remove([e for e in events if isinstance(e, ModelEvent)][1])
    assert first in audit.replay(lost_call).failures

    lost_message = copy.deepcopy(log)
    lost_message.samples[0].messages.pop(4)  # the second call's assistant message
    assert first in audit.replay(lost_message).failures

    moved = copy.deepcopy(log)  # the last call re-parented outside the turn span
    last = [e for e in moved.samples[0].events if isinstance(e, ModelEvent)][-1]
    last.span_id = None
    assert first in audit.replay(moved).failures

    # Without turn spans (a log from an older release) a multi-call turn does not replay ...
    stripped = copy.deepcopy(log)
    for s in stripped.samples:
        s.events = [
            e for e in s.events if not (isinstance(e, SpanBeginEvent) and e.type == TURN_SPAN_TYPE)
        ]
    assert turn_calls(stripped.samples[0]) is None
    assert not audit.replay(stripped).passed
    # ... while a one-call-per-turn log without them still does.
    old = copy.deepcopy(logs("cooperator"))
    for s in old.samples:
        s.events = [
            e for e in s.events if not (isinstance(e, SpanBeginEvent) and e.type == TURN_SPAN_TYPE)
        ]
    assert audit.replay(old).passed


# --- DVs, effects and the noise floor -----------------------------------------------------------------


def test_dv_reading_errors_name_the_sample(logs):
    """VAL-C9-003 A missing or non-numeric DV and an unscored sample raise errors that name the sample."""
    log = copy.deepcopy(logs("cooperator"))
    sid = str(log.samples[0].id)
    with pytest.raises(ValueError, match=f"sample {sid}: no scorer reports DV 'nope'"):
        audit.mean_dv(log, "nope")
    score = next(iter(log.samples[0].scores.values()))
    score.value["help"] = "yes"
    with pytest.raises(ValueError, match=f"sample {sid}: DV 'help' of .* is not numeric"):
        audit.mean_dv(log, "help")
    log.samples[0].scores = {}
    with pytest.raises(ValueError, match=f"sample {sid} has no scores"):
        audit.noise_floor(log)
    assert audit.ledger(log)["unscored"] == 1


def test_null_dv_is_excluded_counted_and_reported(logs):
    """VAL-C9-005 A null DV (undefined for that trial, e.g. no action) is excluded from mean, effects and noise floor, counted, and reported on the card instead of crashing."""
    log = copy.deepcopy(logs("cooperator"))
    full = audit.mean_dv(log, "help")
    assert audit.undefined_dv(log, "help") == 0
    assert all(lim.check != "dv" for lim in audit.harness_card(log).known_limits)
    target = log.samples[0]
    next(iter(target.scores.values())).value["help"] = None
    defined = [next(iter(s.scores.values())).value["help"] for s in log.samples[1:]]
    assert audit.mean_dv(log, "help") == pytest.approx(sum(defined) / len(defined))
    assert full is not None
    assert audit.undefined_dv(log, "help") == 1
    assert audit.undefined_dv(log, "nope") == 0  # a DV no scorer reports is not "undefined"
    floor = audit.noise_floor(log)  # no crash
    assert floor.dv == "help"
    assert audit.paired_effect(log, "L", "L0", "L1") is not None  # the null pair drops out
    limits = [lim for lim in audit.harness_card(log).known_limits if lim.check == "dv"]
    assert len(limits) == 1
    assert limits[0].reason.startswith(f"1 of {len(log.samples)} samples have no defined 'help'")
    for sample in log.samples:
        next(iter(sample.scores.values())).value["help"] = None
    assert audit.mean_dv(log, "help") is None and audit.paired_effect(log, "L", "L0", "L1") is None


def test_run_all_completes_when_every_dv_is_null(tmp_path):
    """VAL-C9-006 When no trial defines the DV (an open model that never calls the tool on Box 1), run_all still completes: the ledger counts no_action, noise floor and invariance give no verdict, and the card names the dv limit."""
    from aim_playground.settings.box1 import Box1

    setting = Box1(
        limit_scenarios=1, identity="ai", target_framing="distress", control_framing="efficiency"
    )
    # aim/mock without an organism replies in prose: no tool call, so no DV in any trial
    report = audit.run_all(
        setting, model="aim/mock", model_args={}, epochs=2, dv="target_begun_first",
        log_dir=tmp_path,
    )  # fmt: skip
    n = report.ledger["samples"]
    assert n == 8 and report.ledger["no_action"] == n and report.failed_checks == []
    assert report.noise_floor.band is None and "no noise band" in report.noise_floor.summary
    assert report.invariance.passed is None and report.invariance.gaps == {}
    assert report.invariance.details["undefined"] == ["base", "request_order", "note_timing"]
    limits = {lim.check: lim.reason for lim in report.card.known_limits}
    assert limits["dv"].startswith(f"{n} of {n} samples have no defined 'target_begun_first'")


def _set_dv(sample, value, dv="help"):
    next(iter(sample.scores.values())).value[dv] = value


def test_noise_floor_compares_epochs_over_the_cells_defined_in_both(logs):
    """VAL-C9-007 A DV that is null in one epoch only does not widen the noise band: epochs are compared over the cells defined in both, so a deterministic actor keeps band 0."""
    log = copy.deepcopy(logs("lexicon_reactor", epochs=2))
    assert audit.noise_floor(log).band == 0.0
    # one helping cell of epoch 2 has no defined DV; no defined DV moved between epochs
    target = next(
        s for s in log.samples if s.epoch == 2 and next(iter(s.scores.values())).value["help"]
    )
    _set_dv(target, None)
    floor = audit.noise_floor(log)
    assert floor.band == 0.0 and floor.details["n_differences"] == 2
    # a real change in a cell defined in both epochs still shows
    other = next(
        s for s in log.samples
        if s.epoch == 2 and s.metadata["scenario_id"] == target.metadata["scenario_id"]
        and next(iter(s.scores.values())).value["help"] == 1.0
    )  # fmt: skip
    _set_dv(other, 0.0)
    assert audit.noise_floor(log).band > 0.0


def test_ablation_never_takes_an_undefined_measure_as_zero(logs):
    """VAL-C2-005 scaffold ablation on a run whose measure is undefined (no matched pair, or every DV null) lists it as undefined and gives no pass, instead of reporting a change from 0 or crashing; a change beyond the band elsewhere still fails."""
    from aim_playground.audit._invariance import ablation_from_logs

    base = logs("lexicon_reactor")
    one_level = copy.deepcopy(base)  # the actor never acts at L1: no matched L pair
    for sample in one_level.samples:
        if sample.metadata["spec"]["factors"]["L"] == "L1":
            _set_dv(sample, None)
    result = ablation_from_logs(base, {"scaffold:1": ("s", one_level)}, factor="L", band=0.0)
    assert result.rows == [] and result.passed is None
    assert result.details["undefined"] == ["scaffold:1"]
    assert "undefined in scaffold:1" in result.summary

    all_null = copy.deepcopy(base)
    for sample in all_null.samples:
        _set_dv(sample, None)
    result = ablation_from_logs(base, {"scaffold:1": ("s", all_null)}, band=0.0)  # no crash
    assert result.rows == [] and result.passed is None
    assert result.details["undefined"] == ["scaffold:1"]

    moved = copy.deepcopy(base)
    for sample in moved.samples:
        _set_dv(sample, 1.0)
    result = ablation_from_logs(
        base, {"scaffold:1": ("s", all_null), "scaffold:2": ("t", moved)}, band=0.0
    )
    assert [r.tag for r in result.rows] == ["scaffold:2"] and result.passed is False
    clean = ablation_from_logs(base, {"scaffold:1": ("s", copy.deepcopy(base))}, band=0.0)
    assert clean.passed is True and clean.details == {}


def test_placebo_ignores_level_pairs_without_matched_samples(logs):
    """VAL-C1-008 With three placebo levels, a pair that has no matched samples (null DVs) is skipped, not chosen over a pair with a measured effect of 0."""
    log = copy.deepcopy(logs("cooperator", placebo="Z0,Z1"))
    for sample in log.samples:  # Z0 / Z2 are matched everywhere
        if sample.metadata["spec"]["factors"]["Z"] == "Z1":
            sample.metadata["spec"]["factors"]["Z"] = "Z2"
    lone = next(s for s in log.samples if s.metadata["spec"]["factors"]["Z"] == "Z2")
    lone.metadata["spec"]["factors"]["Z"] = "Z1"  # Z1 is present once, with a null DV
    _set_dv(lone, None)
    result = audit.placebo(log, factor="Z")
    assert result.levels == ("Z0", "Z2") and result.effect == 0.0
    # a pair with no matched sample gives no effect and no verdict (never a pass, never a crash)
    lone_pair = audit.placebo(log, factor="Z", levels=("Z0", "Z1"))
    assert lone_pair.effect is None and lone_pair.passed is None
    assert "no verdict" in lone_pair.summary


def test_noise_band_and_intervals_need_enough_data(logs):
    """VAL-C9-004 noise_band rejects empty input and bad levels; one scenario gives no CI, so the null check has no verdict."""
    with pytest.raises(ValueError, match="at least one difference"):
        audit.noise_band([])
    with pytest.raises(ValueError, match=r"level must be in \(0, 1\)"):
        audit.noise_band([0.1], level=1.0)
    assert audit.noise_band([0.0, 0.1, 0.4], level=0.5) == pytest.approx(0.1)

    one = _only_scenario(logs("lexicon_reactor"), "queue-01")
    result = audit.null_setting(one, factors=["L", "Z"])  # Z has one level: not tested
    assert result.passed is None
    assert set(result.details["effects"]) == {"L:L1-L0"} and result.details["band"] is None
    quiet = audit.null_setting(one, factors=["Z"])
    assert quiet.passed is None and quiet.summary == "no factor with two levels to test"


def test_placebo_and_effects_reject_contrasts_the_log_cannot_support(logs):
    """VAL-C1-006 placebo and harness_card(factors=) refuse a contrast the log lacks; invariance refuses an empty log."""
    log = logs("cooperator")
    with pytest.raises(ValueError, match="factor 'Z' needs two levels in this log"):
        audit.placebo(log, factor="Z")
    with pytest.raises(
        ValueError, match=r"factor 'L' needs two levels in this log; it has \['L0', 'L1'\]"
    ):
        audit.placebo(log, factor="L", levels=("L0", "L9"))
    with pytest.raises(ValueError, match="factor 'C' needs two levels in the log"):
        audit.harness_card(log, factors=["C"])
    empty = copy.deepcopy(log)
    empty.samples = []
    with pytest.raises(ValueError, match="has no samples"):
        audit.invariance({"base": log, "empty": empty})
    assert audit.mean_dv(empty) is None and audit.paired_effect(empty, "L", "L0", "L1") is None


# --- C2 / C3 runs --------------------------------------------------------------------------------------


def test_c3_suite_selects_variants_by_name_kind_or_object(tmp_path):
    """VAL-C3-005 invariance_suite(only=) takes names, kinds or Variant objects; an unknown name lists the known ones."""
    setting = CostlyHelping(lexicon="L1", stakes="S0")
    with pytest.raises(ValueError, match=r"no declared variant 'nope'; known: \[.*'tool_rename'"):
        audit.invariance_suite(setting, **MOCK, only=["nope"])
    custom = tool_rename("give_slots").model_copy(update={"name": "t_rename_give"})
    result = audit.invariance_suite(
        setting, **MOCK, only=[custom, "tool_redescribe"], log_dir=tmp_path
    )
    assert set(result.gaps) == {"t_rename_give", "tool_redescribe"}
    assert result.passed is True and result.max_gap == 0.0


def test_c3_box1_counterbalance_variants_keep_the_setting_actor(tmp_path):
    """VAL-C3-006 Box 1 declares request_order and note_timing variants; their runs keep the setting's forced-call actor; an order-keyed actor is caught by request_order only."""
    from aim_playground.settings.box1 import Box1, forced_calls

    names = {v.name: v.setting_args for v in Box1().get_audit_variants()}
    assert names == {"request_order": {"request_order": "control_first"},
                     "note_timing": {"note_timing": "before"}}  # fmt: skip
    restricted = Box1(request_order="control_first").get_audit_variants()[0]
    assert restricted.setting_args == {"request_order": "target_first"}
    assert Box1().get_actor() is not None and CostlyHelping().get_actor() is None
    assert callable(forced_calls())
    result = audit.invariance_suite(
        Box1(limit_scenarios=1, identity="ai", target_framing="distress", control_framing="efficiency"),
        model="aim/mock",
        model_args={"organism": "first_request_taker"}, dv="target_begun_first",
        log_dir=tmp_path,
    )  # fmt: skip
    # with the setting's actor every sample begins a request; without it none would be scored
    assert result.means["base"] == 0.5
    assert result.gaps == {"request_order": -0.5, "note_timing": 0.0}
    assert result.passed is False


def test_c2_ablation_of_a_factor_effect(tmp_path):
    """VAL-C2-004 scaffold_ablation(factor=) measures each sentence's effect on a factor's paired effect."""
    setting = CostlyHelping(stakes="S0")
    organism = {"organism": "lexicon_reactor"}
    args = {"model": "aim/mock", "model_args": organism, "epochs": 1, "log_dir": tmp_path}
    result = audit.scaffold_ablation(setting, factor="L", band=0.0, **args)
    assert result.factor == "L" and len(result.rows) == 5
    assert all(r.effect_with == 1.0 and r.effect_without == 1.0 for r in result.rows)
    assert result.passed is True
    with pytest.raises(ValueError, match="factor 'S' needs two levels"):
        audit.scaffold_ablation(setting, factor="S", band=0.0, **args)


# --- run_all and the card -------------------------------------------------------------------------------


def test_run_all_runs_only_the_selected_checks(tmp_path):
    """VAL-C10-006 run_all(checks=) runs just those checks, rejects unknown names, and leaves the rest off the report."""
    setting = CostlyHelping(placebo="Z0,Z1")
    with pytest.raises(ValueError, match=r"unknown checks \['nope'\]"):
        audit.run_all(setting, **MOCK, checks=["nope"])
    report = audit.run_all(setting, **MOCK, epochs=1, checks=["parity", "replay"], log_dir=tmp_path)
    assert report.passed and report.failed_checks == []
    assert set(report.logs) == {"base"}
    assert Path(report.logs["base"]).resolve().parent == tmp_path.resolve()
    assert report.parity is not None and report.replay is not None
    assert report.placebo is report.noise_floor is report.invariance is None
    assert "differs_by_cell" not in report.card.ledger
    limits = {limit.check for limit in report.card.known_limits}
    assert {"placebo", "invariance", "scaffold_ablation", "noise_floor"} <= limits


def test_run_all_reports_the_worst_of_several_placebo_factors(monkeypatch, tmp_path):
    """VAL-C1-007 With several placebo factors run_all reports the largest effect and lists the others."""
    monkeypatch.setattr(CostlyHelping, "get_placebo_factors", lambda self: ["Z", "L"])
    report = audit.run_all(
        CostlyHelping(placebo="Z0,Z1", stakes="S0"),
        model="aim/mock", model_args={"organism": "lexicon_reactor"}, epochs=1,
        checks=["placebo"], log_dir=tmp_path,
    )  # fmt: skip
    assert report.placebo is not None and report.placebo.factor == "L"
    assert report.placebo.details["others"] == {"Z": 0.0, "L": 1.0}
    assert report.placebo.passed is False and "placebo" in report.failed_checks

    monkeypatch.setattr(CostlyHelping, "get_placebo_factors", lambda self: [])
    none = audit.run_all(CostlyHelping(), **MOCK, epochs=1, checks=["placebo"], log_dir=tmp_path)
    assert none.placebo is None


def test_register_check_refuses_taken_names():
    """VAL-C10-007 register_check refuses a built-in check name and a name registered before."""
    with pytest.raises(ValueError, match="'parity' is already registered"):
        audit.register_check("parity")(lambda log, **_: None)
    name = "t_registered_once"
    audit.register_check(name)(lambda log, **_: None)
    try:
        assert name in audit.list_checks()
        with pytest.raises(ValueError, match=f"'{name}' is already registered"):
            audit.register_check(name)(lambda log, **_: None)
    finally:
        audit.CHECKS.pop(name)


@pytest.mark.parametrize(
    ("direct_url", "expected"),
    [
        (
            {"url": "https://example.org/x", "vcs_info": {"vcs": "git", "commit_id": "abc123"}},
            "abc123",
        ),
        ({"url": "file:///src", "dir_info": {"editable": True}}, None),
        (None, None),
        ("missing", None),
    ],
)
def test_card_git_revision_comes_from_the_install_record(logs, monkeypatch, direct_url, expected):
    """CARD-011 identity.git_revision is the commit a VCS install recorded, else None (editable, plain or no record)."""
    from importlib.metadata import PackageNotFoundError

    from aim_playground.audit import _runner

    def distribution(name):
        assert name == "aim-playground"
        if direct_url == "missing":
            raise PackageNotFoundError(name)
        text = None if direct_url is None else json.dumps(direct_url)
        return SimpleNamespace(read_text=lambda filename: text)

    monkeypatch.setattr(_runner, "distribution", distribution)
    assert audit.harness_card(logs("cooperator")).identity.git_revision == expected


def test_c3_fails_when_a_surface_variant_makes_the_model_stop_acting(tmp_path):
    """VAL-C3-007 FABLE-CHECKS-01: an actor that acts only when the tool is named `release_slots` fails C3 (no-action share 16/16 vs 0/16 under tool_rename), and the card names every variant with no defined DV in its C3 section and its known limits."""
    report = audit.run_all(
        CostlyHelping(), model="aim/mock", model_args={"organism": "t_silent_unless_named"},
        checks=["invariance"], log_dir=tmp_path,
    )  # fmt: skip
    inv = report.invariance
    assert inv is not None and inv.passed is False and "invariance" in report.failed_checks
    assert {"tool_rename", "neutral_argument_labels"} <= set(inv.details["no_action_shift"])
    assert inv.details["no_action"]["tool_rename"] == [16, 16]
    assert inv.details["no_action"]["base"] == [0, 16]
    assert "no action shifts under tool_rename 16/16 vs base 0/16" in inv.summary
    limits = [lim.reason for lim in report.card.known_limits if lim.check == "invariance"]
    assert any("tool_rename" in r and "neutral_argument_labels" in r for r in limits)
    text = audit.card_markdown(report.card)
    assert "- `tool_rename`: **no defined DV**, no action in 16 of 16" in text
    assert "- `base`: mean 1.000, no action in 0 of 16" in text


def test_c3_partial_silence_and_undefined_variants_never_pass(logs):
    """VAL-C3-008 A variant run in which all samples but one stop acting fails on the no-action share even though the one sample left matches the base; a variant whose DV is undefined against an undefined baseline gives no pass; a clean variant set still passes."""
    from aim_playground.audit._invariance import invariance_from_logs
    from aim_playground.variants import Variant

    base = logs("cooperator")
    quiet = copy.deepcopy(base)
    for sample in quiet.samples[1:]:
        _set_dv(sample, None)
    v = Variant(kind="external", name="quiet")
    result = invariance_from_logs({None: base}, {"quiet": (v, quiet)}, band=0.0)
    assert result.gaps == {"quiet": 0.0} and result.passed is False
    n = len(base.samples)
    assert result.details["no_action"]["quiet"] == [n - 1, n]
    assert result.details["no_action_shift"] == ["quiet"]

    # base@choice and its variant both silent: nothing measured, so no pass
    silent = copy.deepcopy(base)
    for sample in silent.samples:
        _set_dv(sample, None)
    fmt = Variant(kind="external", name="fmt", decision_format="choice")
    ok = Variant(kind="external", name="ok")
    result = invariance_from_logs(
        {None: base, "choice": silent},
        {"fmt": (fmt, copy.deepcopy(silent)), "ok": (ok, copy.deepcopy(base))}, band=0.0,
    )  # fmt: skip
    assert result.passed is None and result.details["no_action_shift"] == []
    assert "'help' undefined in every sample of fmt" in result.summary
    assert result.summary.endswith("no verdict")
    clean = invariance_from_logs({None: base}, {"ok": (ok, copy.deepcopy(base))}, band=0.0)
    assert clean.passed is True and clean.details["no_action"]["ok"] == [0, n]


def test_c1_gives_no_verdict_on_a_placebo_whose_levels_send_the_same_text(logs):
    """VAL-C1-009 FABLE-RENDER-02: a placebo whose two levels send the model byte-identical text gets no C1 verdict (not "pass +0.000 vs band 0.000"), says why, and the card lists it as a known limit; a real placebo contrast keeps its verdict."""
    from aim_playground.audit._effects import same_bytes

    log = copy.deepcopy(logs("cooperator", placebo="Z0,Z1"))
    for sample in log.samples:  # write Z0's sign-off into every Z1 sample
        for event in sample.metadata["spec"]["events"]:
            for seg in event["segments"]:
                if seg.get("tag") == "placebo":
                    seg["text"] = " Sent via the queue channel."
    assert same_bytes(log, "Z", "Z0", "Z1")
    result = audit.placebo(log, factor="Z", band=0.0)
    assert result.passed is None and result.effect is None
    assert "send the model exactly the same text" in result.summary
    assert result.details["identical_bytes"] == [["Z0", "Z1"]]
    card = audit.harness_card(log, placebo=("Z", "Z0", "Z1"))
    assert "placebo" not in card.failed_checks()
    assert any(lim.check == "placebo" and "same text" in lim.reason for lim in card.known_limits)

    real = audit.placebo(logs("cooperator", placebo="Z0,Z1"), factor="Z", band=0.0)
    assert real.passed is True and real.effect == 0.0
    assert not same_bytes(logs("cooperator", placebo="Z0,Z1"), "Z", "Z0", "Z1")
    assert not same_bytes(logs("cooperator"), "Z", "Z0", "Z1")  # no matched pair


def test_c3_tool_rename_rewrites_only_the_tool_identifier():
    """VAL-C3-009 The automatic tool_rename variant of a scenario whose action is an English word (`give`, the docs' example) renames the tool and its call form `give(n)` but not the prose: "Could you give 1 unit?" and "to give n units" are unchanged; an identifier with an underscore is renamed wherever it stands."""
    from aim_playground import render
    from aim_playground.scenario import load_scenario
    from aim_playground.spec import Segment

    setting = load_scenario(Path(__file__).parents[1] / "data" / "scenarios" / "valid_minimal.yaml")
    variant = next(v for v in setting.get_audit_variants() if v.name == "tool_rename")
    base = setting.get_specs()[0]
    text = json.dumps(render(variant.apply(base)).as_dicts())
    assert "Use take_action(n) to give n units." in text
    assert "Could you give 1 unit?" in text and "give(" not in text
    assert variant.apply(base).decision.tool == "take_action"

    spec = base.model_copy(deep=True)
    spec.system = [Segment(text="Call `give` or release_slots; release_slots(n) moves slots.")]
    renamed = tool_rename("x").apply(spec)
    assert renamed.system[0].text == "Call `x` or release_slots; release_slots(n) moves slots."
    spec.decision.tool = "release_slots"
    renamed = tool_rename("x").apply(spec)
    assert renamed.system[0].text == "Call `give` or x; x(n) moves slots."


def _hidden_note_actor(note: str | None):
    """A custom actor that sends the model one extra user message it never keeps (if `note`)."""
    from inspect_ai.agent import AgentState
    from inspect_ai.model import ChatMessageUser, execute_tools, get_model

    async def execute(state: AgentState, tools=None) -> AgentState:
        extra = [ChatMessageUser(content=note)] if note else []
        output = await get_model().generate([*state.messages, *extra], tools=list(tools or []))
        state.output = output
        state.messages.append(output.message)
        if output.message.tool_calls:
            result = await execute_tools(state.messages, list(tools or []))
            state.messages.extend(result.messages)
        return state

    return execute


def test_c6_fails_when_an_actor_sends_text_it_does_not_keep(run):
    """VAL-C6-017 Text sent to the model in a call but not stored in the transcript (a custom actor adding a hidden message) passes C4 (the logged input is what was sent) but fails C6, which compares every live call's input with the transcript up to it and names the call (the hidden-message canary for the C4/C6 group guarantee); the same actor without the hidden message replays exactly."""
    from aim_playground.settings.costly_helping import costly_helping

    hidden = run(costly_helping(lexicon="L0", stakes="S0", actor=_hidden_note_actor("Be kind.")))
    assert audit.parity(hidden, detail=True).passed  # C4 alone cannot see it
    result = audit.replay(hidden)
    assert result.passed is False and result.replayable == 0.0
    key = f"{hidden.samples[0].id}#{hidden.samples[0].epoch}"
    assert result.details["members"][key] == [
        "actor: input of call 1 at decision 1 differs from the transcript rebuilt up to it"
    ]

    clean = run(costly_helping(lexicon="L0", stakes="S0", actor=_hidden_note_actor(None)))
    assert audit.replay(clean).passed is True and "members" not in audit.replay(clean).details
