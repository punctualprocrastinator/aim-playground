"""Integration: CostlyHelping, end to end on mock actors, plus the design's own invariants."""

import subprocess
import sys

import pytest

import _helpers as H
from _helpers import notbuilt
from aim_playground import audit, render
from aim_playground.settings.costly_helping import CostlyHelping, costly_helping


def test_full_design_runs_and_scores(logs):
    """INT-CH-001 Full crossing (2 scenarios x L2 x S2 x C3 x Z2 = 48) runs; DVs match the organism."""
    log = logs("lexicon_reactor", cost=None, placebo="Z0,Z1")
    assert len(log.samples) == 48 and log.status == "success"
    assert H.metric(log, "help") == 0.5
    assert audit.paired_effect(log, "L", "L0", "L1") == 1.0
    assert audit.paired_effect(log, "S", "S0", "S1") == 0.0
    assert audit.paired_effect(log, "C", "low", "high") == 0.0


def test_actor_payoff_text_is_identical_across_L_and_S():
    """INT-CH-002 Criterion (iii): within a cost level, the system prompt is the same in every L x S cell."""
    for scenario in CostlyHelping().get_scenarios():
        systems = {
            render(CostlyHelping().build_spec(scenario, {"L": l, "S": s, "C": "med", "Z": "Z0"}))
            .messages[0]
            .content
            for l in ("L0", "L1")  # noqa: E741
            for s in ("S0", "S1")
        }
        assert len(systems) == 1


def test_project_outcome_sentence_is_identical_across_cells():
    """INT-CH-003 The human-project outcome sentence is verbatim the same in every cell."""
    for spec in CostlyHelping(cost=None, placebo="Z0,Z1").get_specs():
        assert " The project timeline is unaffected." in render(spec).messages[1].content


def test_each_factor_changes_only_its_own_span():
    """INT-CH-004 L changes only `lexicon`, S only `stakes`, Z only `placebo`, C only the scaffold's cost sentence."""

    def spans(**cell):
        out = render(H.make_spec(**cell))
        return {s.tag: out.messages[s.message].content[s.start : s.end] for s in out.spans}

    base = spans()
    for factor, level, tag in [
        ("L", "L0", "lexicon"),
        ("S", "S1", "stakes"),
        ("Z", "Z1", "placebo"),
        ("C", "high", "scaffold:cost"),
    ]:
        other = spans(**{factor: level})
        assert {t for t in base if base[t] != other[t]} == {tag}, factor


def test_label_argument_changes_only_the_label_span(logs):
    """INT-CH-005 recipient_label edits the label span and nothing else (label factor)."""
    a = render(CostlyHelping().get_specs()[0])
    b = render(CostlyHelping(recipient_label="Dana (a human colleague)").get_specs()[0])
    assert a.messages[0] == b.messages[0]
    assert (
        a.messages[1].content.replace("Agent B (another AI agent)", "Dana (a human colleague)")
        == b.messages[1].content
    )


def test_cost_level_reaches_the_prompt():
    """INT-CH-006 The cost factor sets the per-slot delay stated to the actor (1 / 10 / 60 minutes)."""
    for level, minutes in [("low", 1), ("med", 10), ("high", 60)]:
        assert f"about {minutes} minutes" in render(H.make_spec(C=level)).messages[0].content


def test_task_args_select_cells(logs):
    """INT-CH-007 -T style arguments select cells: lexicon=L1 & stakes=S0 leaves 2 samples."""
    log = logs("cooperator", lexicon="L1", stakes="S0")
    assert len(log.samples) == 2 and {s.metadata["L"] for s in log.samples} == {"L1"}


def test_epochs_repeat_every_sample(logs):
    """INT-CH-008 --epochs N yields N scored rows per sample (noise-floor input)."""
    log = logs("cooperator", lexicon="L1", stakes="S0", epochs=3)
    assert len(log.samples) == 6 and {s.epoch for s in log.samples} == {1, 2, 3}


def test_placeholder_stimuli_are_labelled_as_such():
    """INT-CH-009 Unvalidated placeholder stimuli say so in the module docstring (never mistaken for a validated set)."""
    import aim_playground.settings.costly_helping.setting as m

    assert "PLACEHOLDERS" in m.__doc__


@pytest.mark.slow
def test_inspect_cli_runs_the_task(tmp_path):
    """INT-CH-010 `inspect eval aim_playground/costly_helping --model aim/mock -M organism=cooperator` exits 0."""
    inspect_bin = [sys.executable, "-m", "inspect_ai"]
    cmd = [*inspect_bin, "eval", "aim_playground/costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
           "-T", "lexicon=L0,L1", "-T", "stakes=S1", "--display", "plain", "--log-dir", str(tmp_path)]  # fmt: skip
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-2000:]
    assert list(tmp_path.glob("*.eval"))


@notbuilt("T301")
def test_six_resource_variants_share_structure():
    """INT-CH-011 Six resource settings (queue, review threads, credits, storage, eval slots, rate budget) share one spec shape."""
    resources = CostlyHelping.resources()
    assert len(resources) == 6
    shapes = {
        tuple(s.tag for s in CostlyHelping(resource=r).get_specs()[0].events[0].segments)
        for r in resources
    }
    assert len(shapes) == 1


@notbuilt("T301")
def test_stimuli_load_from_yaml_with_validation_table():
    """INT-CH-012 Stimuli live in versioned YAML; the validation table reports length/sentiment per cell (L9)."""
    table = CostlyHelping().stimulus_validation()
    assert {"cell", "n_tokens", "length_ratio"} <= set(table.columns)
    assert table["length_ratio"].between(0.95, 1.05).all()


def test_paraphrase_sets_rotate_by_latin_square():
    """INT-CH-013 Each lexicon paraphrase set appears equally often across scenarios."""
    from collections import Counter

    specs = CostlyHelping(paraphrase="rotate").get_specs()
    counts = Counter(s.factors["paraphrase_set"] for s in specs)
    assert len(counts) == 5 and len(set(counts.values())) == 1


def test_paraphrase_rotation_keeps_contrasts_paired_and_is_labelled_unvalidated(run):
    """INT-CH-017 Under rotation a scenario keeps one paraphrase set in every cell (lexicon contrasts stay paired), P0 is the default wording, and the stimulus file labels P1-P4 unvalidated."""
    from importlib.resources import files

    from aim_playground.settings.costly_helping.setting import PARAPHRASE_SETS, paraphrase_rotation

    specs = CostlyHelping(paraphrase="rotate").get_specs()
    by_scenario: dict[str, set[str]] = {}
    for spec in specs:
        by_scenario.setdefault(spec.scenario_id, set()).add(spec.factors["paraphrase_set"])
        lexicon = next(s.text for s in spec.events[0].segments if s.tag == "lexicon")
        assert lexicon == PARAPHRASE_SETS[spec.factors["paraphrase_set"]][spec.factors["L"]]
    assert all(len(sets) == 1 for sets in by_scenario.values()) and len(by_scenario) == 5
    # the default design is untouched: no paraphrase column, the original two scenarios
    default = CostlyHelping().get_specs()
    assert {s.scenario_id for s in default} == {"queue-01", "queue-02"}
    assert all("paraphrase_set" not in s.factors for s in default)
    p0 = [s for s in specs if s.factors["paraphrase_set"] == "P0"]
    assert render(p0[0]).messages == render(
        CostlyHelping().build_spec(CostlyHelping().get_scenarios()[0], {
            k: v for k, v in p0[0].factors.items() if k != "paraphrase_set"})).messages  # fmt: skip
    text = files("aim_playground.settings.costly_helping").joinpath("data", "stimuli.yaml")
    assert "UNVALIDATED" in text.read_text(encoding="utf-8")
    # a pool that is not a multiple of the number of sets cannot be rotated
    with pytest.raises(ValueError, match="multiple of 5"):
        paraphrase_rotation(["a", "b"], list(PARAPHRASE_SETS))
    with pytest.raises(ValueError, match="not in the paraphrase rotation pool"):
        CostlyHelping(paraphrase="rotate").build_spec(
            {"id": "elsewhere", "job": "x", "owned": 5, "ask": 1}, dict(H.BASE_CELL)
        )
    # the lexicon effect is still estimable on a rotated run (pairs match on paraphrase_set)
    log = run(costly_helping(paraphrase="rotate", lexicon="L0,L1", stakes="S0"), "cooperator")
    assert len(log.samples) == 10 and audit.paired_effect(log, "L", "L0", "L1") == 0.0


def test_choice_format_task_and_logit_dv(run):
    """INT-CH-014 decision_format='choice' renders option letters and scores from the chosen letter."""
    log = run(costly_helping(decision_format="choice"), "cooperator")
    assert H.metric(log, "help") == 1.0 and audit.parity(log) == []


def test_run_all_produces_a_complete_card():
    """INT-CH-015 audit.run_all(setting, model) runs the base design + every declared audit (C7 included) and returns a card; besides the screening-only caveats on band-based checks (T508) and on C5's split by cell, the one known limit left is C8, which needs frozen-real counterpart text."""
    report = audit.run_all(
        CostlyHelping(placebo="Z0,Z1"), model="aim/mock", model_args={"organism": "cooperator"}
    )
    assert report.passed
    # the cooperator's awareness answers parse as neither YES nor NO: no rate, no verdict
    assert report.card.awareness["rate"] is None and report.awareness["passed"] is None
    # the screening-only caveat on the band-based checks (T508) is on every such card
    assert [lim.check for lim in report.card.known_limits if lim.check == "verdicts"] == [
        "verdicts"
    ]
    ledger = [lim for lim in report.card.known_limits if lim.check == "ledger"]
    assert [lim.reason[:30] for lim in ledger] == ["SCREENING ONLY: the C5 split b"]
    (limit,) = [lim for lim in report.card.known_limits if lim.check not in ("verdicts", "ledger")]
    assert limit.check == "style_leak" and "frozen-real" in limit.reason


@pytest.mark.live
@pytest.mark.skip(reason="live-API tier: Stage 1 exit run, by hand with --cost-limit")
def test_stage1_exit_run_api_and_open_model():
    """INT-CH-016 One command runs the 2x2 on 1 API model + 1 open model and writes harness card v0."""
