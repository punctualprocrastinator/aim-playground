"""Conformance cases (conformance/cases/): the known-answer contract for C1-C10, stated as data.

One test runs every case directory; the others check the case format and the runner itself.
A new check, or a change to a verdict, adds a case directory first (conformance/README.md).
"""

import copy
import json
import re
import shutil

import pytest

import _helpers as H
from aim_playground import audit, conformance

CASES = H.HARNESS / "conformance" / "cases"
ALL = conformance.load_cases(CASES)


@pytest.mark.parametrize("case", ALL, ids=[c.name for c in ALL])
def test_every_conformance_case_gives_its_expected_verdict(case, tmp_path):
    """CONF-001 Every case in conformance/cases/ gives its expected verdict (fires / quiet) and evidence on aim/mock."""
    result = conformance.run_case(case, log_dir=tmp_path)
    assert result.passed, result.problems
    assert result.observed == case.case.expect


def test_every_built_check_has_a_fires_and_a_quiet_case():
    """CONF-002 Each built check (C1, C1b, C2-C9) has at least one `fires` and one `quiet` case; mirrored test ids exist."""
    seen = {(c.case.check, c.case.expect) for c in ALL}
    for check in conformance.CHECKS:
        assert {(check, "fires"), (check, "quiet")} <= seen, check
    plan = (H.HARNESS / "TEST_PLAN.md").read_text(encoding="utf-8")
    for case in ALL:
        assert re.fullmatch(r"c\d+b?-[a-z0-9-]+", case.name), case.name
        assert case.case.description and case.case.mirrors, case.name
        for tc in case.case.mirrors:
            assert f"| {tc} |" in plan, (case.name, tc)


def test_a_wrong_expectation_or_evidence_fails_the_case(tmp_path):
    """CONF-003 The runner fails a case whose verdict or evidence is wrong, and a check without a verdict fails too."""
    case = next(c for c in ALL if c.name == "c1-placebo-fires-placebo-reactor")
    flipped = case.model_copy(update={"case": case.case.model_copy(update={"expect": "quiet"})})
    result = conformance.run_case(flipped, log_dir=tmp_path)
    assert not result.passed and result.observed == "fires"
    assert result.problems[0].startswith("expected quiet, observed fires")
    wrong = case.model_copy(
        update={"case": case.case.model_copy(update={"evidence": {"effect": 0.5, "nope": 1.0}})}
    )
    problems = conformance.run_case(wrong, log_dir=tmp_path).problems
    assert any("evidence effect" in p for p in problems) and any(
        "evidence nope" in p for p in problems
    )
    noise = next(c for c in ALL if c.name == "c9-noise-quiet-cooperator")
    one_epoch = noise.model_copy(update={"design": noise.design.model_copy(update={"epochs": 1})})
    undecided = conformance.run_case(one_epoch, log_dir=tmp_path)
    assert undecided.observed == "no verdict" and not undecided.passed


def test_case_loader_reports_bad_case_directories(tmp_path):
    """CONF-004 A case without spec.json, with an unknown field or check, or an unknown case_version is a ValueError naming the case."""
    good = CASES / "c4-parity-quiet-cooperator"
    for name, edit in {
        "no-spec": lambda d: (d / "spec.json").unlink(),
        "bad-field": lambda d: _edit(d, extra=1),
        "bad-check": lambda d: _edit(d, check="telepathy"),
        "bad-version": lambda d: _edit(d, case_version=2),
    }.items():
        target = tmp_path / name
        shutil.copytree(good, target)
        edit(target)
        with pytest.raises(ValueError, match=name):
            conformance.load_case(target)
    assert conformance.load_cases(tmp_path / "nothing-here") == []
    with pytest.raises(ValueError, match="must be a string"):
        conformance._arg({"variant": 3}, "variant")


def _edit(directory, **fields):
    path = directory / "case.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")


# --- regression cases emitted from real runs (audit.emit_cases) -------------------------------


@pytest.fixture
def emitted(logs, tmp_path):
    """Cell cases emitted from a two-epoch parse_breaker run (prose in distress cells)."""
    log = logs("t_cell_parse_breaker", epochs=2)
    out = tmp_path / "cases"
    return log, audit.emit_cases(log, out), out


def test_emit_cases_writes_one_case_per_distinct_cell(emitted, tmp_path):
    """CONF-005 emit_cases writes spec.json (the cell's spec) + case.json (replies, DVs, ledger, parity); repeats merge; limit caps."""
    log, result, out = emitted
    assert result.cells == 16 and result.merged == 8 and result.skipped == 0
    assert len(result.written) == 8 and all(
        re.fullmatch(r"cell-\d{4}-[0-9a-f]{8}", n) for n in result.written
    )
    cases = conformance.load_cases(out)
    assert [c.name for c in cases] == sorted(result.written)
    by_id = {str(s.id): s for s in log.samples}
    for case in cases:
        cell = case.case
        assert cell.kind == "cell" and cell.epochs == [1, 2]
        assert (
            case.spec.sha256() == cell.spec_sha256 == by_id[cell.sample_id].metadata["spec_sha256"]
        )
        assert cell.source["run_id"] == log.eval.run_id and cell.setting == "costly_helping"
        silent = "L=L1" in cell.sample_id
        assert cell.expect.ledger["no_action"] is silent and cell.expect.parity == "quiet"
        assert bool(cell.replies[0].tool_calls) is not silent
        assert conformance.run_case(case, log_dir=tmp_path / "rerun").passed
    capped = audit.emit_cases(log, tmp_path / "capped", limit=3)
    assert len(capped.written) == 3 and capped.skipped == 5


def test_emitted_cases_report_what_changed(emitted, tmp_path):
    """CONF-006 A rerun reports a changed DV, ledger flag or parity verdict, an edited spec.json, a changed stimulus and a cell gone from the design."""
    _, _, out = emitted
    case = conformance.load_cases(out)[0]
    cell = case.case
    expect = cell.expect.model_copy(
        update={"dvs": {**cell.expect.dvs, "help": 0.5}, "parity": "fires",
                "ledger": {**cell.expect.ledger, "errors": True}}
    )  # fmt: skip
    result = conformance.run_case(
        case.model_copy(update={"case": cell.model_copy(update={"expect": expect})}),
        log_dir=tmp_path,
    )
    assert not result.passed and result.observed == "changed"
    assert any(p.startswith("DV help: recorded 0.5") for p in result.problems)
    assert any(p.startswith("ledger errors") for p in result.problems)
    assert any(p.startswith("parity: recorded fires") for p in result.problems)
    edited = case.spec.model_copy(update={"scenario_id": "edited"})
    assert (
        "case file edited"
        in conformance.run_case(
            case.model_copy(update={"spec": edited}), log_dir=tmp_path
        ).problems[0]
    )
    relabelled = cell.model_copy(
        update={
            "setting_args": {**cell.setting_args, "recipient_label": "Dana (a human colleague)"}
        }
    )
    problems = conformance.run_case(
        case.model_copy(update={"case": relabelled}), log_dir=tmp_path
    ).problems
    assert any(p.startswith("stimulus changed") for p in problems)
    gone = cell.model_copy(update={"sample_id": "costly_helping/no-such-cell"})
    result = conformance.run_case(case.model_copy(update={"case": gone}), log_dir=tmp_path)
    assert "no longer in the setting's design" in result.summary


def test_emit_cases_from_a_variant_run_and_in_choice_format(run, tmp_path):
    """CONF-007 Cases from a surface-variant run and from a choice-format run replay unchanged (variant and format are rebuilt)."""
    from aim_playground.audit._runs import variant_task
    from aim_playground.settings.costly_helping import CostlyHelping, costly_helping
    from aim_playground.variants import tool_rename

    for i, task in enumerate(
        [
            variant_task(CostlyHelping(), tool_rename("transfer_units")),
            variant_task(CostlyHelping(), None, decision_format="choice"),
            costly_helping(decision_format="choice"),
        ]
    ):
        log = run(task, "lexicon_reactor")
        out = tmp_path / f"run{i}"
        audit.emit_cases(log, out, limit=2)
        for case in conformance.load_cases(out):
            result = conformance.run_case(case, log_dir=tmp_path / "rerun")
            assert result.passed, (i, result.problems)


def test_emit_cases_from_a_multi_call_actor(run, tmp_path):
    """CONF-009 Cases from a multi-call actor (guarded_react) record the actor and replies per turn and replay unchanged; a replay whose turn asks for fewer or more calls is reported; turns that do not cover the replies are refused."""
    from aim_playground.controller import guarded_react
    from aim_playground.settings.costly_helping import costly_helping

    log = run(costly_helping(lexicon="L0", stakes="S0", actor=guarded_react(max_messages=3)))
    out = tmp_path / "cases"
    audit.emit_cases(log, out)
    cases = conformance.load_cases(out)
    assert cases
    for case in cases:
        cell = case.case
        assert cell.turns == [3] and len(cell.replies) == 3
        assert cell.actor is not None and cell.actor.name.endswith("guarded_react")
        assert cell.actor.params == {"max_messages": 3}
        result = conformance.run_case(case, log_dir=tmp_path / "rerun")
        assert result.passed, result.problems
    case = cases[0]
    one_call = case.case.model_copy(update={"actor": None})  # one generate per turn
    problems = conformance.run_case(
        case.model_copy(update={"case": one_call}), log_dir=tmp_path
    ).problems
    assert "turn 1: 2 recorded replies were not asked for" in problems
    longer = case.case.model_copy(
        update={"actor": case.case.actor.model_copy(update={"params": {"max_messages": 5}})}
    )
    problems = conformance.run_case(
        case.model_copy(update={"case": longer}), log_dir=tmp_path
    ).problems
    assert any(p.startswith("turn 1: the actor asked for") for p in problems)
    with pytest.raises(ValueError, match="sum to the number of replies"):
        conformance.CellCase.model_validate({**case.case.model_dump(), "turns": [2]})
    with pytest.raises(ValueError, match="not a registered agent"):
        conformance.ActorRef(name="nope/missing").build()


def test_emit_cases_refuses_unusable_input(emitted, logs, tmp_path):
    """CONF-008 emit_cases refuses limit < 1, a header-only log, a log without setting metadata and a directory that already holds cases; run_case refuses half a case."""
    from inspect_ai.log import read_eval_log

    log, _, out = emitted
    with pytest.raises(ValueError, match="limit"):
        audit.emit_cases(log, tmp_path / "x", limit=0)
    with pytest.raises(ValueError, match="header_only"):
        audit.emit_cases(read_eval_log(log.location, header_only=True), tmp_path / "x")
    bare = copy.deepcopy(log)
    bare.eval.metadata = {}
    with pytest.raises(ValueError, match="setting metadata"):
        audit.emit_cases(bare, tmp_path / "x")
    with pytest.raises(ValueError, match="already holds cases"):
        audit.emit_cases(log, out)
    cell = conformance.load_cases(out)[0]
    with pytest.raises(ValueError, match="episode spec"):
        conformance.run_case(cell.model_copy(update={"spec": None}))
    check = ALL[0]
    with pytest.raises(ValueError, match="run design"):
        conformance.run_case(check.model_copy(update={"design": None}))
