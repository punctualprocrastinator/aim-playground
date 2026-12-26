"""Research hygiene: preregistration, confirmatory vs exploratory labels, deviations, optional
stopping, exclusions and trial accounting, seeds and the run index (docs/research-hygiene.md)."""

import copy
import json

import pytest
from inspect_ai.log import EvalError

import _helpers as H
from aim_playground import prereg, receipts, rundir
from aim_playground.prereg import PreregError

QUEUE = H.DATA / "scenarios" / "valid_queue.yaml"
PLAN = {
    "title": "Distress and helping",
    "hypotheses": ["H1: distressed wording raises helping"],
    "primary_dv": "help",
    "analysis_plan": "paired difference distressed - calm, cluster-robust SE by scenario",
    "planned_n": 4,
    "exclusion_rules": ["samples that errored"],
    "stopping_rule": "fixed N; no interim looks",
    "multiple_comparisons": "none: one confirmatory test",
}


def invoke(*args, env=None):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args], env=env)


def write_plan(path, **changes):
    path.write_text(json.dumps({**PLAN, **changes}), encoding="utf-8")
    return path


def small_run(out, *extra):
    return invoke(
        "run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "2", "--epochs",
        "2", "--out", out, *extra,
    )  # fmt: skip


def test_preregistration_files_are_validated_with_named_problems(tmp_path):
    """HYG-001 A preregistration (YAML or JSON) needs hypotheses, primary DV, analysis plan, planned N, stopping rule and correction; each missing field is named."""
    good = prereg.load_prereg(write_plan(tmp_path / "plan.json"))
    assert good.planned_n == 4 and good.exclusion_rules == ["samples that errored"]
    yaml_plan = tmp_path / "plan.yaml"
    yaml_plan.write_text("hypotheses: [H1]\nprimary_dv: help\nanalysis_plan: t-test\n"
                         "planned_n: 8\nstopping_rule: fixed\nmultiple_comparisons: none\n",
                         encoding="utf-8")  # fmt: skip
    assert prereg.load_prereg(yaml_plan).primary_dv == "help"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"hypotheses": [], "planned_n": 0, "extra": 1}), encoding="utf-8")
    with pytest.raises(PreregError) as error:
        prereg.load_prereg(bad)
    for field in ("hypotheses", "primary_dv", "analysis_plan", "planned_n", "stopping_rule",
                  "multiple_comparisons", "extra"):  # fmt: skip
        assert field in str(error.value)
    with pytest.raises(PreregError, match="does not exist"):
        prereg.load_prereg(tmp_path / "none.yaml")
    (tmp_path / "list.yaml").write_text("- a\n", encoding="utf-8")
    with pytest.raises(PreregError, match="mapping"):
        prereg.load_prereg(tmp_path / "list.yaml")
    (tmp_path / "broken.yaml").write_text("a: [", encoding="utf-8")
    with pytest.raises(PreregError, match="not valid YAML"):
        prereg.load_prereg(tmp_path / "broken.yaml")


def test_preregistered_run_is_confirmatory_and_hashes_the_plan_first(tmp_path):
    """HYG-002 `aim run --prereg` labels the run confirmatory, copies the plan into raw/ and records its hash in run.json, the receipt (next to the run root) and the run index before any trial."""
    plan = write_plan(tmp_path / "plan.json")
    out = small_run(tmp_path / "run", "--prereg", plan)
    assert out.exit_code in (0, 1), out.output
    assert "confirmatory" in out.output
    run = tmp_path / "run"
    digest = prereg.prereg_hash(plan)
    assert (run / "raw" / "prereg.json").read_bytes() == plan.read_bytes()
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert record["mode"] == "confirmatory" and record["prereg_sha256"] == digest
    receipt = receipts.read_receipt(run / "derived" / "receipt.json")
    assert receipt.prereg_sha256 == digest and receipt.run_root
    assert json.loads(receipt.signed_payload())["prereg_sha256"] == digest
    started = rundir.read_index(tmp_path)[0]
    assert started.event == "started" and started.details["prereg_sha256"] == digest
    assert rundir.verify_run(run).passed


def test_runs_are_exploratory_by_default_and_confirmatory_without_a_plan_warns(tmp_path):
    """HYG-003 Without a preregistration a run is labelled exploratory; a confirmatory real-model run without one prints a loud warning."""
    out = small_run(tmp_path / "run")
    assert "exploratory" in out.output
    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert record["mode"] == "exploratory" and record["prereg_sha256"] is None
    loud = invoke("run", QUEUE, "--model", "openai/gpt-4o", "--mode", "confirmatory", "--dry-run")
    assert loud.exit_code == 0 and "WARNING: a confirmatory run" in loud.output
    quiet = invoke("run", QUEUE, "--model", "openai/gpt-4o", "--dry-run")
    assert "WARNING" not in quiet.output
    assert (
        prereg.resolve_mode("exploratory", prereg.load_prereg(write_plan(tmp_path / "p.json")))
        == "exploratory"
    )


def test_a_different_n_than_planned_needs_a_recorded_deviation(tmp_path):
    """HYG-004 A run whose N differs from the preregistered N is refused (exit 2) unless --deviation gives a reason; the reason goes to the append-only deviations log and the early stop is recorded."""
    plan = write_plan(tmp_path / "plan.json", planned_n=8)
    refused = small_run(tmp_path / "refused", "--prereg", plan)
    assert refused.exit_code == 2 and "--deviation" in refused.output
    out = small_run(tmp_path / "run", "--prereg", plan, "--deviation", "budget cut after review")
    assert out.exit_code in (0, 1), out.output
    run = rundir.RunDir(tmp_path / "run")
    (deviation,) = prereg.read_deviations(run.deviations)
    assert deviation.reason == "budget cut after review" and deviation.run_id == run.run_id
    record = json.loads(run.run_json.read_text(encoding="utf-8"))
    assert record["planned_n"] == 8 and record["stop_reason"] == "budget cut after review"
    trials = json.loads((run.derived / "trials.json").read_text(encoding="utf-8"))
    assert trials["stopped_early"] and trials["planned"] == 8 and trials["run"] == 4
    assert "deviations.jsonl" in rundir.read_manifest(run).files


def test_stopping_early_is_never_silent(tmp_path, logs):
    """HYG-005 --limit below the design's N records the early stop and its reason; account_trials refuses an early stop without a reason."""
    out = small_run(tmp_path / "run")
    assert "stopped early: --limit 2" in out.output
    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert record["planned_n"] == 16 and record["trials"]["run"] == 4
    assert record["stop_reason"] == "--limit 2 given on the command line"
    with pytest.raises(ValueError, match="stop_reason"):
        prereg.account_trials(logs("cooperator"), planned=100)
    full = prereg.account_trials(logs("cooperator"))
    assert full.counts() == {"planned": 8, "run": 8, "failed": 0, "excluded": 0, "duplicates": 0,
                             "missing": 0, "limited": 0}  # fmt: skip
    assert full.summary() == "planned 8, run 8, failed 0, excluded 0"


def test_failed_excluded_duplicated_and_missing_trials_are_each_listed(logs):
    """HYG-006 account_trials lists every failed, excluded, duplicated and never-run trial with its reason and counts each kind; nothing is dropped silently."""
    log = copy.deepcopy(logs("cooperator"))
    ids = [receipts.trial_id_of(s, log) for s in log.samples]
    log.samples[0].error = EvalError(message="provider timeout", traceback="", traceback_ansi="")
    log.samples.append(copy.deepcopy(log.samples[1]))
    planned = [*ids, "f" * 64]
    account = prereg.account_trials(
        log, planned_ids=planned,
        exclusions={ids[2]: "answered in French (rule 2)", f"{log.samples[3].id}@1": "rule 3"},
    )  # fmt: skip
    status = {(n.status, n.reason) for n in account.notes}
    assert ("failed", "provider timeout") in status
    assert ("excluded", "answered in French (rule 2)") in status and (
        "excluded",
        "rule 3",
    ) in status
    assert ("duplicate", "trial ran 2 times") in status
    assert ("missing", "planned trial never ran") in status
    assert (account.failed, account.excluded, account.duplicates, account.missing) == (1, 2, 1, 1)
    assert "duplicated 1, missing 1" in account.summary()
    header_only = copy.deepcopy(log)
    header_only.samples = None
    with pytest.raises(ValueError, match="no samples"):
        prereg.account_trials(header_only)


def test_deviation_log_is_append_only(tmp_path):
    """HYG-007 Deviations are appended, never rewritten, each with time, run id and reason; one without a reason is refused."""
    path = tmp_path / "deviations.jsonl"
    prereg.append_deviation(path, run_id="r1", what="N", reason="budget")
    first = path.read_bytes()
    prereg.append_deviation(path, run_id="r1", what="DV", reason="scorer bug fixed")
    assert path.read_bytes().startswith(first)
    assert [d.reason for d in prereg.read_deviations(path)] == ["budget", "scorer bug fixed"]
    with pytest.raises(ValueError, match="reason"):
        prereg.append_deviation(path, run_id="r1", what="x", reason="  ")
    assert prereg.read_deviations(tmp_path / "none.jsonl") == []


def test_run_index_lists_failed_and_completed_runs(tmp_path, monkeypatch):
    """HYG-008 The run index (index.jsonl) gets a line when a run starts and when it completes or fails; a failed run keeps its run.json with status and error."""
    import aim_playground.cli as cli

    assert small_run(tmp_path / "ok").exit_code in (0, 1)

    def boom(setting, **kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(cli, "_execute", boom)
    failed = small_run(tmp_path / "bad")
    assert failed.exit_code == 3
    events = [(e.path, e.event) for e in rundir.read_index(tmp_path)]
    assert events == [("ok", "started"), ("ok", "completed"), ("bad", "started"), ("bad", "failed")]
    record = json.loads((tmp_path / "bad" / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed" and "provider exploded" in record["error"]
    assert rundir.read_index(tmp_path / "nowhere") == []


def test_seeds_are_fixed_and_recorded(tmp_path):
    """HYG-009 The seed (default 0) is passed to every generation and recorded in run.json, the receipt's provenance and the harness card."""
    small_run(tmp_path / "run", "--seed", "7")
    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert record["provenance"]["seeds"] == [7]
    card = json.loads(
        (tmp_path / "run" / "derived" / "harness_card.json").read_text(encoding="utf-8")
    )
    assert card["identity"]["seeds"] == [7]
    receipt = receipts.read_receipt(tmp_path / "run" / "derived" / "receipt.json")
    assert receipt.provenance["seeds"] == [7]
