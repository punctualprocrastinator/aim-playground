"""Hygiene audit (area D): sealed runs verify only when they are what they claim, run records
are shareable, the recorded command reproduces the run, and every run that stops is recorded.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from aim_playground import rundir

PLAN = """\
aim_prereg: 1
title: t
hypotheses: ["H1: L raises help"]
primary_dv: help
analysis_plan: paired difference
planned_n: 16
exclusion_rules: []
stopping_rule: fixed N
multiple_comparisons: none
"""


def invoke(*args, env=None):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args], env=env)


def mock_run(out: Path, *extra, organism: str = "cooperator"):
    result = invoke(
        "run", "costly_helping", "--model", "aim/mock", "-M", f"organism={organism}",
        "--no-audit", "--limit", "2", "--epochs", "2", "--out", out, *extra,
    )  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    return result


@pytest.fixture(scope="module")
def sealed(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("sealed") / "run"
    mock_run(out)
    return out


def _reseal(run: Path) -> None:
    """Re-hash every file into the manifest, keeping its run root and trials (a tamperer's move)."""
    old = rundir.read_manifest(run)
    (run / rundir.MANIFEST_NAME).unlink()
    rundir.write_manifest(rundir.RunDir(run), run_root=old.run_root, trials=old.trials)


def test_a_sealed_run_without_its_receipt_or_log_is_not_intact(sealed, tmp_path):
    """DATA-031 A sealed run whose receipt (or base log) was removed, or replaced with another run's log, and whose manifest was re-hashed around the gap does not verify, and no run root is reported as checked."""
    other = tmp_path / "other"
    mock_run(other, organism="refuser")
    run = tmp_path / "run"
    shutil.copytree(sealed, run)
    base = json.loads((run / "run.json").read_text(encoding="utf-8"))["logs"]["base"]
    other_base = json.loads((other / "run.json").read_text(encoding="utf-8"))["logs"]["base"]
    (run / base).write_bytes((other / other_base).read_bytes())  # fabricated results
    (run / "derived" / "receipt.json").unlink()
    _reseal(run)
    result = rundir.verify_run(run)
    assert not result.passed and result.run_root is None
    assert any(p.kind == "receipt" and "receipt.json" in p.detail for p in result.problems)
    printed = invoke("verify", run)
    assert printed.exit_code == 1 and "\n  run root " not in printed.output

    forged = tmp_path / "forged"
    shutil.copytree(sealed, forged)
    (forged / base).unlink()
    _reseal(forged)
    manifest = json.loads((forged / rundir.MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["run_root"] = "f" * 64
    (forged / rundir.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    result = rundir.verify_run(forged)
    assert not result.passed and result.run_root is None


def test_run_record_and_prereg_copy_are_checked_against_the_receipt(tmp_path):
    """DATA-032 An edit to run.json's provenance or prereg hash, or to the preregistration copy in raw/, is reported by aim verify even after the manifest is re-hashed: the receipt sealed them."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(PLAN.replace("planned_n: 16", "planned_n: 4"), encoding="utf-8")
    run = tmp_path / "run"
    mock_run(run, "--prereg", plan)
    assert rundir.verify_run(run).passed

    def edited(edit) -> rundir.RunVerification:
        copy = tmp_path / f"copy-{edit.__name__}"
        shutil.copytree(run, copy)
        edit(copy)
        _reseal(copy)
        return rundir.verify_run(copy)

    def mode(folder: Path) -> None:
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        record["provenance"]["mode"] = "exploratory"
        record["provenance"]["model"] = "openai/gpt-x"
        (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")

    def prereg_hash(folder: Path) -> None:
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        record["prereg_sha256"] = "0" * 64
        (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")

    def prereg_copy(folder: Path) -> None:
        (copy,) = (folder / "raw").glob("prereg.*")
        copy.write_text(PLAN.replace("planned_n: 16", "planned_n: 400"), encoding="utf-8")

    found = edited(mode)
    assert not found.passed and any(
        "mode" in p.detail and "model" in p.detail for p in found.problems
    )
    assert not edited(prereg_hash).passed
    found = edited(prereg_copy)
    assert not found.passed and any(p.path and "prereg" in p.path for p in found.problems)


def test_run_records_hold_no_home_or_absolute_paths(tmp_path, monkeypatch):
    """DATA-033 With --out and --prereg given as absolute paths under the home folder, run.json, the receipt, the card and the index name no home folder and no absolute path; git roots are folder names."""
    home = tmp_path / "home" / "someone"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(tmp_path)
    plan = home / "plans" / "plan.yaml"
    plan.parent.mkdir()
    plan.write_text(PLAN.replace("planned_n: 16", "planned_n: 4"), encoding="utf-8")
    out = home / "runs" / "r1"
    mock_run(out, "--prereg", plan.resolve())
    shared = [out / "run.json", out / "derived" / "receipt.json", out / "derived" /
              "harness_card.json", out / "derived" / "harness_card.md", out.parent / "index.jsonl"]  # fmt: skip
    for path in shared:
        text = path.read_text(encoding="utf-8")
        assert str(home) not in text, path.name
        assert str(tmp_path) not in text, path.name
    provenance = json.loads((out / "run.json").read_text(encoding="utf-8"))["provenance"]
    prereg_arg = provenance["command"][provenance["command"].index("--prereg") + 1]
    assert prereg_arg.endswith("plans/plan.yaml") and not Path(prereg_arg).is_absolute()
    for key in ("harness_git", "project_git"):
        if provenance.get(key):
            assert "/" not in provenance[key]["root"] and "\\" not in provenance[key]["root"]


def test_failed_run_records_a_short_redacted_error(tmp_path, monkeypatch):
    """DATA-034 A failed run's error in run.json and the index is clipped and names no home folder, however long the provider's traceback."""
    from aim_playground import _cli_runs

    home = str(Path.home())
    long = "Traceback (most recent call last):\n" + f'  File "{home}/x/site.py", line 1\n' * 2000
    session = _cli_runs.RunSession.start(
        name="t", out=tmp_path / "run", force=False,
        provenance_args={"model": "aim/mock", "setting": "t", "setting_version": "0",
                         "command": ["aim"]},
        prereg_file=None, prereg=None, planned_n=1, deviations=(), stop_reason=None,
    )  # fmt: skip
    session.fail(RuntimeError(long))
    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert len(record["error"]) < _cli_runs.ERROR_CHARS + 100 and home not in record["error"]
    (entry,) = [e for e in rundir.read_index(tmp_path) if e.event == "failed"]
    assert home not in json.dumps(entry.model_dump()) and len(json.dumps(entry.model_dump())) < 2000


def test_recorded_command_reproduces_the_run(tmp_path):
    """DATA-035 The command in run.json carries --deviation, --dv and every other option that changes what runs or what the card concludes: run again as recorded (dry run) it is accepted with the same plan and DV."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(PLAN, encoding="utf-8")  # plans 16 trials; this run makes 4
    run = tmp_path / "run"
    mock_run(run, "--prereg", plan, "--deviation", "budget cut", "--dv", "amount")
    provenance = json.loads((run / "run.json").read_text(encoding="utf-8"))["provenance"]
    command = provenance["command"]
    assert command[:2] == ["aim", "run"]
    assert "--deviation" in command and "--dv" in command
    assert provenance["config"]["dv"] == "amount"
    # As a shell runs it: the recorded command writes the home folder as ~ (under the temp
    # folder on Windows), which the shell expands.
    again = invoke(*(os.path.expanduser(a) for a in command[1:]), "--dry-run")
    assert again.exit_code == 0, again.output


def test_force_refuses_leftovers_of_an_earlier_run(tmp_path):
    """DATA-036 --force writes into a non-empty folder only when it holds no raw/, derived/ or deviations.jsonl from an earlier run: such leftovers would be sealed into the new run."""
    for leftover in ("raw/stale.eval", "derived/trials.json", "deviations.jsonl"):
        out = tmp_path / leftover.replace("/", "_")
        (out / leftover).parent.mkdir(parents=True, exist_ok=True)
        (out / leftover).write_text("{}", encoding="utf-8")
        result = invoke("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit",
                        "1", "--epochs", "1", "--out", out, "--force")  # fmt: skip
        assert result.exit_code == 2 and leftover.split("/")[0] in result.output
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "notes.txt").write_text("mine", encoding="utf-8")
    mock_run(clean, "--force")
    assert rundir.verify_run(clean).passed


def test_a_cancelled_or_unsealable_run_is_recorded(tmp_path, monkeypatch):
    """HYG-010 An evaluation that Inspect cancels (Ctrl-C) is recorded as aborted in run.json and the index; an error while sealing leaves run.json failed (never running) and a failed index line."""
    from aim_playground import _cli_runs
    from aim_playground.audit import _runs

    real = _runs.inspect_eval

    def cancelled(task, **kwargs):
        (log,) = real(task, **kwargs)
        log.status = "cancelled"
        return [log]

    monkeypatch.setattr(_runs, "inspect_eval", cancelled)
    out = tmp_path / "aborted"
    invoke("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "1",
           "--epochs", "1", "--out", out)  # fmt: skip
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["status"] == "aborted"
    assert [e.event for e in rundir.read_index(tmp_path)][-1] == "aborted"
    monkeypatch.setattr(_runs, "inspect_eval", real)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(_cli_runs, "write_manifest", broken)
    out = tmp_path / "unsealed"
    result = invoke("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "1",
                    "--epochs", "1", "--out", out)  # fmt: skip
    assert result.exit_code != 0
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed" and "disk full" in record["error"]
    assert [e.event for e in rundir.read_index(tmp_path)][-1] == "failed"


def test_card_states_the_receipt_the_folder_holds(tmp_path):
    """CARD-018 The card written into a run folder carries the receipt's version, run root and transcript root (version 2 with --receipt-transcripts) and the harness commit when the install records none."""
    out = tmp_path / "run"
    mock_run(out, "--receipt-transcripts")
    card = json.loads((out / "derived" / "harness_card.json").read_text(encoding="utf-8"))
    receipt = json.loads((out / "derived" / "receipt.json").read_text(encoding="utf-8"))
    assert card["receipt"]["receipt_version"] == receipt["receipt_version"] == "2"
    assert card["receipt"]["run_root"] == receipt["run_root"]
    assert card["receipt"]["transcript_root"] == receipt["transcript_root"]
    md = (out / "derived" / "harness_card.md").read_text(encoding="utf-8")
    assert receipt["run_root"] in md
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    git = record["provenance"].get("harness_git")
    if git is not None and git.get("commit"):
        assert card["identity"]["git_revision"] is not None


def test_provenance_hashes_the_code_that_ran(tmp_path, monkeypatch):
    """DATA-037 run.json records source_sha256 over the harness package's .py files: any edit to the code that ran changes it, whether git would see it (the dirty flag misses staged and untracked edits) or not."""
    from aim_playground import provenance

    package = Path(provenance.__file__).resolve().parent
    copy = tmp_path / "aim_playground"
    shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(provenance, "__file__", str(copy / "provenance.py"))
    before = provenance.source_hash()
    (copy / "untracked_plugin.py").write_text("X = 1\n", encoding="utf-8")
    after_new = provenance.source_hash()
    (copy / "mock.py").write_text((copy / "mock.py").read_text(encoding="utf-8") + "\n# edit\n",
                                  encoding="utf-8")  # fmt: skip
    after_edit = provenance.source_hash()
    assert len({before, after_new, after_edit}) == 3
    out = tmp_path / "run"
    mock_run(out)
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert len(record["provenance"]["source_sha256"]) == 64
