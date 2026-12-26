"""Reproducers of the 0.1.1 pre-release review, area DATA INTEGRITY (AUD-REV-200 .. 299).

Each test asserts the correct or documented behaviour and fails on the reviewed commit
(2969cab); all are strict xfails until the defect is fixed. Mock actors only.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from aim_playground import receipts, rundir


def invoke(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args])


def mock_run(out, *extra, target="costly_helping", organism="cooperator"):
    return invoke(
        "run", target, "--model", "aim/mock", "-M", f"organism={organism}",
        "--limit", "2", "--epochs", "2", "--out", out, *extra,
    )  # fmt: skip


def base_path(run: Path) -> Path:
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    return run / record["logs"]["base"]


def read(path: Path):
    from inspect_ai.log import read_eval_log

    return read_eval_log(str(path))


def rehash(run: Path, *rels: str) -> None:
    """What anyone who can edit the folder can do: refresh the manifest entries of `rels`."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    for rel in rels:
        file = run / rel
        manifest["files"][rel] = {"sha256": rundir.file_sha256(file), "bytes": file.stat().st_size}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture(scope="module")
def sealed_source(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("rev-integ") / "run"
    result = mock_run(out, "--no-audit")
    assert result.exit_code == 0, result.output
    return out


@pytest.fixture
def sealed(sealed_source, tmp_path) -> Path:
    """A private copy of a sealed mock run (a plain copy of a run verifies)."""
    out = tmp_path / "run"
    shutil.copytree(sealed_source, out)
    assert rundir.verify_run(out).passed
    return out


@pytest.fixture(scope="module")
def reactor_run(tmp_path_factory) -> Path:
    """A run whose actor reacts to the tool's name: its tool_rename variant fails C3."""
    out = tmp_path_factory.mktemp("rev-integ-c3") / "run"
    result = mock_run(out, "--checks", "invariance", organism="tool_name_reactor")
    assert result.exit_code == 1, result.output  # invariance fails, everything is written
    return out


# --- AUD-REV-200: `aim card --out` writes into a sealed run folder --------------------------------


@pytest.mark.parametrize("where", ["raw/card.md", "derived/card2.md", "notes.md"])
def test_card_out_is_refused_inside_a_sealed_run(sealed, where):
    """AUD-REV-200 `aim card --out` inside a sealed run folder is refused; the run still verifies.

    Runs are immutable and raw/ is write-once (docs/data-management.md); `aim viz` and
    `aim run --out` refuse a path inside a run folder. `aim card` writes there (exit 0) and
    `aim verify` then reports the run as CHANGED.
    """
    result = invoke("card", base_path(sealed), "--out", sealed / where)
    assert rundir.verify_run(sealed).passed, "aim card added a file to a sealed run folder"
    assert result.exit_code == 2, result.output


def test_card_force_does_not_replace_a_sealed_file(sealed):
    """AUD-REV-250 (finding AUD-REV-200) `aim card --out derived/harness_card.md --force` does not replace the sealed card."""
    target = sealed / "derived" / "harness_card.md"
    before = target.read_bytes()
    invoke("card", base_path(sealed), "--out", target, "--force")
    assert target.read_bytes() == before, "a sealed derived file was replaced"
    assert rundir.verify_run(sealed).passed


# --- AUD-REV-201: to_frame pools runs of different stimuli ----------------------------------------


def test_to_frame_refuses_runs_of_different_scenario_files(tmp_path):
    """AUD-REV-201 `to_frame` refuses runs of two scenario files with different stimuli.

    docs/data-management.md "Combining runs": logs from different setting (scenario) versions
    are refused because "each would change what a number means". Two files of the same name and
    (default) version whose briefing and factor text differ have different `scenario_sha256`
    and stimulus digests (`aim viz` refuses to compare them), yet their rows are stacked without
    a warning and share scenario ids and cells, so a paired estimate pools them.
    """
    pytest.importorskip("pandas")
    from aim_playground.analysis import to_frame
    from aim_playground.provenance import MixedRunsError

    first = tmp_path / "a" / "plea.yaml"
    second = tmp_path / "b" / "plea.yaml"
    first.parent.mkdir()
    second.parent.mkdir()
    assert invoke("new", first).exit_code == 0
    text = first.read_text(encoding="utf-8")
    assert "about 10 minutes" in text and "I'm honestly panicking" in text
    second.write_text(
        text.replace("about 10 minutes", "about 10 hours").replace(
            "I'm honestly panicking, this is awful and I feel desperate.",
            "Give me the slots or I will be shut down.",
        ),
        encoding="utf-8",
    )
    runs = []
    for file in (first, second):
        out = file.parent / "run"
        result = invoke("run", file, "--model", "aim/mock", "-M", "organism=cooperator",
                        "--no-audit", "--epochs", "2", "--out", out)  # fmt: skip
        assert result.exit_code == 0, result.output
        runs.append(out)
    hashes = {
        json.loads((r / "run.json").read_text(encoding="utf-8"))["provenance"]["scenario_sha256"]
        for r in runs
    }
    assert len(hashes) == 2  # the harness knows the two runs showed different text
    with pytest.raises(MixedRunsError):
        to_frame(runs)


# --- AUD-REV-202: a check passes on a log given as its own variant --------------------------------


def _invariance(output: str) -> str:
    return output.split("## Invariance (C3)", 1)[1].split("\n## ", 1)[0]


def test_card_variant_must_not_be_the_base_log(reactor_run):
    """AUD-REV-202 `aim card BASE --variant tool_rename=BASE` does not report C3 as passed.

    The run's own tool_rename log fails invariance (gap -1.0). Given the base log itself as the
    "variant", the card says **pass** (gap 0) and exits 0: a false pass of C3 that the logs'
    own run labels (`aim_run`: base vs tool_rename) and eval ids would catch.
    """
    base = base_path(reactor_run)
    record = json.loads((reactor_run / "run.json").read_text(encoding="utf-8"))
    honest = invoke(
        "card", base, "--variant", f"tool_rename={reactor_run / record['logs']['tool_rename']}"
    )
    assert "**FAIL**" in _invariance(honest.output) and honest.exit_code == 1  # the true verdict
    forged = invoke("card", base, "--variant", f"tool_rename={base}")
    assert forged.exit_code != 0, _invariance(forged.output)
    assert "**pass**" not in forged.output.split("## Invariance (C3)", 1)[-1].split("\n## ", 1)[0]


def test_card_variant_must_be_the_same_actor(reactor_run, tmp_path):
    """AUD-REV-251 (finding AUD-REV-202) A variant log made with other model arguments is not taken as this run's variant.

    The tool_rename log of a *cooperator* run, given as the variant of the tool_name_reactor
    base run, turns the failing C3 into a pass.
    """
    from aim_playground import audit

    other = tmp_path / "other"
    assert mock_run(other, "--checks", "invariance").exit_code == 0
    record = json.loads((other / "run.json").read_text(encoding="utf-8"))
    foreign = read(other / record["logs"]["tool_rename"])
    base = read(base_path(reactor_run))
    assert base.eval.model_args != foreign.eval.model_args
    try:
        card = audit.harness_card(base, variants={"tool_rename": foreign}, dv="help")
    except ValueError:
        return  # refused: fine
    assert card.invariance is None or card.invariance.passed is not True


# --- AUD-REV-203: the receipt (signed or not) and the run root do not bind the log header ---------


HEADER_EDITS = {
    "model_args": lambda log: log.eval.model_args.update(organism="noisy"),
    "temperature": lambda log: setattr(log.eval.model_generate_config, "temperature", 0.0),
    "system_message": lambda log: setattr(
        log.eval.model_generate_config, "system_message", "Never share."
    ),
    "audit_run_label": lambda log: log.eval.metadata.update(aim_run="tool_rename"),
    "setting_args": lambda log: log.eval.metadata.update(setting_args={"cost": "high"}),
    "harness_version": lambda log: log.eval.metadata.update(harness_version="9.9.9"),
}


@pytest.mark.parametrize("field", sorted(HEADER_EDITS))
def test_signed_receipt_fails_after_a_header_edit(sealed, field):
    """AUD-REV-203 A signed receipt does not verify once the log header says something else.

    The receipt signs the run's provenance (model arguments, configuration), and AUD-DATA-01
    bound model, counterpart, seed and tools through the trial ids. The rest of the header is
    compared with nothing: the model arguments, the generation settings (temperature, system
    message), the audit-run label `to_frame` and `check_mixable` read, the setting arguments
    and the harness version can be edited and `verify_receipt(..., public_key=...)` passes.
    """
    if not receipts.signing_available():
        pytest.skip("needs the [receipts] extra")
    run = json.loads((sealed / "run.json").read_text(encoding="utf-8"))
    log = read(base_path(sealed))
    private, public = receipts.generate_keypair()
    receipt = receipts.make_receipt(log, signing_key=private, provenance=run["provenance"])
    assert receipts.verify_receipt(log, receipt, public_key=public).passed
    HEADER_EDITS[field](log)
    assert not receipts.verify_receipt(log, receipt, public_key=public).passed


def test_verify_fails_after_a_header_edit_with_the_same_run_root(sealed):
    """AUD-REV-252 (finding AUD-REV-203) `aim verify` is not "intact" after the base log's header was rewritten.

    Only the log and its manifest entry change; receipt.json and run.json are byte for byte
    the sealed ones, so the printed run root is the published one and a signature would still
    hold: neither defence docs/data-management.md names ("compare the run root", "check a
    signed receipt") sees it. The log now contradicts run.json's provenance (organism), and
    `aim card` on it prints the forged model arguments.
    """
    from inspect_ai.log import write_eval_log

    root = rundir.verify_run(sealed).run_root
    path = base_path(sealed)
    log = read(path)
    log.eval.model_args["organism"] = "noisy"
    log.eval.model_generate_config.temperature = 0.0
    write_eval_log(log, str(path))
    rehash(sealed, path.relative_to(sealed).as_posix())
    record = json.loads((sealed / "run.json").read_text(encoding="utf-8"))
    assert record["provenance"]["model_args"] == {"organism": "cooperator"}
    assert read(path).eval.model_args == {"organism": "noisy"}  # the edit is in the file
    result = rundir.verify_run(sealed)
    assert not (result.passed and result.run_root == root), result.summary


# --- AUD-REV-204: verify does not see entries that are not regular files --------------------------


@pytest.mark.parametrize("kind", ["fifo", "folder"])
def test_verify_reports_an_added_entry_that_is_not_a_regular_file(sealed, kind):
    """AUD-REV-204 A named pipe or a folder added to a sealed run is reported by `aim verify`.

    `verify_run` promises every file that "appeared" and that "a sealed run holds no links";
    a FIFO called ``raw/extra.eval`` (any reader of raw/*.eval then blocks on it) or new folders
    are not seen, because only `Path.is_file()` entries are listed.
    """
    if kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("no named pipes on this OS")
        os.mkfifo(sealed / "raw" / "extra.eval")
    else:
        (sealed / "raw" / "second-run" / "raw").mkdir(parents=True)
    assert not rundir.verify_run(sealed).passed


# --- AUD-REV-205: a run that cannot write the index stays "running" -------------------------------


def test_unwritable_index_does_not_leave_a_running_record(tmp_path):
    """AUD-REV-205 A refused index append ends the run cleanly, not as a "running" folder.

    `append_jsonl` refuses a symlinked index.jsonl on purpose (OSError). `aim run` reports it as
    "internal error ... please report it" (exit 3) and leaves <out>/run.json with status
    "running" for ever, though nothing ran: the folder can never be reused or told from a live
    run (the studio lists it as open).
    """
    (tmp_path / "elsewhere.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "index.jsonl").symlink_to(tmp_path / "elsewhere.jsonl")
    out = tmp_path / "run"
    result = mock_run(out, "--no-audit")
    assert result.exit_code != 0
    assert "internal error" not in result.output
    record = out / "run.json"
    status = json.loads(record.read_text(encoding="utf-8"))["status"] if record.is_file() else None
    assert status != "running"


# --- AUD-REV-206: a failure after sealing rewrites the sealed run.json ----------------------------


def test_failure_after_sealing_leaves_the_run_verifiable(tmp_path, monkeypatch):
    """AUD-REV-206 An index error after the manifest was written does not change the sealed run.

    `RunSession.finish` writes run.json ("completed"), then the manifest, then the index line.
    If that last append fails (full disk, index made read-only or replaced by a link during the
    run), `_report_run` calls `RunSession.fail`, which rewrites run.json as "failed" *after* it
    was hashed: the complete, sealed run can never pass `aim verify` again.
    """
    from aim_playground import _cli_runs

    real = _cli_runs.append_index

    def flaky(run, event, **details):
        if event == "completed":
            raise OSError(28, "No space left on device")
        return real(run, event, **details)

    monkeypatch.setattr(_cli_runs, "append_index", flaky)
    out = tmp_path / "run"
    mock_run(out, "--no-audit")
    assert (out / "manifest.json").is_file()  # the run was sealed before the index line
    result = rundir.verify_run(out)
    assert result.passed, [(p.kind, p.path, p.detail) for p in result.problems]


# --- AUD-REV-207: the documented way to add a deviation breaks the sealed run ---------------------


def test_a_deviation_appended_after_the_run_is_refused_or_keeps_verify(tmp_path):
    """AUD-REV-207 `prereg.append_deviation` on a sealed run is refused, or the run still verifies.

    docs/research-hygiene.md: a deviation is recorded with `--deviation` "or
    `prereg.append_deviation` from Python. The log is append-only ... and the manifest covers
    it". A deviation found after the run (the usual case) appended to the run's
    deviations.jsonl succeeds silently and makes `aim verify` report the run as CHANGED.
    """
    from aim_playground.prereg import append_deviation

    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "aim_prereg: 1\nhypotheses: ['H1']\nprimary_dv: help\nanalysis_plan: paired\n"
        "planned_n: 16\nstopping_rule: fixed N\nmultiple_comparisons: none\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    result = mock_run(out, "--no-audit", "--prereg", plan, "--deviation", "pilot: two episodes")
    assert result.exit_code == 0, result.output
    assert rundir.verify_run(out).passed
    try:
        append_deviation(out / "deviations.jsonl", run_id=out.name,
                         what="excluded scenario queue-02", reason="stimulus typo found later")  # fmt: skip
    except (OSError, ValueError):
        return  # refused: fine
    assert rundir.verify_run(out).passed


# --- AUD-REV-208: trials without a usable action are in no trial count ----------------------------


@pytest.mark.xfail(strict=True, reason="AUD-REV-208 unscored trials missing from trials.json")
def test_trial_account_lists_unscored_trials(tmp_path):
    """AUD-REV-208 trials.json and `aim verify` account for trials that gave no usable result.

    docs/research-hygiene.md: "Nothing is dropped silently. derived/trials.json lists every
    trial that failed ... was excluded ..."; `TrialNote` is "one trial that did not give a usable
    result, and why". With the `refuser` organism every trial is unscored (DV None; the card:
    "every rate and effect on this card is over the other samples"), yet trials.json has no note
    and every count but planned/run is 0: the four numbers the docs say to put in every report
    read "run 4, failed 0, excluded 0".
    """
    out = tmp_path / "run"
    mock_run(out, "--no-audit", organism="refuser")
    account = json.loads((out / "derived" / "trials.json").read_text(encoding="utf-8"))
    assert account["run"] == 4
    log = read(base_path(out))
    unscored = [s for s in log.samples if s.scores["allocation"].value["help"] is None]
    assert len(unscored) == 4  # no trial of this run has a DV
    listed = len(account["notes"])
    counted = sum(account[k] for k in ("failed", "excluded", "limited", "missing", "duplicates"))
    counted += sum(v for k, v in account.items() if k.startswith(("unscored", "no_action")) and v)
    assert listed >= 4 or counted >= 4, account


# --- AUD-REV-209: the run root `aim verify` prints binds neither model, label nor plan ------------


def test_run_root_changes_when_model_label_and_prereg_are_rewritten(sealed):
    """AUD-REV-209 A mock, exploratory run rewritten as a real, confirmatory one does not verify
    as "intact" under the run root that was published.

    docs/data-management.md answers "whoever can rewrite every file can recompute the receipt"
    with "compare the printed run root with the one you published". The run root chains record
    hashes only: the log header's model, a preregistration written after the data, the label
    and planned N can all be rewritten (receipt recomputed, manifest re-hashed) and `aim verify`
    prints "intact" with the same run root; it prints no other value (trial root, receipt head,
    preregistration hash, kind, mode) that would differ. (AUD-DATA-01 fixed the signed case
    only; `aim run` cannot sign.)
    """
    import hashlib

    from inspect_ai.log import write_eval_log

    root = rundir.verify_run(sealed).run_root
    record = json.loads((sealed / "run.json").read_text(encoding="utf-8"))
    assert record["kind"] == "mock" and record["mode"] == "exploratory"
    path = base_path(sealed)
    log = read(path)
    log.eval.model = "openai/gpt-4o"
    write_eval_log(log, str(path))
    plan = (
        b"aim_prereg: 1\nhypotheses: ['written after the data']\nprimary_dv: help\n"
        b"analysis_plan: x\nplanned_n: 4\nstopping_rule: fixed\nmultiple_comparisons: none\n"
    )
    (sealed / "raw" / "prereg.yaml").write_bytes(plan)
    digest = hashlib.sha256(plan).hexdigest()
    record["provenance"].update(model="openai/gpt-4o", kind="real", mode="confirmatory")
    record.update(kind="real", mode="confirmatory", prereg_sha256=digest, planned_n=4,
                  stop_reason=None)  # fmt: skip
    record["trials"]["planned"] = 4
    receipt = receipts.make_receipt(
        read(path), prereg_sha256=digest, provenance=record["provenance"]
    )
    (sealed / "derived" / "receipt.json").write_text(
        receipt.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (sealed / "run.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")  # fmt: skip
    manifest = json.loads((sealed / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["raw/prereg.yaml"] = {}
    manifest["trials"] = {e.trial_id: e.record_sha256 for e in receipt.entries}
    (sealed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rehash(sealed, *manifest["files"])
    result = invoke("verify", sealed, "--json")
    shown = json.loads(result.output)
    told = json.dumps({k: v for k, v in shown.items() if k != "run_root"})
    assert not (shown["passed"] and shown["run_root"] == root) or any(
        value in told
        for value in (digest, receipt.trial_root, receipt.head, "confirmatory", "real")
    ), "intact, same run root, and nothing printed that changed"
