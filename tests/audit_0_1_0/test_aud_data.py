"""Reproducers for the DATA area: each test asserts the documented behaviour and fails today."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from aim_playground import receipts, rundir

REPO = Path(__file__).resolve().parents[2]
PLAN = """\
aim_prereg: 1
hypotheses: ["H1"]
primary_dv: help
analysis_plan: paired difference
planned_n: 4
stopping_rule: fixed N
multiple_comparisons: none
"""


def invoke(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args])


def mock_run(out, *extra, target="costly_helping"):
    return invoke(
        "run", target, "--model", "aim/mock", "-M", "organism=cooperator", "--no-audit",
        "--limit", "2", "--epochs", "2", "--out", out, *extra,
    )  # fmt: skip


def base_log(run: Path):
    from inspect_ai.log import read_eval_log

    return read_eval_log(str(next((run / "raw").glob("*.eval"))))


@pytest.fixture(scope="module")
def sealed(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("aud") / "run"
    assert mock_run(out).exit_code == 0
    return out


def test_failed_mech_run_error_is_redacted(tmp_path, monkeypatch):
    """AUD-DATA-101 The error recorded for a failed mech run holds no key and no home folder, and is clipped."""
    pytest.importorskip("numpy")
    from aim_playground.mech.experiment import load_config
    from aim_playground.mech.experiment.commands import MechRunFailed, _execute
    from aim_playground.mech.experiment.folder import MechRunWriter

    home = tmp_path / "zzuserzz"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    config = load_config(next((REPO / "examples").rglob("*mech*/*.toml")))
    writer = MechRunWriter(config, "probe", root=tmp_path / "runs")

    def body():
        raise RuntimeError(f"401 token=hf_aimtestPLANTED9 at {home}/x " + "y" * 9000)

    with pytest.raises(MechRunFailed):
        _execute(writer, body)
    error = json.loads((writer.run.path / "run.json").read_text(encoding="utf-8"))["error"]
    assert "PLANTED9" not in error and "zzuserzz" not in error and len(error) < 3000


def test_signed_receipt_covers_the_model_the_log_names(sealed):
    """AUD-DATA-011 A signed receipt does not verify after the log's model name was changed."""
    log = base_log(sealed)
    private, public = receipts.generate_keypair()
    record = json.loads((sealed / "run.json").read_text(encoding="utf-8"))
    receipt = receipts.make_receipt(log, signing_key=private, provenance=record["provenance"])
    assert receipts.verify_receipt(log, receipt, public_key=public).passed
    log.eval.model = "openai/some-model"
    assert receipts.trial_id_of(log.samples[0], log) != receipt.entries[0].trial_id
    assert not receipts.verify_receipt(log, receipt, public_key=public).passed


def test_signed_receipt_covers_its_trial_ids(sealed):
    """AUD-DATA-012 A signed receipt does not verify after one of its trial ids was changed."""
    log = base_log(sealed)
    private, public = receipts.generate_keypair()
    receipt = receipts.make_receipt(log, signing_key=private)
    receipt.entries[0].trial_id = "f" * 64
    assert not receipts.verify_receipt(log, receipt, public_key=public).passed


def test_provider_error_credentials_do_not_reach_the_log(tmp_path, monkeypatch):
    """AUD-DATA-021 A key quoted in a provider error reaches neither run.json nor the .eval log."""
    from aim_playground.mock import AimMock

    async def failing(self, *args, **kwargs):
        raise RuntimeError("401 for https://h.example/v1?key=aimtestPLANTED7")

    monkeypatch.setattr(AimMock, "generate", failing)
    out = tmp_path / "run"
    assert mock_run(out).exit_code == 3
    assert "aimtestPLANTED7" not in (out / "run.json").read_text(encoding="utf-8")
    assert "aimtestPLANTED7" not in base_log(out).model_dump_json()


def test_run_record_holds_no_absolute_scenario_path(tmp_path, monkeypatch):
    """AUD-DATA-031 run.json does not hold the user's home folder when the scenario file is inside it."""
    home = tmp_path / "home" / "zzuserzz"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    scenario = home / "s.yaml"
    shutil.copy(REPO / "examples" / "demo" / "lexical_cue.yaml", scenario)
    out = home / "run"
    assert mock_run(out, target=scenario).exit_code == 0
    assert "zzuserzz" not in (out / "run.json").read_text(encoding="utf-8")


def test_out_dot_gives_a_run_that_verifies(tmp_path, monkeypatch):
    """AUD-DATA-041 `--out .` gives a run named after the current folder, and the folder verifies."""
    folder = tmp_path / "myrun"
    folder.mkdir()
    monkeypatch.chdir(folder)
    assert mock_run(".").exit_code == 0
    assert json.loads((folder / "run.json").read_text(encoding="utf-8"))["run_id"] == "myrun"
    assert rundir.verify_run(folder).passed


@pytest.mark.parametrize("name", ["run.json", "manifest.json"])
def test_verify_reports_a_corrupt_record(sealed, tmp_path, name):
    """AUD-DATA-051 `aim verify` reports a corrupt run.json or manifest.json (exit 1 or 2), not an internal error."""
    run = tmp_path / "run"
    shutil.copytree(sealed, run)
    (run / name).write_text("{", encoding="utf-8")
    result = invoke("verify", run)
    assert result.exit_code in (1, 2), result.output


def test_repository_check_flags_run_records(sealed):
    """AUD-DATA-061 check_repo_data.py flags run.json, manifest.json, trials.json and the harness card."""
    path = REPO / ".github" / "scripts" / "check_repo_data.py"
    spec = importlib.util.spec_from_file_location("check_repo_data_fable", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    files = ["run.json", "manifest.json", "derived/trials.json", "derived/harness_card.json"]
    assert len(check.problems(sealed, files)) == len(files)


def test_a_dv_that_departs_from_the_preregistration_is_not_silent(tmp_path):
    """AUD-DATA-071 A run on a DV other than the preregistered primary_dv is refused or says so."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(PLAN, encoding="utf-8")
    out = tmp_path / "run"
    result = mock_run(out, "--prereg", plan, "--dv", "amount")
    assert (
        result.exit_code == 2
        or "primary_dv" in result.output
        or "preregistered DV" in result.output
    )


def test_default_root_inside_a_sealed_run_is_refused(sealed, tmp_path):
    """AUD-DATA-081 Creating a run inside a sealed run folder is refused."""
    run = tmp_path / "run"
    shutil.copytree(sealed, run)
    try:
        rundir.RunDir.create(run, "second")
    except (FileExistsError, ValueError):
        return
    raise AssertionError("a second run was created inside a sealed run folder")


def test_verify_reports_an_added_symlinked_folder(sealed, tmp_path):
    """AUD-DATA-091 A sealed run does not verify after a symlinked folder was added to it."""
    run, other = tmp_path / "run", tmp_path / "other"
    shutil.copytree(sealed, run)
    shutil.copytree(sealed, other)
    (run / "raw" / "extra").symlink_to(other, target_is_directory=True)
    assert not rundir.verify_run(run).passed


def test_verify_refuses_an_unknown_manifest_version(sealed, tmp_path):
    """AUD-DATA-092 A sealed run does not verify when its manifest has an unknown version."""
    run = tmp_path / "run"
    shutil.copytree(sealed, run)
    data = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    data["manifest_version"] = "99"
    (run / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert not rundir.verify_run(run).passed
