"""The model-running `aim mech` commands against a numpy stand-in for the model side (fast tier).

`commands._model()` returns the module that boots and runs the model (`_model`, torch). Here it
returns `FakeModelSide`, which keeps that module's interface but computes readouts from token
ids with numpy, so the orchestration around the model runs without torch: which cells are paired,
which folders are written and sealed, which checks and known limits are recorded, and how errors
map to refusals (before the folder) and failed runs (after it). The real model side runs in the
slow end-to-end test (MEXP-013).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from _mech_fake import CONFIG, D_MODEL, N_LAYERS, FakeModelSide
from click.testing import CliRunner

from aim_playground.cli import main
from aim_playground.mech.experiment import (
    MechRunFailed,
    MissingExtraError,
    commands,
    load_activations,
    loads_config,
    run_patch,
    run_probe,
    run_record,
    run_report,
    run_steer,
    run_transplant,
)
from aim_playground.rundir import verify_run


@pytest.fixture
def fake(monkeypatch):
    side = FakeModelSide()
    monkeypatch.setattr(commands, "_model", lambda: side)
    return side


@pytest.fixture
def config(tmp_path):
    np.save(tmp_path / "direction.npy", np.arange(D_MODEL, dtype=np.float32))
    path = tmp_path / "exp.toml"
    path.write_text(CONFIG, encoding="utf-8")
    return loads_config(CONFIG, path=path)


def _sealed(run):
    result = verify_run(run.path)
    assert result.passed and result.receipt_checked, result.summary
    return json.loads((run.path / "run.json").read_text(encoding="utf-8"))


def test_record_steer_patch_transplant_report(fake, config, tmp_path):
    """MEXP-014 With the model side stubbed: record writes one row per sample with the identity; steer reads probe, mean-difference, unembedding and file directions, passes the alpha-0 check and runs random controls and ablation; patch pairs cells within scenario; transplant pairs donor and recipient, passes the full-transplant check and records the one-path limit; report collects all of it; every folder verifies."""
    root = tmp_path / "runs"
    record = run_record(config, root=root)
    meta = _sealed(record)
    assert (
        meta["identity"]["model_revision"] == "f" * 40
        and meta["identity"]["versions"]["torch"] == "fake"
    )
    acts = load_activations(record.path)
    assert len(acts.rows) == 16 and acts.meta.layers == [0, 1] and acts.meta.d == D_MODEL
    assert all(r.extra["logit_diff"] is not None and r.template_sha256 for r in acts.rows)
    assert (record.path / "raw" / "exports.jsonl").is_file()

    probe = run_probe(config, inputs=[record.path], root=root)
    steer = run_steer(config, inputs=[record.path, probe.path], root=root)
    meta = _sealed(steer)
    assert {c["check"] for c in meta["checks"].values()} == {
        f"zero_alpha_{n}" for n in ("probe-dir", "mean-dir", "unembed-dir", "file-dir")
    }
    assert steer.passed and {i["command"] for i in meta["inputs"]} == {"record", "probe"}
    data = json.loads((steer.path / "raw" / "steering.json").read_text(encoding="utf-8"))
    assert [r["direction"] for r in data["rows"]] == [
        "probe-dir",
        "mean-dir",
        "unembed-dir",
        "file-dir",
    ]
    unembed = next(r for r in data["rows"] if r["direction"] == "unembed-dir")
    assert unembed["slope"] == pytest.approx(1.0) and unembed["n_random"] == 4  # 2 per seed
    # 4 random directions: no verdict (FABLE-MECH-02); 2 scenarios: a t-interval and its limit
    assert unembed["exceeds_random"] is None and len(data["cosines"]) == 6
    assert unembed["n_scenarios"] == 2 and unembed["ci"] is not None
    limits = {lim["check"] for lim in meta["known_limits"]}
    assert {"steering_few_scenarios", "steering_random_power"} <= limits
    ablation = json.loads((steer.path / "raw" / "ablation.json").read_text(encoding="utf-8"))
    assert {r["factor"] for r in ablation["rows"]} == {"wording", "stakes"}  # not the placebo
    assert all(r["n_random"] == 2 for r in ablation["rows"])
    assert np.load(steer.path / "raw" / "steering" / "unembed-dir.random.npy").shape == (4, 16, 3)

    patch = run_patch(config, root=root)
    rows = json.loads((patch.path / "raw" / "patching.json").read_text(encoding="utf-8"))["rows"]
    assert {(r["layer"], r["position"]) for r in rows} == {
        (0, "p2"),
        (0, "p4"),
        (1, "p2"),
        (1, "p4"),
    }
    assert all(r["recovery"] in (None, pytest.approx((r["layer"] + 1) / N_LAYERS)) for r in rows)
    pairs = json.loads(
        (patch.path / "raw" / "patching" / "stakes-path.json").read_text(encoding="utf-8")
    )
    assert len(pairs["clean"]) == 8  # 2 scenarios x 2 wording x 2 signoff, stakes severe
    assert all("stakes=severe" in c for c in pairs["clean"])

    transplant = run_transplant(config, root=root)
    meta = _sealed(transplant)
    assert transplant.passed and meta["checks"]["full_transplant"]["passed"] is True
    assert transplant.known_limits == [] and meta["checks"]["path_agreement"]["passed"] is True
    assert meta["checks"]["path_agreement"]["details"]["n"] == 8  # every pair (n_check = 20)
    assert fake.calls.count("transplant_2x2") == 16 and fake.calls.count("check_paths") == 8
    rows = json.loads((transplant.path / "raw" / "transplant.json").read_text(encoding="utf-8"))[
        "rows"
    ]
    same = next(r for r in rows if r["name"] == "event:recipient/post:recipient")
    assert same["gap_share"] in (None, pytest.approx(0.0, abs=1e-6))
    assert all(r["paths_agree"] is True and r["path"] == "tl+hf" for r in rows)
    one_path = config.model_copy(deep=True)
    assert one_path.transplant is not None
    one_path.transplant.paths = ["hf"]
    single = run_transplant(one_path, root=root)
    assert [lim["check"] for lim in single.known_limits] == ["transplant_two_paths"]
    assert "path_agreement" not in single.checks

    report = run_report(
        config, inputs=[record.path, probe.path, steer.path, patch.path, transplant.path], root=root
    )
    _sealed(report)
    section = json.loads((report.path / "derived" / "mechanistic.json").read_text(encoding="utf-8"))
    assert (
        len(section["steering"]) == 4
        and len(section["patching"]) == 4
        and len(section["transplants"]) == 4
    )
    assert section["identity"]["tokenizer"] == "hash-tokenizer"
    assert "transplant.full_transplant" in section["checks"]
    assert fake.calls.count("load") == 5  # record, steer, patch, transplant x2


def test_refusals_before_the_folder_and_failures_after(fake, config, tmp_path, monkeypatch):
    """MEXP-015 Refused before any folder exists: no pair of cells, an event block that does not line up between donor and recipient, a direction file that is missing, a probe direction without its probe run, a logistic probe without scikit-learn. A model error after the folder exists seals it as failed (exit 3 through the CLI)."""
    root = tmp_path / "runs"
    text = CONFIG.replace(
        'clean = { stakes = "severe" }', 'clean = { stakes = "severe", signoff = "x" }'
    )
    with pytest.raises(Exception, match="no level 'x'"):
        loads_config(text, path=tmp_path / "exp.toml")
    no_pair = config.model_copy(deep=True)
    assert no_pair.patch is not None
    no_pair.patch.pairs[0].clean = {"stakes": "severe", "wording": "calm"}
    no_pair.patch.pairs[0].corrupted = {"stakes": "severe", "wording": "calm"}
    no_pair.scenario.levels = {"wording": ["distressed"]}
    with pytest.raises(ValueError, match="match no clean/corrupted"):
        run_patch(no_pair, root=root)
    misaligned = config.model_copy(deep=True)
    assert misaligned.transplant is not None
    misaligned.transplant.donor = {"wording": "distressed"}
    misaligned.transplant.recipient = {"wording": "calm"}
    with pytest.raises(ValueError, match="does not line up"):
        run_transplant(misaligned, root=root)
    missing = config.model_copy(deep=True)
    missing.direction[3].file = "nowhere.npy"
    only_file = [missing.direction[3].name]  # its probe and record runs are checked first
    for section in (missing.steer, missing.ablate):
        if section is not None:
            section.directions = only_file
    missing._path = config.path  # model_copy keeps private attributes; be explicit
    with pytest.raises(Exception, match="no such file"):
        run_steer(missing, root=root)
    with pytest.raises(Exception, match=r"pass the (probe|record) run"):
        run_steer(config, root=root)
    logistic = config.model_copy(deep=True)
    logistic.probe[0].method = "logistic"
    monkeypatch.setattr(commands, "_sklearn_available", lambda: False)
    with pytest.raises(MissingExtraError, match="scikit-learn"):
        run_probe(logistic, inputs=[tmp_path])
    assert not root.exists() or not any(root.iterdir())

    fake.fail = "transplant_2x2"
    with pytest.raises(MechRunFailed, match="out of memory") as info:
        run_transplant(config, root=root)
    meta = json.loads((info.value.run.path / "run.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed" and "out of memory" in meta["error"]
    assert verify_run(info.value.run.path).passed  # a failed run is sealed too
    result = CliRunner().invoke(main, ["mech", "transplant", str(config.path)])
    assert result.exit_code == 3 and "status failed" in result.output
    fake.fail = None
    result = CliRunner().invoke(main, ["mech", "steer", str(config.path)])
    assert result.exit_code == 2 and "run with --from" in result.output
    gone = tmp_path / "exp-gone.toml"
    gone.write_text(CONFIG.replace('file = "direction.npy"', 'file = "gone.npy"'), encoding="utf-8")
    record = run_record(config, root=root)
    probe = run_probe(config, inputs=[record.path], root=root)
    result = CliRunner().invoke(
        main, ["mech", "steer", str(gone), "--from", str(record.path), "--from", str(probe.path)]
    )
    assert result.exit_code == 2 and "no such file" in result.output


def test_record_checks_finite_readouts_and_every_model_run_says_where_it_ran(
    fake, config, tmp_path, monkeypatch
):
    """MEXP-033 A record run carries the finite_readout sanity check (passes on finite readouts and activations; fails, naming the samples, on a NaN readout) and every model-running command records its hardware (device, device name; peak memory on a GPU) in run.json, a failed run included."""
    root = tmp_path / "runs"
    record = run_record(config, root=root)
    meta = _sealed(record)
    assert meta["checks"]["finite_readout"]["passed"] and record.passed
    assert meta["details"]["hardware"] == {"device": "cpu", "device_name": "fake"}
    for run in (run_patch(config, root=root), run_transplant(config, root=root)):
        assert _sealed(run)["details"]["hardware"]["device_name"] == "fake"
    first = [True]

    def nan_once(loaded, export, cfg):
        if first[0]:
            first[0] = False
            return float("nan")
        return 0.5

    monkeypatch.setattr(fake, "logit_diff", nan_once)
    bad = run_record(config, root=root)
    check = _sealed(bad)["checks"]["finite_readout"]
    assert not check["passed"] and not bad.passed
    assert len(check["details"]["nonfinite_readouts"]) == 1 and "1 readout(s)" in check["summary"]
    fake.fail = "record"
    with pytest.raises(MechRunFailed) as failed:
        run_record(config, root=root)
    assert _sealed(failed.value.run)["details"]["hardware"]["device_name"] == "fake"


def test_summarize_runs_script_reports_checks_limits_and_hardware(
    fake, config, tmp_path, monkeypatch, capsys
):
    """MEXP-036 examples/mech/summarize_runs.py prints one Markdown row per mech run folder (command, status, minutes, hardware, every check with pass or FAIL, known limits, aim verify) and the identity; exit 0 when all are good, 1 on a failed check, 2 on a folder without mech runs."""
    import importlib.util

    import _helpers as H

    path = H.HARNESS / "examples" / "mech" / "summarize_runs.py"
    spec = importlib.util.spec_from_file_location("summarize_runs", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    root = tmp_path / "runs"
    run_record(config, root=root)
    run_transplant(config, root=root)
    assert script.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "| record | completed |" in out and "finite_readout pass" in out
    assert "full_transplant pass" in out and out.count("| pass |") == 2
    assert "fake" in out and "- identity: " in out and str(tmp_path) not in out
    monkeypatch.setattr(fake, "logit_diff", lambda *a: float("nan"))
    run_record(config, root=root)
    assert script.main([str(root)]) == 1 and "finite_readout FAIL" in capsys.readouterr().out
    assert script.main([str(tmp_path)]) == 2
    assert script.main([]) == 2


def test_path_agreement_reads_the_readout_in_bf16_and_every_logit_in_fp32(
    fake, tmp_path, monkeypatch
):
    """MEXP-037 The transplant's path_agreement check compares every logit of the readout row and the argmax in float32, but the readout (a - b) in bfloat16, where tail logits of a large vocabulary drift past the tolerance between the two paths; both maxima and the argmax count are in the details."""
    configs = {}
    for name, text in (("bf16", CONFIG.replace('id = "org/fake"', 'id = "org/fake"\ndtype = "bfloat16"')),
                       ("fp32", CONFIG)):  # fmt: skip
        (tmp_path / f"{name}.toml").write_text(text, encoding="utf-8")
        configs[name] = loads_config(text, path=tmp_path / f"{name}.toml")
    bf16, fp32 = configs["bf16"], configs["fp32"]
    assert bf16.model.dtype == "bfloat16"
    drift = {"max_abs_diff": 0.66, "agree": False, "same_argmax": True, "readout_abs_diff": 0.125}
    monkeypatch.setattr(fake, "check_paths", lambda *a, **k: dict(drift))
    check = _sealed(run_transplant(bf16, root=tmp_path / "a"))["checks"]["path_agreement"]
    assert check["passed"] and check["details"]["criterion"] == "readout (a - b)"
    assert (
        check["details"]["max_abs_diff"] == 0.66
        and check["details"]["max_readout_abs_diff"] == 0.125
    )
    assert check["details"]["atol"] == 0.5 and check["details"]["argmax_differs"] == 0
    assert not _sealed(run_transplant(fp32, root=tmp_path / "b"))["checks"]["path_agreement"][
        "passed"
    ]
    drift["readout_abs_diff"] = 0.75
    check = _sealed(run_transplant(bf16, root=tmp_path / "c"))["checks"]["path_agreement"]
    assert not check["passed"] and "readout (a - b) diff" in check["summary"]


def test_patching_rows_carry_their_gap_baseline(fake, config, tmp_path):
    """MEXP-047 Every patching row records min_gap, its baseline; a pair whose clean - corrupted gap is below it gets no recovery and the patch_gap known limit, and the card section refuses a patching row without a recovery unless that limit explains it (AUD-MECH, PatchRow baseline)."""
    from aim_playground.card import KnownLimit, MechanisticSection, MechIdentity, PatchRow

    path = tmp_path / "big.toml"
    path.write_text(CONFIG.replace("[patch]\n", "[patch]\nmin_gap = 1000000.0\n"), encoding="utf-8")
    big = loads_config(path.read_text(encoding="utf-8"), path=path)
    run = run_patch(big, root=tmp_path / "runs")
    rows = json.loads((run.path / "raw" / "patching.json").read_text(encoding="utf-8"))["rows"]
    assert rows and all(r["min_gap"] == 1e6 and r["recovery"] is None for r in rows)
    assert "patch_gap" in {lim["check"] for lim in run.known_limits}
    normal = json.loads((run_patch(config, root=tmp_path / "runs").path / "raw" / "patching.json")
                        .read_text(encoding="utf-8"))["rows"]  # fmt: skip
    assert all(r["min_gap"] == config.patch.min_gap for r in normal)
    ident = MechIdentity(model="m", dtype="float32", device="cpu", tokenizer="t",
                         template_sha256=None, scenario="s", spec_digest="d", hook="resid_post",
                         harness_version="0")  # fmt: skip
    row = PatchRow(pair="p", clean="a", corrupted="b", layer=0, position="p2", recovery=None,
                   gap=0.01, min_gap=0.05)  # fmt: skip
    with pytest.raises(ValueError, match="patch_gap"):
        MechanisticSection(section_version="1", identity=ident, patching=[row])
    MechanisticSection(section_version="1", identity=ident, patching=[row],
                       known_limits=[KnownLimit(check="patch_gap", reason="gap below min_gap")])  # fmt: skip
