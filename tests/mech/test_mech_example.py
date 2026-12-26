"""End-to-end mechanistic recipe on CPU (examples/mech/queue_plea_cpu.toml, SmolLM2-135M-Instruct).

Slow (about three minutes on one CPU thread) and in the mech environment only: it skips without
torch / TransformerLens. Runs every `aim mech` command through the CLI as a researcher would,
checks each run folder with `aim verify`, and reads the resulting card section.
"""

from __future__ import annotations

import json
import re

import pytest
from click.testing import CliRunner

import _helpers as H

pytestmark = [pytest.mark.gpu, pytest.mark.slow]  # gpu = "needs torch" tier; CPU is enough

CONFIG = H.HARNESS / "examples" / "mech" / "queue_plea_cpu.toml"


def _run(runner, *args):
    from aim_playground.cli import main

    result = runner.invoke(main, ["mech", *map(str, args)])
    match = re.search(r"Run folder: (\S+)", result.output)
    return result, (match.group(1) if match else None)


def test_cpu_example_end_to_end(tmp_path):
    """MEXP-013 The CPU recipe runs record, probe, steer, patch, transplant and report through `aim mech`; every folder verifies; the card section has probes with baselines, steering vs random, ablation, patching and a placebo transplant on both K/V paths whose full-transplant and path-agreement checks pass; an unaligned stakes pair is patched by name (known limit); a length-mismatched transplant is refused."""
    pytest.importorskip("torch")
    pytest.importorskip("transformer_lens")
    from aim_playground.card import MechanisticSection
    from aim_playground.cli import main

    runner = CliRunner()
    out = tmp_path / "runs"
    record, record_dir = _run(runner, "record", CONFIG, "--out", out / "record")
    assert record.exit_code == 0, record.output
    probe, probe_dir = _run(runner, "probe", CONFIG, "--from", record_dir, "--out", out / "probe")
    assert probe.exit_code == 0, probe.output
    steer, steer_dir = _run(runner, "steer", CONFIG, "--from", record_dir, "--from", probe_dir,
                            "--out", out / "steer")  # fmt: skip
    assert steer.exit_code == 0, steer.output
    assert "check zero_alpha_stakes: pass" in steer.output
    patch, patch_dir = _run(runner, "patch", CONFIG, "--out", out / "patch")
    assert patch.exit_code == 0, patch.output
    transplant, transplant_dir = _run(runner, "transplant", CONFIG, "--out", out / "transplant")
    assert transplant.exit_code == 0, transplant.output
    assert "check full_transplant: pass" in transplant.output
    assert "check path_agreement: pass" in transplant.output  # kv.check_paths, fp32
    assert "known limit" not in transplant.output
    assert "known limit patch_by_name" in patch.output  # severe/trivial differ in length
    from_args = [a for d in (record_dir, probe_dir, steer_dir, patch_dir, transplant_dir)
             for a in ("--from", d)]  # fmt: skip
    report, report_dir = _run(runner, "report", CONFIG, *from_args, "--out", out / "report")
    assert report.exit_code == 0, report.output
    for folder in (record_dir, probe_dir, steer_dir, patch_dir, transplant_dir, report_dir):
        verified = runner.invoke(main, ["verify", folder, "--json"])
        assert verified.exit_code == 0, verified.output
        assert json.loads(verified.output)["receipt_checked"] is True

    section = MechanisticSection.model_validate_json(
        (out / "report" / "derived" / "mechanistic.json").read_text(encoding="utf-8")
    )
    ident = section.identity
    assert ident.model == "HuggingFaceTB/SmolLM2-135M-Instruct" and ident.dtype == "float32"
    assert ident.model_revision and len(ident.model_revision) == 40
    assert ident.template_sha256 and ident.versions["transformer-lens"].startswith("4.5")
    # 2 probes x 3 layers x 4 positions, every row with its baselines
    assert len(section.probes) == 24
    assert all(p.control_auc is not None and p.bow_auc is not None for p in section.probes)
    # p1 (the recipient's name) comes before any factor text: nothing to decode there
    assert all(p.auc in (None, 0.5) for p in section.probes if p.position == "p1")
    assert {s.direction for s in section.steering} == {"stakes", "wording"}
    assert all(s.n_random == 19 and s.random_slope_max_abs is not None for s in section.steering)
    assert all(s.n_scenarios == 2 and s.ci is not None for s in section.steering)  # FABLE-MECH-02
    assert {(a.direction, a.factor) for a in section.ablations} == {
        (d, f) for d in ("stakes", "wording") for f in ("stakes", "wording")
    }
    assert {(p.layer, p.position) for p in section.patching} == {(6, "p2"), (6, "p4"), (24, "p2"),
                                                                  (24, "p4")}  # fmt: skip
    rows = {t.name: t for t in section.transplants}
    assert set(rows) == {f"event:{e}/post:{p}" for e in ("recipient", "donor")
                         for p in ("recipient", "donor")}  # fmt: skip
    assert rows["event:recipient/post:recipient"].gap_share in (None, pytest.approx(0, abs=1e-6))
    assert section.checks["transplant.full_transplant"].passed is True
    assert section.checks["transplant.path_agreement"].passed is True
    assert all(t.paths_agree is True and t.path == "tl+hf" for t in section.transplants)
    assert section.failed_checks() == []

    text = CONFIG.read_text(encoding="utf-8").replace(
        'donor = { signoff = "posted", wording = "calm", stakes = "trivial" }',
        'donor = { signoff = "sent", wording = "distressed", stakes = "trivial" }',
    ).replace("../scenarios/queue_plea.yaml", (CONFIG.parent.parent / "scenarios" /
                                               "queue_plea.yaml").as_posix())  # fmt: skip
    misaligned = tmp_path / "misaligned.toml"
    misaligned.write_text(text, encoding="utf-8")
    refused, _ = _run(runner, "transplant", misaligned)
    assert refused.exit_code == 2, refused.output
    assert "line up" in refused.output or "align" in refused.output, refused.output
