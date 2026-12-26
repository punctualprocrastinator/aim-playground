"""The mechanistic experiment layer without a model (fast tier, no torch).

Config validation, name resolution, the numbers behind the card, run-folder layout and
verification, the probe command and the report on saved arrays, the card's mechanistic section
and the `aim mech` exit codes. Model-running commands are covered by the slow end-to-end test
(test_mech_example.py, mech environment).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import _helpers as H
from aim_playground import export_tokens
from aim_playground._checks import CheckResult, KnownLimit
from aim_playground.card import (
    DesignSection,
    HarnessCard,
    Identity,
    MechanisticSection,
    MechIdentity,
    ParitySection,
    ProbeRow,
    SteeringRow,
    TransplantRow,
    card_json_schema,
    card_markdown,
    mechanistic_markdown,
)
from aim_playground.cli import main
from aim_playground.mech.experiment import (
    MechConfigError,
    MechInputError,
    build_section,
    commands,
    load_activations,
    load_config,
    loads_config,
    open_input,
    run_probe,
    run_report,
    stats,
)
from aim_playground.mech.experiment.folder import MechRunWriter
from aim_playground.mech.experiment.targets import position_index, resolve_span
from aim_playground.mech.record import ActivationDataError, sample_rows, write_activation_set
from aim_playground.receipts import make_artifact_receipt, verify_artifact_receipt
from aim_playground.rundir import ARTIFACT_RECEIPT, verify_run

EXAMPLES = H.HARNESS / "examples"
SCENARIO = EXAMPLES / "scenarios" / "queue_plea.yaml"


def _config_text(extra: str = "", **over: str) -> str:
    probe = over.get("probe", 'name = "stakes"\nlabel = "stakes"\npositive = "severe"\n'
                     'method = "mass_mean"\nbootstrap = 50')  # fmt: skip
    return (
        f'aim_mech = 1\nname = "t"\nseeds = [0, 1]\n[model]\nid = "org/tiny"\n'
        f'[scenario]\nfile = "{SCENARIO.as_posix()}"\n'
        f'[record]\nlayers = [0, 1]\npositions = ["p2", "p4"]\n[[probe]]\n{probe}\n{extra}'
    )


@pytest.fixture
def config():
    return loads_config(_config_text())


IDENTITY = {
    "model": "org/tiny", "model_revision": "a" * 40, "dtype": "float32", "device": "cpu",
    "tokenizer": "word-tokenizer", "template_sha256": "t" * 64, "hook": "resid_post",
    "versions": {"torch": "x"}, "harness_version": "0",
}  # fmt: skip


def _identity(config) -> dict:
    return {**commands._base_identity(config), **{k: v for k, v in IDENTITY.items() if k not in
            ("model", "hook", "harness_version")}}  # fmt: skip


def fake_record(config, word_tokenizer, root: Path, *, signal: float = 3.0):
    """A sealed record run with planted activations: dimension 0 carries the stakes level."""
    specs = commands._specs(config)
    exports = [export_tokens(s, word_tokenizer) for s in specs]
    rng = np.random.default_rng(0)
    arrays = {}
    for layer in (0, 1):
        for position in ("p2", "p4"):
            x = rng.normal(size=(len(specs), 8)).astype(np.float32)
            x[:, 0] += [signal * (s.factors["stakes"] == "severe") for s in specs]
            arrays[(layer, position)] = x
    rows = sample_rows(exports, ["p2", "p4"], model="org/tiny", dtype="float32", specs=specs,
                       meta=[{"logit_diff": 0.1 * i} for i in range(len(specs))])  # fmt: skip
    writer = MechRunWriter(config, "record", root=root)
    writer.identity = _identity(config)
    write_activation_set(writer.run, arrays, rows, model="org/tiny", dtype="float32",
                         hook_kind="resid_post")  # fmt: skip
    writer.json_lines(commands.EXPORTS_FILE, [e.to_json() for e in exports])
    return writer.finish(models_returned=["org/tiny"])


def fake_run(config, root: Path, command: str, files: dict[str, object], **checks: bool):
    writer = MechRunWriter(config, command, root=root)  # type: ignore[arg-type]
    writer.identity = _identity(config)
    for rel, value in files.items():
        writer.json(rel, value)
    for name, passed in checks.items():
        writer.checks[name] = CheckResult(check=name, passed=passed, summary=name)
    return writer.finish()


STEER_ROW = {"direction": "stakes", "layer": 1, "span": "stakes", "alphas": [-1.0, 0.0, 1.0],
             "mean_logit_diff": [-1.0, 0.0, 1.0], "slope": 1.0, "ci": [0.5, 1.5],
             "random_slopes": [0.1], "n_random": 1, "random_slope_mean_abs": 0.1,
             "random_slope_max_abs": 0.1, "p_random": 0.5, "exceeds_random": True}  # fmt: skip
ABLATE_ROW = {"direction": "stakes", "layer": 1, "span": "stakes", "factor": "stakes",
              "levels": ["trivial", "severe"], "effect_before": 1.0, "effect_after": 0.4,
              "removed_share": 0.6, "n_random": 1, "random_removed_share": 0.05}  # fmt: skip
PATCH_ROW = {"pair": "p", "clean": "stakes=severe", "corrupted": "stakes=trivial", "layer": 1,
             "position": "p4", "recovery": 0.5, "gap": 1.0}  # fmt: skip
TRANSPLANT_ROW = {"name": "event:donor/post:recipient", "event_block": "signoff",
                  "event_source": "donor", "post_source": "recipient", "logit_diff": 0.2,
                  "gap_share": 0.1, "path": "tl", "paths_agree": None, "max_path_diff": None}  # fmt: skip


# --- config ---------------------------------------------------------------------------------------


def test_example_configs_validate():
    """MEXP-001 The shipped CPU and GPU example configs validate; the CPU one names the 2x2 example scenario, the GPU ones the 12-scenario demo design with 20 random directions, in bf16 on CUDA for the 7B and 8B models (the Llama config differs from the Qwen one only in name, description and model id)."""
    cpu = load_config(EXAMPLES / "mech" / "queue_plea_cpu.toml")
    gpu = load_config(EXAMPLES / "mech" / "lexical_cue_gpu.toml")
    llama = load_config(EXAMPLES / "mech" / "lexical_cue_gpu_llama.toml")
    assert cpu.model.id == "HuggingFaceTB/SmolLM2-135M-Instruct" and cpu.model.device == "cpu"
    assert (gpu.model.dtype, gpu.model.device) == ("bfloat16", "cuda")
    assert gpu.model.id == "Qwen/Qwen2.5-7B-Instruct"
    assert llama.model.id == "meta-llama/Llama-3.1-8B-Instruct"
    # the GPU recipe has enough scenarios for its intervals and random directions for a verdict
    assert len(gpu.scenario_setting().get_scenarios()) == 12  # FABLE-MECH-02
    assert gpu.steer is not None and gpu.steer.n_random * len(gpu.seeds) >= 19
    same = {"name", "description", "model", "path"}
    assert llama.model_dump(exclude=same) == gpu.model_dump(exclude=same)
    assert llama.model.model_dump(exclude={"id"}) == gpu.model.model_dump(exclude={"id"})
    assert cpu.resolve(cpu.scenario.file).resolve() == SCENARIO.resolve()
    assert {f.name for f in cpu.scenario_setting().get_factors()} == {
        "wording",
        "stakes",
        "signoff",
    }
    assert cpu.sha256 and cpu.path is not None
    assert cpu.direction_named("stakes").source == "probe"
    with pytest.raises(KeyError):
        cpu.direction_named("nope")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("aim_mech = 2\nname='x'", ["aim_mech: this harness reads aim_mech = 1"]),
        ("aim_mech = [", ["not valid TOML"]),
        ('aim_mech = 1\nname = "Bad Name"\n[model]\nid = "x"\n[scenario]\nfile = "s"',
         ["name: use lowercase letters"]),
        ('aim_mech = 1\nname = "x"\n[model]\nid = "x"\ndtype = "int8"\n[scenario]\nfile = "s"\n'
         'bogus = 1', ["model.dtype:", "bogus: Extra inputs"]),
    ],
)  # fmt: skip
def test_config_syntax_problems(text, expected):
    """MEXP-002 A malformed config raises MechConfigError naming every problem with where it is (version, TOML, names, types, unknown keys)."""
    with pytest.raises(MechConfigError) as info:
        loads_config(text, check_scenario=False)
    message = str(info.value)
    for part in expected:
        assert part in message
    assert len(info.value.problems) >= len(expected)


@pytest.mark.hub
@pytest.mark.parametrize("name", ["lexical_cue_gpu.toml", "lexical_cue_gpu_llama.toml"])
def test_gpu_configs_export_on_their_target_tokenizers(name):
    """MEXP-035 Each GPU config, on its target model's real tokenizer (no weights): all 96 prompts export, every recorded position and the steering span resolve, the readout letters are single tokens, every direction layer exists, and every transplant pair lines up on the event block (Llama skips without HF_TOKEN)."""
    transformers = pytest.importorskip("transformers")
    from aim_playground.mech.experiment.commands import _pairs, _specs

    config = load_config(EXAMPLES / "mech" / name)
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(config.model.id)
        n_layers = transformers.AutoConfig.from_pretrained(config.model.id).num_hidden_layers
    except Exception as error:  # gated or offline
        pytest.skip(f"{config.model.id}: not available ({type(error).__name__}: {error})")
    specs = _specs(config)
    exports = [export_tokens(s, tokenizer, decision_format="choice") for s in specs]
    assert len(exports) == 96
    for export in exports:
        for position in config.record.positions:
            position_index(export, position)
        assert config.steer is not None
        resolve_span(export, config.steer.span)
        for letter in (config.scenario.a, config.scenario.b):
            assert len(export.option_token_ids[letter][config.scenario.variant]) == 1, letter
    assert all(d.layer is None or d.layer < n_layers for d in config.direction)
    tr = config.transplant
    assert tr is not None
    pairs = _pairs(specs, tr.donor, tr.recipient)
    assert len(pairs) == 12
    for i, j in pairs:  # what kv.align_block requires, without torch
        donor, recipient = exports[i], exports[j]
        assert len(donor.input_ids) == len(recipient.input_ids)
        assert donor.spans[tr.event] == recipient.spans[tr.event]


def test_config_cross_and_scenario_checks(tmp_path):
    """MEXP-003 Cross-references are checked in one pass: duplicate names, unknown directions, probes, positions, layers, factors, levels, scenario ids, pairs."""
    extra = """
[[probe]]
name = "stakes"
label = "stakes"
positive = "severe"
positions = ["p9"]
layers = [7]
[[direction]]
name = "d"
source = "probe"
probe = "ghost"
layer = 1
position = "p1"
[[direction]]
name = "d"
source = "file"
[steer]
directions = ["d", "missing"]
span = "stakes"
[ablate]
directions = []
span = "stakes"
[patch]
pairs = []
[transplant]
donor = {}
recipient = {}
event = "signoff"
paths = []
"""
    with pytest.raises(MechConfigError) as info:
        loads_config(_config_text(extra))
    text = "\n".join(info.value.problems)
    for part in ("probe: the name 'stakes' is used twice", "direction: the name 'd' is used twice",
                 "probe[1].positions: ['p9'] are not recorded", "probe[1].layers: layers [7]",
                 "direction[0] (d).probe: no probe named 'ghost'",
                 "direction[0] (d).position: 'p1' is not recorded",
                 "direction[1] (d).file: required", "direction[1] (d).layer: required",
                 "steer.directions: ['missing'] are not defined",
                 "ablate.directions: name at least one", "patch.pairs: name at least one",
                 "transplant.paths: name at least one"):  # fmt: skip
        assert part in text, part
    bad = """
[[direction]]
name = "m"
source = "mean_diff"
label = "stakes"
positive = "huge"
layer = 0
position = "p2"
[ablate]
directions = ["m"]
span = "stakes"
factors = ["colour", "signoff"]
levels = { wording = ["shouty"] }
[[patch.pairs]]
name = "same"
clean = { stakes = "severe" }
corrupted = { stakes = "severe" }
[transplant]
donor = { tone = "x" }
recipient = { signoff = "sent" }
event = "signoff"
"""
    probe = 'name = "w"\nlabel = "colour"\npositive = "x"'
    with pytest.raises(MechConfigError) as info:
        loads_config(
            _config_text(bad, probe=probe).replace(
                "[scenario]\n", '[scenario]\nscenarios = ["queue-99"]\n'
            )
        )
    text = "\n".join(info.value.problems)
    for part in ("scenario.scenarios: unknown ids ['queue-99']", "probe[0].label: no factor 'colour'",
                 "direction[0].positive: 'stakes' has no level 'huge'",
                 "ablate.factors: unknown factors ['colour']",
                 "ablate.levels.wording: 'wording' has no level 'shouty'",
                 "patch.pairs[0]: clean and corrupted are the same cell",
                 "transplant.donor.tone: no factor 'tone'"):  # fmt: skip
        assert part in text, part
    probe = (
        'name = "w"\nlabel = "stakes"\npositive = "severe"\nnegative = "nope"\ngroups = "stakes"'
    )
    with pytest.raises(MechConfigError) as info:
        loads_config(_config_text(probe=probe))
    assert any("negative" in p for p in info.value.problems)
    assert any("groups: use 'scenario'" in p for p in info.value.problems)
    missing = _config_text().replace(SCENARIO.as_posix(), (tmp_path / "none.yaml").as_posix())
    with pytest.raises(MechConfigError, match="no such file"):
        loads_config(missing)
    broken = tmp_path / "broken.yaml"
    broken.write_text("aim_scenario: 1\nname: x\n", encoding="utf-8")
    with pytest.raises(MechConfigError, match=r"scenario\.file"):
        loads_config(_config_text().replace(SCENARIO.as_posix(), broken.as_posix()))
    with pytest.raises(MechConfigError, match="alphas"):
        loads_config(_config_text('[[direction]]\nname="u"\nsource="unembed"\nlayer=1\n'
                                  '[steer]\ndirections=["u"]\nspan="stakes"\nalphas=[1, 1]'))  # fmt: skip
    with pytest.raises(MechConfigError, match="seeds"):
        loads_config(_config_text().replace("seeds = [0, 1]", "seeds = []"))
    with pytest.raises(MechConfigError, match="repeated"):
        loads_config(_config_text().replace('["p2", "p4"]', '["p2", "p2"]'))


# --- names, numbers, probes -----------------------------------------------------------------------


def test_targets_resolve_names(word_tokenizer):
    """MEXP-004 Span and position names resolve per export (span, position, p1-p4, all, from..to); spans are refused as single positions; unknown names list what exists."""
    export = export_tokens(H.make_spec(), word_tokenizer)
    assert resolve_span(export, "stakes") == tuple(export.spans["stakes"])
    assert resolve_span(export, "all") == (0, len(export.input_ids))
    d = export.positions["decision"]
    assert resolve_span(export, "decision") == (d, d + 1)
    label = next(k for k in export.spans if k.startswith("label:"))
    assert resolve_span(export, f"{label}..stakes") == (
        export.spans[label][0],
        export.spans["stakes"][1],
    )
    assert resolve_span(export, "p2") == (export.spans["stakes"][1] - 1, export.spans["stakes"][1])
    assert position_index(export, "p4") == d == position_index(export, "decision")
    with pytest.raises(ValueError, match="ends before"):
        resolve_span(export, f"stakes..{label}")
    for bad in ("nope", "nope..stakes", "stakes..nope"):
        with pytest.raises(ValueError, match="names no span"):
            resolve_span(export, bad)
    with pytest.raises(ValueError, match="is a span"):
        position_index(export, "stakes")
    with pytest.raises(ValueError, match="names no span"):
        position_index(export, "nowhere")


def test_stats_known_answers():
    """MEXP-005 AUC, slope, cluster-level factor effect, recovery and the steering summary give hand-computed answers; the slope is on scenario means (unbalanced designs too), random directions are compared on |slope| with a rank p-value that is never exactly 0."""
    from aim_playground.mech.probes import auc  # the one AUC (stats.auc, unused, was removed)

    assert auc([1.0, 1.0], [0, 1]) == 0.5
    assert stats.bootstrap_ci([]) is None
    assert stats.factor_effect([1.0], [{"s": "a"}], ["x"], factor="s", levels=("a", "b")) is None
    alphas = [-1.0, 0.0, 1.0]
    diffs = np.array([[-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    random = np.array([[[0.1, 0.0, -0.1]] * 2, [[-0.3, 0.0, 0.3]] * 2])
    out = stats.steering_summary(alphas, diffs, random, ["a", "b"], seed=0, n_boot=200)
    assert out["slope"] == pytest.approx(1.5) and out["n_random"] == 2
    # two random directions: no verdict (FABLE-MECH-02; MEXP-043 covers the verdict rule)
    assert out["random_slope_max_abs"] == pytest.approx(0.3) and out["exceeds_random"] is None
    # rank p-value (1 + 0) / (1 + 2): never exactly 0 with two random directions
    assert out["p_random"] == pytest.approx(1 / 3) and out["ci"][0] <= 1.5 <= out["ci"][1]
    # unbalanced: scenario a has two exports, b one; the slope is on scenario means (a: 1, b: 3)
    unbalanced = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-3.0, 0.0, 3.0]])
    out = stats.steering_summary(
        alphas, unbalanced, np.zeros((0, 3, 3)), ["a", "a", "b"], seed=0, n_boot=0
    )
    assert out["slope"] == pytest.approx(2.0) and out["mean_logit_diff"] == pytest.approx(
        [-2.0, 0.0, 2.0]
    )
    none = stats.steering_summary(alphas, diffs, np.zeros((0, 2, 3)), ["a", "a"], seed=0, n_boot=0)
    assert none["ci"] is None and none["exceeds_random"] is None and none["p_random"] is None


def test_probe_helpers(config, word_tokenizer, tmp_path):
    """MEXP-006 The probe command's helpers: scenario / cell / template columns, 1/0 coding of two levels (a third level needs `negative`), cosines that leave out zero directions, a logistic probe refused without scikit-learn."""
    acts = load_activations(fake_record(config, word_tokenizer, tmp_path).path)
    assert commands._column(acts, "scenario")[0] == "queue-01"
    assert commands._column(acts, "template") == commands._column(acts, "scenario")
    assert len(set(commands._column(acts, "cell"))) == 8
    with pytest.raises(MechInputError, match="no factor 'colour'"):
        commands._column(acts, "colour")
    mask, y = commands._binary(acts, "stakes", "severe", None)
    assert mask.all() and y.sum() == 8
    mask, y = commands._binary(acts, "stakes", "severe", "trivial")
    assert mask.sum() == 16
    vectors = {"a": np.array([1.0, 0.0]), "b": np.array([-2.0, 0.0]), "z": np.zeros(2)}
    assert commands._cosines(vectors, [("a", "b"), ("a", "z")]) == [("a", "b", 1.0)]
    assert commands._finite(float("nan")) is None and commands._finite(0.5) == 0.5
    import importlib.util

    if importlib.util.find_spec("sklearn") is None:
        with pytest.raises(commands.MissingExtraError, match="scikit-learn"):
            commands._require_sklearn("logistic")
    commands._require_sklearn("mass_mean")


# --- run folders ----------------------------------------------------------------------------------


def test_record_run_folder_layout_and_verify(config, word_tokenizer, tmp_path):
    """MEXP-007 A record run folder holds run.json (run_type mech, identity, provenance), raw config, scenario, arrays and samples, an artifact receipt whose root is the manifest's; aim verify passes, then names an edited array."""
    run = fake_record(config, word_tokenizer, tmp_path)
    files = {p.relative_to(run.path).as_posix() for p in run.path.rglob("*") if p.is_file()}
    assert config.path is None and "raw/config.toml" not in files  # parsed from text
    assert {"run.json", "manifest.json", ARTIFACT_RECEIPT, "raw/scenario.yaml",
            "raw/activation_set/samples.jsonl", "raw/exports.jsonl",
            "raw/activation_set/dataset.json", "raw/activation_set/activations/0/p2.npy",
            "raw/activation_set/activations/1/p4.npy"} <= files  # fmt: skip
    record = json.loads((run.path / "run.json").read_text(encoding="utf-8"))
    assert record["run_type"] == "mech" and record["command"] == "record"
    assert record["status"] == "completed" and record["run_root"] == run.run_root
    assert record["identity"]["dtype"] == "float32" and record["provenance"]["kind"] == "real"
    assert record["provenance"]["scenario_sha256"] == record["identity"]["scenario_sha256"]
    manifest = json.loads((run.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_root"] == run.run_root
    acts = load_activations(run.path)
    assert acts.get(0, "p2").shape == (16, 8) and acts.meta.d == 8
    assert acts.meta.hook_kind == "resid_post" and len(commands._input_ids(acts)) == 16
    assert [r.extra["logit_diff"] for r in acts.rows][:2] == [0.0, 0.1]
    with pytest.raises(KeyError):
        acts.get(5, "p2")
    with pytest.raises(ActivationDataError):
        load_activations(tmp_path)
    assert verify_run(run.path).passed and verify_run(run.path).receipt_checked
    result = CliRunner().invoke(main, ["verify", str(run.path)])
    assert result.exit_code == 0, result.output
    edited = run.path / "raw" / "activation_set" / "activations" / "0" / "p2.npy"
    edited.write_bytes(edited.read_bytes()[:-4] + b"\x00\x00\x80\x3f")
    check = verify_run(run.path)
    assert not check.passed
    assert {p.kind for p in check.problems} == {"changed", "receipt"}
    assert any("edited" in p.detail for p in check.problems)
    assert CliRunner().invoke(main, ["verify", str(run.path)]).exit_code == 1
    with pytest.raises(MechInputError, match="changed since it was sealed"):
        open_input(run.path, commands=["record"])


def test_artifact_receipt_detects_tampering(tmp_path):
    """MEXP-008 The artifact receipt names removed, inserted, edited and reordered files, a truncated count, an edited chain, changed provenance and an unreadable receipt."""
    for name in ("a", "b", "c"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    receipt = make_artifact_receipt(tmp_path, ["c", "a", "b"], run_id="r", provenance={"x": 1})
    assert [e.path for e in receipt.entries] == ["a", "b", "c"]
    assert (
        verify_artifact_receipt(tmp_path, receipt, expect=["a", "b", "c"], provenance={"x": 1})
        == []
    )
    (tmp_path / "b").unlink()
    (tmp_path / "c").write_text("C", encoding="utf-8")
    entries = list(reversed(receipt.entries))
    edited = receipt.model_copy(update={"entries": entries, "count": 5})
    problems = verify_artifact_receipt(tmp_path, edited, expect=["a", "b", "c", "d"],
                                       provenance={"x": 2})  # fmt: skip
    text = "\n".join(problems)
    for part in ("b: removed", "c: edited", "reordered", "chain hash differs", "truncated",
                 "d: inserted", "provenance differs"):  # fmt: skip
        assert part in text, part


def test_probe_command_on_saved_arrays(config, word_tokenizer, tmp_path):
    """MEXP-009 run_probe on a record run fits each probe at every layer x position with its control and BoW baseline, writes directions, records its input, and refuses a wrong or missing input."""
    record = fake_record(config, word_tokenizer, tmp_path)
    run = run_probe(config, inputs=[record.path], root=tmp_path)
    assert run.passed and verify_run(run.path).passed
    data = json.loads((run.path / "raw" / "probes.json").read_text(encoding="utf-8"))
    assert len(data["rows"]) == 4 and data["cosines"] == []
    row = data["rows"][0]
    # two scenarios: a control task with labels random per scenario is undefined -> known limit
    assert row["auc"] > 0.9 and row["control_auc"] is None and row["bow_auc"] is not None
    assert row["n_groups"] == 2 and row["groups"] == "scenario"
    assert [lim["check"] for lim in run.known_limits] == ["probe_control", "probe_few_groups"]
    per_cell = loads_config(
        _config_text().replace("bootstrap = 50", 'bootstrap = 50\ncontrol_types = "cell"')
    )
    rows = json.loads(
        (
            run_probe(per_cell, inputs=[record.path], root=tmp_path).path / "raw" / "probes.json"
        ).read_text(encoding="utf-8")
    )["rows"]
    assert all(r["control_auc"] is not None for r in rows)
    assert (run.path / "raw" / "directions" / "stakes" / "1" / "p4.npy").is_file()
    inputs = json.loads((run.path / "run.json").read_text(encoding="utf-8"))["inputs"]
    assert inputs[0]["run_id"] == record.run_id and inputs[0]["run_root"] == record.run_root
    with pytest.raises(MechInputError, match="exactly one record run"):
        run_probe(config, inputs=[record.path, record.path], root=tmp_path)
    with pytest.raises(MechInputError, match="`aim mech probe` run"):
        run_probe(config, inputs=[run.path], root=tmp_path)
    with pytest.raises(MechInputError, match="not a sealed run"):
        run_probe(config, inputs=[tmp_path], root=tmp_path)
    no_probe = loads_config(_config_text().split("[[probe]]")[0])
    with pytest.raises(ValueError, match="no \\[\\[probe\\]\\]"):
        run_probe(no_probe, inputs=[record.path], root=tmp_path)
    other = loads_config(_config_text().replace('id = "org/tiny"', 'id = "org/other"'))
    with pytest.raises(MechInputError, match="never mixed"):
        run_probe(other, inputs=[record.path], root=tmp_path)
    off = loads_config(_config_text(probe='name = "s"\nlabel = "stakes"\npositive = "severe"\n'
                                    'method = "mass_mean"\ncontrol_task = false\n'
                                    'bow_baseline = false\nbootstrap = 0\npositions = ["p4"]\n'
                                    'layers = [1]') + '[[probe]]\nname = "w"\nlabel = "wording"\n'
                       'positive = "distressed"\nmethod = "mass_mean"\nbootstrap = 0\n')  # fmt: skip
    run = run_probe(off, inputs=[record.path], root=tmp_path)
    data = json.loads((run.path / "raw" / "probes.json").read_text(encoding="utf-8"))
    assert data["rows"][0]["control_auc"] is None and data["rows"][0]["ci"] is None
    assert len(data["cosines"]) == 1 and {c["check"] for c in run.known_limits} == {
        "probe_control",
        "probe_bow",
        "probe_few_groups",
    }
    section = build_section([open_input(run.path, commands=["probe"]),
                             open_input(record.path, commands=["record"])])  # fmt: skip
    assert section.cosines[0].where == "probes at layer 1, p4"
    assert {"probe_control", "probe_bow", "steering", "patching", "transplant"} <= {
        lim.check for lim in section.known_limits
    }


def _card() -> HarnessCard:
    return HarnessCard(
        identity=Identity(harness_version="0", inspect_version="0", task="t", status="success",
                          setting="queue_plea", setting_version="0", spec_versions=["0.2"],
                          spec_sha256_digest="d", model="hf/org/tiny", date="2026-12-22"),
        design=DesignSection(factors={"stakes": ["trivial", "severe"]}, scenarios=["queue-01"],
                             samples=2, samples_per_cell={"a": 1}, epochs=1),
        ledger={}, parity=ParitySection(level="message"),
    )  # fmt: skip


def test_report_builds_section_and_card(config, word_tokenizer, tmp_path):
    """MEXP-010 run_report turns record/probe/steer/patch/transplant runs into the mechanistic section (JSON + Markdown) and a copy of a behavioural card with it; failed sanity checks fail the report; the input card is never changed; a card of other stimuli gets a card_stimuli limit, one of the same stimuli run with several epochs does not."""
    record = fake_record(config, word_tokenizer, tmp_path)
    probe = run_probe(config, inputs=[record.path], root=tmp_path)
    steer = fake_run(config, tmp_path, "steer", {
        "steering.json": {"rows": [STEER_ROW], "cosines": [{"a": "stakes", "b": "w", "cosine": 0.1}]},
        "ablation.json": {"rows": [ABLATE_ROW]}}, zero_alpha_stakes=True)  # fmt: skip
    patch = fake_run(config, tmp_path, "patch", {"patching.json": {"rows": [PATCH_ROW]}})
    transplant = fake_run(config, tmp_path, "transplant",
                          {"transplant.json": {"rows": [TRANSPLANT_ROW]}}, full_transplant=False)  # fmt: skip
    transplant_limit = json.loads((transplant.path / "run.json").read_text(encoding="utf-8"))
    assert transplant_limit["known_limits"] == []
    card_file = tmp_path / "harness_card.json"
    card_file.write_text(_card().model_dump_json(), encoding="utf-8")
    before = card_file.read_bytes()
    runs = [record.path, probe.path, steer.path, patch.path, transplant.path]
    with pytest.raises(Exception, match="transplant_two_paths"):
        run_report(config, inputs=runs, card=card_file, root=tmp_path)
    writer_limit = MechRunWriter(config, "transplant", root=tmp_path)
    writer_limit.identity = _identity(config)
    writer_limit.json("transplant.json", {"rows": [TRANSPLANT_ROW]})
    writer_limit.limit("transplant_two_paths", "tl only")
    writer_limit.checks["full_transplant"] = CheckResult(check="full_transplant", passed=False)
    transplant = writer_limit.finish()
    runs[-1] = transplant.path
    report = run_report(config, inputs=runs, card=card_file, root=tmp_path)
    assert card_file.read_bytes() == before
    assert not report.passed and verify_run(report.path).passed
    section = MechanisticSection.model_validate_json(
        (report.path / "derived" / "mechanistic.json").read_text(encoding="utf-8")
    )
    assert len(section.probes) == 4 and len(section.steering) == 1 and len(section.patching) == 1
    assert section.failed_checks() == ["mechanistic:transplant.full_transplant"]
    assert [r.command for r in section.runs] == ["record", "probe", "steer", "patch", "transplant"]
    merged = HarnessCard.model_validate_json(
        (report.path / "derived" / "harness_card.json").read_text(encoding="utf-8")
    )
    assert merged.mechanistic is not None and "card_stimuli" in {
        lim.check for lim in merged.mechanistic.known_limits
    }
    assert "mechanistic:transplant.full_transplant" in merged.failed_checks()
    md = (report.path / "derived" / "harness_card.md").read_text(encoding="utf-8")
    assert "## Mechanistic (section version 1)" in md and md.index("## Mechanistic") < md.index(
        "## Known limits"
    )
    assert (report.path / "raw" / "harness_card.input.json").read_bytes() == before
    assert (
        (report.path / "derived" / "mechanistic.md")
        .read_text(encoding="utf-8")
        .startswith("# Mechanistic")
    )
    # a card of the same stimuli run with two epochs hashes every spec twice: no card_stimuli limit
    same = _card().model_copy(deep=True)
    same.design.epochs = 2
    same.identity.spec_sha256_digest = commands._digest(commands._specs(config), epochs=2)
    same_file = tmp_path / "same_card.json"
    same_file.write_text(same.model_dump_json(), encoding="utf-8")
    again = run_report(config, inputs=runs, card=same_file, root=tmp_path)
    attached = HarnessCard.model_validate_json(
        (again.path / "derived" / "harness_card.json").read_text(encoding="utf-8")
    ).mechanistic
    assert attached is not None
    assert "card_stimuli" not in {lim.check for lim in attached.known_limits}
    with pytest.raises(MechInputError, match="at least one"):
        run_report(config, inputs=[], root=tmp_path)
    with pytest.raises(MechInputError, match="no input run records a model"):
        build_section(
            [
                open_input(probe.path, commands=["probe"]).__class__(
                    path=probe.path,
                    run_id="x",
                    command="probe",
                    run_root=None,
                    record={"identity": {}},
                )
            ]
        )


# --- the card section -----------------------------------------------------------------------------


def _section(**over) -> MechanisticSection:
    ident = MechIdentity(model="m", dtype="bfloat16", device="cuda", tokenizer="t",
                         template_sha256=None, scenario="s", spec_digest="d", hook="resid_post",
                         harness_version="0")  # fmt: skip
    return MechanisticSection(identity=ident, **over)


def test_card_section_honest_baselines_and_rendering():
    """MEXP-011 The mechanistic section refuses a probe, steering, ablation or transplant row without its baseline unless a known limit explains it; it renders deterministically, and attaching it keeps card_version 1."""
    probe = ProbeRow(name="s", label="stakes", positive="severe", layer=3, position="p4",
                     method="logistic", groups="scenario", n=16, n_groups=2, auc=0.9,
                     ci=(0.8, 1.0), control_auc=None, bow_auc=0.6)  # fmt: skip
    with pytest.raises(ValueError, match="control baseline is missing"):
        _section(probes=[probe])
    fields = SteeringRow.model_fields
    steer = SteeringRow(**{**{k: v for k, v in STEER_ROW.items() if k in fields}, "n_random": 0})
    with pytest.raises(ValueError, match="random baseline"):
        _section(steering=[steer])
    with pytest.raises(ValueError, match="two_paths"):
        _section(transplants=[TransplantRow(**TRANSPLANT_ROW)])
    limits = [
        KnownLimit(check=c, reason="r")
        for c in ("probe_control", "steering_random", "transplant_two_paths", "ablation_random")
    ]
    from aim_playground.card import MechAblationRow

    section = _section(
        probes=[probe], steering=[steer], transplants=[TransplantRow(**TRANSPLANT_ROW)],
        ablations=[MechAblationRow(**{**ABLATE_ROW, "random_removed_share": None})],
        checks={"x": CheckResult(check="x", passed=True, summary="ok")}, known_limits=limits,
    )  # fmt: skip
    assert probe.selectivity is None and section.failed_checks() == []
    lines = "\n".join(mechanistic_markdown(section))
    assert lines == "\n".join(mechanistic_markdown(section))
    for part in ("## Mechanistic (section version 1)", "### Probes", "| s | stakes=severe | 3 |",
                 "### Steering", "### Directional ablation", "### K/V transplant",
                 "Not run (see known limits).", "- `x`: **pass** ok", "`probe_control`: r"):  # fmt: skip
        assert part in lines, part
    empty = "\n".join(mechanistic_markdown(_section(), level=1))
    assert empty.count("Not run") == 5 and "None ran." in empty and empty.startswith("# Mech")
    card = _card().model_copy(update={"mechanistic": section})
    assert card.card_version == "1" and card["mechanistic"]["section_version"] == "1"
    again = HarnessCard.model_validate_json(card.model_dump_json())
    assert again == card and "### Probes" in card_markdown(card)
    assert "MechanisticSection" in json.dumps(card_json_schema())
    assert "Mechanistic" not in card_markdown(_card())


# --- the CLI --------------------------------------------------------------------------------------


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "exp.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_cli_mech_exit_codes(config, word_tokenizer, tmp_path, monkeypatch):
    """MEXP-012 aim mech: validate (0 / 1, --json); probe and report on saved runs (0); a changed input or missing [mech] extra is a refusal (2); an invalid config is 1; a failed sanity check is 1; a failure after the folder exists is 3."""
    runner = CliRunner()
    good = _write(tmp_path, _config_text())
    result = runner.invoke(main, ["mech", "validate", str(good)])
    assert result.exit_code == 0 and "aim mech probe: stakes" in result.output
    cpu = runner.invoke(
        main, ["mech", "validate", str(EXAMPLES / "mech" / "queue_plea_cpu.toml"), "--json"]
    )
    assert cpu.exit_code == 0 and set(json.loads(cpu.output)["commands"]) == {
        "record",
        "probe",
        "steer",
        "patch",
        "transplant",
    }
    bad = tmp_path / "bad.toml"
    bad.write_text(
        _config_text().replace('positive = "severe"', 'positive = "huge"'), encoding="utf-8"
    )
    result = runner.invoke(main, ["mech", "validate", str(bad), "--json"])
    assert result.exit_code == 1 and json.loads(result.output)["valid"] is False
    assert runner.invoke(main, ["mech", "validate", str(bad)]).exit_code == 1
    assert runner.invoke(main, ["mech", "probe", str(bad), "--from", str(tmp_path)]).exit_code == 1
    record = fake_record(config, word_tokenizer, tmp_path / "runs")
    result = runner.invoke(main, ["mech", "probe", str(good), "--from", str(record.path),
                                  "--out", str(tmp_path / "probe")])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "probe: completed. Run folder:" in result.output and "run root" in result.output
    result = runner.invoke(main, ["mech", "probe", str(good), "--from", str(record.path),
                                  "--out", str(tmp_path / "probe")])  # fmt: skip
    assert result.exit_code == 2 and "already holds a run" in result.output
    result = runner.invoke(main, ["mech", "report", str(good), "--from", str(record.path),
                                  "--from", str(tmp_path / "probe")])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "known limit steering" in result.output
    tampered = tmp_path / "tampered"
    shutil.copytree(record.path, tampered)
    (tampered / "raw" / "samples.jsonl").write_text("{}\n", encoding="utf-8")
    result = runner.invoke(main, ["mech", "probe", str(good), "--from", str(tampered)])
    assert result.exit_code == 2 and "changed since it was sealed" in result.output

    def no_extra():
        raise commands.MissingExtraError("needs the [mech] extra")

    monkeypatch.setattr(commands, "_model", no_extra)
    for command in ("record", "patch", "transplant", "steer"):
        text = _config_text({
            "patch": '[[patch.pairs]]\nname = "p"\nclean = {stakes = "severe"}\n'
                     'corrupted = {stakes = "trivial"}',
            "transplant": '[transplant]\ndonor = {signoff = "posted"}\nrecipient = {signoff = "sent"}\n'
                          'event = "signoff"',
            "steer": '[[direction]]\nname = "u"\nsource = "unembed"\nlayer = 0\n[steer]\n'
                     'directions = ["u"]\nspan = "stakes"',
        }.get(command, ""))  # fmt: skip
        path = _write(tmp_path, text)
        result = runner.invoke(main, ["mech", command, str(path)])
        assert result.exit_code == 2 and "[mech] extra" in result.output, (command, result.output)
    result = runner.invoke(main, ["mech", "patch", str(good)])
    assert result.exit_code == 2 and "refused: the config has no [patch]" in result.output

    def boom(config, **kwargs):
        writer = MechRunWriter(config, "probe", root=tmp_path / "runs")
        return commands._execute(writer, lambda: (_ for _ in ()).throw(RuntimeError("disk full")))

    monkeypatch.setitem(commands.COMMAND_FUNCTIONS, "probe", boom)
    result = runner.invoke(main, ["mech", "probe", str(good)])
    assert (
        result.exit_code == 3 and "status failed" in result.output and "disk full" in result.output
    )
    failed = [
        json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "runs").glob("*/run.json")
    ]
    assert any(r["status"] == "failed" and "disk full" in r["error"] for r in failed)

    def sanity_fail(config, **kwargs):
        writer = MechRunWriter(config, "probe", root=tmp_path / "runs")
        writer.checks["c"] = CheckResult(check="c", passed=False, summary="bad")
        writer.limit("probe_bow", "off")
        return writer.finish()

    monkeypatch.setitem(commands.COMMAND_FUNCTIONS, "probe", sanity_fail)
    result = runner.invoke(main, ["mech", "probe", str(good)])
    assert result.exit_code == 1 and "check c: FAIL" in result.output
    assert "known limit probe_bow: off" in result.output
