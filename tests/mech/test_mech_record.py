"""Span addressing and intervention records, without torch (fast tier)."""

import dataclasses
import json
import warnings

import pytest

import _helpers as H
from aim_playground import export_tokens
from aim_playground.mech import HOOK_NAMES, design_positions, resolve_target
from aim_playground.mech import record as R
from aim_playground.rundir import RunDir


def _record(**update):
    base = R.InterventionRecord(
        kind="steer", model="m", hook_kind="resid_post", hook_names=["blocks.2.hook_resid_post"],
        layers=[2], target="lexicon", tokens=[5, 7], strength=4.0, direction_sha256="d",
        direction_norm=1.0, episode_id="s/x/c", tokenizer="t", template_sha256="ab",
        input_sha256="cd", versions={"transformer-lens": "4.5.0", "torch": "2.15.0"},
        created_utc="2027-01-01T00:00:00Z",
    )  # fmt: skip
    return base.model_copy(update=update)


def test_resolve_target_addresses_spans_positions_and_design_positions(word_tokenizer):
    """MECH-018 resolve_target maps span keys, position names, p1-p4, 'all' and checked (first, end) ranges to token ranges; anything else is a named error."""
    export = export_tokens(H.make_spec(), word_tokenizer, decision_format="choice")
    n = len(export.input_ids)
    assert resolve_target(export, "lexicon") == tuple(export.spans["lexicon"])
    assert resolve_target(export, "decision") == (n - 1, n)
    first, end = resolve_target(export, "last:stakes")
    assert (first, end) == (export.positions["last:stakes"], export.positions["last:stakes"] + 1)
    for name, position in design_positions(export).items():
        assert resolve_target(export, name) == (position, position + 1)
    assert resolve_target(export, "all") == (0, n)
    assert resolve_target(export, (2, 5)) == (2, 5)
    for bad in ((3, 3), (-1, 2), (0, n + 1)):
        with pytest.raises(ValueError, match="must satisfy"):
            resolve_target(export, bad)
    with pytest.raises(ValueError, match=r"no span or position 'lexicn'.*spans: \[.*'lexicon'"):
        resolve_target(export, "lexicn")


def test_records_round_trip_through_the_run_folder(tmp_path):
    """MECH-019 append_record appends one JSON line per intervention to <run>/interventions.jsonl and read_records returns them; bad folders and lines are named errors."""
    run = RunDir.create(tmp_path, "mech")
    assert R.read_records(run) == []
    first, second = _record(), _record(kind="cap", strength=0.5, target="p2", tokens=[9, 10])
    path = R.append_record(run, first)
    R.append_record(run.path, second)
    assert path == run.path / R.INTERVENTIONS_NAME
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["steer", "cap"]
    assert R.read_records(str(run.path)) == [first, second]
    assert first.record_version == R.RECORD_VERSION == "1"
    with pytest.raises(ValueError, match="not a run folder"):
        R.append_record(tmp_path / "missing", first)
    path.write_text(path.read_text(encoding="utf-8") + "\n{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"interventions\.jsonl:4: not an intervention record"):
        R.read_records(run)
    with pytest.raises(ValueError):  # frozen and closed: no silent extra fields
        R.InterventionRecord(**{**first.model_dump(), "extra": 1})


def test_input_hash_identifies_the_token_sequence(word_tokenizer):
    """MECH-020 input_sha256 changes with any token id and not with metadata; replay_problems ignores time and versions only."""
    export = export_tokens(H.make_spec(), word_tokenizer, decision_format="choice")
    digest = R.input_sha256(export)
    assert R.input_sha256(dataclasses.replace(export, episode_id="other")) == digest
    changed = dataclasses.replace(export, input_ids=[*export.input_ids[:-1], 10**6])
    assert R.input_sha256(changed) != digest
    record = _record()
    assert (
        R.replay_problems(record, record.model_copy(update={"created_utc": "x", "versions": {}}))
        == []
    )
    problems = R.replay_problems(
        record, record.model_copy(update={"strength": 8.0, "tokens": [5, 8]})
    )
    assert problems == ["tokens: recorded [5, 7], now [5, 8]", "strength: recorded 4.0, now 8.0"]


def test_replay_canary_refuses_mismatched_hooks_or_template():
    """MECH-021 check_replay refuses a replay whose template hash, model, span or strength differs, whose hook names are missing or remapped, or whose count differs; version drift only warns."""
    hooks = {"blocks.2.hook_resid_post"}
    record = _record()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        R.check_replay(
            [record], [record.model_copy(update={"created_utc": "later"})], available_hooks=hooks
        )
    cases = [
        ({"template_sha256": "ef"}, "template_sha256: recorded 'ab', now 'ef'"),
        ({"model": "other"}, "model: recorded 'm'"),
        ({"strength": 2.0}, "strength"),
        ({"input_sha256": "zz"}, "input_sha256"),
    ]
    for update, message in cases:
        with pytest.raises(R.ReplayError, match=message):
            R.check_replay([record], [record.model_copy(update=update)], available_hooks=hooks)
    with pytest.raises(
        R.ReplayError, match=r"hook names missing on this model: \['blocks\.2\.hook_resid_post'\]"
    ):
        R.check_replay([record], [record], available_hooks=set())
    remapped = record.model_copy(update={"hook_names": ["blocks.2.hook_old_name"]})
    with pytest.raises(R.ReplayError, match="HOOK_NAMES now maps 'resid_post'"):
        R.check_replay([remapped], [remapped], available_hooks={"blocks.2.hook_old_name"})
    with pytest.raises(R.ReplayError, match="1 interventions recorded, 2 planned"):
        R.check_replay([record], [record, record], available_hooks=hooks)
    future = record.model_copy(update={"record_version": "9"})
    with pytest.raises(R.ReplayError, match="unknown record_version '9'"):
        R.check_replay([future], [record], available_hooks=hooks)
    kv = record.model_copy(update={
        "kind": "kv_transplant", "hook_kind": "attn_k+attn_v",
        "hook_names": [HOOK_NAMES["attn_k"].format(layer=2), HOOK_NAMES["attn_v"].format(layer=2)],
    })  # fmt: skip
    R.check_replay([kv], [kv], available_hooks=set(kv.hook_names))
    custom = record.model_copy(
        update={"hook_kind": "not_a_short_name"}
    )  # unknown kinds: no remap check
    R.check_replay([custom], [custom], available_hooks=hooks)
    drift = record.model_copy(update={"versions": {"transformer-lens": "4.6.0", "torch": "2.15.0"}})
    with pytest.warns(R.ReplayWarning, match="transformer-lens"):
        R.check_replay([record], [drift], available_hooks=hooks)


# --- activation datasets (numpy only) -----------------------------------------------------------


def _rows(n=4):
    return [
        R.SampleRow(
            index=i, sample_id=f"s/x{i // 2}/c{i % 2}", episode_id=f"s/x{i // 2}/c{i % 2}",
            setting="s", scenario_id=f"x{i // 2}", cell=f"c{i % 2}",
            factors={"S": f"S{i % 2}", "L": "L0"}, tokens={"p1": [3, 4], "stakes@mean": [5, 9]},
            n_tokens=12, input_sha256="0" * 64, template_sha256=None, tokenizer="t", model="m",
            dtype="torch.float32", extra={"consequence": "time" if i < 2 else "money"},
        )
        for i in range(n)
    ]  # fmt: skip


def _arrays(n=4, d=3, layers=(0, 2), positions=("p1", "stakes@mean")):
    import numpy as np

    rng = np.random.default_rng(0)
    return {(layer, key): rng.normal(size=(n, d)) for layer in layers for key in positions}


def test_activation_dataset_round_trips_with_hashes(tmp_path):
    """MECH-030 write_activation_set stores float32 [n, d] arrays per layer and position with samples.jsonl and a hashed dataset.json; load_activations reads them back (also from a run folder) as the probes' ActivationsLike (dict rows, string layer keys, get) with columns, labels and groups."""
    import numpy as np

    arrays = _arrays()
    data = R.write_activation_set(
        tmp_path / "ds", arrays, _rows(), model="m", dtype="torch.float32",
        hook_kind="resid_post", hook_names={0: "blocks.0.hook_resid_post"},
        provenance={"config": {"seed": 1}},
    )  # fmt: skip
    files = sorted(p.relative_to(data.path).as_posix() for p in data.path.rglob("*") if p.is_file())
    assert files == ["activations/0/p1.npy", "activations/0/stakes@mean.npy",
                     "activations/2/p1.npy", "activations/2/stakes@mean.npy", "dataset.json",
                     "samples.jsonl"]  # fmt: skip
    loaded = R.load_activations(tmp_path / "ds")
    assert loaded.layers == ["0", "2"] and loaded.positions == ["p1", "stakes@mean"]
    assert len(loaded) == 4 and loaded.meta.d == 3 and loaded.meta.n_samples == 4
    assert loaded.meta.reduce == {"p1": "last", "stakes@mean": "mean"}
    assert loaded.meta.hook_names == {"0": "blocks.0.hook_resid_post"}
    assert loaded.meta.provenance == {"config": {"seed": 1}}
    x = loaded.array(2, "stakes@mean")
    assert x.dtype == np.float32 and x.shape == (4, 3)
    assert np.allclose(x, arrays[2, "stakes@mean"].astype(np.float32))
    assert np.array_equal(loaded.array(0, "p1", mmap=True), loaded.array(0, "p1"))
    assert loaded.labels("S") == ["S0", "S1", "S0", "S1"]
    assert loaded.groups() == ["x0", "x0", "x1", "x1"]
    assert loaded.column("extra.consequence") == ["time", "time", "money", "money"]
    assert loaded.column("cell") == ["c0", "c1", "c0", "c1"]
    # the probes' ActivationsLike protocol: dict rows, string layer keys, get(layer, position)
    assert isinstance(loaded.samples[0], dict) and loaded.samples[2]["factors"]["S"] == "S0"
    assert loaded.samples[0]["scenario_id"] == "x0" and loaded.rows[0].scenario_id == "x0"
    assert np.array_equal(loaded.get("2", "p1"), loaded.get(2, "p1"))
    assert np.array_equal(loaded.get("2", "p1"), loaded.array(2, "p1"))
    assert loaded.column("S") == loaded.labels("S")  # a bare factor name
    for bad in ("factors.Q", "nope"):
        with pytest.raises(KeyError):
            loaded.column(bad)
    with pytest.raises(KeyError, match=r"no array at layer 1, position 'p1'; layers \['0', '2'\]"):
        loaded.array(1, "p1")
    entry = loaded.meta.arrays[0]
    assert entry.sha256 == R.file_sha256(loaded.path / entry.file) and entry.shape == [4, 3]
    assert loaded.meta.dataset_sha256 == R.dataset_digest(loaded.meta.arrays,
                                                          loaded.meta.samples_sha256)  # fmt: skip
    run = RunDir.create(tmp_path, "mech")
    in_run = R.write_activation_set(run, arrays, _rows(), model="m", dtype="f", hook_kind="k")
    assert in_run.path == run.raw / "activation_set"
    assert R.load_activations(run.path).meta.dataset_sha256 == in_run.meta.dataset_sha256
    assert R.parse_position("label:B@first") == ("label:B", "first")
    assert R.position_file("label:B") == "label=B.npy"
    with pytest.raises(R.ActivationDataError, match="reduce one of"):
        R.parse_position("stakes@max")


def test_activation_dataset_refuses_changes_and_bad_input(tmp_path):
    """MECH-031 load_activations refuses an edited array or samples file, a missing file and an unknown version; write_activation_set refuses a non-empty folder, a partial grid, ragged shapes, misnumbered rows and repeated sample ids."""
    import json

    import numpy as np

    folder = tmp_path / "ds"
    R.write_activation_set(folder, _arrays(), _rows(), model="m", dtype="f", hook_kind="k")
    with pytest.raises(R.ActivationDataError, match="write-once"):
        R.write_activation_set(folder, _arrays(), _rows(), model="m", dtype="f", hook_kind="k")
    array = folder / "activations" / "0" / "p1.npy"
    original = array.read_bytes()
    np.save(array, np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(R.ActivationDataError, match=r"activations/0/p1\.npy: sha256 differs"):
        R.load_activations(folder)
    assert R.load_activations(folder, verify=False).array(0, "p1").sum() == 0
    array.unlink()
    with pytest.raises(R.ActivationDataError, match=r"activations/0/p1\.npy: missing"):
        R.load_activations(folder)
    array.write_bytes(original)
    samples = folder / "samples.jsonl"
    text = samples.read_text(encoding="utf-8")
    samples.write_text(text.replace('"time"', '"TIME"'), encoding="utf-8")
    with pytest.raises(R.ActivationDataError, match=r"samples\.jsonl: sha256 differs"):
        R.load_activations(folder)
    samples.write_text(text, encoding="utf-8")
    meta = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    (folder / "dataset.json").write_text(json.dumps({**meta, "dataset_version": "9"}),
                                         encoding="utf-8")  # fmt: skip
    with pytest.raises(R.ActivationDataError, match="dataset_version '9'"):
        R.load_activations(folder)
    with pytest.raises(R.ActivationDataError, match="not an activation dataset"):
        R.load_activations(tmp_path)
    partial = _arrays()
    del partial[2, "p1"]
    ragged = {**_arrays(), (0, "p1"): np.ones((4, 5))}
    renumbered = [r.model_copy(update={"index": r.index + 1}) for r in _rows()]
    repeated = [r.model_copy(update={"sample_id": "same"}) for r in _rows()]
    for arrays, rows, message in [
        (partial, _rows(), "every \\(layer, position\\)"),
        (ragged, _rows(), "one shape"),
        (_arrays(), renumbered, "numbered 0..n-1"),
        (_arrays(), repeated, "sample ids repeat"),
        (_arrays(n=3), _rows(), "3 rows, but there are 4 samples"),
    ]:
        with pytest.raises(R.ActivationDataError, match=message):
            R.write_activation_set(tmp_path / message[:5], arrays, rows, model="m", dtype="f",
                                   hook_kind="k")  # fmt: skip


def test_sample_rows_describe_each_export(word_tokenizer):
    """MECH-032 sample_rows gives each export its ids, scenario, cell, factors, token ranges of every position key and input hash; epoch and template ids make sample ids unique; specs add the spec hash and must match the exports."""
    from aim_playground.settings.costly_helping import CostlyHelping

    specs = CostlyHelping(decision_format="choice").get_specs()[:2]
    exports = [export_tokens(s, word_tokenizer) for s in specs]
    rows = R.sample_rows(exports, ["p1", "p4", "stakes@mean"], model="m", dtype="bf16",
                         specs=specs, meta=[{"epoch": 1, "template_id": "T2", "kind": "a"}, {}])  # fmt: skip
    first, second = rows
    assert first.sample_id == f"{specs[0].episode_id}|T2|e1" and first.epoch == 1
    assert first.template_id == "T2" and first.extra == {"kind": "a"}
    assert second.sample_id == specs[1].episode_id and second.epoch == 0
    assert first.scenario_id == specs[0].scenario_id and first.cell == specs[0].cell
    assert first.setting == "costly_helping" and first.spec_sha256 == specs[0].sha256()
    assert first.factors == specs[0].factors and first.dtype == "bf16"
    positions = design_positions(exports[0])
    assert first.tokens["p1"] == [positions["p1"], positions["p1"] + 1]
    assert first.tokens["stakes@mean"] == exports[0].spans["stakes"]
    assert first.input_sha256 == R.input_sha256(exports[0])
    plain = R.sample_rows(exports, ["p4"], model="m", dtype="f")
    assert plain[0].scenario_id == specs[0].scenario_id and plain[0].spec_sha256 is None
    with pytest.raises(ValueError, match="specs has 1 entries for 2 exports"):
        R.sample_rows(exports, ["p4"], model="m", dtype="f", specs=specs[:1])
    with pytest.raises(ValueError, match="pass specs in the order of the exports"):
        R.sample_rows(exports, ["p4"], model="m", dtype="f", specs=specs[::-1])
    with pytest.raises(ValueError, match="no span or position 'nowhere'"):
        R.sample_rows(exports, ["nowhere"], model="m", dtype="f")
