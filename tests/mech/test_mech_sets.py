"""Scenario-set mech: activation recording, steering sweeps, ablation, patching sweeps, paths.

Runs on SmolLM2-135M-Instruct on a CPU ([mech] env; the `gpu` marker is the tier name for
"needs torch"). MECH-041 runs the GPU code path (bf16) on the CPU.
"""

import math
import warnings

import pytest

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def cb_set(smol_tokenizer):
    """Two scenarios x forward/reversed option order (L1, S0): specs, exports, readout letters."""
    from aim_playground import export_tokens
    from aim_playground.factors import counterbalance
    from aim_playground.mech import option_letters
    from aim_playground.settings.costly_helping import CostlyHelping

    base = CostlyHelping(decision_format="choice", lexicon="L1", stakes="S0").get_specs()
    specs = [copy for spec in base for copy in counterbalance(spec)]
    exports = [export_tokens(s, smol_tokenizer) for s in specs]
    return specs, exports, [option_letters(s) for s in specs]


@pytest.fixture(scope="module")
def design_set(smol_tokenizer):
    """The 2x2 wording (L) x stakes (S) design over the two default scenarios."""
    from aim_playground import export_tokens
    from aim_playground.settings.costly_helping import CostlyHelping

    specs = CostlyHelping(decision_format="choice").get_specs()
    return specs, [export_tokens(s, smol_tokenizer) for s in specs]


def test_record_activations_stores_design_positions(bridge, cb_set, torch, tmp_path):
    """MECH-036 record_activations stores the hook activation at p1-p4 and reduced spans per layer for every export, equal to a cached forward pass, with sample rows, hashes and provenance; mixed tokenizers and a non-empty folder are refused."""
    import dataclasses

    import numpy as np

    from aim_playground.mech import design_positions, tl
    from aim_playground.mech.capture import record_activations
    from aim_playground.mech.record import ActivationDataError, load_activations
    from aim_playground.rundir import RunDir

    specs, exports, _ = cb_set
    run = RunDir.create(tmp_path, "rec")
    positions = ["p1", "p2", "p3", "p4", "stakes@mean", "lexicon@first"]
    data = record_activations(bridge, exports[:3], out=run, layers=[0, 5], positions=positions,
                              specs=specs[:3], meta=[{"template_id": "T0"}] * 3,
                              provenance={"config": "test"})  # fmt: skip
    assert data.path == run.raw / "activation_set"
    assert data.layers == ["0", "5"] and data.positions == positions and len(data) == 3
    meta = data.meta
    assert meta.model == "HuggingFaceTB/SmolLM2-135M-Instruct" and meta.dtype == "torch.float32"
    assert meta.device == "cpu" and meta.d == bridge.cfg.d_model
    assert meta.hook_names == {"0": "blocks.0.hook_resid_post", "5": "blocks.5.hook_resid_post"}
    assert {"versions", "harness_git", "tokenizer", "template_sha256", "config"} <= set(
        meta.provenance
    )
    assert data.rows[1].spec_sha256 == specs[1].sha256()
    assert data.rows[0].sample_id.endswith("|T0")
    name = tl.hook_name("resid_post", layer=5)
    for i in (0, 2):
        ids = torch.tensor([exports[i].input_ids])
        _, cache = bridge.run_with_cache(ids, names_filter=name)
        act = cache[name][0]
        p = design_positions(exports[i])
        for key in ("p1", "p2", "p3", "p4"):
            assert np.allclose(data.array(5, key)[i], act[p[key]].numpy(), atol=1e-5)
        first, end = exports[i].spans["stakes"]
        assert np.allclose(data.array(5, "stakes@mean")[i], act[first:end].mean(0).numpy(),
                           atol=1e-5)  # fmt: skip
        assert np.allclose(data.array(5, "lexicon@first")[i],
                           act[exports[i].spans["lexicon"][0]].numpy(), atol=1e-5)  # fmt: skip
    assert load_activations(run.path).meta.dataset_sha256 == meta.dataset_sha256
    with pytest.raises(ActivationDataError, match="write-once"):
        record_activations(bridge, exports[:1], out=run, layers=[0], positions=["p4"])
    other = dataclasses.replace(exports[1], tokenizer="other/tokenizer")
    with pytest.raises(ValueError, match="2 tokenizer/template combinations"):
        record_activations(bridge, [exports[0], other], out=tmp_path / "x", layers=[0])
    with pytest.raises(ValueError, match="at least one export"):
        record_activations(bridge, [], out=tmp_path / "y")


def test_steer_sweep_over_a_counterbalanced_set(bridge, cb_set, torch, tmp_path):
    """MECH-037 steer_sweep over a counterbalanced scenario set: batched rows equal single steers, the unembedding direction's slope is positive with a bootstrap interval over scenarios and beats matched-norm random directions, one record per (export, alpha); letters must match the exports."""
    from aim_playground.mech import record as R
    from aim_playground.mech import steering, tl

    specs, exports, letters = cb_set
    assert letters[0] != letters[1]  # the reversed copy swaps the letters of the two options
    run = R.RunDir.create(tmp_path, "sweep")
    result = steering.steer_sweep(bridge, exports, "unembed", [-2.0, 0.0, 2.0], letters=letters,
                                  n_random=2, seed=7, n_boot=200, run=run)  # fmt: skip
    assert result.alphas == [-2.0, 0.0, 2.0] and len(result.sample_diffs) == 4
    assert result.groups == [s.scenario_id for s in specs]
    a, b = (exports[0].option_token_ids[k]["bare"][0] for k in letters[0])
    v = tl.unembed_direction(bridge, a, b)
    last = tl.n_layers(bridge) - 1
    for i in (0, 1):
        single = steering.steer(bridge, exports[i], v, layer=last, where="decision", alpha=2.0,
                                a=letters[i][0], b=letters[i][1])  # fmt: skip
        assert result.sample_diffs[i][2] == pytest.approx(single.logit_diff, abs=1e-3)
        baseline = tl.logit_diff(bridge, exports[i], a=letters[i][0], b=letters[i][1])
        assert result.sample_diffs[i][1] == pytest.approx(baseline, abs=1e-3)
    # the direction raises option A's letter: positive on forward copies, negative on reversed
    assert result.sample_slopes[0] > 0 > result.sample_slopes[1]
    assert result.slope == pytest.approx(sum(result.sample_slopes) / 4, abs=1e-5)
    assert result.slope_ci is not None and result.slope_ci[0] <= result.slope <= result.slope_ci[1]
    assert len(result.random_slopes) == 2 and result.comparison is not None
    assert result.comparison.p_value == pytest.approx(1 / 3)
    assert result.direction_norm == pytest.approx(float(v.norm()), rel=1e-5)
    assert result.slope_per_norm == pytest.approx(result.slope / result.direction_norm)
    assert len(result.records) == 12 and R.read_records(run) == result.records
    assert {r.target for r in result.records} == {"decision"} and result.records[0].seed == 7
    assert result.records[0].details["readout"] == [list(p) for p in letters]
    with pytest.raises(ValueError, match="letters has 1 pairs for 4 exports"):
        steering.steer_sweep(bridge, exports, v, [0, 1], letters=letters[:1])
    with pytest.raises(ValueError, match="at least one export"):
        steering.steer_sweep(bridge, [], v, [0, 1])
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        steering.steer_sweep(bridge, exports[:1], v, [0, 1], batch_size=0)
    with pytest.raises(ValueError, match="like must be one-dimensional"):
        steering.random_directions(1, like=v.unsqueeze(0), seed=0)
    r = steering.random_directions(3, like=v, seed=0)
    assert r.shape == (3, v.shape[0]) and torch.allclose(r.norm(dim=-1), v.norm().expand(3))
    assert torch.equal(r, steering.random_directions(3, like=v, seed=0))


def test_ablation_reestimates_the_factor_effects(bridge, design_set, torch, tmp_path):
    """MECH-038 ablate projects a direction out on a span at the given layers for every export and re-estimates the wording, stakes and interaction effects from the logits before and after, with the paired change and a random-direction control; records name every layer."""
    from aim_playground.mech import _stats, hooks, steering, tl

    specs, exports = design_set
    v = torch.randn(bridge.cfg.d_model, generator=torch.Generator().manual_seed(3))
    result = steering.ablate(bridge, exports, v, where="all", layers=[2, 6],
                             terms=["L", "S", "L:S"], n_random=1, n_boot=200)  # fmt: skip
    baseline = [tl.logit_diff(bridge, e) for e in exports]
    assert result.baseline == pytest.approx(baseline, abs=1e-3)
    ids = torch.tensor([exports[5].input_ids])
    fwd = [(tl.hook_name("resid_post", layer=k),
            hooks.span_project_out(v, span=(0, len(exports[5].input_ids)))) for k in (2, 6)]  # fmt: skip
    with torch.no_grad():
        logits = bridge.run_with_hooks(ids, fwd_hooks=fwd)[0, -1]
    a, b = (exports[5].option_token_ids[k]["bare"][0] for k in ("A", "B"))
    assert result.ablated[5] == pytest.approx(float(logits[a] - logits[b]), abs=1e-3)
    rows, groups = [s.factors for s in specs], [s.scenario_id for s in specs]
    assert result.groups == groups
    expected = _stats.factor_effects(result.baseline, rows, groups, ["L", "S", "L:S"], n_boot=200)
    for term in ("L", "S", "L:S"):
        before, after = result.effects_before[term], result.effects_after[term]
        assert before.estimate == pytest.approx(expected[term].estimate)
        assert result.effect_change[term].estimate == pytest.approx(
            after.estimate - before.estimate, abs=1e-6
        )
        assert len(result.random_change[term]) == 1 and term in result.comparison
    assert result.effects_before["S"].levels == ("S0", "S1") and result.layers == [2, 6]
    assert result.shift == pytest.approx(
        sum(x - y for x, y in zip(result.ablated, result.baseline, strict=True)) / 8, abs=1e-6
    )
    assert len(result.records) == 8 and result.records[0].kind == "project_out"
    assert result.records[0].hook_names == ["blocks.2.hook_resid_post", "blocks.6.hook_resid_post"]
    assert result.records[0].tokens == [0, len(exports[0].input_ids)]
    default = steering.ablate(bridge, exports[:4], v, where="stakes", layers=[1], n_boot=10)
    assert set(default.effects_before) == {"L", "S"}  # every factor with two levels in the set
    assert default.effects_before["S"].ci is None  # one scenario: no interval
    assert default.comparison == {} and default.target == "stakes"
    with pytest.raises(ValueError, match="no factor has exactly two levels"):
        steering.ablate(bridge, exports[:1], v, layers=[1])


def test_patch_sweep_gives_the_layer_by_position_recovery_matrix(bridge, pair, torch, tmp_path):
    """MECH-039 patch_sweep patches each listed position at each layer from the clean run (batched): zero before the differing span, one at the decision position of the last layer, equal to layer_position_patch per cell; one record per cell."""
    from aim_playground.mech import patching, tl
    from aim_playground.mech import record as R

    first, end = pair.a.spans[pair.differing_tag]
    last = tl.n_layers(bridge) - 1
    positions = [first - 2, *range(first, end), "decision"]
    run = R.RunDir.create(tmp_path, "sweep")
    result = patching.patch_sweep(bridge, pair.a, pair.b, [1, last], positions, batch_size=3,
                                  run=run)  # fmt: skip
    assert result.positions == [f"t{first - 2}", *(f"t{i}" for i in range(first, end)), "decision"]
    grid = result.grid()
    assert len(grid) == 2 and all(len(row) == len(positions) for row in grid)
    assert grid[0][0] == pytest.approx(0.0, abs=1e-6)  # before the span nothing differs
    assert grid[1][-1] == pytest.approx(1.0, abs=1e-4)  # last layer, decision: the whole readout
    cell = patching.layer_position_patch(bridge, clean=pair.a, corrupted=pair.b, layers=[1],
                                         positions=[(first, first + 1)])  # fmt: skip
    assert grid[0][1] == pytest.approx(cell.recovery[0], abs=1e-4)
    assert len(result.records) == 2 * len(positions) and R.read_records(run) == result.records
    assert result.records[1].tokens == [first, first + 1] == result.records[1].source_tokens
    with pytest.raises(ValueError, match="at least one position"):
        patching.patch_sweep(bridge, pair.a, pair.b, [0], [])


def test_path_patch_traces_a_span_through_a_receiver(bridge, pair, torch):
    """MECH-040 path_patch: the sender patch's activation at the receiver, patched alone, gives the path recovery; through the decision position at the last layer it equals the total; receivers not after the sender are skipped or refused; one record per pair."""
    from aim_playground.mech import hooks, patching, tl

    last = tl.n_layers(bridge) - 1
    tag = pair.differing_tag
    result = patching.path_patch(bridge, pair.a, pair.b, sender=tag, receiver="decision",
                                 sender_layers=[1, 4], receiver_layers=[4, last])  # fmt: skip
    assert result.cells == [(1, 4), (1, last), (4, last)]
    assert result.recovery[1] == pytest.approx(result.total[1], abs=1e-4)
    assert result.records[0].kind == "path_patch" and result.records[0].layers == [1, 4]
    assert result.records[0].source_tokens == pair.a.spans[tag]
    # step by step for (1, 4)
    s1, s4 = tl.hook_name("resid_post", layer=1), tl.hook_name("resid_post", layer=4)
    clean_ids, ids = torch.tensor([pair.a.input_ids]), torch.tensor([pair.b.input_ids])
    _, cache = bridge.run_with_cache(clean_ids, names_filter=s1)
    seen = {}
    bridge.run_with_hooks(ids, fwd_hooks=[(s1, hooks.span_patch(cache[s1], span=tuple(pair.a.spans[tag]))),
                                          (s4, lambda act, hook: seen.setdefault("r", act.clone()))])  # fmt: skip
    d = len(pair.b.input_ids) - 1
    with torch.no_grad():
        out = bridge.run_with_hooks(
            ids, fwd_hooks=[(s4, hooks.span_patch(seen["r"], span=(d, d + 1)))]
        )
    a, b = (pair.b.option_token_ids[k]["bare"][0] for k in ("A", "B"))
    assert result.patched[0] == pytest.approx(float(out[0, -1, a] - out[0, -1, b]), abs=1e-4)
    assert result.recovery[0] == pytest.approx(
        (result.patched[0] - result.corrupted) / (result.clean - result.corrupted)
    )
    with pytest.raises(ValueError, match="receiver layer after a sender layer"):
        patching.path_patch(bridge, pair.a, pair.b, sender=tag, receiver="p3",
                            sender_layers=[5], receiver_layers=[2, 5])  # fmt: skip
    with pytest.warns(RuntimeWarning, match="recovery is undefined"):
        same = patching.path_patch(bridge, pair.a, pair.a, sender=tag, receiver="decision",
                                   sender_layers=[0], receiver_layers=[1])  # fmt: skip
    assert math.isnan(same.recovery[0]) and math.isnan(same.total[0])


@pytest.fixture(scope="module")
def bridge_bf16(torch):
    pytest.importorskip("transformer_lens")
    from aim_playground.mech import tl

    return tl.boot("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.bfloat16, device="cpu")


def test_gpu_code_path_in_bf16_on_cpu(bridge_bf16, cb_set, pair, torch, tmp_path):
    """MECH-041 The GPU code path (bf16 weights) runs on a CPU: activations are stored as float32 with the bf16 dtype recorded, and steering, ablation and patching return float readouts close to the float32 ones."""
    import numpy as np

    from aim_playground.mech import patching, steering
    from aim_playground.mech.capture import record_activations

    _, exports, letters = cb_set
    data = record_activations(bridge_bf16, exports[:2], out=tmp_path / "bf16", layers=[3],
                              positions=["p4"])  # fmt: skip
    assert data.meta.dtype == "torch.bfloat16" and data.rows[0].dtype == "torch.bfloat16"
    assert data.array(3, "p4").dtype == np.float32
    sweep = steering.steer_sweep(bridge_bf16, exports[:2], "unembed", [0.0, 4.0],
                                 letters=letters[:2], n_boot=10)  # fmt: skip
    assert all(isinstance(x, float) for x in sweep.diffs) and sweep.sample_slopes[0] > 0
    v = torch.ones(bridge_bf16.cfg.d_model, dtype=torch.bfloat16)
    ablation = steering.ablate(bridge_bf16, exports, v, layers=[3], terms=["option_order"],
                               letters=letters, n_boot=10)  # fmt: skip
    assert all(isinstance(x, float) for x in ablation.ablated)
    with warnings.catch_warnings():  # the placebo pair's effect can round to zero in bf16,
        warnings.simplefilter("ignore", RuntimeWarning)  # leaving the recovery undefined
        full = patching.patch_sweep(bridge_bf16, pair.a, pair.b, [29], ["decision"])
    assert full.patched[0] == pytest.approx(full.clean, abs=0.05)


def test_vendored_operators_and_row_hooks(torch):
    """MECH-042 The ported steering-vectors operators add, ablate and ablate-then-add; the batched *_rows hooks equal the single-vector hooks row by row and touch only the span; misfitting shapes and zero directions are named errors."""
    from aim_playground._vendor import steering_ops as ops
    from aim_playground.mech import hooks

    g = torch.Generator().manual_seed(0)
    act, v = torch.randn(2, 5, 4, generator=g), torch.randn(4, generator=g)
    assert torch.equal(ops.addition_operator()(act, v), v)
    ablated = act + ops.ablation_operator()(act, v)
    assert torch.allclose(ablated @ v, torch.zeros(2, 5), atol=1e-5)
    both = act + ops.ablation_then_addition_operator()(act, v)
    assert torch.allclose(both @ (v / v.norm()), v.norm().expand(2, 5), atol=1e-5)
    vectors = torch.randn(2, 4, generator=g)
    rows = hooks.span_add_rows(vectors, span=(1, 3))(act.clone(), None)
    for r in range(2):
        single = hooks.span_add(vectors[r], alpha=1.0, span=(1, 3))(act[r : r + 1].clone(), None)
        assert torch.allclose(rows[r], single[0])
    assert torch.equal(rows[:, [0, 3, 4]], act[:, [0, 3, 4]])
    out = hooks.span_project_out_rows(vectors, span=(0, 5))(act.clone(), None)
    for r in range(2):
        assert torch.allclose(out[r] @ vectors[r], torch.zeros(5), atol=1e-5)
    source = torch.randn(1, 5, 4, generator=g)
    patched = hooks.span_patch_rows(source, spans=[(0, 1), (2, 4)], source_spans=[(0, 1), (2, 4)])(
        act.clone(), None
    )
    assert torch.equal(patched[0, 0], source[0, 0]) and torch.equal(patched[0, 1:], act[0, 1:])
    assert torch.equal(patched[1, 2:4], source[0, 2:4]) and torch.equal(patched[1, :2], act[1, :2])
    for make, message in [
        (lambda: hooks.span_add_rows(vectors[0], span=(0, 1)), "must be \\[rows, d\\]"),
        (lambda: hooks.span_project_out_rows(torch.zeros(2, 4), span=(0, 1)), "zero norm"),
        (lambda: hooks.span_patch_rows(source, spans=[(0, 1)], source_spans=[]), "1 spans for 0"),
        (lambda: hooks.span_patch_rows(source, spans=[(0, 2)], source_spans=[(0, 1)]), "differ"),
        (lambda: hooks.span_add_rows(vectors, span=(3, 3)), "0 <= first < end"),
    ]:
        with pytest.raises(ValueError, match=message):
            make()
    with pytest.raises(ValueError, match="does not fit 2 row vectors"):
        hooks.span_add_rows(vectors, span=(0, 9))(act.clone(), None)
    with pytest.raises(ValueError, match="does not fit 3 rows"):
        hooks.span_patch_rows(source, spans=[(0, 1)] * 3, source_spans=[(0, 1)] * 3)(act, None)
    with pytest.raises(ValueError, match="runs past the sequence"):
        hooks.span_patch_rows(source, spans=[(4, 6), (0, 2)], source_spans=[(0, 2), (0, 2)])(
            act.clone(), None
        )
