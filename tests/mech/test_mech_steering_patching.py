"""Span-addressed steering and patching, their records and the replay canary ([mech] env, CPU).

Runs on SmolLM2-135M-Instruct on a CPU (the `gpu` marker is the tier name for "needs torch").
MECH-028 is the GPU twin on the target models and skips without CUDA.
"""

import dataclasses
import math
import os

import pytest

import _helpers as H

pytestmark = pytest.mark.gpu


def test_steer_addresses_the_named_span_and_records_it(bridge, export, torch, tmp_path):
    """MECH-022 steer adds, projects out or caps on exactly the named span and records model, hook names, layer, tokens, strength, direction hash and template hash; run= logs it; expect= replays it and refuses a changed template, strength or hook."""
    from aim_playground.mech import record as R
    from aim_playground.mech import steering, tl
    from aim_playground.rundir import RunDir

    run = RunDir.create(tmp_path, "steer")
    v = torch.randn(bridge.cfg.d_model, generator=torch.Generator().manual_seed(0))
    result = steering.steer(bridge, export, v, layer=3, where="lexicon", alpha=4.0, run=run)
    (rec,) = result.records
    assert rec.kind == "steer" and rec.model == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert rec.hook_names == ["blocks.3.hook_resid_post"] and rec.layers == [3]
    assert rec.target == "lexicon" and rec.tokens == export.spans["lexicon"]
    assert rec.strength == 4.0 and len(rec.direction_sha256) == 64
    assert rec.direction_norm == pytest.approx(float(v.norm()))
    assert rec.template_sha256 == export.template_sha256 and rec.tokenizer == export.tokenizer
    assert rec.input_sha256 == R.input_sha256(export)
    assert {"transformer-lens", "torch", "transformers", "aim-playground"} <= set(rec.versions)
    assert R.read_records(run) == [rec]
    assert result.logits.shape == (bridge.cfg.d_vocab,)
    zero = steering.steer(bridge, export, v, layer=3, where="lexicon", alpha=0.0)
    assert zero.logit_diff == pytest.approx(tl.logit_diff(bridge, export), abs=1e-4)
    assert abs(result.logit_diff - zero.logit_diff) > 1e-4

    again = steering.steer(bridge, export, v, layer=3, where="lexicon", alpha=4.0, expect=[rec])
    assert torch.allclose(again.logits, result.logits)
    other_template = dataclasses.replace(export, template_sha256="0" * 64)
    with pytest.raises(R.ReplayError, match="template_sha256"):
        steering.steer(bridge, other_template, v, layer=3, where="lexicon", alpha=4.0, expect=[rec])
    with pytest.raises(R.ReplayError, match="strength"):
        steering.steer(bridge, export, v, layer=3, where="lexicon", alpha=5.0, expect=[rec])
    gone = rec.model_copy(update={"hook_names": ["blocks.3.hook_renamed"]})
    with pytest.raises(R.ReplayError, match="hook names missing on this model"):
        steering.steer(bridge, export, v, layer=3, where="lexicon", alpha=4.0, expect=[gone])
    with pytest.raises(R.ReplayError, match="direction_sha256"):
        steering.steer(bridge, export, -v, layer=3, where="lexicon", alpha=4.0, expect=[rec])

    out = steering.steer(bridge, export, v, layer=3, where="p2", op="project_out")
    assert out.records[0].kind == "project_out" and out.records[0].strength is None
    assert out.records[0].tokens == [export.spans["stakes"][1] - 1, export.spans["stakes"][1]]
    capped = steering.steer(bridge, export, v, layer=3, where="stakes", op="cap", tau=0.25)
    assert capped.records[0].kind == "cap" and capped.records[0].strength == 0.25
    for kwargs, message in [({"op": "add"}, "needs alpha"), ({"op": "cap"}, "needs tau"),
                            ({"op": "project_out", "alpha": 1.0}, "neither alpha nor tau"),
                            ({"op": "scale", "alpha": 1.0}, "unknown op"),
                            ({"alpha": 1.0, "where": "nowhere"}, "no span or position 'nowhere'")]:  # fmt: skip
        with pytest.raises(ValueError, match=message):
            steering.steer(bridge, export, v, layer=3, **{"where": "lexicon", **kwargs})
    with pytest.raises(ValueError, match=r"layers must be non-empty and in 0\.\.29"):
        steering.steer(bridge, export, v, layer=30, where="lexicon", alpha=1.0)


def test_dose_response_records_and_refuses_bad_input(bridge, export, torch):
    """MECH-023 dose_response logs one record per alpha with the seed and controls; fewer than two alphas, an unknown direction or no option letters are refused."""
    from aim_playground.mech import steering

    result = steering.dose_response(
        bridge, export, direction="unembed", n_random=1, alphas=(0.0, 2.0), seed=3, where="p4"
    )
    assert [r.strength for r in result.records] == [0.0, 2.0]
    assert all(r.seed == 3 and r.details["n_random"] == 1 for r in result.records)
    assert len(result.random_diffs) == 1 and result.slope > 0
    assert result.diffs[0] == pytest.approx(result.random_diffs[0][0], abs=1e-4)  # alpha 0
    with pytest.raises(ValueError, match="two distinct alphas"):
        steering.dose_response(
            bridge, export, direction="unembed", n_random=0, alphas=(1, 1), seed=0
        )
    with pytest.raises(ValueError, match="unknown direction 'probe'"):
        steering.dose_response(bridge, export, direction="probe", n_random=0, alphas=(0, 1), seed=0)
    with pytest.raises(ValueError, match="n_random must be >= 0"):
        steering.dose_response(
            bridge, export, direction="unembed", n_random=-1, alphas=(0, 1), seed=0
        )
    one = dataclasses.replace(export, option_token_ids={})
    with pytest.raises(ValueError, match="needs two option letters"):
        steering.dose_response(bridge, one, direction="unembed", n_random=0, alphas=(0, 1), seed=0)


def test_patching_by_span_between_cells(bridge, pair, smol_tokenizer, torch, tmp_path):
    """MECH-024 layer_position_patch patches named spans per layer between two cells: a grid of recoveries, zero before the differing span, one record per cell; misaligned or differently exported runs are refused."""
    from aim_playground import export_tokens
    from aim_playground.mech import patching
    from aim_playground.mech import record as R
    from aim_playground.rundir import RunDir

    run = RunDir.create(tmp_path, "patch")
    targets = [pair.differing_tag, "decision", (0, 3)]
    result = patching.layer_position_patch(
        bridge, clean=pair.a, corrupted=pair.b, layers=[1, 4], positions=targets, run=run
    )
    assert result.positions == [pair.differing_tag, "decision", "tokens"]
    assert result.cells == [(1, pair.differing_tag), (1, "decision"), (1, "tokens"),
                            (4, pair.differing_tag), (4, "decision"), (4, "tokens")]  # fmt: skip
    grid = result.grid()
    assert len(grid) == 2 and all(len(row) == 3 for row in grid)
    assert grid[0][2] == pytest.approx(0.0, abs=1e-6) and grid[1][2] == pytest.approx(0.0, abs=1e-6)
    records = R.read_records(run)
    assert records == result.records and len(records) == 6
    assert {r.kind for r in records} == {"patch"}
    assert (
        records[0].source_episode_id == pair.a.episode_id
        and records[0].episode_id == pair.b.episode_id
    )
    assert records[0].tokens == pair.b.spans[pair.differing_tag] == records[0].source_tokens
    assert records[3].hook_names == ["blocks.4.hook_resid_post"]
    replay = patching.layer_position_patch(
        bridge, clean=pair.a, corrupted=pair.b, layers=[1, 4], positions=targets, expect=records
    )
    assert replay.recovery == pytest.approx(result.recovery, nan_ok=True)
    with pytest.raises(R.ReplayError, match="6 interventions recorded, 3 planned"):
        patching.layer_position_patch(
            bridge, clean=pair.a, corrupted=pair.b, layers=[1], positions=targets, expect=records
        )
    longer = export_tokens(H.make_spec(L="L0"), smol_tokenizer)
    with pytest.raises(ValueError, match="token-aligned"):
        patching.layer_position_patch(
            bridge, clean=longer, corrupted=pair.b, layers=[1], positions="all"
        )
    with pytest.raises(ValueError, match="template_sha256 differs"):
        patching.layer_position_patch(
            bridge, clean=dataclasses.replace(pair.a, template_sha256="x"), corrupted=pair.b,
            layers=[1], positions="all",
        )  # fmt: skip
    with pytest.raises(ValueError, match="at least one target"):
        patching.layer_position_patch(
            bridge, clean=pair.a, corrupted=pair.b, layers=[1], positions=[]
        )
    with pytest.warns(RuntimeWarning, match="recovery is undefined"):
        same = patching.layer_position_patch(
            bridge, clean=pair.a, corrupted=pair.a, layers=[0], positions="all"
        )
    assert math.isnan(same.recovery[0])


TARGETS = [
    m.strip()
    for m in os.environ.get(
        "AIM_MECH_MODELS", "meta-llama/Meta-Llama-3.1-8B-Instruct,Qwen/Qwen2.5-7B-Instruct"
    ).split(",")
    if m.strip()
]


@pytest.mark.parametrize("model", TARGETS)
def test_target_model_interventions_on_gpu(model, torch):
    """MECH-028 On each target model in bf16 (GPU): a span steer moves the readout and is recorded, and a full-position patch recovers the clean logits (CPU twins: MECH-008/022)."""
    pytest.importorskip("transformer_lens")
    transformers = pytest.importorskip("transformers")
    from aim_playground.export import TemplateError, export_minimal_pair
    from aim_playground.mech import patching, steering, tl

    device = os.environ.get("AIM_MECH_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("GPU tier: no CUDA device")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
        pair = export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), tokenizer)
    except TemplateError as error:
        pytest.skip(f"{model}: no exact export ({error})")
    except Exception as error:  # gated or offline
        pytest.skip(f"{model}: tokenizer not available ({type(error).__name__}: {error})")
    bridge = tl.boot(model, dtype=torch.bfloat16, device=device)
    try:
        a, b = (pair.a.option_token_ids[k]["bare"][0] for k in ("A", "B"))
        direction = tl.unembed_direction(bridge, a, b)
        last = tl.n_layers(bridge) - 1
        low = steering.steer(bridge, pair.a, direction, layer=last, where="decision", alpha=-4.0)
        high = steering.steer(bridge, pair.a, direction, layer=last, where="decision", alpha=4.0)
        assert high.logit_diff > low.logit_diff and high.records[0].model == model
        middle = tl.n_layers(bridge) // 2
        patch = patching.layer_position_patch(
            bridge, clean=pair.a, corrupted=pair.b, layers=[middle], positions="all"
        )
        assert patch.recovery[0] == pytest.approx(1.0, abs=5e-2) or math.isnan(patch.recovery[0])
    finally:
        del bridge
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
