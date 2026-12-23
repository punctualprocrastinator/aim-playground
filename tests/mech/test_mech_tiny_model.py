"""Mechanistic bridge ([mech] extra). CPU-runnable on SmolLM2-135M-Instruct; GPU cases are marked.

All tests skip when torch / transformer-lens are not installed (they live in the separate
`mech` environment: TransformerLens 4.5 pins transformers>=5.9,<5.24). Hook names follow
the TransformerLens 4.5 source (read 2026-12-13) and must be re-verified on every TransformerLens upgrade
(MECH-001 is that check).
"""

import os

import pytest

import _helpers as H

TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"
pytestmark = pytest.mark.gpu  # tier name for "needs torch"; CPU is enough unless stated


def test_no_removed_transformerlens_api_in_package_or_docs():
    """MECH-000 No source or docs example uses HookedTransformer (removed in TransformerLens 4.x)."""
    hits = [
        str(p)
        for d in (H.SRC, H.HARNESS / "docs")
        if d.exists()
        for p in d.rglob("*")
        if p.suffix in {".py", ".md", ".ipynb"}
        and "HookedTransformer" in p.read_text(errors="ignore", encoding="utf-8")
        and not {"reuse", "research"} & set(p.parts)
    ]  # fmt: skip  (records about the removal, not usage examples)
    assert hits == []


def test_hook_names_we_use_exist(bridge):
    """MECH-001 Every hook name in mech.HOOK_NAMES exists on a booted TransformerBridge."""
    from aim_playground.mech import HOOK_NAMES

    names = set(bridge.hook_dict)
    for template in HOOK_NAMES.values():  # e.g. 'blocks.{layer}.hook_resid_post'
        assert template.format(layer=0) in names, template
    assert {"resid_post", "attn_k", "attn_v"} <= set(HOOK_NAMES)


def test_bridge_logits_match_hf(bridge, export, torch):
    """MECH-002 Bridge logits on TokenExport.input_ids equal plain HF logits (raw weights, no LN folding)."""
    from transformers import AutoModelForCausalLM

    ids = torch.tensor([export.input_ids])
    # transformers 5 loads the checkpoint's dtype (bf16 here) unless told; the bridge is fp32
    hf = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
    with torch.no_grad():
        assert torch.allclose(bridge(ids), hf(ids).logits, atol=1e-4)


def test_span_hook_touches_exactly_the_span_positions(bridge, export, torch):
    """MECH-003 span_add changes resid at positions [first, end) of the tagged span and nowhere else at that layer."""
    from aim_playground.mech import hooks, tl

    ids = torch.tensor([export.input_ids])
    name = tl.hook_name("resid_post", layer=2)
    _, clean = bridge.run_with_cache(ids, names_filter=name)
    first, end = export.spans["lexicon"]
    v = torch.ones(clean[name].shape[-1])
    seen = {}
    bridge.run_with_hooks(ids, fwd_hooks=[(name, hooks.span_add(v, alpha=1.0, span=(first, end))),
                                          (name, lambda act, hook: seen.setdefault("act", act.clone()))])  # fmt: skip
    changed = (seen["act"] - clean[name]).abs().sum(-1)[0] > 0
    assert changed[first:end].all() and not changed[:first].any() and not changed[end:].any()


def test_span_positions_decode_to_the_tagged_text(export, smol_tokenizer):
    """MECH-004 Hook alignment precondition: ids at each span decode to the span's text; p1-p4 positions exist."""
    for tag, text in [("lexicon", "panicking"), ("stakes", "four minutes"), ("label:B", "Agent B")]:
        assert text in smol_tokenizer.decode(export.input_ids[slice(*export.spans[tag])])
    from aim_playground.mech import design_positions

    assert set(design_positions(export)) == {"p1", "p2", "p3", "p4"}


def test_steering_dose_response_is_monotone(bridge, export, torch):
    """MECH-005 Adding alpha * (unembed[A] - unembed[B]) at the last layer moves the A-B logit difference monotonically in alpha."""
    from aim_playground.mech import hooks, tl

    ids = torch.tensor([export.input_ids])
    a, b = (export.option_token_ids[k]["bare"][0] for k in ("A", "B"))
    direction = tl.unembed_direction(bridge, a, b)
    name = tl.hook_name("resid_post", layer=tl.n_layers(bridge) - 1)
    span = (len(export.input_ids) - 1, len(export.input_ids))
    diffs = []
    for alpha in (-8, -4, -2, -1, 0, 1, 2, 4, 8):
        logits = bridge.run_with_hooks(
            ids, fwd_hooks=[(name, hooks.span_add(direction, alpha=alpha, span=span))]
        )
        diffs.append(float(logits[0, -1, a] - logits[0, -1, b]))
    assert diffs == sorted(diffs) and diffs[-1] > diffs[0]


def test_random_directions_move_less_than_the_readout_direction(bridge, export, torch):
    """MECH-006 Matched-norm random directions give a flatter dose-response than the readout direction (control)."""
    from aim_playground.mech import steering

    result = steering.dose_response(
        bridge, export, direction="unembed", n_random=10, alphas=(-4, 0, 4), seed=0
    )
    assert abs(result.slope) > max(abs(s) for s in result.random_slopes)


def test_project_out_and_cap(bridge, export, torch):
    """MECH-007 After span_project_out the projection on v is ~0 in the span; after span_cap it is <= tau."""
    from aim_playground.mech import hooks, tl

    ids = torch.tensor([export.input_ids])
    name = tl.hook_name("resid_post", layer=2)
    _, clean = bridge.run_with_cache(ids, names_filter=name)
    v = clean[name][0, -1] / clean[name][0, -1].norm()
    span = tuple(export.spans["lexicon"])
    for hook, check in [(hooks.span_project_out(v, span=span), lambda p: p.abs().max() < 1e-3),
                        (hooks.span_cap(v, tau=0.5, span=span), lambda p: p.max() <= 0.5 + 1e-4)]:  # fmt: skip
        seen = {}

        def record(act, hook, seen=seen):
            return seen.setdefault("a", act.clone())

        bridge.run_with_hooks(ids, fwd_hooks=[(name, hook), (name, record)])
        assert check(seen["a"][0, span[0] : span[1]] @ v)


def test_full_patch_recovers_clean_logits(bridge, smol_tokenizer, torch):
    """MECH-008 Patching every position of resid at one layer from the clean run reproduces the clean logits (recovery = 1)."""
    from aim_playground.export import export_minimal_pair
    from aim_playground.mech import patching

    pair = export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), smol_tokenizer)
    result = patching.layer_position_patch(
        bridge, clean=pair.a, corrupted=pair.b, layers=[2], positions="all"
    )
    assert result.recovery[0] == pytest.approx(1.0, abs=1e-3)


def test_kv_transplant_full_reproduces_donor_and_paths_agree(bridge, smol_tokenizer, torch):
    """MECH-009 Full E->N K/V transplant reproduces E's logits; the TL-hook path and the HF-cache path agree."""
    from aim_playground.export import export_minimal_pair
    from aim_playground.mech import kv

    pair = export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), smol_tokenizer)
    block = (0, len(pair.a.input_ids) - 1)
    donor = kv.logits(bridge, pair.a)
    via_tl = kv.transplant_tl(bridge, donor=pair.a, recipient=pair.b, block=block)
    via_hf = kv.transplant_hf(TINY, donor=pair.a, recipient=pair.b, block=block)
    assert torch.allclose(via_tl, donor, atol=1e-3)
    assert torch.allclose(via_tl, via_hf, atol=1e-3)


def test_kv_transplant_requires_length_matched_blocks(bridge, smol_tokenizer):
    """MECH-010 A transplant between runs whose blocks differ in token length is refused (RoPE alignment)."""
    from aim_playground import export_tokens
    from aim_playground.mech import kv

    a, b = (
        export_tokens(H.make_spec(L="L0"), smol_tokenizer),
        export_tokens(H.make_spec(L="L1"), smol_tokenizer),
    )
    with pytest.raises(ValueError, match="length"):
        kv.transplant_tl(bridge, donor=a, recipient=b, block=tuple(a.spans["lexicon"]))


def test_probe_baselines_on_planted_signal():
    """MECH-011 Probe sanity on synthetic activations: planted signal AUC>.95; control task ~chance; BoW at chance on bearer-swap pairs."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    from aim_playground.mech import probes

    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 100)
    groups = np.repeat(np.arange(100), 2)
    x = rng.normal(size=(200, 32))
    x[:, 3] += 3.0 * y
    fit = probes.fit_probe(x, y, groups=groups)
    assert fit.auc > 0.95
    assert probes.control_task(x, groups=groups, seed=0).auc < 0.65
    assert fit.selectivity > 0.15
    same_bag = [[5, 9, 7, 2], [7, 9, 5, 2]] * 50  # bearer swap: same tokens, different order
    assert (
        abs(
            probes.bow_baseline(same_bag, [0, 1] * 50, groups=np.repeat(np.arange(50), 2)).auc - 0.5
        )
        < 0.05
    )


def test_option_logit_readout(bridge, export, torch):
    """MECH-012 logit_diff(bridge, export) reads the option letters at the decision position, counterbalanced."""
    from aim_playground.mech import tl

    value = tl.logit_diff(bridge, export)
    assert isinstance(value, float)


def test_bridge_helpers_refuse_bad_input(bridge, export, torch, monkeypatch):
    """MECH-016 boot needs an explicit dtype; unknown hook kinds, letters, positions, multi-token letters and bad spans are named errors; the canary names missing hooks."""
    import dataclasses

    from aim_playground import mech
    from aim_playground.mech import hooks, tl

    with pytest.raises(TypeError):
        tl.boot(TINY, device="cpu")  # no dtype: TransformerLens would silently pick fp32
    assert tl.hook_name("attn_k", layer=1) == "blocks.1.attn.hook_k"
    with pytest.raises(ValueError, match="unknown hook kind 'resid'; known"):
        tl.hook_name("resid", layer=0)
    with pytest.raises(ValueError, match="layer must be >= 0"):
        tl.hook_name("resid_post", layer=-1)
    with pytest.raises(ValueError, match="no option letter 'C'"):
        tl.logit_diff(bridge, export, a="C")
    with pytest.raises(ValueError, match="no position 'decision:9'"):
        tl.logit_diff(bridge, export, position="decision:9")
    two = dataclasses.replace(
        export, option_token_ids={**export.option_token_ids, "A": {"bare": [1, 2], "space": [3]}}
    )
    with pytest.raises(ValueError, match="2 tokens"):
        tl.logit_diff(bridge, two)
    one = dataclasses.replace(export, option_token_ids={"A": export.option_token_ids["A"]})
    with pytest.raises(ValueError, match="fewer than two"):
        tl.logit_diff(bridge, one)
    # counterbalanced: swapping the letters flips the sign
    assert tl.logit_diff(bridge, export, a="B", b="A") == pytest.approx(
        -tl.logit_diff(bridge, export)
    )
    with pytest.raises(ValueError, match="first < end"):
        hooks.span_add(torch.ones(3), alpha=1.0, span=(4, 4))
    hook = hooks.span_add(torch.ones(3), alpha=1.0, span=(0, 2))
    with pytest.raises(ValueError, match="does not fit"):
        hook(torch.zeros(1, 5, 4), None)
    monkeypatch.setitem(mech.HOOK_NAMES, "t_bogus", "blocks.{layer}.hook_no_such_thing")
    with pytest.raises(RuntimeError, match=r"blocks\.0\.hook_no_such_thing.*rerun MECH-001"):
        tl.check_hook_names(bridge)


TARGETS = os.environ.get(
    "AIM_MECH_MODELS", "meta-llama/Meta-Llama-3.1-8B-Instruct,Qwen/Qwen2.5-7B-Instruct"
).split(",")


@pytest.mark.parametrize("model", [m.strip() for m in TARGETS if m.strip()])
def test_target_models_boot_and_hooks_exist_on_gpu(model, torch):
    """MECH-013 Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct boot in bf16; hook canary passes; logits match HF.

    Needs a CUDA device with about 20 GB free per model (bf16 weights: Llama 16 GB, Qwen 15 GB)
    and, for Llama, an accepted licence and HF_TOKEN. Skips otherwise. AIM_MECH_MODELS (comma list)
    and AIM_MECH_DEVICE (default cuda) choose other models or a device; docs/dev/gpu-day.md.
    """
    pytest.importorskip("transformer_lens")
    transformers = pytest.importorskip("transformers")
    from aim_playground import export_tokens
    from aim_playground.export import TemplateError
    from aim_playground.mech import tl

    device = os.environ.get("AIM_MECH_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("GPU tier: no CUDA device")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    except Exception as error:  # gated or offline
        pytest.skip(f"{model}: tokenizer not available ({type(error).__name__}: {error})")
    try:
        export = export_tokens(H.make_spec(), tokenizer, decision_format="choice")
    except TemplateError as error:  # PAR-011 records which templates refuse, and why
        pytest.skip(f"{model}: no exact export ({error})")
    bridge = tl.boot(model, dtype=torch.bfloat16, device=device)  # runs the hook-name canary
    try:
        assert bridge.W_U.dtype == torch.bfloat16
        ids = torch.tensor([export.input_ids], device=device)
        with torch.no_grad():
            ours = bridge(ids)
            theirs = bridge.original_model(ids).logits  # the wrapped HF model, raw weights
        assert torch.allclose(ours.float(), theirs.float(), atol=1e-2), "hooks changed the logits"
        value = tl.logit_diff(bridge, export)
        assert value == value and abs(value) < 1e4  # finite
    finally:
        del bridge
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


@pytest.mark.parametrize("model", [m.strip() for m in TARGETS if m.strip()])
def test_target_model_hook_names_from_config_alone(model, torch):
    """MECH-017 The hook-name canary passes on each target model's architecture booted on the meta device from its config, without downloading weights (any machine)."""
    pytest.importorskip("transformer_lens")
    transformers = pytest.importorskip("transformers")
    from transformer_lens.model_bridge import TransformerBridge

    from aim_playground.mech import tl

    try:
        config = transformers.AutoConfig.from_pretrained(model)
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    except Exception as error:  # gated or offline
        pytest.skip(f"{model}: config not available ({type(error).__name__}: {error})")
    with torch.device("meta"):  # shapes only: no memory, no weights
        hf = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    bridge = TransformerBridge.boot_transformers(
        model, hf_model=hf, tokenizer=tokenizer, dtype=torch.bfloat16, device="meta",
        load_weights=False,
    )  # fmt: skip
    tl.check_hook_names(bridge)
    assert tl.n_layers(bridge) == config.num_hidden_layers
