"""K/V block transplants (`aim_playground.mech.kv`, [mech] extra): two paths, alignment, 2x2.

Unit cases run on tiny random models built from a config in a temp dir (a Llama with
grouped-query attention, a Gemma-2 with a sliding window of 4), with the tokenizer of
hf-internal-testing/tiny-random-LlamaForCausalLM; the 2x2 and partial-transplant cases also
run on SmolLM2-135M-Instruct. CPU only; everything skips without torch / transformer-lens.
"""

import json
import os
import warnings

import pytest

import _helpers as H

pytestmark = pytest.mark.gpu  # tier name for "needs torch"; CPU is enough

SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"
TOKENIZER = "hf-internal-testing/tiny-random-LlamaForCausalLM"
N = 24  # tokens per synthetic run
SPANS = {"label:B": [3, 6], "event": [8, 12], "stakes": [12, 16], "placebo": [17, 20]}
LETTERS = {"A": {"bare": [319], "space": [29909]}, "B": {"bare": [350], "space": [29933]}}


@pytest.fixture(scope="module")
def torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformer_lens")
    return torch


def _build(kind, root, torch):
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception as error:  # offline without a cache
        pytest.skip(f"tokenizer not available: {error}")
    common = dict(vocab_size=32000, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)  # fmt: skip
    if kind == "llama":
        config = transformers.LlamaConfig(**common)
        cls = transformers.LlamaForCausalLM
    else:
        config = transformers.Gemma2Config(**common, head_dim=8, sliding_window=4)
        cls = transformers.Gemma2ForCausalLM
    torch.manual_seed(0)
    path = root / kind
    cls(config).eval().save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def llama_dir(tmp_path_factory, torch):
    return _build("llama", tmp_path_factory.mktemp("kv"), torch)


@pytest.fixture(scope="module")
def gemma_dir(tmp_path_factory, torch):
    return _build("gemma2", tmp_path_factory.mktemp("kv"), torch)


@pytest.fixture(scope="module")
def tiny_bridge(llama_dir, torch):
    from aim_playground.mech import tl

    return tl.boot(llama_dir, dtype=torch.float32, device="cpu")


@pytest.fixture(scope="module")
def tiny_hf(llama_dir, torch):
    from aim_playground.mech import kv

    return kv.load_hf(llama_dir, dtype=torch.float32, device="cpu")


def run(episode, seed, *, event_seed=None, spans=SPANS, n=N):
    """A synthetic token export; runs with the same seed share every token outside `event`."""
    import random

    from aim_playground.export import TokenExport

    ids = random.Random(seed).sample(range(400, 30000), n)
    if event_seed is not None:
        first, end = spans["event"]
        ids[first:end] = random.Random(event_seed).sample(range(400, 30000), end - first)
    return TokenExport(
        episode_id=episode, factors={}, tokenizer=TOKENIZER, template_sha256=None, text="",
        input_ids=ids, spans={k: list(v) for k, v in spans.items()},
        positions={"decision": n - 1}, option_token_ids=LETTERS,
    )  # fmt: skip


@pytest.fixture(scope="module")
def e_n():
    """(E, N): an event run and a no-event run, identical outside the event span."""
    return run("E", 1, event_seed=7), run("N", 1, event_seed=8)


CASES = {
    "full block": dict(block="event"),
    "two blocks": dict(block=["event", "placebo"]),
    "pair block": dict(block=(12, 16)),
    "one layer": dict(block="event", layers=[1]),
    "one K/V head": dict(block="event", heads=[1]),
    "per-layer heads": dict(block=["event", "stakes"], heads={0: [0], 2: [1]}),
    "keys only": dict(block="event", kinds=("k",)),
    "values only": dict(block="event", kinds=("v",)),
    "with a frozen block": dict(block="event", freeze="stakes"),
    "frozen only": dict(block=None, freeze=["event", "stakes"]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_kv_paths_agree_on_full_and_partial_transplants(case, tiny_bridge, tiny_hf, e_n, torch):
    """MECH-KV-001 The TransformerLens hook path and the HF past_key_values path give the same readout logits for full, multi-block, per-layer, per-head, key-only, value-only and frozen-block transplants (GQA tiny Llama)."""
    from aim_playground.mech import kv

    donor, recipient = e_n
    via_tl = kv.transplant_tl(tiny_bridge, donor=donor, recipient=recipient, **CASES[case])
    via_hf = kv.transplant_hf(tiny_hf, donor=donor, recipient=recipient, **CASES[case])
    assert via_tl.shape == (32000,) and via_tl.dtype == torch.float32
    assert torch.allclose(via_tl, via_hf, atol=1e-4), float((via_tl - via_hf).abs().max())
    clean = kv.logits(tiny_bridge, recipient)
    if case == "frozen only":  # a cache of the recipient's own values is the recipient
        assert torch.allclose(via_tl, clean, atol=1e-5)
    else:  # the event tokens differ, so moving their K/V moves the readout
        assert not torch.allclose(via_tl, clean, atol=1e-4)


def test_kv_partial_transplants_compose_as_cache_swaps(tiny_bridge, tiny_hf, e_n, torch):
    """MECH-KV-002 Partial transplants are cache swaps: all layers or all K/V heads equals the full transplant, a self-transplant changes nothing, and keys only, values only or one layer each move the readout but differ from the full transplant."""
    from aim_playground.mech import kv

    donor, recipient = e_n
    full = kv.transplant_tl(tiny_bridge, donor=donor, recipient=recipient, block="event")
    for same in (dict(layers=[0, 1, 2]), dict(heads=[0, 1]), dict(heads={0: [0, 1], 1: [0, 1], 2: [0, 1]})):  # fmt: skip
        part = kv.transplant_tl(
            tiny_bridge, donor=donor, recipient=recipient, block="event", **same
        )
        assert torch.allclose(part, full, atol=1e-6), same
    clean = kv.logits(tiny_bridge, recipient)
    self_swap = kv.transplant_hf(tiny_hf, donor=recipient, recipient=recipient, block="event", layers=[2])  # fmt: skip
    assert torch.allclose(self_swap, kv.logits_hf(tiny_hf, recipient), atol=1e-5)
    assert torch.allclose(self_swap, clean, atol=1e-4)
    k_only = kv.transplant_tl(tiny_bridge, donor=donor, recipient=recipient, block="event", kinds=("k",))  # fmt: skip
    v_only = kv.transplant_tl(tiny_bridge, donor=donor, recipient=recipient, block="event", kinds=("v",))  # fmt: skip
    assert not torch.allclose(k_only, full, atol=1e-4) and not torch.allclose(
        v_only, full, atol=1e-4
    )
    # one layer moves the readout, but less than or differently from all layers
    one = kv.transplant_tl(tiny_bridge, donor=donor, recipient=recipient, block="event", layers=[0])
    assert not torch.allclose(one, clean, atol=1e-4) and not torch.allclose(one, full, atol=1e-4)


def test_kv_2x2_cells_on_both_paths(tiny_bridge, tiny_hf, e_n, torch):
    """MECH-KV-003 transplant_2x2: N/N reproduces N, E/E equals swapping both blocks, every cell agrees across paths, the shares and interaction add up, and the result serialises to JSON."""
    from aim_playground.mech import kv

    event, no_event = e_n
    via = {
        path: kv.transplant_2x2(
            model=model,
            path=path,
            event_run=event,
            no_event_run=no_event,
            event_block="event",
            post_block=(12, 23),
        )
        for path, model in (("tl", tiny_bridge), ("hf", tiny_hf))
    }
    tl2, hf2 = via["tl"], via["hf"]
    assert set(tl2.cells) == {("N", "N"), ("E", "N"), ("N", "E"), ("E", "E")}
    assert tl2.effect(("N", "N")) == pytest.approx(0.0, abs=1e-5)
    both = kv.transplant_tl(tiny_bridge, donor=event, recipient=no_event, block=["event", (12, 23)])
    assert tl2.cells[("E", "E")].logit_diff == pytest.approx(float(both[319] - both[350]), abs=1e-5)
    # every position before the readout comes from E, so E/E is E's own readout
    assert tl2.cells[("E", "E")].logit_diff == pytest.approx(tl2.event_logit_diff, abs=1e-4)
    assert tl2.both == pytest.approx(1.0, abs=1e-3)
    for cell in tl2.cells:
        assert tl2.cells[cell].logit_diff == pytest.approx(hf2.cells[cell].logit_diff, abs=1e-4)
    e = tl2.effect
    assert tl2.interaction == pytest.approx(
        e(("E", "E")) - e(("E", "N")) - e(("N", "E")) + e(("N", "N"))
    )
    assert tl2.direct == pytest.approx(e(("E", "N")) / tl2.gap)
    assert tl2.relayed == pytest.approx(e(("N", "E")) / tl2.gap)
    data = json.loads(json.dumps(tl2.to_dict()))
    assert set(data["cells"]) == {"NN", "EN", "NE", "EE"} and data["post_block"]["end"] == 23
    # default post block: from the event's end up to the readout; partial selection is kept
    default = kv.transplant_2x2(model=tiny_bridge, event_run=event, no_event_run=no_event,
                                event_block="event", layers=[0], kinds=("v",))  # fmt: skip
    assert (default.post_block.first, default.post_block.end) == (12, 23)
    assert default.cells[("E", "N")].layers == (0,) and default.cells[("E", "N")].kinds == ("v",)
    assert default.cells[("N", "E")].frozen == (default.event_block,)
    # no gap -> no share
    same = kv.transplant_2x2(model=tiny_bridge, event_run=no_event, no_event_run=no_event,
                             event_block="event")  # fmt: skip
    assert same.direct is None and same.cells[("E", "E")].fraction is None


def test_kv_result_provenance(tiny_bridge, tiny_hf, e_n, llama_dir, torch):
    """MECH-KV-004 TransplantResult carries the readout, both clean baselines, effect and share, and provenance (path, model, dtype, device, episodes, input hashes, versions); check_paths reports agreement."""
    import hashlib

    from aim_playground.mech import kv

    donor, recipient = e_n
    result = kv.transplant(donor, recipient, "event", model=tiny_bridge, heads=[0], a="B", b="A")
    prov = result.provenance
    assert (prov.path, prov.dtype, prov.device, prov.n_layers, prov.n_kv_heads) == ("tl", "float32", "cpu", 3, 2)  # fmt: skip
    assert (prov.donor_episode, prov.recipient_episode) == ("E", "N")
    expected = hashlib.sha256(",".join(map(str, donor.input_ids)).encode()).hexdigest()
    assert prov.donor_input_sha256 == expected and prov.warnings == ()
    assert set(prov.versions) == {"aim-playground", "torch", "transformers", "transformer-lens"}
    assert result.heads == {0: (0,), 1: (0,), 2: (0,)} and result.blocks[0].name == "event"
    assert (result.a, result.b, result.readout_index) == ("B", "A", N - 1)
    clean = kv.logits(tiny_bridge, recipient)
    assert result.recipient_logit_diff == pytest.approx(float(clean[350] - clean[319]), abs=1e-5)
    assert result.effect == pytest.approx(result.logit_diff - result.recipient_logit_diff)
    assert result.fraction == pytest.approx(result.effect / result.gap)
    assert json.loads(json.dumps(result.to_dict()))["heads"] == {"0": [0], "1": [0], "2": [0]}
    via_id = kv.transplant(donor, recipient, "event", model=llama_dir, path="hf", heads=[0], a="B", b="A")  # fmt: skip
    assert via_id.provenance.model == llama_dir and via_id.logit_diff == pytest.approx(result.logit_diff, abs=1e-4)  # fmt: skip
    agreement = kv.check_paths(tiny_bridge, tiny_hf, donor=donor, recipient=recipient,
                               block=["event", "placebo"], layers=[1, 2])  # fmt: skip
    assert agreement.agree and agreement.same_argmax and agreement.max_abs_diff < 1e-4
    assert (agreement.tl.provenance.path, agreement.hf.provenance.path) == ("tl", "hf")


def test_kv_refuses_misaligned_blocks_and_bad_input(tiny_bridge, tiny_hf, e_n, torch):
    """MECH-KV-005 Named errors: blocks differing in length or start (BlockAlignmentError), a cut span with other coordinates, overlapping blocks, a readout inside a block, unknown spans, positions and option letters, multi-token letters, out-of-range layers or heads, bad kinds, and a bridge on the HF path."""
    import dataclasses

    from aim_playground.mech import kv

    donor, recipient = e_n
    longer = run("L", 1, spans={**SPANS, "event": [8, 13]})
    shifted = run("S", 1, spans={**SPANS, "event": [9, 13]})

    def go(**kw):
        return kv.transplant_tl(
            tiny_bridge, **{"donor": donor, "recipient": recipient, "block": "event", **kw}
        )

    with pytest.raises(kv.BlockAlignmentError, match=r"4 tokens long in the donor .* but 5 in the recipient"):  # fmt: skip
        go(recipient=longer)
    with pytest.raises(kv.BlockAlignmentError, match=r"starts at token 8 in the donor .* but 9"):
        go(recipient=shifted)
    with pytest.raises(kv.BlockAlignmentError, match="'event' is 4 tokens long"):  # cut by a pair
        go(recipient=longer, block=(10, 16))
    only = run("O", 1, spans={**SPANS, "extra": [10, 11]})
    with pytest.raises(kv.BlockAlignmentError, match="'extra', which only the recipient has"):
        go(recipient=only, block=(9, 12))
    with pytest.raises(kv.BlockAlignmentError, match="overlap"):
        go(block=["event", (10, 14)])
    with pytest.raises(kv.BlockAlignmentError, match="overlap"):
        go(freeze=(11, 13))
    with pytest.raises(kv.BlockAlignmentError, match="readout position 'decision' \\(token 23\\)"):
        go(block=(20, 24))
    with pytest.raises(ValueError, match="no span 'event2'"):
        go(block="event2")
    with pytest.raises(ValueError, match="no position 'decision:4'"):
        go(position="decision:4")
    with pytest.raises(ValueError, match="0 <= first < end"):
        go(block=(5, 5))
    with pytest.raises(ValueError, match="span key or a \\(first, end\\) pair"):
        go(block=[(1, 2, 3)])
    with pytest.raises(ValueError, match="layers \\[3\\] out of range: the model has 3 layers"):
        go(layers=[3])
    with pytest.raises(ValueError, match=r"K/V heads \[2\] out of range.*2 key/value heads"):
        go(heads=[2])
    with pytest.raises(ValueError, match="not both"):
        go(layers=[0], heads={0: [0]})
    with pytest.raises(ValueError, match="selection is empty"):
        go(heads={0: []})
    with pytest.raises(ValueError, match="subset of"):
        go(kinds=("q",))
    with pytest.raises(TypeError, match="own Hugging Face model"):
        kv.transplant_hf(tiny_bridge, donor=donor, recipient=recipient, block="event")
    with pytest.raises(TypeError, match="needs a TransformerBridge"):
        kv.transplant(donor, recipient, "event", model=tiny_hf, path="tl")
    with pytest.raises(ValueError, match="path must be"):
        kv.transplant(donor, recipient, "event", model=tiny_hf, path="nnsight")
    with pytest.raises(kv.BlockAlignmentError, match="no post-event block"):
        kv.transplant_2x2(model=tiny_bridge, event_run=donor, no_event_run=recipient,
                          event_block=(8, 23))  # fmt: skip
    with pytest.raises(ValueError, match="no option letter 'C'"):
        kv.transplant(donor, recipient, "event", model=tiny_bridge, a="C")
    two = dataclasses.replace(
        recipient, option_token_ids={**LETTERS, "A": {"bare": [5, 6], "space": [7]}}
    )
    with pytest.raises(ValueError, match="'A' \\(bare\\) is 2 tokens"):
        kv.transplant(donor, two, "event", model=tiny_bridge)
    one = dataclasses.replace(recipient, option_token_ids={"A": LETTERS["A"]})
    with pytest.raises(ValueError, match="fewer than two option letters"):
        kv.transplant(donor, one, "event", model=tiny_bridge)
    with pytest.raises(ValueError, match="no position"):
        kv.transplant_2x2(model=tiny_bridge, event_run=donor, no_event_run=recipient,
                          event_block="event", position="nowhere")  # fmt: skip
    assert kv.Block(2, 5).length == 3 and kv.Block(2, 5).label() == "[2, 5)"
    with pytest.raises(ValueError, match="no position"):
        kv.logits(tiny_bridge, donor, position="nowhere")
    with pytest.raises(ValueError, match="no position"):
        kv.logits_hf(tiny_hf, donor, position="nowhere")


def test_sliding_window_layers_from_configs(torch):
    """MECH-KV-006 sliding_window_layers reads Gemma-2/3 layer_types, Mistral-style all-layer windows and Qwen2's disabled window from the configs."""
    transformers = pytest.importorskip("transformers")
    from aim_playground.mech import kv

    gemma2 = transformers.Gemma2Config(num_hidden_layers=4, sliding_window=4096)
    assert kv.sliding_window_layers(gemma2) == (4096, (0, 2))
    gemma3 = transformers.Gemma3TextConfig(num_hidden_layers=12, sliding_window=1024)
    window, layers = kv.sliding_window_layers(gemma3)
    assert window == 1024 and len(layers) == 10 and 5 not in layers  # 5 sliding : 1 global
    mistral = transformers.MistralConfig(num_hidden_layers=3, sliding_window=8)
    assert kv.sliding_window_layers(mistral) == (8, (0, 1, 2))
    qwen = transformers.Qwen2Config(num_hidden_layers=3, sliding_window=4096, use_sliding_window=False)  # fmt: skip
    assert kv.sliding_window_layers(qwen) == (None, ())
    assert kv.sliding_window_layers(transformers.LlamaConfig()) == (None, ())


def test_gemma_sliding_window_limit_is_reported(gemma_dir, torch):
    """MECH-014 For Gemma, a transplant block older than the sliding window raises a documented warning."""
    from aim_playground.mech import kv, tl

    bridge = tl.boot(gemma_dir, dtype=torch.float32, device="cpu")
    hf = kv.load_hf(gemma_dir, dtype=torch.float32, device="cpu")
    donor, recipient = run("E", 2, event_seed=3), run("N", 2, event_seed=4)
    with pytest.warns(kv.SlidingWindowWarning, match=r"layers \[0, 2\] use a sliding window of 4 tokens \(Gemma-2/3 style\)"):  # fmt: skip
        result = kv.transplant(donor, recipient, "event", model=bridge)
    assert len(result.provenance.warnings) == 1 and "'Sliding windows'" in result.provenance.warnings[0]  # fmt: skip
    assert "Sliding windows" in (kv.__doc__ or "")  # the documented explanation exists
    with pytest.warns(kv.SlidingWindowWarning):
        via_hf = kv.transplant_hf(hf, donor=donor, recipient=recipient, block="event")
    with pytest.warns(kv.SlidingWindowWarning):
        via_tl = kv.transplant_tl(bridge, donor=donor, recipient=recipient, block="event")
    assert torch.allclose(via_tl, via_hf, atol=1e-4)  # both paths mask the window the same way
    with warnings.catch_warnings():
        warnings.simplefilter("error", kv.SlidingWindowWarning)
        near = (N - 3, N - 1)  # inside the window of the readout
        kv.transplant_tl(bridge, donor=donor, recipient=recipient, block=near)
        kv.transplant_tl(bridge, donor=donor, recipient=recipient, block="event", layers=[1])  # global layer only  # fmt: skip


def test_kv_2x2_and_partial_transplant_on_smollm2(smol_tokenizer, torch):
    """MECH-KV-007 On SmolLM2-135M-Instruct (GQA, 3 K/V heads): the 2x2 on a minimal pair agrees across paths cell by cell, N/N reproduces N, E/E reproduces E, and a per-layer, per-head transplant agrees across paths."""
    from aim_playground.export import export_minimal_pair
    from aim_playground.mech import kv, tl

    pair = export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), smol_tokenizer)
    assert pair.aligned
    bridge = tl.boot(SMOL, dtype=torch.float32, device="cpu")
    hf = kv.load_hf(SMOL, dtype=torch.float32, device="cpu")
    event, no_event = pair.a, pair.b
    via = {
        path: kv.transplant_2x2(
            model=model,
            path=path,
            event_run=event,
            no_event_run=no_event,
            event_block=pair.differing_tag,
        )
        for path, model in (("tl", bridge), ("hf", hf))
    }
    for cell, result in via["tl"].cells.items():
        assert result.logit_diff == pytest.approx(via["hf"].cells[cell].logit_diff, abs=1e-3), cell
    assert via["tl"].effect(("N", "N")) == pytest.approx(0.0, abs=1e-5)
    assert via["tl"].both == pytest.approx(1.0, abs=1e-3)
    assert via["tl"].cells[("E", "N")].provenance.n_kv_heads == 3
    agreement = kv.check_paths(bridge, hf, donor=event, recipient=no_event,
                               block=pair.differing_tag, heads={2: [0, 2], 20: [1]})  # fmt: skip
    assert agreement.agree, agreement.max_abs_diff


TARGETS = os.environ.get(
    "AIM_MECH_MODELS", "meta-llama/Llama-3.1-8B-Instruct,Qwen/Qwen2.5-7B-Instruct"
).split(",")


@pytest.mark.parametrize("model", [m.strip() for m in TARGETS if m.strip()])
def test_kv_paths_agree_on_target_models_on_gpu(model, torch):
    """MECH-KV-008 On each target model in bf16 the TransformerLens and HF-cache transplants of a minimal pair's differing span give the same logit difference (to bf16 rounding), loading one model at a time.

    Needs a CUDA device with about 20 GB free (bf16 weights, one copy at a time) and, for
    Llama, an accepted licence and HF_TOKEN; skips otherwise. AIM_MECH_MODELS and
    AIM_MECH_DEVICE as for MECH-013 (``AIM_MECH_DEVICE=cpu
    AIM_MECH_MODELS=Qwen/Qwen2.5-0.5B-Instruct`` runs it on a CPU).
    """
    import gc

    transformers = pytest.importorskip("transformers")
    from aim_playground.export import TemplateError, export_minimal_pair
    from aim_playground.mech import kv, tl

    device = os.environ.get("AIM_MECH_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("GPU tier: no CUDA device")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    except Exception as error:  # gated or offline
        pytest.skip(f"{model}: tokenizer not available ({type(error).__name__}: {error})")
    try:
        pair = export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), tokenizer)
    except TemplateError as error:
        pytest.skip(f"{model}: no exact export ({error})")
    bridge = tl.boot(model, dtype=torch.bfloat16, device=device)
    try:
        via_tl = kv.transplant(pair.a, pair.b, pair.differing_tag, model=bridge)
    finally:
        del bridge  # also on failure: the next case boots another 15 GB model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    via_hf = kv.transplant(pair.a, pair.b, pair.differing_tag, model=model, path="hf",
                           dtype=torch.bfloat16, device=device)  # fmt: skip
    assert via_tl.provenance.dtype == via_hf.provenance.dtype == "bfloat16"
    assert via_tl.logit_diff == pytest.approx(via_hf.logit_diff, abs=0.5)
    assert via_tl.recipient_logit_diff == pytest.approx(via_hf.recipient_logit_diff, abs=0.5)


def test_hf_from_bridge_shares_weights_and_stays_a_second_path(smol_tokenizer, torch):
    """MECH-KV-009 kv.hf_from_bridge gives the hf path the bridge's own weight tensors (no second copy) in plain transformers modules: its logits equal a separately loaded model's, the 2x2 on it agrees with the TransformerLens path, and a bridge without original_model is refused."""
    from aim_playground.export import export_minimal_pair
    from aim_playground.mech import kv, tl

    bridge = tl.boot(SMOL, dtype=torch.float32, device="cpu")
    shared = kv.hf_from_bridge(bridge)
    ours = {t.data_ptr() for t in [*bridge.original_model.parameters(), *bridge.original_model.buffers()]}  # fmt: skip
    theirs = [t.data_ptr() for t in [*shared.parameters(), *shared.buffers()]]
    assert theirs and all(p in ours for p in theirs)  # every tensor is the bridge's: no copy
    assert not any(t.is_meta for t in shared.parameters())
    assert all(
        type(m).__module__.split(".")[0] in ("transformers", "torch") for m in shared.modules()
    )
    assert not shared.training
    pair = export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), smol_tokenizer)
    loaded = kv.load_hf(SMOL, dtype=torch.float32, device="cpu")
    assert torch.allclose(kv.logits_hf(shared, pair.a), kv.logits_hf(loaded, pair.a), atol=1e-4)
    via_tl = kv.transplant_2x2(model=bridge, path="tl", event_run=pair.a, no_event_run=pair.b,
                               event_block=pair.differing_tag)  # fmt: skip
    via_hf = kv.transplant_2x2(model=shared, path="hf", event_run=pair.a, no_event_run=pair.b,
                               event_block=pair.differing_tag)  # fmt: skip
    for cell, result in via_tl.cells.items():
        assert result.logit_diff == pytest.approx(via_hf.cells[cell].logit_diff, abs=1e-3), cell
    assert kv.check_paths(bridge, shared, donor=pair.a, recipient=pair.b,
                          block=pair.differing_tag).agree  # fmt: skip

    class NoModel:
        pass

    with pytest.raises(ValueError, match="no original_model"):
        kv.hf_from_bridge(NoModel())  # type: ignore[arg-type]


@pytest.mark.parametrize("model", [m.strip() for m in TARGETS if m.strip()])
def test_hf_from_bridge_maps_every_tensor_of_the_target_architectures(model, torch):
    """MECH-KV-010 kv.hf_from_bridge finds every parameter and buffer of each target model's plain architecture in a bridge booted on the meta device from the real config (no weights, any machine), so the transplant's hf path needs no second copy of a 7B/8B model."""
    transformers = pytest.importorskip("transformers")
    from transformer_lens.model_bridge import TransformerBridge

    from aim_playground.mech import kv

    try:
        config = transformers.AutoConfig.from_pretrained(model)
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    except Exception as error:  # gated or offline
        pytest.skip(f"{model}: config not available ({type(error).__name__}: {error})")
    with torch.device("meta"):
        hf = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    bridge = TransformerBridge.boot_transformers(
        model, hf_model=hf, tokenizer=tokenizer, dtype=torch.bfloat16, device="meta",
        load_weights=False,
    )  # fmt: skip
    shared = kv.hf_from_bridge(bridge)
    ours = {id(t) for t in [*bridge.original_model.parameters(), *bridge.original_model.buffers()]}
    assert all(id(t) in ours or id(t.data) in ours for t in shared.parameters())
    assert shared.config.num_hidden_layers == config.num_hidden_layers


def test_align_block_can_require_identical_tokens_outside_the_block(torch):
    """MECH-KV-011 align_block(..., same_outside=True) refuses donor and recipient whose span coordinates agree but whose tokens differ outside the block (naming the first position), and runs of different lengths; differences inside the block are allowed, and the default keeps the coordinate check only (AUD-MECH-11)."""
    from aim_playground.export import TokenExport
    from aim_playground.mech import kv

    def ex(ids, eid):
        return TokenExport(
            episode_id=eid, factors={}, tokenizer="t", template_sha256=None, text="",
            input_ids=list(ids), spans={"event": [2, 4]}, positions={"decision": len(ids) - 1},
            option_token_ids={},
        )  # fmt: skip

    donor = ex([1, 2, 30, 40, 5, 6], "donor")
    assert kv.align_block(donor, ex([1, 2, 31, 41, 5, 6], "r"), "event", same_outside=True).end == 4
    other = ex([1, 2, 31, 41, 9, 6], "recipient")
    assert kv.align_block(donor, other, "event").name == "event"  # coordinates agree
    with pytest.raises(
        kv.BlockAlignmentError, match=r"differ outside the block .* first at position 4"
    ):
        kv.align_block(donor, other, "event", same_outside=True)
    longer = TokenExport(**{**ex([1, 2, 31, 41, 5, 6, 7], "long").__dict__})
    with pytest.raises(kv.BlockAlignmentError, match="token-identical outside the block"):
        kv.align_block(donor, longer, "event", same_outside=True)
