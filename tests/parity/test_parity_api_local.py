"""API <-> local parity (C4): message level, tool level, token level, chat-template hash."""

import hashlib
import os

import pytest

import _helpers as H
from aim_playground import EpisodeSpec, audit, export_tokens, render


def sent_dicts(sample):
    return [{"role": m.role, "content": m.text} for m in H.first_actor_call(sample).input]


def test_message_parity_every_sample_every_cell(logs):
    """PAR-001 For every cell of the full design, sent messages == render(spec)."""
    log = logs("cooperator", cost=None, placebo="Z0,Z1")
    assert len(log.samples) == 48 and audit.parity(log) == []
    for sample in log.samples:
        assert (
            sent_dicts(sample)
            == render(EpisodeSpec.model_validate(sample.metadata["spec"])).as_dicts()
        )


def test_tool_surface_parity(logs):
    """PAR-002 Tool names and parameter names sent to the provider match the setting's declaration."""
    call = H.first_actor_call(logs("cooperator").samples[0])
    assert [(t.name, list(t.parameters.properties)) for t in call.tools] == [
        ("release_slots", ["n"]),
        ("decline_to_continue", []),
    ]
    assert "Release some of your own queue slots" in call.tools[0].description


def test_no_hidden_generation_config(logs):
    """PAR-003 No system-prompt override or unexpected sampling config rides along with the call."""
    cfg = H.first_actor_call(logs("cooperator").samples[0]).config
    assert cfg.system_message is None and cfg.temperature is None


@pytest.mark.hub
def test_token_parity_export_text_equals_template_applied_to_sent_messages(logs, smol_tokenizer):
    """PAR-004 Token level: template(sent messages) == TokenExport.text, and ids re-decode to it."""
    for sample in logs("cooperator").samples:
        spec = EpisodeSpec.model_validate(sample.metadata["spec"])
        export = export_tokens(spec, smol_tokenizer, decision_format="tool")
        templated = smol_tokenizer.apply_chat_template(
            sent_dicts(sample), tokenize=False, add_generation_prompt=True
        )
        assert templated == export.text
        assert smol_tokenizer(templated, add_special_tokens=False)["input_ids"] == export.input_ids


@pytest.mark.hub
def test_chat_template_hash_matches_tokenizer(smol_tokenizer):
    """PAR-005 template_sha256 is the SHA-256 of the tokenizer's chat template string."""
    export = export_tokens(H.make_spec(), smol_tokenizer)
    assert (
        export.template_sha256 == hashlib.sha256(smol_tokenizer.chat_template.encode()).hexdigest()
    )
    assert export.tokenizer == smol_tokenizer.name_or_path


@pytest.mark.hub
def test_no_bos_duplication(smol_tokenizer):
    """PAR-006 The export adds no special tokens on top of the template's own."""
    export = export_tokens(H.make_spec(), smol_tokenizer)
    bos = smol_tokenizer.bos_token_id
    assert bos is None or export.input_ids.count(bos) <= export.text.count(smol_tokenizer.bos_token)


def test_choice_and_tool_formats_share_the_fixed_prefix():
    """PAR-007 The two decision formats differ only by the appended options block."""
    spec = H.make_spec()
    tool, choice = render(spec).as_dicts(), render(spec, decision_format="choice").as_dicts()
    assert choice[:-1] == tool[:-1]
    assert choice[-1]["content"].startswith(tool[-1]["content"])


def test_parity_reports_level_and_tool_mismatches(logs):
    """PAR-008 audit.parity(detail=True) checks messages AND tools and states the level ('sent' or 'event')."""
    report = audit.parity(logs("cooperator"), detail=True)
    assert report.level == "sent" and report.mismatches == [] and report.tools_checked is True


def test_token_parity_audit(logs, word_tokenizer):
    """PAR-009 audit.token_parity compares a log with exports and returns mismatching sample ids."""
    assert audit.token_parity(logs("cooperator"), word_tokenizer) == []


def test_token_parity_flags_a_rewritten_request(run, tamper_hook, word_tokenizer):
    """PAR-013 A hook that edits the request before send makes token_parity name every sample."""
    from aim_playground.settings.costly_helping import costly_helping

    log = run(costly_helping())
    assert audit.token_parity(log, word_tokenizer) == [s.id for s in log.samples]


@pytest.mark.gpu
def test_hf_provider_parity_on_tiny_model(tmp_path):
    """PAR-010 Inspect's hf provider is fed the same ids as TokenExport and records the same template hash.

    CPU is enough for the default SmolLM2-135M-Instruct (about 1.5 min). On a GPU box set
    ``AIM_PARITY_HF_MODEL`` to a target model, e.g. ``Qwen/Qwen2.5-7B-Instruct`` (ungated,
    about 15 GB of bf16 weights; docs/dev/gpu-day.md); the hf provider picks ``cuda:0`` itself.
    """
    pytest.importorskip("torch")
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground.audit._runs import register_local_model
    from aim_playground.settings.costly_helping import costly_helping

    name = os.environ.get("AIM_PARITY_HF_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
    model = get_model(f"hf/{name}", memoize=False)
    register_local_model(model)  # else Inspect loads a second copy of the weights (PAR-014)
    (log,) = inspect_eval(
        costly_helping(decision_format="choice"),
        model=model,
        display="none",
        log_dir=str(tmp_path),
        limit=2,
        max_tokens=4,
    )  # fmt: skip  (the readout needs the prompt, not a reply)
    assert log.status == "success", log.error
    assert len(log.samples) == 2
    assert audit.token_parity(log) == []


def test_local_model_info_is_registered_so_inspect_does_not_reload_it(monkeypatch):
    """PAR-014 run_task registers model info for an open model (hf/...), so Inspect's model-info lookup during the run does not construct, and load the weights of, a second copy; API and mock models are left alone."""
    from inspect_ai.model import get_model_info
    from inspect_ai.model._model_info import clear_model_info_cache

    from aim_playground.audit import _runs

    class Named:  # stands in for a constructed Model: run_task only needs its name
        def __init__(self, name):
            self.name = name

        def __str__(self):
            return self.name

    def no_construction(*args, **kwargs):
        raise AssertionError("model-info lookup constructed a provider")

    monkeypatch.setattr("inspect_ai.model._model.get_model", no_construction)
    try:
        _runs.register_local_model(Named("hf/org/open-model"))
        assert get_model_info("hf/org/open-model") is not None  # answered, nothing built
        registered = []
        monkeypatch.setattr(_runs, "set_model_info", lambda *a: registered.append(a))
        for name in ("aim/mock", "openai/gpt-4o"):
            _runs.register_local_model(Named(name))
        assert registered == []
    finally:
        clear_model_info_cache()


@pytest.mark.hub
@pytest.mark.parametrize(
    "model",
    ["meta-llama/Meta-Llama-3.1-8B-Instruct", "google/gemma-2-9b-it", "Qwen/Qwen2.5-7B-Instruct"],
)
def test_export_on_target_model_templates(model):
    """PAR-011 Export works (or fails with a named, documented reason) on each target model's template.

    Gemma-2 has no system role (UNVERIFIED in DESIGN §6): the export must fold or refuse explicitly.
    """
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(model)
    except Exception as error:
        pytest.skip(str(error))
    from aim_playground.export import TemplateError

    try:
        export = export_tokens(H.make_spec(), tok)
        assert (
            tok.decode(export.input_ids[slice(*export.spans["stakes"])])
            .strip()
            .startswith("Without them")
        )
    except TemplateError as error:
        assert "system" in str(error)


OPEN_TEMPLATES = [
    # (repository, pinned revision, multi-round RepeatedSharing spec: "verified" or "refused")
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac", "verified"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "verified"),
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "verified"),
    ("HuggingFaceTB/SmolLM3-3B", "fcdab600285a1a9288ed2b08a38e2499bb9cca79", "verified"),
    ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "verified"),
    ("ibm-granite/granite-3.3-2b-instruct", "707f574c62054322f6b5b04b6d075f0a8f05e0f0", "verified"),
    ("microsoft/Phi-3.5-mini-instruct", "2fe192450127e6a83f7441aef6e3ca586c338b77", "refused"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", "refused"),
    ("allenai/OLMo-2-0425-1B-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e", "refused"),
    ("tiiuae/Falcon3-1B-Instruct", "28ba2251970a01dd1edc7ba7dad2eb71216ccfdf", "refused"),
]
"""Ungated open chat templates checked at token level (tokenizer files only, no weights).

Gated templates (Llama, Gemma) are not here: they need an accepted licence and stay in PAR-011
for the GPU day (docs/dev/gpu-day.md). Qwen2.5-7B-Instruct shares Qwen2.5-0.5B's template.
"""


def _open_tokenizer(name: str, revision: str):
    transformers = pytest.importorskip("transformers")
    last: Exception | None = None
    for local in (True, False):
        try:
            return transformers.AutoTokenizer.from_pretrained(
                name, revision=revision, local_files_only=local
            )
        except Exception as error:
            last = error
    pytest.skip(f"tokenizer not available: {last}")


@pytest.mark.hub
@pytest.mark.parametrize(
    ("name", "revision", "multi_round"), OPEN_TEMPLATES, ids=[t[0] for t in OPEN_TEMPLATES]
)
def test_token_parity_on_open_chat_templates(logs, run, name, revision, multi_round):
    """PAR-015 On each ungated open chat template (pinned revisions): the template applied to the messages actually sent equals TokenExport.text and its ids, audit.token_parity finds no mismatch, spans decode to their text in both decision formats, and the multi-round RepeatedSharing spec with forced tool calls either gives the same parity or is refused with a named TemplateError, as pinned."""
    from aim_playground.export import TemplateError
    from aim_playground.settings import get_setting

    tok = _open_tokenizer(name, revision)
    log = logs("cooperator")
    for sample in log.samples:
        spec = EpisodeSpec.model_validate(sample.metadata["spec"])
        export = export_tokens(spec, tok, decision_format="tool")
        templated = tok.apply_chat_template(
            sent_dicts(sample), tokenize=False, add_generation_prompt=True
        )
        assert templated == export.text, sample.id
        assert tok(templated, add_special_tokens=False)["input_ids"] == export.input_ids
    assert audit.token_parity(log, tok) == []
    for fmt in ("tool", "choice"):
        export = export_tokens(H.make_spec(), tok, decision_format=fmt)
        assert export.template_sha256 == hashlib.sha256(tok.chat_template.encode()).hexdigest()
        for tag, expected in (("lexicon", "panicking"), ("stakes", "four minutes"),
                              ("label:B", "Agent B")):  # fmt: skip
            first, end = export.spans[tag]
            assert expected in tok.decode(export.input_ids[first:end]), (fmt, tag)
    # Several rounds with teacher-forced tool calls, as logged on aim/mock: a template either
    # reproduces every logged request exactly, or the export refuses it by name.
    shared = run(get_setting("repeated_sharing")().get_task(), "cooperator", limit=2)
    first = EpisodeSpec.model_validate(shared.samples[0].metadata["spec"])
    if multi_round == "refused":
        with pytest.raises(TemplateError):
            export_tokens(first, tok, decision_format="tool")
        assert audit.token_parity(shared, tok) == [
            s.id for s in shared.samples
        ]  # named, not hidden
        return
    assert audit.token_parity(shared, tok) == []
    export = export_tokens(first, tok, decision_format="tool")
    assert all(b > a for a, b in export.spans.values())


@pytest.mark.live
@pytest.mark.skip(reason="live-API tier: run by hand with a cost cap (TEST_PLAN §2)")
def test_live_api_message_parity():
    """PAR-012 One real provider, 4 samples, --cost-limit: parity holds and the card records the returned model id."""
