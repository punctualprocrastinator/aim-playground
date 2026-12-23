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


@pytest.mark.live
@pytest.mark.skip(reason="live-API tier: run by hand with a cost cap (TEST_PLAN §2)")
def test_live_api_message_parity():
    """PAR-012 One real provider, 4 samples, --cost-limit: parity holds and the card records the returned model id."""
