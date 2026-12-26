"""`aim run` with a local model (`hf/`, `vllm/`): the weights are loaded once, by the run itself.

Before, one `aim run --model hf/...` loaded the weights three times in one process: Inspect's
model-info lookup (planning the cost estimate), the pre-flight load check, and the run. On a 24 GB
GPU a 7B model then did not fit.
"""

from __future__ import annotations

import pytest

import aim_playground.cli as cli


def test_local_models_are_never_built_for_a_price_or_a_load_check(monkeypatch):
    """CLI-092 For hf/ and vllm/ models `aim run` neither asks Inspect's model database for a price (which builds the model) nor builds the model to check it loads: a price comes from the price file only, vllm/ is not checked before the run, and hf/ is checked from its config alone; API models still get both."""
    import inspect_ai.model as model_module

    built: list[str] = []

    def no_build(name, *args, **kwargs):
        built.append(name)
        raise AssertionError(f"built {name}")

    monkeypatch.setattr(model_module, "get_model_info", no_build)
    monkeypatch.setattr(model_module, "get_model", no_build)
    for name in ("hf/org/tiny", "vllm/org/tiny"):
        assert cli._price_of(name, None) is None
        assert cli._price_of(name, {name: "zero"}) == "zero"
    assert cli._load_problem("vllm/org/tiny", {"device": "cuda:0"}) is None
    try:
        import transformers  # noqa: F401
    except ImportError:  # the core environment: the run names the missing package itself
        assert cli._load_problem("hf/org/tiny", {"device": "cpu"}) is None
    else:
        problem = cli._load_problem("hf/no-such-org/no-such-model-xyz", {"device": "cpu"})
        assert problem is not None and problem.startswith("cannot load hf/no-such-org")
    assert built == []
    # an API model is still priced from Inspect's database and trial-built
    assert cli._load_problem("openai/gpt-4o-mini", {}) is not None
    assert built == ["openai/gpt-4o-mini"]
    with pytest.raises(AssertionError):
        model_module.get_model_info("openai/gpt-4o-mini")
