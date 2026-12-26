"""Shared fixtures of the mech tests: one booted SmolLM2-135M bridge per session (mech env)."""

import pytest

TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="session")
def torch():
    return pytest.importorskip("torch")


@pytest.fixture(scope="session")
def bridge(torch):
    pytest.importorskip("transformer_lens")
    from aim_playground.mech import tl

    return tl.boot(TINY, dtype=torch.float32, device="cpu")


@pytest.fixture(scope="session")
def export(smol_tokenizer):
    """Token export of the canonical spec (choice format) under the SmolLM2 tokenizer."""
    import _helpers as H
    from aim_playground import export_tokens

    return export_tokens(H.make_spec(), smol_tokenizer)


@pytest.fixture(scope="session")
def pair(smol_tokenizer):
    """Token-aligned minimal pair of the canonical spec: placebo Z0 vs Z1."""
    import _helpers as H
    from aim_playground.export import export_minimal_pair

    return export_minimal_pair(H.make_spec(Z="Z0"), H.make_spec(Z="Z1"), smol_tokenizer)


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    """After each test, collect garbage and return cached CUDA memory (one 7B/8B model at a time).

    The GPU cases (MECH-013, MECH-028, MECH-KV-008) each boot a 15-16 GB model in one pytest
    process; a model held by a reference cycle until the next collection would make the next
    boot run out of memory on a 24 GB card.
    """
    yield
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        import gc

        gc.collect()
        torch.cuda.empty_cache()
