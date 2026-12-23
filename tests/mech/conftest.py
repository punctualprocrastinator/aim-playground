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
