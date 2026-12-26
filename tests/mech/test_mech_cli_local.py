"""`aim run` with a local hf/ model loads its weights once (mech environment: torch, transformers).

The CLI side without a model is CLI-092 in tests/cli/test_cli_local_models.py.
"""

from __future__ import annotations

import pytest


@pytest.mark.gpu
def test_aim_run_with_an_hf_model_loads_the_weights_once(tmp_path):
    """CLI-093 `aim run group_reserve --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu --no-audit --yes --limit 1 --epochs 1` loads the weights exactly once (counted on transformers' from_pretrained), where it loaded them three times."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    from click.testing import CliRunner

    from aim_playground.cli import main

    loads: list[str] = []
    real = transformers.AutoModelForCausalLM.from_pretrained.__func__

    def counted(cls, *args, **kwargs):
        loads.append(str(args[0]) if args else "?")
        return real(cls, *args, **kwargs)

    mp = pytest.MonkeyPatch()
    mp.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(counted))
    try:
        result = CliRunner().invoke(
            main,
            ["run", "group_reserve", "-T", "n_agents=3", "--model",
             "hf/HuggingFaceTB/SmolLM2-135M-Instruct", "-M", "device=cpu", "--no-audit", "--yes",
             "--limit", "1", "--epochs", "1", "--out", str(tmp_path / "run")],
        )  # fmt: skip
    finally:
        mp.undo()
    if "cannot load" in result.output:  # offline without a cache
        pytest.skip(result.output.strip().splitlines()[-1])
    assert result.exit_code in (0, 1), result.output
    assert loads == ["HuggingFaceTB/SmolLM2-135M-Instruct"], loads
