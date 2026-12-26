"""The model side of `aim mech` on a real (tiny) model: one weight load per process, device checks.

Mech environment only (torch, TransformerLens); SmolLM2-135M-Instruct on the CPU.
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner

import _helpers as H

pytestmark = pytest.mark.gpu  # tier name for "needs torch"; CPU is enough

CONFIG = H.HARNESS / "examples" / "mech" / "queue_plea_cpu.toml"


@pytest.fixture
def model_side(torch):
    pytest.importorskip("transformer_lens")
    from aim_playground.mech.experiment import _model

    _model.release()
    yield _model
    _model.release()


def test_weights_load_once_per_process(model_side, monkeypatch):
    """MEXP-032 The experiment layer boots a model once per process: a second command with the same model id, revision, dtype and device reuses the loaded weights (and its shared-weight hf path), and a different dtype first drops the model held, so two copies never coexist."""
    from aim_playground.mech.experiment import load_config

    boots: list[str] = []
    real = model_side.TransformerBridge.boot_transformers

    def counted(*args, **kwargs):
        boots.append(str(kwargs.get("dtype")))
        return real(*args, **kwargs)

    monkeypatch.setattr(model_side.TransformerBridge, "boot_transformers", counted)
    config = load_config(CONFIG)
    first = model_side.load(config)
    assert model_side.load(config) is first and len(boots) == 1
    assert first.hf(config) is first.hf(config)
    bf16 = config.model_copy(
        update={"model": config.model.model_copy(update={"dtype": "bfloat16"})}
    )
    other = model_side.load(bf16)
    assert other is not first and len(boots) == 2 and len(model_side._LOADED) == 1
    hw = model_side.hardware(other)
    assert hw["device"] == "cpu" and hw["device_name"] == "cpu" and hw["threads"] >= 1


def test_cuda_config_without_cuda_is_refused_before_any_folder(model_side, torch, tmp_path):
    """MEXP-034 A config with device = "cuda" on a machine where torch sees no CUDA device is refused (exit 2) with the reason and the CPU fallback, before the model loads or any run folder exists; cuda:N past the last device is refused the same way."""
    if torch.cuda.is_available():
        pytest.skip("this machine has a CUDA device")
    from aim_playground.cli import main

    text = CONFIG.read_text(encoding="utf-8").replace('device = "cpu"', 'device = "cuda"')
    assert 'device = "cuda"' in text
    config = tmp_path / "mech" / "gpu.toml"
    config.parent.mkdir()
    config.write_text(text.replace("../scenarios/", f"{(CONFIG.parent.parent / 'scenarios').as_posix()}/"),
                      encoding="utf-8")  # fmt: skip
    out = tmp_path / "runs" / "record"
    result = CliRunner().invoke(main, ["mech", "record", str(config), "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert "sees no CUDA device" in result.output and 'device = "cpu"' in result.output
    assert not out.exists() and not model_side._LOADED
    with pytest.raises(ValueError, match="no CUDA device"):
        model_side.check_device("cuda:3")
    model_side.check_device("cpu")
