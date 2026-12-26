"""The steering slope's interval and its verdict against random directions (FABLE-MECH-02).

A percentile bootstrap over two scenarios covered the true slope about half the time, and
``exceeds`` compared the slope with the largest of two random slopes, so a randomly initialised
model got a confident "exceeds = yes" on the shipped two-scenario design. Now the interval is a
t-interval over per-scenario slopes (none below two scenarios), ``exceeds`` needs at least 19
random directions, p <= 0.05 and an interval that excludes 0, and the command records known
limits below 10 scenarios and below 19 random directions.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from _mech_fake import CONFIG, FakeModelSide

import _helpers as H
from aim_playground.mech.experiment import (
    commands,
    load_config,
    loads_config,
    run_probe,
    run_record,
    run_report,
    run_steer,
    stats,
)

ALPHAS = [-1.0, 0.0, 1.0]


def _design(slopes, per_scenario: int = 2, noise: float = 0.0, seed: int = 0):
    """Exports whose dose-response has the given slope per scenario."""
    rng = np.random.default_rng(seed)
    rows, clusters = [], []
    for c, s in enumerate(slopes):
        for _ in range(per_scenario):
            rows.append(s * np.asarray(ALPHAS) + rng.normal(0, noise, len(ALPHAS)))
            clusters.append(f"s{c}")
    return np.asarray(rows), clusters


def _random(n, n_exports, scale=0.01, seed=1):
    if n == 0:
        return np.zeros((0, n_exports, len(ALPHAS)))
    rng = np.random.default_rng(seed)
    slopes = rng.normal(0, scale, n)
    return np.stack([np.tile(s * np.asarray(ALPHAS), (n_exports, 1)) for s in slopes])


def test_slope_interval_is_a_t_interval_over_scenarios_with_a_strict_verdict():
    """MEXP-043 The steering slope's interval is a 95% t-interval over per-scenario slopes (hand-computed values; none for one scenario); it covers the true slope about 95% of the time with 2, 3, 5 and 10 scenarios, where the former bootstrap covered about half at 2; exceeds_random has no verdict below 19 random directions or without an interval, and is True only with p <= 0.05 and an interval that excludes 0."""
    assert stats.t975(1) == 12.706 and stats.t975(9) == 2.262
    assert stats.t_interval([1.0, 3.0]) == (-10.706, 14.706)  # 2 +- 12.706 * sqrt(2) / sqrt(2)
    assert stats.t_interval([2.0]) is None
    one, clusters = _design([0.5], per_scenario=3)
    out = stats.steering_summary(ALPHAS, one, _random(20, 3), clusters, seed=0)
    assert out["ci"] is None and out["exceeds_random"] is None and out["n_scenarios"] == 1
    two, clusters = _design([1.0, 3.0])
    out = stats.steering_summary(ALPHAS, two, _random(20, 4), clusters, seed=0)
    assert out["slope"] == pytest.approx(2.0) and out["ci"] == pytest.approx((-10.706, 14.706))
    assert out["scenario_slopes"] == pytest.approx([1.0, 3.0])
    assert out["p_random"] == pytest.approx(1 / 21) and out["exceeds_random"] is False  # CI has 0
    few = stats.steering_summary(ALPHAS, two, _random(4, 4), clusters, seed=0)
    assert few["exceeds_random"] is None  # 4 random directions: the smallest p is 1/5
    tight, clusters = _design([1.9, 2.0, 2.1, 2.0])
    out = stats.steering_summary(ALPHAS, tight, _random(19, 8), clusters, seed=0)
    assert out["ci"][0] > 0 and out["p_random"] == pytest.approx(1 / 20)
    assert out["exceeds_random"] is True
    rng = np.random.default_rng(7)
    for k in (2, 3, 5, 10):
        hits = 0
        for _ in range(400):
            design, clusters = _design(
                0.5 + rng.normal(0, 1, k), noise=0.01, seed=int(rng.integers(1e9))
            )
            ci = stats.steering_summary(
                ALPHAS, design, _random(0, len(clusters)), clusters, seed=0
            )["ci"]
            hits += ci[0] <= 0.5 <= ci[1]
        assert 0.91 <= hits / 400 <= 0.99, (k, hits / 400)


@pytest.fixture
def fake(monkeypatch):
    side = FakeModelSide()
    monkeypatch.setattr(commands, "_model", lambda: side)
    return side


def test_steer_records_scenarios_and_limits(fake, tmp_path):
    """MEXP-044 With the model side stubbed: a steer run records each row's scenario count and the known limits steering_few_scenarios (under 10 scenarios) and steering_random_power (under 19 random directions); one scenario gives no interval and the steering_interval limit; the card table has a scenarios column; probes on under 10 groups carry probe_few_groups."""
    path = tmp_path / "exp.toml"
    path.write_text(CONFIG, encoding="utf-8")
    np.save(tmp_path / "direction.npy", np.arange(8, dtype=np.float32))
    config = loads_config(CONFIG, path=path)
    root = tmp_path / "runs"
    record = run_record(config, root=root)
    probe = run_probe(config, inputs=[record.path], root=root)
    assert "probe_few_groups" in {lim["check"] for lim in probe.known_limits}
    steer = run_steer(config, inputs=[record.path, probe.path], root=root)
    limits = {lim["check"]: lim["reason"] for lim in steer.known_limits}
    assert "2 scenarios" in limits["steering_few_scenarios"]
    assert "1/5 > 0.05" in limits["steering_random_power"]  # 2 per seed x 2 seeds
    rows = json.loads((steer.path / "raw" / "steering.json").read_text(encoding="utf-8"))["rows"]
    assert all(r["n_scenarios"] == 2 and r["exceeds_random"] is None for r in rows)
    report = run_report(config, inputs=[record.path, probe.path, steer.path], root=root)
    text = (report.path / "derived" / "mechanistic.md").read_text(encoding="utf-8")
    assert "| direction | layer | span | scenarios | slope |" in text and "| 2 | " in text
    first = config.scenario_setting().get_scenarios()[0]["id"]
    one_text = CONFIG.replace("[scenario]\n", f'[scenario]\nscenarios = ["{first}"]\n').replace(
        'directions = ["probe-dir", "mean-dir", "unembed-dir", "file-dir"]',
        'directions = ["unembed-dir", "file-dir"]',
    )  # one scenario: no probe (grouped folds need two groups), so no probe direction
    path.write_text(one_text, encoding="utf-8")
    one = load_config(path)
    r1 = run_record(one, root=root)
    s1 = run_steer(one, inputs=[r1.path], root=root)
    assert "steering_interval" in {lim["check"] for lim in s1.known_limits}
    rows = json.loads((s1.path / "raw" / "steering.json").read_text(encoding="utf-8"))["rows"]
    assert all(r["ci"] is None and r["n_scenarios"] == 1 for r in rows)


@pytest.mark.gpu
@pytest.mark.slow
def test_random_init_model_never_exceeds_random_on_the_shipped_design(tmp_path):
    """MEXP-045 A randomly initialised SmolLM2-135M architecture on the shipped CPU design (queue_plea_cpu.toml: 2 scenarios, 19 random directions) gets no exceeds = yes: every steering row is False or no verdict against 19+ random directions, and the run carries the steering_few_scenarios limit (the former bootstrap gave this model exceeds = yes, FABLE-MECH-02). Steering a random network does move its logits, consistently across scenarios, so a slope interval may exclude 0: the verdict is whether the direction beats random ones."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformer_lens")
    transformers = pytest.importorskip("transformers")
    from aim_playground.mech.experiment import _model

    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    try:
        hf_config = transformers.AutoConfig.from_pretrained(name)
        tokenizer = transformers.AutoTokenizer.from_pretrained(name)
    except Exception as error:  # offline without a cache
        pytest.skip(f"{name}: not available ({error})")
    torch.manual_seed(0)
    model_dir = tmp_path / "random-smollm2"
    transformers.AutoModelForCausalLM.from_config(hf_config).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    shipped = H.HARNESS / "examples" / "mech" / "queue_plea_cpu.toml"
    text = shipped.read_text(encoding="utf-8").replace(
        'id = "HuggingFaceTB/SmolLM2-135M-Instruct"', f'id = "{model_dir.as_posix()}"'
    )
    text = text.replace('file = "../scenarios/queue_plea.yaml"',
                        f'file = "{(shipped.parent.parent / "scenarios" / "queue_plea.yaml").as_posix()}"')  # fmt: skip
    path = tmp_path / "random.toml"
    path.write_text(text, encoding="utf-8")
    config = load_config(path)
    assert config.steer is not None and config.steer.n_random * len(config.seeds) >= 19
    _model.release()
    try:
        record = run_record(config, root=tmp_path / "runs")
        probe = run_probe(config, inputs=[record.path], root=tmp_path / "runs")
        steer = run_steer(config, inputs=[record.path, probe.path], root=tmp_path / "runs")
    finally:
        _model.release()
    rows = json.loads((steer.path / "raw" / "steering.json").read_text(encoding="utf-8"))["rows"]
    assert rows and all(r["exceeds_random"] is not True for r in rows)
    assert all(r["n_random"] >= 19 and r["n_scenarios"] == 2 for r in rows)
    assert "steering_few_scenarios" in {lim["check"] for lim in steer.known_limits}


def test_steer_records_where_directions_came_from_and_runs_keep_no_personal_paths(
    fake, tmp_path, monkeypatch
):
    """MEXP-046 A steer run records each direction's source run, stimulus digest and whether it was fitted on the steered stimuli (the in_sample_direction limit when it was; a held-out record run is accepted and not flagged; a file direction is recorded by name and hash); input runs are recorded by relative path; a failed run's error is recorded with secrets redacted, the home folder as ~ and clipped; the CLI records --from, --out and --force in the run's command."""
    from pathlib import Path

    from click.testing import CliRunner

    from aim_playground.cli import main
    from aim_playground.mech.experiment import MechRunFailed

    def write(name, text):
        (tmp_path / name).write_text(text, encoding="utf-8")
        return load_config(tmp_path / name)

    np.save(tmp_path / "direction.npy", np.arange(8, dtype=np.float32))
    config = write("exp.toml", CONFIG)
    record = run_record(config, out=tmp_path / "rec")
    probe = run_probe(config, inputs=[record.path], out=tmp_path / "probe")
    steer = run_steer(config, inputs=[record.path, probe.path], out=tmp_path / "steer")
    meta = json.loads((steer.path / "run.json").read_text(encoding="utf-8"))
    sources = meta["details"]["direction_sources"]
    assert sources["probe-dir"]["in_sample"] and sources["mean-dir"]["in_sample"]
    assert (
        sources["file-dir"]["file"] == "direction.npy" and len(sources["file-dir"]["sha256"]) == 64
    )
    assert sources["unembed-dir"] == {"source": "unembed"}
    limit = next(lim for lim in steer.known_limits if lim["check"] == "in_sample_direction")
    assert "mean-dir" in limit["reason"] and "probe-dir" in limit["reason"]
    assert {i["path"] for i in meta["inputs"]} == {"../rec", "../probe"}

    ids = [s["id"] for s in config.scenario_setting().get_scenarios()]

    def only(sid):
        text = CONFIG.replace("[scenario]\n", f'[scenario]\nscenarios = ["{sid}"]\n')
        return text.replace('["probe-dir", "mean-dir", "unembed-dir", "file-dir"]', '["mean-dir"]')

    held = run_record(write("a.toml", only(ids[0])), out=tmp_path / "held")
    other = run_steer(write("b.toml", only(ids[1])), inputs=[held.path], out=tmp_path / "other")
    detail = json.loads((other.path / "run.json").read_text(encoding="utf-8"))["details"]
    assert detail["direction_sources"]["mean-dir"]["in_sample"] is False
    assert "in_sample_direction" not in {lim["check"] for lim in other.known_limits}

    key = "sk" + "-" + "q" * 24  # built here so the repository scan finds no key-like literal
    secret = f"failed reading {Path.home()}/models/x with api_key={key} " + "x" * 5000

    def boom(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr(fake, "record", boom)
    with pytest.raises(MechRunFailed) as failed:
        run_record(config, out=tmp_path / "failed")
    error = json.loads((failed.value.run.path / "run.json").read_text(encoding="utf-8"))["error"]
    assert str(Path.home()) not in error and "~/models/x" in error
    assert key not in error and len(error) <= 2000

    monkeypatch.undo()
    monkeypatch.setattr(commands, "_model", lambda: FakeModelSide())
    result = CliRunner().invoke(main, ["mech", "probe", str(tmp_path / "exp.toml"), "--from",
                                       str(record.path), "--out", str(tmp_path / "p2")])  # fmt: skip
    assert result.exit_code == 0, result.output
    argv = json.loads((tmp_path / "p2" / "run.json").read_text(encoding="utf-8"))["provenance"][
        "command"
    ]
    assert argv[:3] == ["aim", "mech", "probe"] and "--from" in argv and "--out" in argv
