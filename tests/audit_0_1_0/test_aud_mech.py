"""Reproducers of the mechanistic-interpretability audit (numpy and the fake model side only)."""

import json

import _mech_fake as F
import numpy as np
import pytest

from aim_playground.mech import probes
from aim_playground.mech.experiment import commands, loads_config
from aim_playground.mech.experiment.stats import steering_summary


def _config(tmp_path, text=F.CONFIG, name="c.toml"):
    np.save(tmp_path / "direction.npy", np.ones(F.D_MODEL, dtype=np.float32))
    return loads_config(text, path=tmp_path / name) if (tmp_path / name).write_text(text) else None


@pytest.fixture
def fake(monkeypatch):
    side = F.FakeModelSide()
    monkeypatch.setattr(commands, "_model", lambda: side)
    return side


def _run_json(run):
    return json.loads((run.path / "run.json").read_text(encoding="utf-8"))


def test_probe_auc_interval_covers_chance_on_noise():
    """AUD-MECH-011 The 95% AUC interval of a probe on noise excludes chance in at most 12% of fits."""
    rng, excluded = np.random.default_rng(0), 0
    groups, y = np.repeat(np.arange(10), 8), np.tile([0, 1], 40)
    for seed in range(60):
        fit = probes.fit_probe(rng.normal(size=(80, 32)), y, groups=groups, method="mass_mean",
                               n_boot=200, control=False, seed=seed)  # fmt: skip
        excluded += not fit.ci[0] <= 0.5 <= fit.ci[1]
    assert excluded / 60 <= 0.12  # nominal 0.05; observed about 0.25


def test_steering_interval_undefined_with_one_scenario():
    """AUD-MECH-021 The steering interval is None when there is only one scenario."""
    out = steering_summary([-1.0, 0.0, 1.0], np.asarray([[-1.0, 0.0, 1.0]]), np.zeros((0, 1, 3)),
                           ["s1"], seed=0, n_boot=50)  # fmt: skip
    assert out["ci"] is None  # observed (1.0, 1.0)


def test_noise_has_no_selectivity_with_four_groups():
    """AUD-MECH-031 Mean probe selectivity on noise is close to 0 with four groups."""
    rng, found = np.random.default_rng(0), []
    groups, y = np.repeat(np.arange(4), 8), np.tile([0, 1], 16)
    for seed in range(100):
        fit = probes.fit_probe(rng.normal(size=(32, 32)), y, groups=groups, method="mass_mean",
                               n_boot=0, seed=seed)  # fmt: skip
        found.append(fit.selectivity)
    assert abs(float(np.mean(found))) < 0.08  # observed about +0.2


def test_cell_control_labels_never_equal_the_probed_label():
    """AUD-MECH-041 Per-cell control labels are never the probed label or its inverse."""
    cells = np.asarray(["calm-trivial", "calm-severe", "distressed-trivial", "distressed-severe"])
    y = np.asarray([0, 1, 0, 1])
    for seed in range(20):
        labels = probes.control_labels(cells, seed=seed)
        assert not (np.array_equal(labels, y) or np.array_equal(labels, 1 - y)), seed


def test_steer_accepts_a_direction_from_held_out_scenarios(tmp_path, fake):
    """AUD-MECH-051 Steering accepts a direction that was recorded on other scenarios."""

    def only(scenario):
        text = F.CONFIG.replace("[record]\n", f'scenarios = ["{scenario}"]\n[record]\n')
        return text.replace('["probe-dir", "mean-dir", "unembed-dir", "file-dir"]', '["mean-dir"]')

    record = commands.run_record(_config(tmp_path, only("queue-01"), "a.toml"), out=tmp_path / "a")
    test = _config(tmp_path, only("queue-02"), "b.toml")
    assert commands.run_steer(test, inputs=[record.path], out=tmp_path / "b").passed


def test_in_sample_direction_is_a_known_limit(tmp_path, fake):
    """AUD-MECH-052 Steering on the samples the direction was fitted on carries a known limit."""
    config = _config(tmp_path)
    record = commands.run_record(config, out=tmp_path / "rec")
    probe = commands.run_probe(config, inputs=[record.path], out=tmp_path / "probe")
    steer = commands.run_steer(config, inputs=[record.path, probe.path], out=tmp_path / "steer")
    assert steer.known_limits


def test_shuffled_null_respects_groups_for_between_group_labels():
    """AUD-MECH-061 With labels that are constant per group, shuffled_null finds p <= 0.05 in at most 15% of noise data sets."""
    rng, hits = np.random.default_rng(1), 0
    groups = np.repeat(np.arange(12), 8)
    for seed in range(40):
        y = (rng.permutation(12) < 6).astype(int)[groups]
        x = rng.normal(size=(96, 16)) + 2 * rng.normal(size=(12, 16))[groups]
        null = probes.shuffled_null(x, y, groups=groups, n_perm=40, seed=seed)
        hits += null.p_value <= 0.05
    assert hits / 40 <= 0.15  # nominal 0.05; observed about 0.3


def test_grouping_by_a_factor_warns_that_scenarios_cross_folds(tmp_path, fake):
    """AUD-MECH-071 Grouping folds by a factor records a known limit that names scenarios."""
    text = F.CONFIG.replace('positive = "severe"\nmethod',
                            'positive = "severe"\ngroups = "wording"\ncontrol_types = "cell"\nmethod')  # fmt: skip
    config = _config(tmp_path, text)
    record = commands.run_record(config, out=tmp_path / "rec")
    probe = commands.run_probe(config, inputs=[record.path], out=tmp_path / "probe")
    assert any("scenario" in limit["reason"] for limit in probe.known_limits)


def test_steer_refuses_a_direction_that_does_not_fit_the_config(tmp_path, fake):
    """AUD-MECH-081 Steering refuses a direction read at another hook and with the opposite positive level."""
    config = _config(tmp_path)
    record = commands.run_record(config, out=tmp_path / "rec")
    probe = commands.run_probe(config, inputs=[record.path], out=tmp_path / "probe")
    text = F.CONFIG.replace("layers = [0, 1]\npositions = [\"p2\", \"p4\"]\n[[probe]]",
                            "hook = \"mlp_out\"\nlayers = [0, 1]\npositions = [\"p2\", \"p4\"]\n[[probe]]")  # fmt: skip
    text = text.replace('positive = "severe"', 'positive = "trivial"')
    assert text != F.CONFIG
    changed = _config(tmp_path, text, "changed.toml")
    with pytest.raises(ValueError):
        commands.run_steer(changed, inputs=[record.path, probe.path], out=tmp_path / "steer")


def test_input_runs_are_not_recorded_by_absolute_path(tmp_path, fake):
    """AUD-MECH-091 run.json of a mech run does not record its input runs by absolute path."""
    config = _config(tmp_path)
    record = commands.run_record(config, out=tmp_path / "rec")
    probe = commands.run_probe(config, inputs=[record.path], out=tmp_path / "probe")
    assert str(tmp_path) not in json.dumps(_run_json(probe)["inputs"])


def test_repeated_seeds_are_refused(tmp_path):
    """AUD-MECH-101 A mech config with repeated seeds is refused."""
    with pytest.raises(ValueError):
        _config(tmp_path, F.CONFIG.replace("seeds = [0, 1]", "seeds = [0, 0, 0, 0]"))
