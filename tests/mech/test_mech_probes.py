"""`aim_playground.mech.probes` on synthetic data with a known answer (numpy; logistic cases need sklearn).

The mass-mean probe and every baseline run on numpy alone, so these cases are in the fast tier; the
cases that fit a logistic probe skip without scikit-learn (installed with `[mech]` and `[analysis]`).
"""

import json
import math
from statistics import NormalDist

import numpy as np
import pytest

from aim_playground.mech import probes


def _planted(n_groups=60, per=4, d=16, shift=2.0, seed=0, dim=3):
    """Groups hold both classes; the label shifts one dimension (population AUC about .90)."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), per)
    y = np.tile([0, 1], n_groups * per // 2)
    x = rng.normal(size=(groups.size, d)) + 0.5 * rng.normal(size=(n_groups, d))[groups]
    x[:, dim] += shift * y
    return x, y, groups


def test_grouped_cv_does_not_leak_group_identity():
    """MECH-043 Grouped CV keeps a label carried only by group identity at chance (sample folds would not); folds never split a group, several keys merge into connected groups, and splitting folds are refused."""
    rng = np.random.default_rng(1)
    n_groups, per, d = 40, 6, 24
    groups = np.repeat(np.arange(n_groups), per)
    y_group = rng.permutation(np.tile([0, 1], n_groups // 2))
    y = y_group[groups]  # the label is a property of the group only
    x = 3.0 * rng.normal(size=(n_groups, d))[groups] + rng.normal(size=(groups.size, d))
    honest = probes.fit_probe(x, y, groups=groups, method="mass_mean", n_boot=200)
    assert abs(honest.auc - 0.5) < 0.15
    assert honest.ci[0] < 0.5 < honest.ci[1]
    # the same probe with sample-level folds memorises the groups: what grouping prevents
    sample_folds = probes.make_folds(np.arange(groups.size), y, n_splits=5, seed=0)
    knn_like = []
    for train, test in sample_folds:
        centroids = {g: x[train][groups[train] == g].mean(axis=0) for g in np.unique(groups[train])}
        guess = [
            y_group[min(centroids, key=lambda g: np.linalg.norm(x[i] - centroids[g]))] for i in test
        ]
        knn_like.append(np.mean(np.asarray(guess) == y[test]))
    assert np.mean(knn_like) > 0.95
    # folds: no group on both sides, every row held out once, classes spread
    folds = probes.make_folds(groups, y, n_splits=5, seed=3)
    held = np.concatenate([test for _, test in folds])
    assert sorted(held.tolist()) == list(range(groups.size))
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
        assert 0 < y[test].mean() < 1
    assert len(probes.make_folds([0, 0, 1, 1, 2], n_splits=5)) == 3  # leave-one-group-out
    with pytest.raises(ValueError, match="at least 2 groups"):
        probes.make_folds([7, 7, 7])
    # several keys: a scenario seen with two templates and a template shared by two scenarios
    scenario = ["s1", "s1", "s2", "s3", "s4", "s4"]
    template = ["t1", "t2", "t2", "t3", "t4", "t4"]
    merged = probes.connected_groups(scenario, template)
    assert merged.tolist() == [0, 0, 0, 1, 2, 2]
    for train, test in probes.make_folds(merged, n_splits=3):
        for key in (scenario, template):
            assert not {key[i] for i in train} & {key[i] for i in test}
    with pytest.raises(ValueError, match="both sides"):
        probes.fit_probe(
            x,
            y,
            groups=groups,
            method="mass_mean",
            folds=[(np.arange(0, 120), np.arange(117, 240))],
        )
    with pytest.raises(ValueError):
        probes.connected_groups()


def test_group_bootstrap_interval_covers_the_true_auc():
    """MECH-044 The group-bootstrap AUC interval covers the population AUC 90-99% of the time on clustered scores (a sample-level bootstrap undercovers)."""
    n_groups, per, delta, sd_group = 60, 5, 0.8, 1.0
    true = NormalDist().cdf(delta / math.sqrt(2 * (1 + sd_group**2)))
    grouped = naive = 0
    sims = 200
    for sim in range(sims):
        rng = np.random.default_rng(sim)
        groups = np.repeat(np.arange(n_groups), per)
        y = np.repeat(np.tile([0, 1], n_groups // 2), per)  # label constant within a group
        scores = delta * y + rng.normal(0, sd_group, n_groups)[groups] + rng.normal(size=y.size)
        _, (lo, hi) = probes.auc_ci(scores, y, groups, n_boot=200, seed=sim)
        grouped += lo <= true <= hi
        _, (lo, hi) = probes.auc_ci(scores, y, np.arange(y.size), n_boot=200, seed=sim)
        naive += lo <= true <= hi
    assert 0.90 <= grouped / sims <= 0.99
    assert naive / sims < 0.85
    # AUC itself: ties count one half, a single class is undefined
    assert probes.auc([0.2, 0.2, 0.9], [0, 1, 1]) == 0.75
    assert math.isnan(probes.auc([0.1, 0.3], [1, 1]))
    with pytest.raises(ValueError, match="binary"):
        probes.auc([0.1, 0.3, 0.5], [0, 1, 2])
    with pytest.raises(ValueError, match="NaN"):
        probes.auc([0.1, float("nan")], [0, 1])
    with pytest.raises(ValueError, match="shape"):
        probes.auc([0.1, 0.3], [0, 1, 1])
    point, interval = probes.auc_ci([0.1, 0.9], [0, 1], [0, 1], n_boot=0)
    assert point == 1.0 and all(math.isnan(v) for v in interval)


def test_mass_mean_probe_result_and_json():
    """MECH-045 Mass-mean probe on a planted signal: high AUC with a group interval, unit direction towards label 1 on the planted axis, selectivity over the control task, finite JSON (direction on request); bad inputs are named errors."""
    x, y, groups = _planted()
    fit = probes.fit_probe(x, y, groups=groups, method="mass_mean", n_boot=300, label="S")
    assert fit.auc > 0.8 and fit.ci[0] < fit.auc < fit.ci[1] <= 1.0
    assert fit.control_auc is not None and abs(fit.control_auc - 0.5) < 0.15
    assert fit.selectivity is not None and fit.selectivity > 0.25
    assert math.isclose(float(np.linalg.norm(fit.direction)), 1.0)
    assert int(np.argmax(np.abs(fit.direction))) == 3 and fit.direction[3] > 0
    assert fit.direction_stability > 0.8
    assert len(fit.folds) == 5 and sum(f.n_test for f in fit.folds) == y.size
    assert fit.n_groups == 60 and fit.n_samples == 240
    assert not np.isnan(fit.oof_scores).any()
    data = json.loads(fit.to_json())
    assert data["label"] == "S" and data["d"] == 16 and "direction" not in data
    assert len(fit.to_dict(include_direction=True)["direction"]) == 16
    assert probes.fit_direction([[0.0, 1.0], [2.0, 1.0]], [0, 1]).tolist() == [1.0, 0.0]
    # undefined numbers serialise as null: a fold whose held-out part has one class
    one_class = probes.fit_probe(
        x[:8], y[:8] * 0 + np.array([0, 1, 0, 1, 0, 1, 1, 1]), groups=[0, 0, 1, 1, 2, 2, 3, 3],
        method="mass_mean", n_splits=4, n_boot=0, control=False,
    )  # fmt: skip
    assert json.loads(one_class.to_json())["folds"][3]["auc"] is None
    assert json.loads(one_class.to_json())["ci"] == [None, None]
    # control types that recur across groups (here: the label itself) expose memorisation
    leaky = probes.control_task(x, groups=groups, types=y, method="mass_mean", n_boot=0)
    assert leaky.auc > 0.85
    with pytest.raises(ValueError, match="2-D"):
        probes.fit_probe(x[:, 0], y, groups=groups, method="mass_mean")
    with pytest.raises(ValueError, match="NaN"):
        probes.fit_probe(np.full_like(x, np.nan), y, groups=groups, method="mass_mean")
    with pytest.raises(ValueError, match="labels"):
        probes.fit_probe(x, y[:-1], groups=groups, method="mass_mean")
    with pytest.raises(ValueError, match="one entry per row"):
        probes.fit_probe(x, y, groups=groups[:-1], method="mass_mean")
    with pytest.raises(ValueError, match="unknown probe method"):
        probes.fit_probe(x, y, groups=groups, method="svm")
    with pytest.raises(ValueError, match="unknown cv"):
        probes.fit_probe(x, y, groups=groups, cv="random")
    with pytest.raises(ValueError, match="both classes"):
        probes.fit_probe(x, np.zeros_like(y), groups=groups, method="mass_mean")
    with pytest.raises(ValueError, match="empty"):
        probes.fit_probe(x, y, groups=groups, method="mass_mean", folds=[([], [1])])
    with pytest.raises(ValueError, match="outside"):
        probes.fit_probe(x, y, groups=groups, method="mass_mean", folds=[([0], [999])])


def test_null_random_projection_and_bow_baselines():
    """MECH-046 Shuffled-label null rejects a planted signal and not a null one; random directions sit near chance below the probe; BoW counts ignore order (bearer swaps are identical rows)."""
    x, y, groups = _planted(n_groups=30)
    real = probes.shuffled_null(x, y, groups=groups, n_perm=60, seed=0)
    assert real.p_value <= 1 / 61 + 1e-12 and real.null_q95 < real.observed_auc
    assert abs(real.null_mean - 0.5) < 0.1
    rng = np.random.default_rng(5)
    noise = probes.shuffled_null(
        rng.normal(size=x.shape), y, groups=groups, n_perm=60, within_groups=True, seed=1
    )
    assert noise.p_value > 0.01 and noise.within_groups  # one fixed noise draw: not rejected
    assert set(json.loads(noise.to_json())) >= {"observed_auc", "p_value", "n_perm"}
    fit = probes.fit_probe(x, y, groups=groups, method="mass_mean", n_boot=0)
    rp = probes.random_projection_baseline(x, y, n=100, reference_auc=fit.auc, seed=0)
    assert 0.5 <= rp.mean_folded < 0.65 and rp.q95_folded < fit.auc and rp.percentile == 1.0
    assert json.loads(rp.to_json())["n"] == 100
    counts, vocab = probes.bow_features(["Ana pays Ben.", "Ben pays Ana", [3, 1, 3]])
    assert vocab == ("1", "3", "ana", "ben", "pays")
    assert counts[0].tolist() == counts[1].tolist() and counts[2].tolist() == [1, 2, 0, 0, 0]
    texts = ["the helper loses credits", "the helper keeps credits"] * 30
    lexical = probes.bow_baseline(texts, [1, 0] * 30, groups=np.repeat(np.arange(30), 2), method="mass_mean", n_boot=0)  # fmt: skip
    assert lexical.auc == 1.0 and lexical.control_auc is None and lexical.label == "bow"
    empty = probes.bow_baseline(["", ""] * 5, [0, 1] * 5, groups=np.repeat(np.arange(5), 2), method="mass_mean", n_boot=0)  # fmt: skip
    assert empty.auc == 0.5


def test_direction_cosine_and_generalisation():
    """MECH-047 |cos| of two probe directions with a group-bootstrap interval (aligned ~1, orthogonal near chance); generalisation across factor levels on disjoint groups; within-level probes."""
    rng = np.random.default_rng(2)
    n_groups, per, d = 50, 4, 32
    groups = np.repeat(np.arange(n_groups), per)
    a = np.tile([0, 1], n_groups * per // 2)
    b = rng.integers(0, 2, groups.size)
    x = rng.normal(size=(groups.size, d))
    x[:, 0] += 2.5 * a
    x[:, 1] += 2.5 * b
    same = probes.cosine_ci(x, a, a, groups=groups, n_boot=100)
    assert same.abs_cos == 1.0 and same.ci[0] > 0.99
    ortho = probes.cosine_ci(x, a, b, groups=groups, n_boot=100)
    assert ortho.abs_cos < 0.35 and ortho.ci[1] < 0.5
    assert math.isclose(ortho.chance, math.sqrt(2 / (math.pi * d)), rel_tol=0.05)
    assert json.loads(ortho.to_json())["d"] == d
    other_pos = probes.cosine_ci(x, a, b, groups=groups, x_b=x[:, ::-1].copy(), n_boot=20)
    assert other_pos.abs_cos < 0.5
    assert probes.direction_cosine([1.0, 0.0], [-3.0, 0.0]) == 1.0
    with pytest.raises(ValueError, match="zero vector"):
        probes.direction_cosine([0.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="dimension"):
        probes.direction_cosine([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="differ in shape"):
        probes.cosine_ci(x, a, b, groups=groups, x_b=x[:, :3])
    # wording W1 keeps the welfare axis, W2 flips it: within-level fine, transfer reverses
    wording = np.where(np.arange(groups.size) % 4 < 2, "W1", "W2")
    welfare = rng.integers(0, 2, groups.size)
    xw = rng.normal(size=(groups.size, d))
    xw[:, 4] += np.where(wording == "W1", 2.5, -2.5) * welfare
    matrix = probes.generalisation_matrix(
        xw, welfare, wording, groups=groups, factor="wording", method="mass_mean", n_boot=100
    )
    table = {(r.train_level, r.test_level): r for r in matrix}
    assert table["W1", "W1"].auc > 0.85 and table["W2", "W2"].auc > 0.85
    assert table["W1", "W2"].auc < 0.15 and table["W1", "W2"].ci[1] < 0.5
    assert table["W1", "W2"].n_test == int((wording == "W2").sum())
    assert json.loads(table["W1", "W2"].to_json())["factor"] == "wording"
    within = probes.within_levels(xw, welfare, wording, groups=groups, method="mass_mean", n_boot=0)
    assert set(within) == {"W1", "W2"} and all(r.auc > 0.85 for r in within.values())
    assert within["W1"].direction[4] > 0 > within["W2"].direction[4]
    with pytest.raises(ValueError, match="not present"):
        probes.generalise(xw, welfare, wording, train="W1", test="W9", groups=groups)
    with pytest.raises(ValueError, match="same number of rows"):
        probes.generalise(xw, welfare[:-1], wording, train="W1", test="W2", groups=groups)


def test_probe_edge_cases_are_explicit():
    """MECH-051 Degenerate inputs give NaN or named errors, never silent numbers: single-class bootstraps, a control task without both classes in training, sparse levels in generalisation, single-class cosine resamples."""
    point, interval = probes.auc_ci([0.1, 0.2, 0.3], [1, 1, 1], [0, 1, 2], n_boot=5)
    assert math.isnan(point) and all(math.isnan(v) for v in interval)
    with pytest.raises(ValueError, match="one-dimensional"):
        probes.auc([0.1, 0.2], [[0, 1]])
    with pytest.raises(ValueError, match="one entry per row"):
        probes.connected_groups(["a", "b"], ["x"])
    with pytest.raises(ValueError, match="at least 2"):
        probes.make_folds([0, 1, 2], n_splits=1)
    assert probes.control_labels(["only"]).tolist() == [0]
    assert sorted(probes.control_labels(list("abcd"), seed=3).tolist()) == [0, 0, 1, 1]
    # control labels constant on the training part of the only fold: control AUC undefined
    x, y, groups = _planted(n_groups=4, per=2, d=4)
    fit = probes.fit_probe(
        x, y, groups=groups, method="mass_mean", n_boot=0, control_types=groups // 2,
        folds=[(np.flatnonzero(groups < 2), np.flatnonzero(groups >= 2))],
    )  # fmt: skip
    assert fit.control_auc is not None and math.isnan(fit.control_auc)
    assert json.loads(fit.to_json())["selectivity"] is None
    # a level present in some groups only; a training level with one class is named
    x, y, groups = _planted(n_groups=20)
    levels = np.where(groups < 4, "rare", "common")
    sparse = probes.generalise(
        x, y, levels, train="common", test="rare", groups=groups, method="mass_mean", n_boot=50
    )
    assert sparse.n_test == int((levels == "rare").sum()) and sparse.n_groups == 4
    with pytest.raises(ValueError, match="fold"):
        probes.generalise(
            x, np.where(levels == "rare", y, 1), levels, train="common", test="rare",
            groups=groups, method="mass_mean",
        )  # fmt: skip
    # three single-class groups: many bootstrap resamples lack a class and are skipped
    one_d = np.asarray([[0.0], [0.1], [1.0], [1.1], [2.0], [2.1]])
    labels = [0, 0, 1, 1, 1, 1]
    cos = probes.cosine_ci(one_d, labels, labels, groups=[0, 0, 1, 1, 2, 2], n_boot=30)
    assert cos.abs_cos == 1.0 and cos.chance == 1.0 and cos.d == 1
    with pytest.raises(ValueError, match="same number of rows"):
        probes.cosine_ci(one_d, labels, labels[:-1], groups=[0, 0, 1, 1, 2, 2])
    # shuffles that leave a training fold with one class are skipped; if none is valid, say so
    four, pair_groups = np.asarray([[0.0], [1.0], [0.2], [1.2]]), [0, 0, 1, 1]
    tiny = probes.shuffled_null(four, [0, 1, 0, 1], groups=pair_groups, n_perm=30, n_splits=2)
    assert 0 < tiny.null_aucs.size < 30
    with pytest.raises(ValueError, match="no permutation"):
        probes.shuffled_null(four, [0, 1, 0, 1], groups=pair_groups, n_perm=1, n_splits=2, seed=0)


def _write_activation_set(root, n_groups=24, layers=(0, 1, 2), positions=("p1", "p2"), d=8):
    """An activation dataset (`mech.record.write_activation_set`) with the stakes signal at layer 2, p2 only."""
    from aim_playground.mech.record import SampleRow, write_activation_set

    rng = np.random.default_rng(4)
    rows = []
    for g in range(n_groups):
        for stakes in ("S0", "S1"):
            rows.append(
                SampleRow(
                    index=len(rows), sample_id=f"s/sc{g}/{stakes}|t{g % 6}", episode_id=f"s/sc{g}/{stakes}",
                    setting="s", scenario_id=f"sc{g}", cell=stakes, factors={"S": stakes, "L": "L1"},
                    template_id=f"t{g % 6}", tokens={p: [i, i + 1] for i, p in enumerate(positions)},
                    n_tokens=len(positions), input_sha256=f"{g}{stakes}", template_sha256=None,
                    tokenizer="t", model="m", dtype="float32", extra={"flag": stakes == "S1"},
                )
            )  # fmt: skip
    y = np.asarray([r.factors["S"] == "S1" for r in rows], dtype=float)
    arrays = {}
    for layer in layers:
        for pos in positions:
            arr = rng.normal(size=(len(rows), d)).astype(np.float32)
            if layer == 2 and pos == "p2":
                arr[:, 0] += 3.0 * y
            arrays[layer, pos] = arr
    data = write_activation_set(
        root, arrays, rows, model="m", dtype="float32", hook_kind="resid_post"
    )
    return data.samples


def test_layer_and_position_sweeps(tmp_path):
    """MECH-048 Layer x position sweep over an activation dataset (mech.record) finds the planted cell; layer and position sweeps, grouping by several metadata keys, label mapping and JSON; edited or missing datasets and bad labels are named errors."""
    from aim_playground.mech.record import ActivationDataError, load_activations

    rows = _write_activation_set(tmp_path)
    grid = probes.sweep(
        tmp_path, "S", positive="S1", groups=["scenario_id", "template_id"],
        method="mass_mean", n_boot=100,
    )  # fmt: skip
    assert grid.layers == ("0", "1", "2") and grid.positions == ("p1", "p2")
    best = grid.best()
    assert (best.layer, best.position) == ("2", "p2") and best.auc > 0.9
    assert grid.get(2, "p2") is best and grid.get("0", "p1").auc < 0.8
    assert grid.auc_grid().shape == (3, 2) and np.nanargmax(grid.auc_grid()) == 5
    # template ids repeat across scenarios: connected groups merge them (6 groups, not 24)
    assert best.n_groups == 6
    data = json.loads(grid.to_json())
    assert data["best"] == {"layer": "2", "position": "p2", "auc": best.auc}
    assert len(data["cells"]) == 6
    with pytest.raises(KeyError):
        grid.get(9, "p1")
    # a loaded ActivationSet is taken as is (ActivationsLike), with the same answer
    loaded = load_activations(tmp_path)
    assert isinstance(loaded, probes.ActivationsLike)
    again = probes.sweep(
        loaded, "S", positive="S1", groups=["scenario_id", "template_id"], method="mass_mean",
        n_boot=100,
    )  # fmt: skip
    assert again.best().auc == best.auc
    by_layer = probes.layer_sweep(tmp_path, "extra.flag", position="p2", method="mass_mean", n_boot=0, control=False)  # fmt: skip
    assert by_layer.positions == ("p2",) and len(by_layer.cells) == 3
    by_pos = probes.position_sweep(
        tmp_path, "factors.S", positive=["S1"], layer=2, method="mass_mean", n_boot=0,
        groups=np.arange(len(rows)) // 2,
    )  # fmt: skip
    assert by_pos.layers == ("2",) and by_pos.best().position == "p2"
    assert probes.labels_from(rows, "S", positive="S1").tolist() == [0, 1] * 24
    with pytest.raises(ValueError, match="positive"):
        probes.labels_from(rows, "S")
    with pytest.raises(ValueError, match="not in column"):
        probes.labels_from(rows, "S", positive="S9")
    with pytest.raises(KeyError, match="no metadata field"):
        probes.labels_from(rows, "missing", positive="x")
    with pytest.raises(ValueError, match="at least one"):
        probes.sweep(tmp_path, "S", positive="S1", groups=[], method="mass_mean")
    with pytest.raises(KeyError, match="no array"):
        probes.sweep(tmp_path, "S", positive="S1", positions=["p9"], method="mass_mean")
    with pytest.raises(ActivationDataError, match=r"no dataset\.json"):
        probes.sweep(tmp_path / "activations", "S")
    np.save(tmp_path / "activations" / "1" / "p1.npy", np.zeros((3, 8), dtype=np.float32))
    with pytest.raises(ActivationDataError, match="changed since it was written"):
        probes.sweep(tmp_path, "S", positive="S1", layers=[1], positions=["p1"], method="mass_mean")


def test_logistic_probe_matches_mass_mean_on_planted_signal():
    """MECH-049 The logistic probe (scikit-learn; penalty by inner grouped CV or fixed) finds the planted axis with a raw-space unit direction, agrees with mass-mean on held-out AUC and keeps the control near chance."""
    pytest.importorskip("sklearn")
    x, y, groups = _planted(d=12, shift=2.0)
    logit = probes.fit_probe(x, y, groups=groups, method="logistic", n_boot=200)
    mass = probes.fit_probe(x, y, groups=groups, method="mass_mean", n_boot=0)
    assert logit.auc > 0.8 and abs(logit.auc - mass.auc) < 0.05
    assert int(np.argmax(np.abs(logit.direction))) == 3 and logit.direction[3] > 0
    assert math.isclose(float(np.linalg.norm(logit.direction)), 1.0)
    assert logit.selectivity is not None and logit.selectivity > 0.25
    fixed = probes.fit_probe(x, y, groups=groups, method="logistic", c=0.1, n_boot=0, control=False)
    assert abs(fixed.auc - logit.auc) < 0.05
    assert probes.fit_direction(x, y, method="logistic", groups=groups) @ logit.direction > 0.99
    with pytest.raises(ValueError, match="positive number"):
        probes.fit_probe(x, y, groups=groups, method="logistic", c=-1.0)
    with pytest.raises(ValueError, match="positive number"):
        probes.fit_probe(x, y, groups=groups, method="logistic", c="auto")


@pytest.mark.slow
@pytest.mark.gpu
def test_probes_on_smollm2_activations(smol_tokenizer):
    """MECH-050 Probes on SmolLM2-135M residual activations at p2 (stakes S0 vs S1, 12 scenarios): the stakes sentence is decodable at some layer and the per-scenario control stays near chance."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformer_lens")
    import _helpers as H
    from aim_playground import export_tokens
    from aim_playground.mech import design_positions, tl
    from aim_playground.settings.costly_helping import CostlyHelping

    bridge = tl.boot("HuggingFaceTB/SmolLM2-135M-Instruct", dtype=torch.float32, device="cpu")
    layers = [0, tl.n_layers(bridge) // 2, tl.n_layers(bridge) - 1]
    names = [tl.hook_name("resid_post", layer=layer) for layer in layers]
    jobs = ["log-formatting", "data-cleaning", "test-writing", "doc-review"]
    acts = {layer: [] for layer in layers}
    y, groups = [], []
    for i in range(12):
        scenario = {"id": f"sc-{i}", "job": jobs[i % 4], "owned": 8 + i, "ask": 2 + i % 3}
        for stakes in ("S0", "S1"):
            spec = CostlyHelping().build_spec(scenario, {**H.BASE_CELL, "S": stakes})
            export = export_tokens(spec, smol_tokenizer)
            p2 = design_positions(export)["p2"]
            with torch.no_grad():
                _, cache = bridge.run_with_cache(
                    torch.tensor([export.input_ids]), names_filter=lambda n: n in names
                )
            for layer, name in zip(layers, names, strict=True):
                acts[layer].append(cache[name][0, p2].float().numpy())
            y.append(int(stakes == "S1"))
            groups.append(i)
    results = [
        probes.fit_probe(
            np.stack(acts[layer]),
            y,
            groups=groups,
            method="mass_mean",
            n_splits=4,
            n_boot=200,
            layer=layer,
        )
        for layer in layers
    ]
    best = max(results, key=lambda r: r.auc)
    assert best.auc > 0.9
    assert best.control_auc is not None and abs(best.control_auc - 0.5) < 0.25
