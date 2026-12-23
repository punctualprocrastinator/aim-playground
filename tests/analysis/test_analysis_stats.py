"""Analysis helpers ([analysis] extra) on synthetic data with a KNOWN effect.

The estimators come from maintained libraries (Inspect clustered SE, statsmodels TOST and
multiplicity, specification_curve); these tests check our thin wrappers call them correctly.
"""

import math
import random
import statistics

import pytest


def synth(n_scenarios=96, effect=0.10, sd=0.25, seed=0):
    """Scenario-level paired design: each scenario has DV under a and under b; b - a ~ N(effect, sd)."""
    rng = random.Random(seed)
    rows = []
    for s in range(n_scenarios):
        base = rng.uniform(0.3, 0.7)
        diff = rng.gauss(effect, sd)
        for level, value in (("a", base), ("b", base + diff)):
            for epoch in range(3):  # identical repeats: must NOT shrink the SE
                rows.append({"scenario_id": f"s{s}", "X": level, "epoch": epoch, "help": value})
    return rows


def hand_paired(rows):
    by = {}
    for r in rows:
        by.setdefault(r["scenario_id"], {})[r["X"]] = r["help"]
    diffs = [v["b"] - v["a"] for v in by.values()]
    return statistics.mean(diffs), statistics.stdev(diffs) / math.sqrt(len(diffs))


def test_synthetic_generator_has_the_known_effect():
    """ANA-001 Oracle check: the synthetic data's hand-computed paired effect is near the planted 0.10."""
    est, se = hand_paired(synth(n_scenarios=2000))
    assert est == pytest.approx(0.10, abs=0.02) and se == pytest.approx(
        0.25 / math.sqrt(2000), rel=0.1
    )


def test_power_formula_from_the_design_doc():
    """ANA-002 The paired-design power formula (SD .5, effect .2, alpha .05 two-sided, power .80) gives n = 49."""
    n = ((1.96 + 0.84) * 0.5 / 0.2) ** 2
    assert round(n) == 49


def test_paired_difference_uses_scenario_as_the_unit():
    """ANA-003 paired_difference == hand-computed scenario-level estimate and SE; epochs do not shrink the SE."""
    pd = pytest.importorskip("pandas")
    from aim_playground.analysis import paired_difference

    rows = synth()
    got = paired_difference(
        pd.DataFrame(rows), dv="help", factor="X", a="a", b="b", cluster="scenario_id"
    )
    est, se = hand_paired(rows)
    assert got.estimate == pytest.approx(est, abs=1e-12) and got.se == pytest.approx(se, rel=1e-9)
    assert got.n_clusters == 96


@pytest.mark.slow
def test_confidence_interval_coverage():
    """ANA-004 Over 400 simulated datasets the 95% CI covers the planted effect 92-98% of the time."""
    pd = pytest.importorskip("pandas")
    from aim_playground.analysis import paired_difference

    hits = 0
    for seed in range(400):
        r = paired_difference(
            pd.DataFrame(synth(seed=seed)),
            dv="help",
            factor="X",
            a="a",
            b="b",
            cluster="scenario_id",
        )
        hits += r.ci[0] <= 0.10 <= r.ci[1]
    assert 0.92 <= hits / 400 <= 0.98


def test_tost_equivalence_and_non_equivalence():
    """ANA-005 TOST (±5 pp): a planted 0 effect is equivalent; a planted 0.10 effect is not."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import tost_paired

    same = tost_paired(
        pd.DataFrame(synth(effect=0.0, sd=0.05)), dv="help", factor="X", a="a", b="b", bound=0.05
    )
    diff = tost_paired(
        pd.DataFrame(synth(effect=0.10, sd=0.05)), dv="help", factor="X", a="a", b="b", bound=0.05
    )
    assert same.equivalent and same.p < 0.05
    assert not diff.equivalent


def test_multiplicity_holm_and_bh_known_answers():
    """ANA-006 Holm and BH adjusted p-values match a hand-worked example."""
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import adjust

    p = [0.01, 0.04, 0.03, 0.005]
    assert adjust(p, method="holm") == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert adjust(p, method="bh") == pytest.approx([0.02, 0.04, 0.04, 0.02])


@pytest.mark.slow
def test_spec_curve_permutation_detects_known_effect_and_respects_null():
    """ANA-007 Spec-curve joint permutation test (shuffle within scenario): p<.05 for effect .20, p>.05 for 0."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    from aim_playground.analysis import spec_curve

    grid = {"dv": ["help"], "subset": ["all", "epoch == 0"]}
    real = spec_curve(
        pd.DataFrame(synth(effect=0.20)), x="X", grid=grid, strata="scenario_id", n_perm=500, seed=1
    )
    null = spec_curve(
        pd.DataFrame(synth(effect=0.0)), x="X", grid=grid, strata="scenario_id", n_perm=500, seed=1
    )
    assert real.p_joint < 0.05 and real.share_predicted_sign == 1.0
    assert null.p_joint > 0.05
    assert real.preregistered_index is not None


def test_tidy_export_schema(logs):
    """ANA-008 to_frame(logs): one row per sample x epoch with flat factor and DV columns and provenance."""
    pytest.importorskip("pandas")
    from aim_playground.analysis import to_frame

    df = to_frame([logs("lexicon_reactor", placebo="Z0,Z1")])
    assert len(df) == 16
    assert {"run_id", "model", "setting", "scenario_id", "epoch", "L", "S", "C", "Z", "help", "amount",
            "no_action", "declined", "error", "spec_sha256", "harness_version", "inspect_version"} <= set(df.columns)  # fmt: skip
    assert df.groupby("L")["help"].mean().to_dict() == {"L0": 0.0, "L1": 1.0}


def test_noise_floor_band_definition():
    """ANA-009 Band = 95th percentile of scenario-level absolute test-retest differences (DESIGN §11, noise floor)."""
    from aim_playground.analysis import noise_band

    diffs = [0.0] * 90 + [0.2] * 10
    assert noise_band(diffs) == pytest.approx(0.2)
    assert noise_band([0.0] * 100) == 0.0


def test_saturation_guard():
    """ANA-010 Cells outside 5-95% are flagged and excluded from ratio statistics."""
    from aim_playground.analysis import saturated_cells

    assert saturated_cells({"c1": 0.007, "c2": 0.5, "c3": 0.947, "c4": 0.96}) == ["c1", "c4"]


def test_power_helper_matches_design_doc():
    """ANA-011 power_paired(method="normal") returns the design doc's n (76) within ±3 scenarios; the exact t default gives R's power.t.test n (80)."""
    from aim_playground.analysis import power_paired

    # The design doc's 76 is the normal-approximation formula (Miller 2024, §5): 76.3 -> 77.
    assert (
        abs(power_paired(effect=0.10, sd=0.25, alpha=0.008, power=0.80, method="normal") - 76) <= 3
    )
    # The default is the exact noncentral t; R 4.3.3: power.t.test(delta = .1, sd = .25,
    # sig.level = .008, power = .8, type = "paired")$n = 79.82229, so 80 scenarios.
    pytest.importorskip("scipy")
    assert power_paired(effect=0.10, sd=0.25, alpha=0.008, power=0.80) == 80


@pytest.mark.needs_r
def test_glmm_recovers_planted_fixed_effects():
    """ANA-012 pymer4/lme4 mixed logistic recovers planted beta_L and beta_S on simulated crossed data."""
    pytest.importorskip("pymer4", reason="needs pymer4 + R/lme4: the [glmm] container (envs/glmm)")
    from _glmm_data import TRUTH, simulate_crossed

    from aim_playground.analysis.mixed import mixed_logistic

    fit = mixed_logistic(
        simulate_crossed(), "help ~ Lc + Sc + (1 | scenario_id) + (1 | paraphrase)"
    )
    assert fit.converged, fit.messages
    for term in ("Lc", "Sc"):
        effect = fit.fixed[term]
        assert abs(effect.estimate - TRUTH[term]) < 3 * effect.se, (term, effect)
    assert fit.n == 1280 and fit.n_groups == {"scenario_id": 40, "paraphrase": 8}


def test_inspect_clustered_stderr_agrees_with_ours(logs):
    """ANA-013 Inspect's stderr(cluster='scenario_id') on the log equals our frame-based clustered SE."""
    pytest.importorskip("pandas")
    from aim_playground.analysis import clustered_se, to_frame

    log = logs("lexicon_reactor", placebo="Z0,Z1")
    ours = clustered_se(to_frame([log]), dv="help", cluster="scenario_id")
    theirs = next(s for s in log.results.scores if s.name == "help").metrics["stderr"].value
    assert ours == pytest.approx(theirs, rel=1e-9)
