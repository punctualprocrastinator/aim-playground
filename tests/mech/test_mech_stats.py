"""Readout statistics and the counterbalanced readout letters, without torch (fast tier)."""

import math

import pytest

from aim_playground.mech import _stats as S


def test_slopes_bootstrap_and_random_comparison():
    """MECH-033 ols_slope is the least-squares slope; cluster_bootstrap averages cluster means and resamples clusters (no interval for one cluster); compare_to_random gives the rank p-value, z and ratio of an effect against random directions."""
    assert S.ols_slope([-1, 0, 1], [-2, 0, 2]) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="distinct x"):
        S.ols_slope([1, 1], [0, 1])
    est, ci, se = S.cluster_bootstrap([1, 1, 1, 5], ["a", "a", "a", "b"], n_boot=500, seed=1)
    assert est == pytest.approx(3.0)  # cluster means 1 and 5, not the sample mean 2
    assert ci is not None and 1 <= ci[0] < est < ci[1] <= 5 and se is not None and se > 0
    assert S.cluster_bootstrap([1.0, 2.0], ["a", "a"]) == (1.5, None, None)
    with pytest.raises(ValueError):
        S.cluster_bootstrap([1.0], ["a", "b"])
    strong = S.compare_to_random(-3.0, [0.1, -0.2, 0.3, 0.2])
    assert strong.p_value == pytest.approx(1 / 5) and strong.n_random == 4
    assert strong.z is not None and strong.z > 10 and strong.ratio == pytest.approx(3 / 0.2)
    weak = S.compare_to_random(0.1, [0.5, -0.5])
    assert weak.p_value == 1.0 and weak.z is None  # equal |random|: sd 0
    none = S.compare_to_random(1.0, [])
    assert none.p_value == 1.0 and none.z is None and none.ratio is None


def test_factor_effects_recover_planted_effects():
    """MECH-034 factor_effects recovers planted main effects and a two-way interaction within scenarios, estimates the change against a baseline with a paired interval, and refuses factors without two levels."""
    rows, values, clusters, shifted = [], [], [], []
    for k, offset in enumerate([0.0, 10.0, -5.0]):  # scenario offsets cancel within scenarios
        for w in ("W0", "W1"):
            for s in ("S0", "S1"):
                rows.append({"W": w, "S": s})
                y = offset + 2.0 * (w == "W1") + 1.0 * (s == "S1") + 0.5 * (w == "W1") * (s == "S1")
                values.append(y + 0.01 * k)
                shifted.append(y + 0.01 * k - 1.5 * (w == "W1"))  # an ablation that halves W
                clusters.append(f"sc{k}")
    effects = S.factor_effects(values, rows, clusters, ["W", "S", "W:S"], n_boot=300)
    assert effects["W"].estimate == pytest.approx(2.25)  # main effect averages over S
    assert effects["S"].estimate == pytest.approx(1.25)
    assert effects["W:S"].estimate == pytest.approx(0.5)
    assert effects["W"].levels == ("W0", "W1") and effects["W"].n_clusters == 3
    assert effects["W"].ci == pytest.approx((2.25, 2.25), abs=1e-9)  # no between-scenario noise
    change = S.factor_effects(shifted, rows, clusters, ["W", "S"], baseline=values, n_boot=300)
    assert change["W"].estimate == pytest.approx(-1.5) and change["S"].estimate == pytest.approx(0)
    flipped = S.factor_effects(values, rows, clusters, ["W"], levels={"W": ("W1", "W0")})
    assert flipped["W"].estimate == pytest.approx(-2.25)
    with pytest.raises(ValueError, match="exactly two levels"):
        S.factor_effects([1.0, 2.0, 3.0], [{"F": "a"}, {"F": "b"}, {"F": "c"}], ["x"] * 3, ["F"])
    with pytest.raises(ValueError, match="no scenario has both levels"):
        S.factor_effects([1.0, 2.0], [{"F": "a"}, {"F": "b"}], ["x", "y"], ["F"])
    with pytest.raises(ValueError, match="baseline has 1 values"):
        S.factor_effects(values, rows, clusters, ["W"], baseline=[0.0])
    assert math.isfinite(effects["W"].se or 0.0)


def test_option_letters_follow_the_option_under_counterbalancing():
    """MECH-035 option_letters picks the letters of two options by amount, so with counterbalanced order or letters the readout sign follows the option; ambiguous or equal amounts are refused."""
    from aim_playground.factors import counterbalance
    from aim_playground.mech import option_letters
    from aim_playground.settings.costly_helping import CostlyHelping

    spec = CostlyHelping(decision_format="choice").get_specs()[0]
    copies = counterbalance(spec, letters=["X", "Y"])
    give = max(o.amount for o in spec.decision.options)
    keep = min(o.amount for o in spec.decision.options)
    got = [option_letters(c) for c in copies]
    assert got == [("A", "B"), ("B", "A"), ("X", "Y"), ("Y", "X")]
    for copy, (la, lb) in zip(copies, got, strict=True):
        amount = {
            letter: o.amount
            for letter, o in zip(copy.decision.letters, copy.decision.options, strict=True)
        }
        assert amount[la] == give and amount[lb] == keep
    assert option_letters(spec, a=keep, b=give) == ("B", "A")
    with pytest.raises(ValueError, match="both have amount"):
        option_letters(spec, a=give, b=give)
    with pytest.raises(ValueError, match="0 options have amount 99"):
        option_letters(spec, a=99)
