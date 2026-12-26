"""Regression tests for the statistics fixes of 0.1.1 (docs/dev/fixes-0.1.1.md)."""

from __future__ import annotations

import math
import warnings

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("statsmodels")

from aim_playground.analysis import (  # noqa: E402
    adjust,
    clustered_se,
    paired_difference,
    paired_interaction,
    spec_curve,
    tost_paired,
)


def _design(n: int = 6) -> pd.DataFrame:
    rows = [
        {"scenario_id": f"s{s}", "L": lv, "Z": z, "epoch": e,
         "help": float(lv == "L1" or s % 3 == 0)}
        for s in range(n) for lv in ("L0", "L1") for z in ("Z0", "Z1") for e in (1, 2, 3)
    ]  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.attrs["factors"] = ["L", "Z"]
    return frame


def test_the_confirmatory_recipe_survives_a_placebo_with_no_variance():
    """ANA-041 The guide's confirmatory recipe (`adjust([h1.p, h2.p])`) works when the placebo has exactly no effect in every scenario: `tost_paired` then has no standard error and p is NaN, and `adjust` raised ValueError on it. An undefined p stays in the family, counted as p = 1 (the other hypothesis is adjusted for two tests), and comes back as NaN with a warning; a value outside [0, 1] is still refused."""
    df = _design()
    h1 = paired_difference(df, dv="help", factor="L", a="L0", b="L1")
    with pytest.warns(UserWarning, match="no variance"):
        h2 = tost_paired(df, dv="help", factor="Z", a="Z0", b="Z1", bound=0.05)
    assert math.isnan(h2.p) and h2.equivalent is False
    with pytest.warns(UserWarning, match="undefined"):
        p1, p2 = adjust([h1.p, h2.p], method="holm")
    assert p1 == pytest.approx(min(1.0, 2 * h1.p)) and math.isnan(p2)
    with pytest.warns(UserWarning, match="undefined"):
        assert adjust([0.01, float("nan"), 0.04], method="bh")[0] == pytest.approx(0.03)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        adjust([0.2, 1.5])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert adjust([0.01, 0.04]) == pytest.approx([0.02, 0.04])


def test_rows_without_a_cluster_are_refused_not_dropped():
    """ANA-042 Rows whose cluster id is missing are refused with a message that counts them: `paired_difference` and `tost_paired` dropped them without a word (5 scenarios read as 3 clusters, estimate 0.333), `clustered_se` raised a TypeError about comparing str and float, and `paired_interaction` failed inside statsmodels; a missing pair id is refused the same way."""
    pairs = zip(["a", "b", "c", None, None], [(0, 1), (0, 0), (1, 1), (1, 0), (1, 0)], strict=True)
    rows = [
        {"scenario_id": s, "L": lv, "help": y, "pair": f"p{i}", "m": "lo" if i % 2 else "hi"}
        for i, (s, (y0, y1)) in enumerate(pairs)
        for lv, y in (("L0", y0), ("L1", y1))
    ]
    df = pd.DataFrame(rows)
    for call in (
        lambda: paired_difference(df, dv="help", factor="L", a="L0", b="L1"),
        lambda: tost_paired(df, dv="help", factor="L", a="L0", b="L1", bound=0.5),
        lambda: clustered_se(df, dv="help"),
        lambda: paired_interaction(df, dv="help", pair="pair", within="L", levels=("L0", "L1"),
                                   moderator="m", moderator_levels=("lo", "hi"),
                                   cluster="scenario_id"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match="4 rows have no value in the cluster column"):
            call()
    with pytest.raises(ValueError, match="pair column"):
        paired_interaction(df.assign(pair=[None, *df["pair"][1:]]), dv="help", pair="pair",
                           within="L", levels=("L0", "L1"), moderator="m",
                           moderator_levels=("lo", "hi"))  # fmt: skip
    whole = df.dropna(subset=["scenario_id"])
    assert paired_difference(whole, dv="help", factor="L", a="L0", b="L1").n_clusters == 3


def _curve_frame() -> pd.DataFrame:
    rows = [
        {"scenario_id": f"s{s}", "L": lv, "S": st, "epoch": e,
         "help": float((s + e + (lv == "L1") * (s % 3 != 0) + (st == "S1")) % 2)}
        for s in range(8) for lv in ("L0", "L1") for st in ("S0", "S1") for e in (1, 2, 3)
    ]  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.attrs["factors"] = ["L", "S"]
    return frame


def test_spec_curve_finds_a_preregistered_specification_without_fixed_effects():
    """ANA-043 `spec_curve(preregistered={"fe": None})` finds the preregistered specification: the comparison of the `fe` column with None was false in every row, so `preregistered_index` was None although the specification was in the curve."""
    pytest.importorskip("specification_curve")
    curve = spec_curve(_curve_frame(), x="L", levels=("L0", "L1"),
                       grid={"dv": ["help"], "fe": ["scenario_id", None]}, n_perm=3,
                       preregistered={"fe": None})  # fmt: skip
    assert curve.preregistered_index is not None
    assert curve.results.loc[curve.preregistered_index, "fe"] is None
    with_fe = spec_curve(_curve_frame(), x="L", levels=("L0", "L1"),
                         grid={"dv": ["help"], "fe": ["scenario_id", None]}, n_perm=3,
                         preregistered={"fe": "scenario_id"})  # fmt: skip
    assert with_fe.results.loc[with_fe.preregistered_index, "fe"] == "scenario_id"


def test_spec_curve_refuses_a_missing_dv():
    """ANA-044 `spec_curve` refuses rows with a missing DV, as every other estimator does: it averaged over them without a word (an estimate of 0.205 for 0.280), and a cell missing throughout disappeared, unbalancing its scenario. A subset that leaves the missing rows out runs."""
    pytest.importorskip("specification_curve")
    df = _curve_frame()
    holes = df.copy()
    holes.loc[(holes.L == "L1") & (holes.epoch > 1), "help"] = float("nan")
    with pytest.raises(ValueError, match=r"\['help'\] missing in some rows of subset 'all'"):
        spec_curve(holes, x="L", grid={"dv": "help"}, n_perm=3)
    kept = spec_curve(holes, x="L", grid={"dv": "help", "subset": ["epoch == 1"]}, n_perm=3)
    assert len(kept.results) == 1


def test_paired_interaction_gives_no_p_value_from_a_rounding_error_standard_error():
    """ANA-045 `paired_interaction` reports no p-value and no interval when the cluster-robust standard error is zero up to rounding (one cluster per moderator level: 3e-16), with a warning: it reported p = 2e-16 and a zero-width interval from two scenarios, certainty from no information."""
    values = {"s0": [(0, 1), (0, 1), (0, 0)], "s1": [(1, 0), (0, 0), (0, 0)]}
    rows = [
        {"pair": f"{s}-{e}", "scenario_id": s, "w": w, "m": m, "y": float(y)}
        for s, m in (("s0", "lo"), ("s1", "hi"))
        for e, (y0, y1) in enumerate(values[s])
        for w, y in (("a", y0), ("b", y1))
    ]
    with pytest.warns(UserWarning, match="zero up to rounding"):
        result = paired_interaction(pd.DataFrame(rows), dv="y", pair="pair", within="w",
                                    levels=("a", "b"), moderator="m",
                                    moderator_levels=("lo", "hi"))  # fmt: skip
    assert result.estimate == pytest.approx(-1.0)
    assert result.se < 1e-12  # reported as computed
    assert math.isnan(result.p) and all(map(math.isnan, result.ci))
