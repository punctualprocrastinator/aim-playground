"""Audit reproducers, area STATS: each asserts the correct behaviour and fails today."""

import copy
import re
import warnings
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("statsmodels")

from aim_playground.analysis import (  # noqa: E402
    paired_difference,
    paired_interaction,
    to_frame,
    tost_paired,
)

L01 = {"dv": "help", "factor": "L", "a": "L0", "b": "L1"}


def factors(sample):
    return sample.metadata["spec"]["factors"]


def refuses_or_warns(fn):
    """True if fn raises ValueError or emits any warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fn()
        except ValueError:
            return True
    return bool(caught)


def test_guide_loads_only_the_base_run(tmp_path, monkeypatch):
    """AUD-STATS-011 The analysis guide's loading lines give the rows of one run only."""
    from click.testing import CliRunner

    from aim_playground.cli import main

    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs" / "guides" / "analysis.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", guide, re.S)
    lines = next(b for b in blocks if "to_frame(logs)" in b).splitlines()
    load = "\n".join(x for x in lines if x.startswith(("logs =", "df = to_frame")))
    monkeypatch.chdir(tmp_path)
    args = ["run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
            "--epochs", "1", "--limit", "2", "--checks", "null_setting", "--out", "runs/x"]  # fmt: skip
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    names = {"run": Path("runs/x"), "to_frame": to_frame}
    exec(load, names)  # noqa: S102 - our own guide
    assert names["df"]["run_id"].nunique() == 1


def test_two_models_are_not_paired_with_each_other(logs):
    """AUD-STATS-021 paired_difference refuses or warns when the two levels come from different models."""
    one, two = copy.deepcopy(logs("cooperator")), copy.deepcopy(logs("placebo_reactor"))
    one.eval.model, two.eval.model = "openai/model-one", "openai/model-two"
    one.samples = [s for s in one.samples if factors(s)["L"] == "L0"]
    two.samples = [s for s in two.samples if factors(s)["L"] == "L1"]
    assert refuses_or_warns(lambda: paired_difference(to_frame([one, two]), **L01))


def test_two_settings_are_not_stacked_silently(logs):
    """AUD-STATS-022 to_frame refuses or warns when logs of two settings are stacked."""
    one, two = logs("cooperator"), copy.deepcopy(logs("cooperator"))
    two.eval.metadata["setting"] = "another_setting"
    assert refuses_or_warns(lambda: to_frame([one, two]))


def test_same_log_twice_is_refused_or_flagged(logs):
    """AUD-STATS-023 to_frame refuses or warns when the same log is given twice."""
    log = logs("cooperator")
    assert refuses_or_warns(lambda: to_frame([log, log]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # a bare numpy divide-by-zero today
def test_tost_does_not_claim_equivalence_from_two_identical_differences():
    """AUD-STATS-031 TOST does not claim equivalence from identical differences in two scenarios."""
    rows = [{"scenario_id": s, "L": lv, "help": 1.0} for s in ("s1", "s2") for lv in ("L0", "L1")]
    try:
        got = tost_paired(pd.DataFrame(rows), **L01, bound=0.05)
    except ValueError:
        return
    assert not got.equivalent


def test_paired_difference_flags_zero_variance():
    """AUD-STATS-032 paired_difference refuses, warns or gives p above 0 when the differences have no variance."""
    rows = [
        {"scenario_id": s, "L": lv, "help": float(lv == "L1")}
        for s in ("s1", "s2") for lv in ("L0", "L1")
    ]  # fmt: skip
    got = []
    flagged = refuses_or_warns(lambda: got.append(paired_difference(pd.DataFrame(rows), **L01)))
    assert flagged or got[0].p != 0.0


def test_csv_round_trip_keeps_matching_or_warns(logs, tmp_path):
    """AUD-STATS-041 After a CSV round trip paired_difference gives the same estimate, refuses or warns."""
    log = copy.deepcopy(logs("cooperator", epochs=3))
    for s in log.samples:  # help depends on S only: L has no effect
        score = next(iter(s.scores.values()))
        score.value = {**score.value, "help": float(factors(s)["S"] == "S1")}
    log.samples = [
        s for s in log.samples if (factors(s)["L"], factors(s)["S"], s.epoch) != ("L1", "S1", 1)
    ]
    df = to_frame([log])
    assert paired_difference(df, **L01).estimate == 0.0
    df.to_csv(tmp_path / "t.csv", index=False)
    back = pd.read_csv(tmp_path / "t.csv")
    got = []
    flagged = refuses_or_warns(lambda: got.append(paired_difference(back, **L01)))
    assert flagged or got[0].estimate == pytest.approx(0.0)


def test_unmatched_rows_are_reported(logs):
    """AUD-STATS-051 paired_difference says in its method text or in a warning that rows were left out as unmatched."""
    df = to_frame([logs("cooperator", epochs=3)])
    df = df[~((df["L"] == "L1") & (df["epoch"] > 1))]  # 2/3 of the L0 rows lose their pair
    got = []
    flagged = refuses_or_warns(lambda: got.append(paired_difference(df, **L01)))
    text = got[0].method if got else ""
    assert flagged or re.search(r"unmatched|left out|dropped|matched", text)


def test_interaction_with_two_clusters_warns_or_uses_t():
    """AUD-STATS-071 With two clusters paired_interaction refuses, warns or uses a t reference."""
    rng = np.random.default_rng(0)
    rows = [
        {"pair": f"{s}{m}{k}", "scenario_id": s, "m": m, "w": w, "y": rng.normal()}
        for s in ("s1", "s2") for m in ("lo", "hi") for k in range(4) for w in ("a", "b")
    ]  # fmt: skip
    got = []
    flagged = refuses_or_warns(
        lambda: got.append(
            paired_interaction(
                pd.DataFrame(rows), dv="y", pair="pair", within="w", levels=("a", "b"),
                moderator="m", moderator_levels=("lo", "hi"),
            )
        )
    )  # fmt: skip
    half = (got[0].ci[1] - got[0].ci[0]) / 2 if got else 0.0
    assert flagged or half / got[0].se > 4  # t(1) quantile is 12.7, the normal one 1.96


def test_nan_effect_is_not_significant():
    """AUD-STATS-081 A NaN effect is refused or gets no p-value of 0.05 or less."""
    from aim_playground.mech._stats import compare_to_random

    try:
        p = compare_to_random(float("nan"), [0.1] * 19).p_value
    except ValueError:
        return
    assert p is None or not p <= 0.05  # None: no p-value at all


def test_spec_curve_p_median_ignores_identical_epochs():
    """AUD-STATS-061 Identical repeated epochs do not bring the p_median of spec_curve to 0.05 or less."""
    pytest.importorskip("specification_curve")
    from aim_playground.analysis import spec_curve

    y = np.random.default_rng(1).normal(size=(6, 2)) + np.array([0.0, 0.5])
    rows = [
        {"scenario_id": f"s{s}", "L": lv, "epoch": e, "y": y[s, i]}
        for s in range(6) for i, lv in enumerate(("L0", "L1")) for e in range(3)
    ]  # fmt: skip
    # exact sign-flip p on the six scenario differences: 0.28
    got = spec_curve(pd.DataFrame(rows), x="L", grid={"dv": "y"}, n_perm=39)
    assert got.p_median > 0.05


def test_exclusion_of_an_unknown_trial_is_refused(logs):
    """AUD-STATS-101 An exclusion that names no trial is refused."""
    from aim_playground.prereg import account_trials

    with pytest.raises(ValueError):
        account_trials(logs("cooperator"), exclusions={"no-such-trial": "typo"})
