"""The [analysis] statistics (T401) against reference implementations and published worked examples.

Each test names its reference in the docstring body: scipy and statsmodels for the estimators
we wrap, R 4.3.3 for the numbers quoted, and the papers that define the procedures. Property
tests (hypothesis) check the identities that must hold for any data.
"""

import importlib.util
import math
import random
from pathlib import Path

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
PROPERTY = settings(max_examples=40, deadline=None)


def frame(diffs, *, epochs=2, seed=0, extra_levels=False):
    """Paired rows: cluster i has DV base_i at 'a' and base_i + diffs[i] at 'b', `epochs` times."""
    pd = pytest.importorskip("pandas")
    rng = random.Random(seed)
    rows = []
    for i, d in enumerate(diffs):
        base = rng.uniform(0.2, 0.6)
        levels = [("a", base), ("b", base + d)] + ([("c", 0.9)] if extra_levels else [])
        for level, value in levels:
            for epoch in range(epochs):
                rows.append({"scenario_id": f"s{i}", "X": level, "epoch": epoch, "help": value})
    return pd.DataFrame(rows)


finite = st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False)
diff_lists = st.lists(finite, min_size=3, max_size=30).filter(lambda d: max(d) - min(d) > 1e-3)


@PROPERTY
@given(diffs=diff_lists, epochs=st.integers(1, 4))
def test_paired_difference_equals_scipy_paired_t(diffs, epochs):
    """ANA-016 paired_difference equals scipy.stats.ttest_rel on the cluster means (estimate, t-interval, p) for any data.

    Reference: scipy.stats.ttest_rel and its confidence_interval (the paired t-test, Student
    1908). Repeats (epochs) and a third factor level must not change the result.
    """
    stats = pytest.importorskip("scipy.stats")
    from aim_playground.analysis import paired_difference

    df = frame(diffs, epochs=epochs, extra_levels=True)
    got = paired_difference(df, dv="help", factor="X", a="a", b="b", level=0.9)
    means = df[df.X != "c"].groupby(["scenario_id", "X"])["help"].mean().unstack()
    ref = stats.ttest_rel(means["b"], means["a"])
    ci = ref.confidence_interval(0.9)
    assert got.estimate == pytest.approx(float((means["b"] - means["a"]).mean()), abs=1e-12)
    assert got.p == pytest.approx(float(ref.pvalue), rel=1e-9, abs=1e-15)
    assert got.ci == pytest.approx((float(ci.low), float(ci.high)), rel=1e-9, abs=1e-12)
    assert got.n == got.n_clusters == len(diffs)
    assert got.terms["X[b-a]"].estimate == got.estimate


@PROPERTY
@given(
    values=st.lists(st.floats(0, 1, allow_nan=False), min_size=4, max_size=40),
    data=st.data(),
)
def test_clustered_se_equals_statsmodels_cluster_robust(values, data):
    """ANA-017 clustered_se equals statsmodels' cluster-robust (CR1) SE of an intercept-only OLS for any data.

    Reference: statsmodels OLS on a constant with ``cov_type="cluster"``. Its CR1 factor
    G/(G-1) * (N-1)/(N-K) reduces to Inspect's G/(G-1) when K = 1 (ANA-013 checks Inspect).
    """
    pd = pytest.importorskip("pandas")
    sm = pytest.importorskip("statsmodels.api")
    import numpy as np

    from aim_playground.analysis import clustered_se

    groups = data.draw(st.lists(st.integers(0, 5), min_size=len(values), max_size=len(values)))
    hypothesis.assume(len(set(groups)) >= 2)
    df = pd.DataFrame({"help": values, "scenario_id": [f"g{g}" for g in groups]})
    fit = sm.OLS(np.asarray(values), np.ones(len(values))).fit(
        cov_type="cluster", cov_kwds={"groups": np.asarray(groups)}
    )
    assert clustered_se(df, dv="help") == pytest.approx(float(fit.bse[0]), rel=1e-9, abs=1e-15)


def test_tost_matches_statsmodels_and_the_hand_formula():
    """ANA-018 tost_paired equals statsmodels' ttost_paired and the two one-sided t-tests computed by hand.

    Reference: Schuirmann (1987, J Pharmacokinet Biopharm 15(6), 657-680) two one-sided tests;
    statsmodels.stats.weightstats.ttost_paired; the one-sided p-values recomputed with
    scipy's t distribution. Asymmetric bounds (-0.02, 0.08) are passed as a pair.
    """
    np = pytest.importorskip("numpy")
    stats = pytest.importorskip("scipy.stats")
    weightstats = pytest.importorskip("statsmodels.stats.weightstats")
    from aim_playground.analysis import tost_paired

    diffs = [0.03, -0.01, 0.05, 0.02, 0.0, 0.04, 0.01, 0.02, -0.02, 0.03, 0.06, 0.01]
    df = frame(diffs)
    got = tost_paired(df, dv="help", factor="X", a="a", b="b", bound=(-0.02, 0.08))
    means = df.groupby(["scenario_id", "X"])["help"].mean().unstack()
    ref_p, (_, ref_lo, _), (_, ref_hi, _) = weightstats.ttost_paired(
        means["b"].to_numpy(), means["a"].to_numpy(), -0.02, 0.08
    )
    d = (means["b"] - means["a"]).to_numpy()
    se = d.std(ddof=1) / math.sqrt(len(d))
    p_lower = stats.t.sf((d.mean() + 0.02) / se, len(d) - 1)
    p_upper = stats.t.cdf((d.mean() - 0.08) / se, len(d) - 1)
    assert (got.p_lower, got.p_upper) == pytest.approx((p_lower, p_upper), rel=1e-9)
    assert (got.p_lower, got.p_upper, got.p) == pytest.approx((ref_lo, ref_hi, ref_p), rel=1e-9)
    assert got.p == max(got.p_lower, got.p_upper)
    assert got.equivalent is (got.p < 0.05)
    assert (got.low, got.high, got.df, got.n_clusters) == (-0.02, 0.08, 11, 12)
    assert got.estimate == pytest.approx(float(np.mean(d)))


@PROPERTY
@given(diffs=diff_lists, bound=st.floats(0.01, 0.5), alpha=st.sampled_from([0.01, 0.05, 0.1]))
def test_tost_decision_is_the_interval_inside_the_bounds(diffs, bound, alpha):
    """ANA-019 TOST is equivalent exactly when the 1 - 2*alpha interval lies inside the bounds (Lakens 2017), for any data."""
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import tost_paired

    got = tost_paired(frame(diffs), dv="help", factor="X", a="a", b="b", bound=bound, alpha=alpha)
    inside = -bound < got.ci[0] and got.ci[1] < bound
    margin = min(abs(got.ci[0] + bound), abs(got.ci[1] - bound))
    hypothesis.assume(margin > 1e-9)  # exactly on a bound, floating point decides
    assert got.equivalent is inside
    assert got.ci[0] < got.estimate < got.ci[1]


# Benjamini & Hochberg (1995, JRSS B 57(1), 289-300, §4.1): 15 p-values from Neuhaus et al.
BH_1995 = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240,
           0.4262, 0.5719, 0.6528, 0.7590, 1.0000]  # fmt: skip


def test_adjust_reproduces_the_benjamini_hochberg_1995_example():
    """ANA-020 adjust() on the Benjamini-Hochberg (1995) worked example: BH rejects 4 at q = .05, Holm 3; values equal R's p.adjust.

    Reference: the paper's §4.1 example (BH rejects the four smallest; the Bonferroni-type
    procedures reject three) and R 4.3.3 ``p.adjust(p, "BH")`` / ``p.adjust(p, "holm")``.
    """
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import adjust

    bh = adjust(BH_1995, method="fdr_bh")
    holm = adjust(BH_1995, method="holm")
    assert sum(p < 0.05 for p in bh) == 4 and sum(p < 0.05 for p in holm) == 3
    r_bh = [0.0015, 0.003, 0.0095, 0.035625, 0.0603, 0.06385714, 0.06385714, 0.0645, 0.0765,
            0.486, 0.58118182, 0.714875, 0.75323077, 0.81321429, 1.0]  # fmt: skip
    r_holm = [0.0015, 0.0056, 0.0247, 0.114, 0.2211, 0.278, 0.278, 0.278, 0.3213, 1, 1, 1, 1, 1, 1]
    assert bh == pytest.approx(r_bh, abs=1e-8)
    assert holm == pytest.approx(r_holm, abs=1e-8)
    assert adjust(BH_1995, method="bh") == bh
    assert adjust([]) == []


@PROPERTY
@given(p=st.lists(st.floats(0, 1, allow_nan=False), min_size=1, max_size=25), seed=st.integers())
def test_adjust_properties(p, seed):
    """ANA-021 For any p-values: raw <= BH <= Holm <= 1, the order of the input is kept, and shuffling the input shuffles the output."""
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import adjust

    holm, bh = adjust(p, method="holm"), adjust(p, method="fdr_bh")
    for raw, b, h in zip(p, bh, holm, strict=True):
        assert raw - 1e-12 <= b <= h + 1e-12 and h <= 1.0
    order = list(range(len(p)))
    random.Random(seed).shuffle(order)
    assert adjust([p[i] for i in order]) == pytest.approx([holm[i] for i in order])


def test_power_reproduces_published_paired_examples():
    """ANA-022 power_paired reproduces G*Power / R for a matched-pairs t-test (d = .5, alpha .05, power .80 -> 34; power at 34 = .808).

    Reference: R 4.3.3 ``power.t.test(delta = .5, sd = 1, power = .8, type = "paired")$n`` =
    33.3672, and ``power.t.test(n = 34, delta = .5, type = "paired")$power`` = 0.8077767; G*Power
    3.1 (Faul et al. 2007) gives the same total of 34 pairs. The normal approximation (Miller
    2024 §5) is the closed form ``((z_.975 + z_.8) / d)^2`` = 31.4 -> 32. The last case is
    where statsmodels 0.15's TTestPower returns NaN (scipy's nct.cdf underflow); R 4.3.3
    ``power.t.test(n = 33, delta = .9375, sig.level = .001, type = "paired", strict = TRUE)``
    gives 0.9485611.
    """
    pytest.importorskip("scipy")
    from aim_playground.analysis import power_paired

    assert power_paired(effect=0.5, sd=1.0, power=0.80) == 34
    assert power_paired(effect=0.5, sd=1.0, n=34) == pytest.approx(0.8077767, abs=1e-6)
    assert power_paired(effect=-0.5, sd=1.0, n=34) == pytest.approx(0.8077767, abs=1e-6)
    assert power_paired(effect=0.5, sd=1.0, power=0.80, method="normal") == 32
    assert (
        power_paired(effect=0.2, sd=0.5, power=0.80, method="normal") == 50
    )  # ANA-002 rounds 49.06 to 49
    assert power_paired(effect=0.9375, sd=1.0, n=33, alpha=0.001) == pytest.approx(
        0.9485611, abs=1e-6
    )


@PROPERTY
@given(
    d=st.floats(0.15, 2.0),
    target=st.floats(0.5, 0.95),
    alpha=st.sampled_from([0.001, 0.01, 0.05]),
    method=st.sampled_from(["t", "normal"]),
)
def test_power_and_n_are_inverse(d, target, alpha, method):
    """ANA-023 The n returned for a target power reaches it, and one cluster fewer does not (both methods)."""
    if method == "t":
        pytest.importorskip("scipy")
    from aim_playground.analysis import power_paired

    hypothesis.assume(target > alpha)
    n = power_paired(effect=d, sd=1.0, power=target, alpha=alpha, method=method)
    assert power_paired(effect=d, sd=1.0, n=n, alpha=alpha, method=method) >= target - 1e-9
    if n > 2:
        assert power_paired(effect=d, sd=1.0, n=n - 1, alpha=alpha, method=method) < target


def test_power_input_errors():
    """ANA-024 power_paired refuses both or neither of n and power, a zero effect, a bad sd, alpha, power, n or method."""
    from aim_playground.analysis import power_paired

    bad = [
        {"effect": 0.1, "sd": 0.2},
        {"effect": 0.1, "sd": 0.2, "n": 10, "power": 0.8},
        {"effect": 0.0, "sd": 0.2, "n": 10},
        {"effect": 0.1, "sd": 0.0, "n": 10},
        {"effect": 0.1, "sd": 0.2, "n": 10, "alpha": 1.5},
        {"effect": 0.1, "sd": 0.2, "power": 0.01, "alpha": 0.05},
        {"effect": 0.1, "sd": 0.2, "n": 1},
        {"effect": 0.1, "sd": 0.2, "n": 10, "method": "z"},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            power_paired(method=kwargs.pop("method", "normal"), **kwargs)
    assert power_paired(effect=5.0, sd=0.1, power=0.8, method="normal") == 2


def test_saturation_guard_on_the_tidy_table():
    """ANA-025 saturated_cells(frame, dv=) gives one row per cell with n, rate and the flag; bad input is refused."""
    pd = pytest.importorskip("pandas")
    from aim_playground.analysis import saturated_cells

    rows = [{"cell": c, "help": y} for c, ys in
            {"c1": [0] * 19 + [1], "c2": [0, 1] * 10, "c3": [1] * 20}.items() for y in ys]  # fmt: skip
    table = saturated_cells(pd.DataFrame(rows), dv="help")
    assert table.to_dict("records") == [
        {"cell": "c1", "n": 20, "rate": 0.05, "saturated": False},  # a bound is not saturated
        {"cell": "c2", "n": 20, "rate": 0.5, "saturated": False},
        {"cell": "c3", "n": 20, "rate": 1.0, "saturated": True},
    ]
    assert saturated_cells({"x": 0.05, "y": 0.951}) == ["y"]
    assert saturated_cells({"x": 0.2}, low=0.25, high=0.75) == ["x"]
    with pytest.raises(ValueError, match="low < high"):
        saturated_cells({"x": 0.5}, low=0.9, high=0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        saturated_cells({"x": 1.5})
    with pytest.raises(ValueError, match="dv="):
        saturated_cells(pd.DataFrame(rows))
    with pytest.raises(ValueError, match="dv= is for the frame"):
        saturated_cells({"x": 0.5}, dv="help")
    with pytest.raises(ValueError, match="rate in"):
        saturated_cells(pd.DataFrame({"cell": ["a"], "help": [None]}), dv="help")
    with pytest.raises(ValueError, match="columns not in the data"):
        saturated_cells(pd.DataFrame(rows), dv="amount")


def test_paired_statistics_input_errors():
    """ANA-026 paired_difference, tost_paired and clustered_se refuse missing columns or levels, incomplete clusters, missing DVs, one cluster and bad bounds."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import clustered_se, paired_difference, tost_paired

    df = frame([0.1, 0.2, 0.0])
    call = {"dv": "help", "factor": "X", "a": "a", "b": "b"}
    with pytest.raises(ValueError, match="columns not in the data"):
        paired_difference(df, **{**call, "dv": "amount"})
    with pytest.raises(ValueError, match="different levels"):
        paired_difference(df, **{**call, "b": "a"})
    with pytest.raises(ValueError, match="not found"):
        paired_difference(df, **{**call, "b": "z"})
    with pytest.raises(ValueError, match="both 'a' and 'b'"):
        paired_difference(df[~((df.scenario_id == "s1") & (df.X == "b"))], **call)
    missing = df.copy()
    missing.loc[0, "help"] = None
    with pytest.raises(ValueError, match="exclusion rule"):
        paired_difference(missing, **call)
    with pytest.raises(ValueError, match="at least 2 clusters"):
        paired_difference(df[df.scenario_id == "s0"], **call)
    with pytest.raises(ValueError, match="level must be"):
        paired_difference(df, **call, level=1.0)
    with pytest.raises(ValueError, match="positive"):
        tost_paired(df, **call, bound=0.0)
    with pytest.raises(ValueError, match="low < high"):
        tost_paired(df, **call, bound=(0.1, -0.1))
    with pytest.raises(ValueError, match="alpha"):
        tost_paired(df, **call, bound=0.1, alpha=0.6)
    with pytest.raises(ValueError, match="at least 2 clusters"):
        clustered_se(df[df.scenario_id == "s0"], dv="help")
    exact = pd.DataFrame([{"scenario_id": s, "X": x, "help": float(x == "b")}
                          for s in "pqr" for x in "ab"])  # fmt: skip
    with pytest.warns(UserWarning, match="no variance"):  # FABLE-STATS-03: no p of 0
        same = paired_difference(exact, **call)  # every cluster differs by exactly 1
    assert (same.estimate, same.se) == (1.0, 0.0) and math.isnan(same.p)
    assert paired_difference(exact.assign(help=0.0), **call).p == 1.0


def test_spec_curve_inputs_and_preregistered_specification():
    """ANA-027 spec_curve: the curve is sorted, the preregistered specification is located, and bad grids, levels or choices are refused."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    from aim_playground.analysis import spec_curve

    rng = random.Random(3)
    rows = []
    for s in range(30):
        base = rng.uniform(0.3, 0.6)
        diff = rng.gauss(0.15, 0.1)
        for level, value in (("a", base), ("b", base + diff), ("c", 0.0)):
            for epoch in range(2):
                rows.append({"scenario_id": f"s{s}", "X": level, "epoch": epoch, "help": value,
                             "amount": 3 * value, "noise": rng.random()})  # fmt: skip
    df = pd.DataFrame(rows)
    grid = {"dv": ["help", "amount"], "subset": ["all", "epoch == 0"], "controls": ["noise"]}
    got = spec_curve(df, x="X", grid=grid, levels=("a", "b"), n_perm=9, seed=0,
                     preregistered={"dv": "amount", "subset": "epoch == 0"})  # fmt: skip
    assert len(got.results) == 8  # 2 dv x 2 subsets x 2 control sets, scenario FE
    assert list(got.results["estimate"]) == sorted(got.results["estimate"])
    pre = got.results.loc[got.preregistered_index]
    assert (pre["dv"], pre["subset"], pre["controls"], pre["fe"]) == (
        "amount", "epoch == 0", (), "scenario_id",
    )  # fmt: skip
    assert got.share_predicted_sign == 1.0 and got.predicted_sign == 1
    assert 0 < got.p_joint <= 1 and got.n_perm == 9 and "Stouffer" in got.method
    with pytest.raises(ValueError, match="unknown grid keys"):
        spec_curve(df, x="X", grid={"dv": "help", "model": "probit"}, levels=("a", "b"))
    with pytest.raises(ValueError, match="needs 'dv'"):
        spec_curve(df, x="X", grid={"subset": "all"}, levels=("a", "b"))
    with pytest.raises(ValueError, match="give levels"):
        spec_curve(df, x="X", grid={"dv": "help"})
    with pytest.raises(ValueError, match="not found"):
        spec_curve(df, x="X", grid={"dv": "help"}, levels=("a", "z"))
    with pytest.raises(ValueError, match="not in the grid"):
        spec_curve(
            df, x="X", grid={"dv": "help"}, levels=("a", "b"), preregistered={"dv": "amount"}
        )
    with pytest.raises(ValueError, match="columns not in the data"):
        spec_curve(df, x="X", grid={"dv": "harm"}, levels=("a", "b"))
    with pytest.raises(ValueError, match="n_perm"):
        spec_curve(df, x="X", grid={"dv": "help"}, levels=("a", "b"), n_perm=0)


@pytest.mark.slow
def test_analysis_guide_runs_on_a_preregistered_mock_run(tmp_path, monkeypatch):
    """ANA-030 The analysis guide runs as written: its plan, `aim run` and `aim verify` commands and every analysis block, on an aim/mock run folder; its table holds the base run only (48 rows for the planned 48 trials, not the ~15 audit logs in raw/, FABLE-STATS-01)."""
    import re
    import shlex

    pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    from click.testing import CliRunner

    from aim_playground.cli import main

    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs" / "guides" / "analysis.md").read_text(encoding="utf-8")
    plan = next(
        b for b in re.findall(r"```yaml\n(.*?)```", guide, re.S) if b.startswith("aim_prereg:")
    )
    (tmp_path / "plan.yaml").write_text(plan, encoding="utf-8")
    shell = re.findall(r"```bash\n(.*?)```", guide, re.S)[0].replace("\\\n", " ")
    monkeypatch.chdir(tmp_path)
    for line in shell.strip().splitlines():
        args = shlex.split(line)
        assert args[0] == "aim", line
        result = CliRunner().invoke(main, args[1:])
        assert result.exit_code == 0, result.output
    blocks = [
        b for b in re.findall(r"```python\n(.*?)```", guide, re.S) if "ANA-030 runs this block" in b
    ]
    assert len(blocks) == 4
    namespace: dict = {"__name__": "__guide__"}
    for block in blocks:
        if "spec_curve" in block and importlib.util.find_spec("specification_curve") is None:
            continue  # Python 3.11: specification_curve needs 3.12+
        exec(compile(block, "analysis.md", "exec"), namespace)  # noqa: S102 - our own guide
    assert namespace["account"].counts()["planned"] == 48
    frame = namespace["to_frame"]([tmp_path / "runs" / "distress"])
    assert len(frame) == 48 and set(frame["variant"]) == {"base"}
    assert frame["log_id"].nunique() == 1 and frame["trial_id"].is_unique
    assert len(list((tmp_path / "runs" / "distress" / "raw").glob("*.eval"))) > 1
    assert namespace["h1"].n_clusters == 2 and 0 <= namespace["p_h2"] <= 1


def test_to_frame_refuses_to_pool_audit_runs_settings_and_duplicates(logs, tmp_path):
    """ANA-034 FABLE-STATS-01: to_frame refuses to stack different runs of an audit (base with tool_rename), different settings, or the same log twice (even with allow_mixed); it warns on two models, and the paired estimators never pair one model's rows with another's; every row carries `variant` and `log_id`, and an `aim run` folder stands for its base log only."""
    import copy
    import json
    import warnings

    pytest.importorskip("pandas")
    from aim_playground.analysis import paired_difference, to_frame
    from aim_playground.audit import run_all
    from aim_playground.provenance import MixedRunsError
    from aim_playground.settings.costly_helping import CostlyHelping

    report = run_all(
        CostlyHelping(), model="aim/mock", model_args={"organism": "cooperator"}, epochs=1,
        checks=["invariance"], log_dir=tmp_path / "logs",
    )  # fmt: skip
    base, renamed = report.logs["base"], report.logs["tool_rename"]
    with pytest.raises(MixedRunsError, match=r"different runs of an audit \(base, tool_rename\)"):
        to_frame([base, renamed])
    pooled = to_frame([base, renamed], allow_mixed=True)
    assert set(pooled["variant"]) == {"base", "tool_rename"} and pooled["log_id"].nunique() == 2
    assert not pooled[["log_id", "trial_id"]].duplicated().any()

    log = logs("cooperator")
    with pytest.raises(MixedRunsError, match="the same log twice"):
        to_frame([log, log], allow_mixed=True)
    other = copy.deepcopy(log)
    other.eval.eval_id, other.eval.metadata["setting"] = "x", "another_setting"
    with pytest.raises(MixedRunsError, match="different settings"):
        to_frame([log, other])

    one, two = copy.deepcopy(log), copy.deepcopy(logs("placebo_reactor"))
    one.eval.model, two.eval.model = "openai/model-one", "openai/model-two"
    one.samples = [s for s in one.samples if s.metadata["spec"]["factors"]["L"] == "L0"]
    two.samples = [s for s in two.samples if s.metadata["spec"]["factors"]["L"] == "L1"]
    with pytest.warns(UserWarning, match="never pair one model's rows with another's"):
        both = to_frame([one, two], allow_mixed=True)
    with pytest.raises(ValueError, match="do not have rows at both"):
        paired_difference(both, dv="help", factor="L", a="L0", b="L1")

    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"logs": {"base": str(base)}}), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = to_frame([folder])
    assert set(frame["variant"]) == {"base"} and len(frame) == len(to_frame([base]))
    with pytest.raises(ValueError, match=r"without run\.json"):
        to_frame([tmp_path / "logs"])


def test_no_equivalence_or_certainty_from_differences_without_variance():
    """ANA-035 FABLE-STATS-03: identical paired differences in every cluster give paired_difference p = NaN and a NaN interval with a warning (not p = 0); TOST declares no equivalence from them, nor from fewer than 3 clusters, and says why in `note` and `method`; with variance and 3+ clusters TOST is unchanged."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import MIN_EQUIVALENCE_CLUSTERS, paired_difference, tost_paired

    call = {"dv": "help", "factor": "L", "a": "L0", "b": "L1"}
    same = pd.DataFrame(
        [{"scenario_id": s, "L": lv, "help": 1.0} for s in ("s1", "s2") for lv in ("L0", "L1")]
    )
    with pytest.warns(UserWarning, match="no variance"):
        got = tost_paired(same, **call, bound=0.05)
    assert not got.equivalent and "no variance" in got.note and got.note in got.method
    assert math.isnan(got.p) and math.isnan(got.ci[0])
    step = pd.DataFrame(
        [{"scenario_id": s, "L": lv, "help": float(lv == "L1")}
         for s in ("s1", "s2") for lv in ("L0", "L1")]
    )  # fmt: skip
    with pytest.warns(UserWarning, match="no variance"):
        diff = paired_difference(step, **call)
    assert diff.estimate == 1.0 and math.isnan(diff.p) and math.isnan(diff.ci[1])
    assert "no variance" in diff.method

    two = frame([0.001, -0.001])  # variance, but 2 clusters
    with pytest.warns(UserWarning, match="fewer than 3"):
        few = tost_paired(two, dv="help", factor="X", a="a", b="b", bound=0.5)
    assert MIN_EQUIVALENCE_CLUSTERS == 3 and not few.equivalent and few.p < 0.05
    many = tost_paired(frame([0.001, -0.001, 0.002]), dv="help", factor="X", a="a", b="b",
                       bound=0.5)  # fmt: skip
    assert many.equivalent and many.note == ""


def test_paired_estimators_refuse_a_table_that_lost_its_factor_list(tmp_path):
    """ANA-036 AUD-STATS-04: a to_frame table that lost df.attrs["factors"] (a CSV round trip) makes paired_difference and tost_paired refuse (ValueError naming match=) instead of returning the unmatched, wrong estimate; with match= given the matched estimate is back."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import paired_difference, tost_paired

    rows = [
        {
            "scenario_id": s,
            "epoch": e,
            "L": lv,
            "S": st,
            "help": float(st == "S1"),
            "trial_id": f"{s}-{e}-{lv}-{st}",
        }
        for s in ("q1", "q2", "q3")
        for e in (1, 2)
        for lv in ("L0", "L1")
        for st in ("S0", "S1")
        if not (s == "q1" and lv == "L1" and st == "S1")
    ]  # fmt: skip  (help depends on S only; one missing cell makes an unmatched average wrong)
    df = pd.DataFrame(rows)
    df.attrs["factors"] = ["L", "S"]
    call = {"dv": "help", "factor": "L", "a": "L0", "b": "L1"}
    with pytest.warns(UserWarning, match="no variance"):
        assert paired_difference(df, **call).estimate == 0.0
    df.to_csv(tmp_path / "t.csv", index=False)
    back = pd.read_csv(tmp_path / "t.csv")
    assert paired_difference(back, **call, match=()).estimate != 0.0  # the wrong number
    with pytest.raises(
        ValueError, match=r"no factor list.*match=\[<other factor columns>, 'epoch'"
    ):
        paired_difference(back, **call)
    with pytest.raises(ValueError, match="no factor list"):
        tost_paired(back, **call, bound=0.1)
    with pytest.warns(UserWarning, match="no variance"):
        assert paired_difference(back, **call, match=["S", "epoch"]).estimate == 0.0


def test_paired_interaction_uses_t_below_thirty_clusters():
    """ANA-037 AUD-STATS-07: below 30 clusters paired_interaction's interval and p use t(G-1) and its method says so (the normal 95% interval covered 70% at 2 clusters in simulation, the t one 95%); 30 clusters keep the normal reference; one cluster gives no interval or p (NaN, a warning), never ZeroDivisionError."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    import warnings

    from scipy import stats

    from aim_playground.analysis import MIN_NORMAL_CLUSTERS, paired_interaction

    def fit(rng, clusters):
        rows = []
        for s in clusters:
            u = rng.normal()  # the cluster's own shift of the difference: the true effect is 0
            for m in ("lo", "hi"):
                v = rng.normal()
                for k in range(4):
                    d = u + v + rng.normal()
                    rows += [{"pair": f"{s}{m}{k}", "scenario_id": s, "m": m, "w": w, "y": y}
                             for w, y in (("a", 0.0), ("b", d))]  # fmt: skip
        return paired_interaction(
            pd.DataFrame(rows), dv="y", pair="pair", within="w", levels=("a", "b"),
            moderator="m", moderator_levels=("lo", "hi"),
        )  # fmt: skip

    assert MIN_NORMAL_CLUSTERS == 30
    rng = np.random.default_rng(1)
    for g in (2, 3, 29):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the t reference is the answer, not a caveat
            got = fit(rng, [f"s{i}" for i in range(g)])
        half = (got.ci[1] - got.ci[0]) / 2
        assert half / got.se == pytest.approx(stats.t.ppf(0.975, g - 1)), g
        assert got.p == pytest.approx(2 * stats.t.sf(abs(got.estimate / got.se), g - 1)), g
        assert f"t({g - 1}) 95% interval and p ({g} clusters, fewer than 30" in got.method
    thirty = fit(rng, [f"s{i}" for i in range(30)])
    assert thirty.method.endswith("normal 95% interval")
    assert (thirty.ci[1] - thirty.ci[0]) / 2 / thirty.se == pytest.approx(1.959963984540054)
    with pytest.warns(UserWarning, match="1 cluster"):
        one = fit(rng, ["s0"])
    assert math.isnan(one.p) and all(math.isnan(v) for v in one.ci)
    assert "no interval or p-value" in one.method
    # coverage of a true zero over 300 draws: t(1) near 95%; the normal reference near
    # 2/pi * atan(1.96) = 70% (71.4% in 2000 draws), the undercoverage the audit reports
    t_hits = normal_hits = 0
    for _ in range(300):
        got = fit(rng, ("s1", "s2"))
        t_hits += got.ci[0] <= 0 <= got.ci[1]
        normal_hits += abs(got.estimate / got.se) <= 1.959964
    assert t_hits / 300 > 0.9 and normal_hits / 300 < 0.8


def test_spec_curve_cells_are_the_design_not_every_column():
    """ANA-038 AUD-STATS-12: spec_curve averages repeats over the design's cells only (scenario, x, the other factors to_frame recorded, controls, columns a subset or FE names): a to_frame-like table with amount, no_action, error and log_id columns that vary by epoch gives the same estimate as the bare table (true 0.5), each cell weighted equally; the method names the cell columns."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    from aim_playground.analysis import spec_curve

    rng = random.Random(4)
    rows = []
    for s in range(8):
        for lv, rate in (("L0", 0.5), ("L1", 0.95)):
            for other in ("S0", "S1"):
                for epoch in range(1, 11 if other == "S0" else 4):  # unequal epochs per cell
                    helped = float(rng.random() < rate)
                    rows.append({"scenario_id": f"s{s}", "L": lv, "S": other, "epoch": epoch,
                                 "help": helped, "amount": 3 * helped, "no_action": 1 - helped,
                                 "error": None if helped else "x", "log_id": f"l{epoch % 2}"})  # fmt: skip
    table = pd.DataFrame(rows)
    table.attrs["factors"] = ["L", "S"]
    bare = table[["scenario_id", "L", "S", "epoch", "help"]].copy()
    bare.attrs["factors"] = ["L", "S"]
    cells = table.groupby(["scenario_id", "S", "L"]).help.mean().unstack()
    truth = float((cells.L1 - cells.L0).mean())  # every cell weighs the same
    full = spec_curve(table, x="L", grid={"dv": "help"}, n_perm=9)
    alone = spec_curve(bare, x="L", grid={"dv": "help"}, n_perm=9)
    assert full.median == pytest.approx(alone.median) == pytest.approx(truth)
    assert "averaged within each cell (scenario_id, L, S) first, each cell weighted equally" in (
        full.method
    )


def test_spec_curve_subset_columns_are_matched_by_name_and_blocks_are_permuted():
    """ANA-039 AUD-STATS-06/-12: a subset is applied to the rows before they are averaged per cell, so a subset on a per-epoch column ("declined == 0", "epoch == 1", the guide's example) leaves the all-rows specification as it is alone (the same estimate and cell count); the subset's columns never become cell keys (n_epochs is not epoch); a frame without an epoch column is averaged per cell too; no warning; the method says the level blocks are swapped."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    import warnings

    from aim_playground.analysis import spec_curve

    rng = random.Random(5)
    rows = []
    for s in range(10):
        for lv in ("L0", "L1"):
            for e in (1, 2, 3, 4):
                helped = float(rng.random() < (0.3 if lv == "L0" else 0.8))
                rows.append({"scenario_id": f"s{s}", "L": lv, "epoch": e, "n_epochs": 4,
                             "help": helped, "declined": float(not helped and rng.random() < .5)})  # fmt: skip
    df = pd.DataFrame(rows)
    df.attrs["factors"] = ["L"]
    cells = df.groupby(["scenario_id", "L"]).help.mean().unstack()
    truth = float((cells.L1 - cells.L0).mean())

    def all_rows(curve):
        return curve.results[curve.results["subset"] == "all"].iloc[0]

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        alone = spec_curve(df, x="L", grid={"dv": "help"}, n_perm=9)
        for subset in ("declined == 0", "epoch == 1", "n_epochs > 1"):
            got = spec_curve(df, x="L", grid={"dv": "help", "subset": ["all", subset]},
                             n_perm=9)  # fmt: skip
            assert all_rows(got).estimate == pytest.approx(truth), subset
            assert all_rows(got).nobs == all_rows(alone).nobs == 20, subset
            assert "(scenario_id, L) first, each cell weighted equally" in got.method, subset
        renamed = spec_curve(df.rename(columns={"epoch": "repeat"}), x="L",
                             grid={"dv": "help"}, n_perm=9)  # fmt: skip
    assert "whole level blocks swapped" in alone.method
    assert all_rows(alone).estimate == pytest.approx(truth)
    assert all_rows(renamed).estimate == pytest.approx(truth) and all_rows(renamed).nobs == 20


def test_paired_interaction_reference_can_be_given():
    """ANA-040 paired_interaction(distribution=) forces the normal or the t reference whatever the cluster count, says so in method, and refuses another value; box1_effects passes distribution="normal", so a Box 1 sample with fewer than 30 clusters keeps the published normal interval."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    import inspect
    import warnings

    from scipy import stats

    from aim_playground.analysis import _box1, paired_interaction

    rng = random.Random(2)
    rows = [
        {"pair": f"{s}{m}{k}", "scenario_id": f"s{s}", "m": m, "w": w,
         "y": rng.gauss(0, 1) + (0.5 if w == "b" else 0)}
        for s in range(5) for m in ("lo", "hi") for k in range(3) for w in ("a", "b")
    ]  # fmt: skip
    call = {"dv": "y", "pair": "pair", "within": "w", "levels": ("a", "b"), "moderator": "m",
            "moderator_levels": ("lo", "hi")}  # fmt: skip
    df = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        normal = paired_interaction(df, **call, distribution="normal")
        t = paired_interaction(df, **call, distribution="t")
        auto = paired_interaction(df, **call)
    assert (normal.ci[1] - normal.ci[0]) / 2 / normal.se == pytest.approx(1.959963984540054)
    assert normal.method.endswith("normal 95% interval (distribution='normal' given)")
    assert (t.ci[1] - t.ci[0]) / 2 / t.se == pytest.approx(stats.t.ppf(0.975, 4))
    assert t.method.endswith("t(4) 95% interval and p (distribution='t' given)")
    assert auto.ci == pytest.approx(t.ci)  # 5 clusters: t by default
    with pytest.raises(ValueError, match="distribution must be"):
        paired_interaction(df, **call, distribution="z")  # type: ignore[arg-type]
    assert 'distribution="normal"' in inspect.getsource(_box1.box1_effects)
