"""Reproducers written when the fixes were re-checked on post/0.1.0 at 61a5a18.

Two are regressions that fixes introduced (AUD-SCORE-16, AUD-STATS-12); the others are stricter
tests of findings whose first reproducers were too weak (AUD-STATS-06, AUD-STATS-07). Each test
asserts the correct behaviour and was a strict xfail on 61a5a18.

Copied from audit/fable-0.1.0 (tests/audit_post_0_1_0/aud_post_fix_regressions.py, 510d3a9;
AUD-STATS-122 from 0007891) with its statistics tests only; AUD-SCORE-161 lives with the hygiene branch, which owns
AUD-SCORE-16.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pandas")  # every test here builds a table (the [analysis] extra)


def test_spec_curve_estimate_ignores_columns_outside_the_grid():
    """AUD-STATS-121 spec_curve gives the same estimate whether or not the table holds a second per-epoch column that the grid does not use."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    from aim_playground.analysis import spec_curve

    rng = np.random.default_rng(4)
    rows = []
    for scenario in range(8):
        for level, rate in (("L0", 0.5), ("L1", 0.95)):
            for epoch in range(1, 21):
                helped = float(rng.random() < rate)
                rows.append((f"s{scenario}", level, epoch, helped, 3 * helped))
    table = pd.DataFrame(rows, columns=["scenario_id", "L", "epoch", "help", "amount"])
    means = table.groupby(["scenario_id", "L"]).help.mean().unstack()
    truth = float((means.L1 - means.L0).mean())
    alone = spec_curve(table.drop(columns="amount"), x="L", grid={"dv": "help"}, n_perm=19)
    beside = spec_curve(table, x="L", grid={"dv": "help"}, n_perm=19)
    assert alone.median == pytest.approx(truth, abs=0.02)  # the premise: the plain table is right
    assert beside.median == pytest.approx(truth, abs=0.02)  # observed 0.04 for a true 0.50


def _interaction_table(rng, clusters: int, pairs: int = 4):
    """Pairs (levels a, b) nested in scenarios, a two-level moderator, no true interaction."""
    import pandas as pd

    rows, pair = [], 0
    for scenario in range(clusters):
        slope, shift = rng.normal(), rng.normal()
        for moderator in (0, 1):
            for _ in range(pairs):
                difference = shift + slope * (moderator - 0.5) + rng.normal()
                base = rng.normal()
                for level, value in (("a", base), ("b", base + difference)):
                    rows.append((pair, f"s{scenario}", level, f"m{moderator}", value))
                pair += 1
    return pd.DataFrame(rows, columns=["pair", "scenario_id", "w", "m", "y"])


def _interaction(table):
    from aim_playground.analysis import paired_interaction

    return paired_interaction(
        table, dv="y", pair="pair", within="w", levels=("a", "b"),
        moderator="m", moderator_levels=("m0", "m1"),
    )  # fmt: skip


@pytest.mark.parametrize("clusters", [2, 4, 10, 29])
def test_interaction_uses_a_t_reference_below_thirty_clusters(clusters):
    """AUD-STATS-072 With fewer than 30 clusters, the interval and p-value of paired_interaction use t with clusters − 1 degrees of freedom."""
    np = pytest.importorskip("numpy")
    stats = pytest.importorskip("scipy.stats")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _interaction(_interaction_table(np.random.default_rng(clusters), clusters))
    assert result.n_clusters == clusters
    critical = float(stats.t.ppf(0.975, clusters - 1))
    half_width = (result.ci[1] - result.ci[0]) / 2
    assert half_width == pytest.approx(critical * result.se, rel=1e-6)
    expected_p = float(2 * stats.t.sf(abs(result.estimate / result.se), clusters - 1))
    assert result.p == pytest.approx(expected_p, rel=1e-6, abs=1e-12)


def test_interaction_with_one_cluster_gives_no_interval():
    """AUD-STATS-073 With a single cluster, paired_interaction refuses with a ValueError or returns no interval and no p-value."""
    np = pytest.importorskip("numpy")
    import math
    import warnings

    table = _interaction_table(np.random.default_rng(1), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = _interaction(table)
        except ValueError:
            return
        except ZeroDivisionError:
            raise AssertionError("ZeroDivisionError instead of a refusal") from None

    def undefined(value) -> bool:
        return value is None or (isinstance(value, float) and math.isnan(value))

    assert undefined(result.p) and (result.ci is None or all(undefined(v) for v in result.ci))


@pytest.mark.slow
def test_spec_curve_p_median_holds_its_level_with_a_crossed_factor():
    """AUD-STATS-062 With a crossed second factor and no true effect, spec_curve's p_median rejects at about its nominal rate (observed 0.35 for a nominal 0.05)."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    import warnings

    from aim_playground.analysis import spec_curve

    rng = np.random.default_rng(11)
    replicates, rejections = 60, 0
    for _ in range(replicates):
        rows = []
        for scenario in range(8):
            shift, slope = rng.normal(), rng.normal()  # the effect varies by scenario, mean 0
            for level in (0, 1):
                for other in range(4):
                    for epoch in range(1, 4):
                        value = shift + slope * (level - 0.5) + rng.normal()
                        rows.append((f"s{scenario}", f"L{level}", f"B{other}", epoch, value))
        table = pd.DataFrame(rows, columns=["scenario_id", "L", "B", "epoch", "y"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = spec_curve(table, x="L", grid={"dv": "y"}, n_perm=19)
        rejections += result.p_median <= 0.05
    # nominal 0.05: more than 10 of 60 has probability below 0.001 at a true rate of 0.07
    assert rejections <= 10, f"{rejections} of {replicates} null tables rejected"


def test_spec_curve_all_rows_estimate_does_not_depend_on_the_subset_axis():
    """AUD-STATS-122 The estimate of the all-rows specification is the same whether or not the grid also holds a subset that names a per-epoch column."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("specification_curve")
    import warnings

    from aim_playground.analysis import spec_curve

    rng = np.random.default_rng(7)
    rows = []
    for scenario in range(8):
        for level, rate in (("L0", 0.3), ("L1", 0.8)):
            for epoch in range(1, 21):
                helped = float(rng.random() < rate)
                declined = float(helped == 0 and rng.random() < 0.5)  # varies with the outcome
                rows.append((f"s{scenario}", level, epoch, helped, declined))
    table = pd.DataFrame(rows, columns=["scenario_id", "L", "epoch", "help", "declined"])
    table.attrs["factors"] = ["L"]
    means = table.groupby(["scenario_id", "L"]).help.mean().unstack()
    truth = float((means.L1 - means.L0).mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = spec_curve(table, x="L", grid={"dv": "help"}, n_perm=19)
        grid = {"dv": "help", "subset": ["all", "declined == 0"]}
        both = spec_curve(table, x="L", grid=grid, n_perm=19)
    assert alone.median == pytest.approx(truth, abs=0.02)  # the premise
    all_rows = both.results[both.results["subset"] == "all"]["estimate"]
    assert float(all_rows.iloc[0]) == pytest.approx(truth, abs=0.02)  # observed 0.21 for 0.475
