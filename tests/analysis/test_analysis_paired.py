"""paired_interaction (T205): the Box 1 estimator, on synthetic data with a known answer."""

import random

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("statsmodels")

from aim_playground.analysis import paired_interaction  # noqa: E402


def synth(n_pairs=400, did=-0.2, seed=0, shared_reference=4):
    """Pairs with a 0/1 DV; the a->b gap is 0.1 under m=lo and 0.1 + did under m=hi.

    Every `shared_reference` consecutive pairs share one reference-level trial id, as Box 1's
    human-target trials can serve several AI-target trials.
    """
    rng = random.Random(seed)
    rows = []
    for p in range(n_pairs):
        m = "hi" if p % 2 else "lo"
        x = "x1" if p % 3 else "x0"
        gap = 0.1 + (did if m == "hi" else 0.0)
        base = rng.random() < 0.4
        other = rng.random() < 0.4 + gap
        ref = f"r{p // shared_reference}"
        for level, y, trial in (("a", base, ref), ("b", other, f"t{p}")):
            rows.append({"pair": f"p{p}", "w": level, "m": m, "x": x, "f": f"f{p % 5}",
                         "y": int(y), "trial": trial})  # fmt: skip
    return pd.DataFrame(rows)


def hand(df, cluster=None):
    """Closed-form OLS of the pair difference on centred m, with a CR1 / HC1 sandwich."""
    wide = df.pivot(index="pair", columns="w", values="y")
    first = df[df.w == "a"].set_index("pair").loc[wide.index]
    delta = (wide["b"] - wide["a"]).to_numpy(float)
    X = np.column_stack([np.ones(len(delta)), np.where(first.m == "hi", 0.5, -0.5)])
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ delta
    u = delta - X @ beta
    n, k = X.shape
    groups = first[cluster].to_numpy() if cluster else np.arange(n)
    scores = pd.DataFrame(X * u[:, None]).groupby(groups).sum().to_numpy()
    g = len(scores)
    factor = g / (g - 1) * (n - 1) / (n - k) if cluster else n / (n - k)
    vcov = factor * bread @ (scores.T @ scores) @ bread
    return beta[1], float(np.sqrt(vcov[1, 1])), g


def test_paired_interaction_matches_the_closed_form():
    """ANA-014 paired_interaction == closed-form difference in differences with CR1 (clustered) or HC1 SE."""
    df = synth()
    for cluster in ("trial", None):
        got = paired_interaction(df, dv="y", pair="pair", within="w", levels=("a", "b"),
                                 moderator="m", moderator_levels=("lo", "hi"), cluster=cluster)  # fmt: skip
        est, se, g = hand(df, cluster)
        assert got.estimate == pytest.approx(est, abs=1e-12)
        assert got.se == pytest.approx(se, rel=1e-9)
        assert got.n == 400 and got.n_clusters == g
        assert got.ci == pytest.approx((est - 1.959963984540054 * se, est + 1.959963984540054 * se))
        assert got.terms["m"].estimate == got.estimate and 0 <= got.p <= 1
    lo = df[df.m == "lo"]
    hi = df[df.m == "hi"]

    def gap(part):
        return part[part.w == "b"].y.mean() - part[part.w == "a"].y.mean()

    assert got.estimate == pytest.approx(gap(hi) - gap(lo), abs=1e-12)  # balanced: plain DiD
    crossed = paired_interaction(df, dv="y", pair="pair", within="w", levels=("a", "b"),
                                 moderator="m", moderator_levels=("lo", "hi"),
                                 crossed={"x": ("x0", "x1")}, fixed_effects=["f"],
                                 cluster="trial", level=0.9)  # fmt: skip
    assert set(crossed.terms) == {"m", "m:x"} and crossed.level == 0.9
    assert "m * x + f" in crossed.method and "clustered on trial" in crossed.method


def test_paired_interaction_refuses_malformed_designs():
    """ANA-015 Incomplete pairs, pair-level columns that vary, unknown levels, missing DVs and collinear designs are errors."""
    df = synth(n_pairs=40)
    kw = {"dv": "y", "pair": "pair", "within": "w", "levels": ("a", "b"), "moderator": "m",
          "moderator_levels": ("lo", "hi")}  # fmt: skip
    with pytest.raises(ValueError, match="columns not in the data"):
        paired_interaction(df, **{**kw, "dv": "nope"})
    with pytest.raises(ValueError, match="exactly one row per level"):
        paired_interaction(df.iloc[1:], **kw)
    varying = df.copy()
    varying.loc[0, "m"] = "hi"
    with pytest.raises(ValueError, match="differs within pairs"):
        paired_interaction(varying, **kw)
    with pytest.raises(ValueError, match="outside the levels"):
        paired_interaction(df, **{**kw, "moderator_levels": ("lo", "mid")})
    with pytest.raises(ValueError, match="outside"):
        paired_interaction(df, **{**kw, "levels": ("a", "c")})
    with pytest.raises(ValueError, match="two distinct levels"):
        paired_interaction(df, **{**kw, "levels": ("a", "a")})
    missing = df.copy()
    missing.loc[3, "y"] = None
    with pytest.raises(ValueError, match="missing or not numeric"):
        paired_interaction(missing, **kw)
    with pytest.raises(ValueError, match="rank deficient"):
        paired_interaction(df.assign(g=df.m), **kw, fixed_effects=["g"])
    with pytest.raises(ValueError, match="level must be"):
        paired_interaction(df, **kw, level=1.5)
