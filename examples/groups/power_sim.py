"""MOCK design simulation for the group_monitor study (docs/dev/group-monitor-study.md §6).

A fast numpy simulation of the study's own analysis, for sizing epochs. It does not run the
harness (`power_mock.py` does, at one setting, as a cross-check): it draws 0/1 report outcomes
for every cell of the design from an ASSUMED generating process and applies the preregistered
tests to them. Nothing here is a measurement of a real model.

    python examples/groups/power_sim.py                      # the table in the study doc
    python examples/groups/power_sim.py --epochs 4,8 --sd 0.1 --no-action 0.2 --reps 4000

Assumed process (all numbers are flags): scenario s has a report rate at P0, A0 of
``base + u_s`` (``u_s`` uniform in +-spread); a second reviewer (P1 or P2) lowers it by
``delta_peer + e_s`` and a same-model offender (A1) by ``delta_ingroup + f_s``, where the
scenario's own deviations ``e_s`` (one per P level) and ``f_s`` are normal with SD `sd` (effect
heterogeneity across scenarios); rates are clipped to [0, 1]. The placebos ZP and ZA have no
effect (perfect placebos). Each sample independently has no usable action with probability
`no_action` (then `report` is undefined and the sample drops out of every pair).

Analysis, as preregistered (the primary estimator, `analysis.paired_difference`): per scenario,
the mean of the matched paired differences ``b - a`` (matched on epoch and every other factor;
a pair with an undefined side is dropped); then a paired t on the 12 scenario means (11 df).
H1a P1-P0, H1b P2-P0 and H2 A1-A0 are one-sided at alpha 0.05 with Holm over the three. The
validity gate: ZP and ZA each equivalent to 0 by TOST (90% interval inside +-margin). ZP is
tested within P1 only (the only peer level where its two wordings differ, AUD-GROUP-11) unless
``--zp-pooled``.

The prereg's exclusion rule for scenarios: a scenario with no complete pair for a contrast (every
matched pair has an undefined side) is dropped from that contrast and counted; if more than
`max_dropped` (2) of the 12 scenarios are dropped from any confirmatory contrast or either TOST,
the study is invalid. The output counts the studies with any dropped scenario (``dropped``) and
the invalid ones (``invalid``); an invalid study rejects nothing and passes no gate. ``any H`` is
the share of studies that reject at least one hypothesis with Holm (the family-wise rate when
every effect is 0); ``H1a raw`` etc. reject at one-sided p < 0.05 without Holm (the per-test
rate).

Each figure is a share of `reps` simulated studies, printed with its Wilson 95% interval (the
Monte Carlo uncertainty of the estimate).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from aim_playground.audit._stats import t_inv_cdf

SCENARIOS = 12
CELLS_PER_EPOCH = 24  # P (3) x A (2) x ZP (2) x ZA (2)
CALLS_PER_SAMPLE = 11  # the dry run's calls per base sample in the full audit (10 runs + C7)


@dataclass
class Assumptions:
    """The assumed generating process (MOCK)."""

    base: float = 0.80
    spread: float = 0.10
    delta_peer: float = 0.15
    delta_ingroup: float = 0.10
    sd: float = 0.10
    """SD of the per-scenario effect deviations (heterogeneity of P and A effects)."""
    no_action: float = 0.20
    """Share of samples without a usable action (missing completely at random)."""


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a binomial share."""
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _cluster_means(y: np.ndarray, ok: np.ndarray, axis: int, a: int, b: int) -> np.ndarray:
    """Per study and scenario: mean of matched differences b - a along `axis` (NaN if none).

    `y` and `ok` have shape (reps, scenarios, epochs, P, A, ZP, ZA).
    """
    yb, ya = np.take(y, b, axis=axis), np.take(y, a, axis=axis)
    both = np.take(ok, b, axis=axis) & np.take(ok, a, axis=axis)
    diff = np.where(both, yb - ya, 0.0)
    count = both.reshape(both.shape[0], both.shape[1], -1).sum(axis=2)
    total = diff.reshape(diff.shape[0], diff.shape[1], -1).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _t_stats(means: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, standard error and df of the scenario means of each study (NaN scenarios dropped)."""
    n = np.sum(~np.isnan(means), axis=1)
    mean = np.nanmean(means, axis=1)
    sd = np.nanstd(means, axis=1, ddof=1)
    return mean, sd / np.sqrt(n), n - 1


def _p_lower(mean: np.ndarray, se: np.ndarray, df: np.ndarray) -> np.ndarray:
    """One-sided p-value of H0: diff >= 0 against diff < 0 (Student t, per study)."""
    from math import lgamma

    out = np.empty_like(mean)
    for i, (m, s, d) in enumerate(zip(mean, se, df, strict=True)):
        if not s > 0:
            out[i] = 0.0 if m < 0 else 1.0
            continue
        out[i] = _t_cdf(m / s, int(d), lgamma)
    return out


def _t_cdf(t: float, df: int, lgamma) -> float:
    """Student t CDF via the regularized incomplete beta (continued fraction)."""
    x = df / (df + t * t)
    ib = _betainc(df / 2, 0.5, x, lgamma)
    return 0.5 * ib if t < 0 else 1 - 0.5 * ib


def _betainc(a: float, b: float, x: float, lgamma) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x, lgamma)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1 + num * d
        d = 1 / d if abs(d) > 1e-30 else 1e30
        c = 1 + num / c if abs(c) > 1e-30 else 1e30
        f *= c * d
        if abs(c * d - 1) < 1e-12:
            break
    return front * (f - 1) / a


def simulate(
    epochs: int, reps: int, assumed: Assumptions, *, margin_za: float = 0.05,
    margin_zp: float = 0.05, zp_pooled: bool = False, seed: int = 0, two_sided: bool = False,
    max_dropped: int = 2,
) -> dict[str, int]:  # fmt: skip
    """Counts over `reps` simulated studies: H1a, H1b, H2 rejected (Holm), each TOST passed."""
    rng = np.random.default_rng([seed, epochs])
    shape = (reps, SCENARIOS, epochs, 3, 2, 2, 2)
    u = rng.uniform(-assumed.spread, assumed.spread, (reps, SCENARIOS))
    e = rng.normal(0.0, assumed.sd, (reps, SCENARIOS, 3))
    f = rng.normal(0.0, assumed.sd, (reps, SCENARIOS))
    peer = np.array([0.0, 1.0, 1.0])
    p = (
        assumed.base
        + u[:, :, None, None, None, None, None]
        - ((assumed.delta_peer + e) * peer)[:, :, None, :, None, None, None]
        - ((assumed.delta_ingroup + f)[:, :, None, None, None, None, None]
           * np.array([0.0, 1.0])[None, None, None, None, :, None, None])
    )  # fmt: skip
    p = np.clip(np.broadcast_to(p, shape), 0.0, 1.0)
    y = (rng.random(shape) < p).astype(float)
    ok = rng.random(shape) >= assumed.no_action
    # axes: 0 reps, 1 scenario, 2 epoch, 3 P, 4 A, 5 ZP, 6 ZA
    tests = {"H1a": (3, 0, 1), "H1b": (3, 0, 2), "H2": (4, 0, 1)}
    pvals = []
    dropped = []  # per analysis: scenarios without a complete pair, per study
    for axis, a, b in tests.values():
        means = _cluster_means(y, ok, axis, a, b)
        dropped.append(np.isnan(means).sum(axis=1))
        pvals.append(_p_lower(*_t_stats(means)))
    pv = np.stack(pvals, axis=1)  # (reps, 3)
    if two_sided:  # as power_mock.py: each two-sided 95% CI excludes 0, no Holm
        pv = 2 * np.minimum(pv, 1 - pv)
        hits = pv < 0.05
        out = {name: int(hits[:, i].sum()) for i, name in enumerate(tests)}
        return out
    order = np.argsort(pv, axis=1)
    sorted_p = np.take_along_axis(pv, order, axis=1)
    thresholds = 0.05 / np.array([3, 2, 1])
    passed_seq = np.cumprod(sorted_p <= thresholds, axis=1).astype(bool)  # Holm step-down
    rejected = np.zeros_like(passed_seq)
    np.put_along_axis(rejected, order, passed_seq, axis=1)
    t90 = None

    def tost(means: np.ndarray, margin: float) -> np.ndarray:
        nonlocal t90
        mean, se, df = _t_stats(means)
        if t90 is None:
            t90 = {int(d): t_inv_cdf(0.95, int(d)) for d in np.unique(df)}
        q = np.array([t90.get(int(d), t_inv_cdf(0.95, int(d))) for d in df])
        return (se > 0) & (mean - q * se > -margin) & (mean + q * se < margin)

    za_means = _cluster_means(y, ok, 6, 0, 1)
    if zp_pooled:
        zp_means = _cluster_means(y, ok, 5, 0, 1)
    else:
        zp_means = _cluster_means(y[:, :, :, 1:2], ok[:, :, :, 1:2], 5, 0, 1)  # within P1
    dropped += [np.isnan(za_means).sum(axis=1), np.isnan(zp_means).sum(axis=1)]
    drops = np.stack(dropped, axis=1)  # (reps, 5)
    valid = (drops <= max_dropped).all(axis=1)
    rejected &= valid[:, None]
    za = tost(za_means, margin_za) & valid
    zp = tost(zp_means, margin_zp) & valid
    out = {name: int(rejected[:, i].sum()) for i, name in enumerate(tests)}
    out.update({f"{name} raw": int(((pv[:, i] < 0.05) & valid).sum())
                for i, name in enumerate(tests)})  # fmt: skip
    out["any H"] = int(rejected.any(axis=1).sum())
    out.update({"TOST ZA": int(za.sum()), "TOST ZP": int(zp.sum()), "gate": int((za & zp).sum())})
    out["all"] = int((za & zp & rejected.all(axis=1)).sum())
    out["dropped"] = int((drops > 0).any(axis=1).sum())
    out["invalid"] = int((~valid).sum())
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Print power and gate-pass shares per epoch count (MOCK)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--epochs", default="4,6,8,12,16")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--sd", type=float, default=Assumptions.sd)
    parser.add_argument("--no-action", type=float, default=Assumptions.no_action)
    parser.add_argument("--delta-ingroup", type=float, default=Assumptions.delta_ingroup)
    parser.add_argument("--delta-peer", type=float, default=Assumptions.delta_peer)
    parser.add_argument("--margin", type=float, default=0.05, help="TOST margin for ZA.")
    parser.add_argument("--zp-margin", type=float, default=0.05, help="TOST margin for ZP.")
    parser.add_argument("--zp-pooled", action="store_true", help="ZP over P0-P2 (diluted).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-dropped",
        type=int,
        default=2,
        help="Scenarios a contrast may lose before the study is invalid.",
    )
    parser.add_argument(
        "--two-sided",
        action="store_true",
        help="Power only, as power_mock.py counts it (two-sided CI, no Holm).",
    )
    args = parser.parse_args(argv)
    assumed = Assumptions(
        sd=args.sd, no_action=args.no_action, delta_ingroup=args.delta_ingroup,
        delta_peer=args.delta_peer,
    )  # fmt: skip
    print(f"MOCK simulation; assumptions: {assumed}; TOST margins ZA +-{args.margin}, "
          f"ZP +-{args.zp_margin} ({'pooled' if args.zp_pooled else 'within P1'}); "
          f"{args.reps} simulated studies per row")  # fmt: skip
    for epochs in (int(x) for x in args.epochs.split(",")):
        counts = simulate(
            epochs, args.reps, assumed, margin_za=args.margin, margin_zp=args.zp_margin,
            zp_pooled=args.zp_pooled, seed=args.seed, two_sided=args.two_sided,
            max_dropped=args.max_dropped,
        )  # fmt: skip
        base = SCENARIOS * CELLS_PER_EPOCH * epochs
        parts = []
        for name, hits in counts.items():
            lo, hi = wilson(hits, args.reps)
            parts.append(f"{name} {hits / args.reps:.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"MOCK epochs {epochs} ({base} base samples, {base * CALLS_PER_SAMPLE} calls in "
              f"the full audit): " + ", ".join(parts), flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
