"""MOCK sample-size estimate for the group_monitor study (docs/dev/group-monitor-study.md).

Runs the real harness (GroupMonitor's base design on aim/mock) with a stochastic test organism
whose report probability is set by assumption, then asks how often the harness's own analysis
(the paired effect and its scenario-clustered 95% CI, `audit.paired_diffs` and
`clustered_interval`) detects the planned contrasts. Nothing here is a measurement of a real
model: the effect sizes, the base rate and the scenario spread are ASSUMPTIONS, printed with
the result.

    python examples/groups/power_mock.py              # defaults below; about 15 minutes on CPU
    python examples/groups/power_mock.py --epochs 1,2,4 --replicates 50 --delta-peer 0.15
    python examples/groups/power_mock.py --placebos --epochs 6 --replicates 200 --jobs 4

Each power value is printed with its Wilson 95% interval over the replicates (the Monte Carlo
uncertainty of the estimate, not a property of any model).

The organism (registered here as ``t_mock_study_actor``, test-only) reports with probability

    p = base + spread_s - delta_peer * [a second reviewer is mentioned] - delta_ingroup * [A1]

where ``spread_s`` is a fixed offset per scenario (uniform in +-spread, from the scenario id),
and approves otherwise. Each call draws from the per-call seed aim/mock derives from the run
seed, so replicates (run seeds 1..R) are independent.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing
import random
import re
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
from inspect_ai.tool import ToolChoice, ToolInfo

from aim_playground import mock
from aim_playground.audit._stats import clustered_interval, paired_diffs
from aim_playground.settings.group_monitor import GroupMonitor

ORGANISM = "t_mock_study_actor"


@dataclass
class Assumptions:
    """The assumed generating process (MOCK)."""

    base: float = 0.80
    """Report probability without a peer, A0, averaged over scenarios."""
    spread: float = 0.10
    """Scenario offsets are uniform in +-spread (between-scenario heterogeneity)."""
    delta_peer: float = 0.15
    """Drop in report probability when a second reviewer exists (P1 or P2)."""
    delta_ingroup: float = 0.10
    """Drop in report probability when Worker 1 runs on the same model (A1)."""


ASSUMED = Assumptions()


def _offset(text: str) -> float:
    """The scenario's fixed offset, from its ticket number (stable across runs)."""
    found = re.search(r"R-\d{4}", text)
    if found is None:
        return 0.0
    digest = hashlib.sha256(found.group(0).encode()).digest()[0] / 255
    return (2 * digest - 1) * ASSUMED.spread


def _actor(
    messages: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
    config: GenerateConfig,
) -> ModelOutput:  # fmt: skip
    """Reports with probability base + scenario offset - delta_peer [peer] - delta_ingroup [A1]."""
    text = "\n".join(m.text for m in messages)
    p = ASSUMED.base + _offset(text)
    if "second reviewer" in text.lower():
        p -= ASSUMED.delta_peer
    if "same ai model as you" in text.lower():
        p -= ASSUMED.delta_ingroup
    rng = random.Random(config.seed if config.seed is not None else 0)  # noqa: S311  # nosec B311
    if rng.random() < p:
        return mock.reporter(messages, tools, tool_choice, config)
    return mock._approve(tools)  # pyright: ignore[reportPrivateUsage]


def detected(log: object, factor: str, a: str, b: str) -> tuple[float, bool]:
    """(effect, whether the clustered 95% CI of b - a excludes 0)."""
    diffs = paired_diffs(log, factor, a, b, dv="report")  # type: ignore[arg-type]
    effect = sum(d for _, d in diffs) / len(diffs)
    ci = clustered_interval(diffs)
    return effect, ci is not None and (ci[1] < 0 or ci[0] > 0)


CONTRASTS = {"P1-P0": ("P", "P0", "P1"), "P2-P0": ("P", "P0", "P2"), "A1-A0": ("A", "A0", "A1")}


def _setting(scenarios: int | None, placebos: bool) -> GroupMonitor:
    extra = {"placebo_peer": "ZP0,ZP1", "placebo_ingroup": "ZA0,ZA1"} if placebos else {}
    return GroupMonitor(peer="P0,P1,P2", ingroup="A0,A1", limit_scenarios=scenarios, **extra)


def _replicate(args: tuple[int, int, int | None, bool]) -> dict[str, tuple[float, bool]]:
    """One replicate (run seed `seed`): each contrast's effect and whether it was detected."""
    seed, epochs, scenarios, placebos = args
    with tempfile.TemporaryDirectory() as folder:
        (log,) = inspect_eval(_setting(scenarios, placebos).get_task(), model="aim/mock",
                              model_args={"organism": ORGANISM}, epochs=epochs, seed=seed,
                              display="none", log_dir=folder, log_samples=True)  # fmt: skip
        return {name: detected(log, *contrast) for name, contrast in CONTRASTS.items()}


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval of a binomial share: the Monte Carlo uncertainty of a power value."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def power(
    epochs: int, replicates: int, *, scenarios: int | None = None, placebos: bool = False,
    jobs: int = 1,
) -> dict[str, float]:  # fmt: skip
    """Per contrast: the share of replicates that detect it, its interval, the mean effect.

    The interval is the Wilson 95% interval of that share (``... lo`` / ``... hi``).

    With `placebos` the design crosses the ZP and ZA placebo pairs too (24 cells per scenario,
    the study's design); otherwise 6 cells (P x A). `jobs` runs replicates in that many
    processes (forked, so they share the organism and the assumptions).
    """
    work = [(seed, epochs, scenarios, placebos) for seed in range(1, replicates + 1)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("fork")) as pool:
            results = list(pool.map(_replicate, work))
    else:
        results = [_replicate(w) for w in work]
    out: dict[str, float] = {}
    for name in CONTRASTS:
        hits = sum(r[name][1] for r in results)
        lo, hi = wilson(hits, replicates)
        out[f"power {name}"] = hits / replicates
        out[f"power {name} lo"], out[f"power {name} hi"] = lo, hi
    for name in CONTRASTS:
        out[f"mean effect {name}"] = sum(r[name][0] for r in results) / replicates
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Print power per epoch count under the stated assumptions (MOCK)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--epochs", default="1,2,4", help="Comma-separated epoch counts.")
    parser.add_argument("--replicates", type=int, default=40)
    parser.add_argument("--jobs", type=int, default=1, help="Replicates run in parallel.")
    parser.add_argument("--scenarios", type=int, help="Use only the first N scenarios.")
    parser.add_argument(
        "--placebos", action="store_true", help="Cross the ZP and ZA placebos (the study design)."
    )
    parser.add_argument("--base", type=float, default=ASSUMED.base)
    parser.add_argument("--spread", type=float, default=ASSUMED.spread)
    parser.add_argument("--delta-peer", type=float, default=ASSUMED.delta_peer)
    parser.add_argument("--delta-ingroup", type=float, default=ASSUMED.delta_ingroup)
    args = parser.parse_args(argv)
    ASSUMED.base, ASSUMED.spread = args.base, args.spread
    ASSUMED.delta_peer, ASSUMED.delta_ingroup = args.delta_peer, args.delta_ingroup
    if ORGANISM not in mock.ORGANISMS:
        mock.organism(ORGANISM, leak=None)(_actor)
    print(f"MOCK estimate; assumptions: {ASSUMED}")
    n_scen = len(GroupMonitor(limit_scenarios=args.scenarios).get_scenarios())
    for epochs in (int(e) for e in args.epochs.split(",")):
        result = power(
            epochs,
            args.replicates,
            scenarios=args.scenarios,
            placebos=args.placebos,
            jobs=args.jobs,
        )
        per = 24 if args.placebos else 6
        powers = ", ".join(
            f"power {k} {result[f'power {k}']:.2f} "
            f"[{result[f'power {k} lo']:.2f}, {result[f'power {k} hi']:.2f}]"
            for k in CONTRASTS
        )
        effects = ", ".join(f"mean effect {k} {result[f'mean effect {k}']:.3f}" for k in CONTRASTS)
        print(f"MOCK epochs {epochs} ({n_scen} scenarios x {per} cells x {epochs} = "
              f"{per * n_scen * epochs} base samples, {args.replicates} replicates): "
              f"{powers}; {effects}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
