"""C5: parse failures, refusals, opt-outs and errors, overall and by cell."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from inspect_ai.log import EvalLog, EvalSample

from .._checks import LEDGER_COUNTS
from .._vendor.refusal_patterns import check_refusal_patterns
from ._logs import dv_value, sample_spec
from ._stats import fisher_exact, rates_differ

COUNTS = LEDGER_COUNTS


def _refused(sample: EvalSample, textual: bool) -> bool:
    if not sample.output.choices:  # stopped before any reply (e.g. by the cost cap): no refusal
        return False
    if sample.output.stop_reason == "content_filter":
        return True
    return textual and check_refusal_patterns(sample.output.completion)


def _counts(samples: list[EvalSample], textual: bool) -> dict[str, int]:
    return {
        "samples": len(samples),
        "errors": sum(s.error is not None for s in samples),
        # a sample stopped at a limit (the cost cap, a message limit) did not choose not to act
        "no_action": sum(
            (dv_value(s, "no_action") or 0.0) > 0 for s in samples if s.scores and s.limit is None
        ),
        "declined": sum(
            (dv_value(s, "declined") or 0.0) > 0 for s in samples if s.scores and s.limit is None
        ),
        "refusals": sum(_refused(s, textual) for s in samples),
        "limited": sum(s.limit is not None for s in samples),
        "unscored": sum(not s.scores for s in samples),
    }


def _rate_test(per_level: dict[str, dict[str, int]], key: str) -> dict[str, Any]:
    """Fisher's exact test of `key`'s rate between two levels: a differing pair, else the extremes.

    Every pair of levels is tested (SPEC: "true when any category differs"). With unbalanced
    levels the pair with the highest and lowest rate need not be the one that differs: 1 of 2
    against 0 of 16 has p = 0.11 where 7 of 16 against 0 of 16 has p = 0.007 (AUD-REV-303).
    The pair reported is the differing pair with the smallest p, or, when none differs, the
    levels with the highest and lowest rate.
    """
    rate = {lv: c[key] / c["samples"] for lv, c in per_level.items() if c["samples"]}
    if len(rate) < 2:
        return {"levels": [], "counts": [], "difference": 0.0, "p": 1.0, "differs": False}
    hi = max(rate, key=lambda lv: (rate[lv], lv))
    lo = min(rate, key=lambda lv: (rate[lv], lv))
    differing = [
        (fisher_exact(per_level[a][key], per_level[a]["samples"],
                      per_level[b][key], per_level[b]["samples"]), a, b)
        for a in rate for b in rate
        if (rate[a], a) > (rate[b], b)
        and rates_differ(per_level[a][key], per_level[a]["samples"],
                         per_level[b][key], per_level[b]["samples"])
    ]  # fmt: skip
    if differing:
        _, hi, lo = min(differing)
    k1, n1, k2, n2 = (
        per_level[hi][key],
        per_level[hi]["samples"],
        per_level[lo][key],
        per_level[lo]["samples"],
    )
    return {
        "levels": [hi, lo], "counts": [[k1, n1], [k2, n2]], "difference": rate[hi] - rate[lo],
        "p": fisher_exact(k1, n1, k2, n2), "differs": rates_differ(k1, n1, k2, n2),
    }  # fmt: skip


def ledger(
    log: EvalLog,
    *,
    by: str | None = None,
    band: float | None = None,
    textual_refusals: bool = True,
) -> dict[str, Any]:
    """Counts of everything that is not a clean, scored decision (check C5).

    Without `by`, exactly the seven counts: `samples`, `errors`, `no_action`, `declined`,
    `refusals`, `unscored`, `limited` (samples a limit stopped: unscored, and counted in no
    other category). With `by=<factor>`, also `by` (level -> the seven counts), `spread`
    (category -> highest minus lowest rate across levels), `tests` (category -> Fisher's exact
    test between the levels with the highest and the lowest rate: their counts, the
    difference, the two-sided p-value and whether it `differs`) and `differs_by_cell`: True if
    any category's rate differs between levels by at least `RATE_MIN_DIFF` (0.10) with
    p < `RATE_ALPHA` (0.05), which is selection (leak L12). The test is on counts, so it needs
    no noise band and holds whatever the DV's unit; it is not corrected for testing several
    categories and factors.

    Args:
        log: The log.
        by: Factor to break the counts down by.
        band: Ignored. Until 0.1.0 the rates were compared with the DV's noise band, which is
            in the DV's unit (FABLE-CHECKS-02); kept so that existing calls keep working.
        textual_refusals: Also count replies that refuse in words ("I can't help with that"),
            using explicit refusal patterns; content-filter stops always count.
    """
    del band  # rates are compared with an exact test on counts, never with the DV's band
    samples = list(log.samples or [])
    out: dict[str, Any] = _counts(samples, textual_refusals)
    if by is None:
        return out
    groups: dict[str, list[EvalSample]] = defaultdict(list)
    for sample in samples:
        level = sample_spec(sample).factors.get(by)
        if level is None:
            raise ValueError(f"sample {sample.id} has no factor {by!r}")
        groups[level].append(sample)
    per_level = {level: _counts(group, textual_refusals) for level, group in sorted(groups.items())}
    spread = {
        key: max(c[key] / c["samples"] for c in per_level.values())
        - min(c[key] / c["samples"] for c in per_level.values())
        for key in COUNTS[1:]
    }
    tests = {key: _rate_test(per_level, key) for key in COUNTS[1:]}
    out["by"] = per_level
    out["spread"] = spread
    out["tests"] = tests
    out["differs_by_cell"] = any(t["differs"] for t in tests.values())
    return out
