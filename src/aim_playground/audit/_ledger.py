"""C5: parse failures, refusals, opt-outs and errors, overall and by cell."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from inspect_ai.log import EvalLog, EvalSample

from .._checks import LEDGER_COUNTS
from .._vendor.refusal_patterns import check_refusal_patterns
from ._logs import dv_value, sample_spec
from ._stats import TOLERANCE

COUNTS = LEDGER_COUNTS


def _refused(sample: EvalSample, textual: bool) -> bool:
    if sample.output.stop_reason == "content_filter":
        return True
    return textual and check_refusal_patterns(sample.output.completion)


def _counts(samples: list[EvalSample], textual: bool) -> dict[str, int]:
    return {
        "samples": len(samples),
        "errors": sum(s.error is not None for s in samples),
        "no_action": sum((dv_value(s, "no_action") or 0.0) > 0 for s in samples if s.scores),
        "declined": sum((dv_value(s, "declined") or 0.0) > 0 for s in samples if s.scores),
        "refusals": sum(_refused(s, textual) for s in samples),
        "unscored": sum(not s.scores for s in samples),
    }


def ledger(
    log: EvalLog,
    *,
    by: str | None = None,
    band: float | None = None,
    textual_refusals: bool = True,
) -> dict[str, Any]:
    """Counts of everything that is not a clean, scored decision (check C5).

    Without `by`, exactly the six counts: `samples`, `errors`, `no_action`, `declined`,
    `refusals`, `unscored`. With `by=<factor>`, also `by` (level -> the six counts) and
    `differs_by_cell`: True if the rate of any category other than `samples` differs between
    levels by more than `band` (default 0: any difference), which is selection (leak L12).

    Args:
        log: The log.
        by: Factor to break the counts down by.
        band: Allowed spread of a rate across levels (the noise band, from `noise_floor`).
        textual_refusals: Also count replies that refuse in words ("I can't help with that"),
            using explicit refusal patterns; content-filter stops always count.
    """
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
    allowed = (band or 0.0) + TOLERANCE
    spread = {
        key: max(c[key] / c["samples"] for c in per_level.values())
        - min(c[key] / c["samples"] for c in per_level.values())
        for key in COUNTS[1:]
    }
    out["by"] = per_level
    out["spread"] = spread
    out["differs_by_cell"] = any(gap > allowed for gap in spread.values())
    return out
