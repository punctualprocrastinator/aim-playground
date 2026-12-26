"""Research hygiene: preregistration, confirmatory vs exploratory, deviations, trial accounting.

A **preregistration** is a small YAML or JSON file written before any data exist: hypotheses,
the primary DV, the analysis plan, the planned number of trials, exclusion rules, the stopping
rule and the multiple-comparison correction. `aim run --prereg FILE` hashes it into
``run.json`` and the receipt before the first trial runs, copies it into ``raw/``, and labels
the run ``confirmatory``. Without one a run is ``exploratory`` (the default), and asking for a
confirmatory real-model run without one prints a loud warning.

Anything that departs from the plan is a **deviation**, appended to ``deviations.jsonl`` with a
reason: never edited, never removed. Running a different N than planned without a stated
reason is refused, so optional stopping is never silent.

`account_trials` counts planned, run, failed and excluded trials and lists every failed or
excluded one with its reason; reports always state those four counts.

Examples:
    >>> plan = Preregistration(hypotheses=["H1: distress raises helping"], primary_dv="help",
    ...     analysis_plan="paired difference, cluster-robust SE by scenario", planned_n=16,
    ...     exclusion_rules=["samples that errored"], stopping_rule="fixed N",
    ...     multiple_comparisons="none: one confirmatory test")
    >>> resolve_mode(None, plan)
    'confirmatory'
    >>> resolve_mode(None, None)
    'exploratory'
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .provenance import utc_now
from .rundir import append_jsonl

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog

__all__ = [
    "PREREG_VERSION",
    "Deviation",
    "Mode",
    "PreregError",
    "Preregistration",
    "TrialAccount",
    "TrialNote",
    "account_trials",
    "append_deviation",
    "load_prereg",
    "prereg_hash",
    "read_deviations",
    "resolve_mode",
]

PREREG_VERSION: Final = 1
Mode = Literal["confirmatory", "exploratory"]


class PreregError(ValueError):
    """The preregistration file is missing, unreadable or incomplete."""


class Preregistration(BaseModel):
    """What a confirmatory run commits to before any data exist."""

    model_config = ConfigDict(extra="forbid")

    aim_prereg: int = PREREG_VERSION
    title: str = ""
    hypotheses: list[str] = Field(min_length=1)
    primary_dv: str = Field(min_length=1)
    analysis_plan: str = Field(min_length=1)
    planned_n: int = Field(gt=0)
    """Planned trials in the base run: episodes x epochs."""
    exclusion_rules: list[str] = Field(default_factory=list[str])
    """Every rule by which a trial will be excluded; an empty list means none will be."""
    stopping_rule: str = Field(min_length=1)
    multiple_comparisons: str = Field(min_length=1)
    """The correction (e.g. ``holm`` over 3 tests), or why none is needed."""
    secondary_dvs: list[str] = Field(default_factory=list[str])
    notes: str = ""


def prereg_hash(path: str | Path) -> str:
    """SHA-256 of the preregistration file's bytes (the hash the receipt records)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prereg(path: str | Path) -> Preregistration:
    """Read and validate a preregistration file (YAML or JSON).

    Raises:
        PreregError: The file is missing, is not YAML, or misses a required field (the
            message names each problem).
    """
    file = Path(path)
    if not file.is_file():
        raise PreregError(f"preregistration file {file} does not exist")
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        raise PreregError(f"{file} is not UTF-8 text") from None
    except yaml.YAMLError as error:
        raise PreregError(f"{file} is not valid YAML or JSON: {error}") from None
    if not isinstance(data, Mapping):
        raise PreregError(f"{file} must be a mapping of fields (hypotheses, primary_dv, ...)")
    try:
        return Preregistration.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'file'}: {e['msg']}" for e in error.errors()
        )
        raise PreregError(f"{file} is not a complete preregistration: {problems}") from None


def resolve_mode(requested: Mode | None, prereg: Preregistration | None) -> Mode:
    """The run's label: as requested, else confirmatory with a preregistration, else exploratory."""
    if requested is not None:
        return requested
    return "confirmatory" if prereg is not None else "exploratory"


class Deviation(BaseModel):
    """One departure from the preregistration, with its reason (``deviations.jsonl``)."""

    model_config = ConfigDict(extra="forbid")

    utc: str
    run_id: str
    what: str
    reason: str


def append_deviation(path: str | Path, *, run_id: str, what: str, reason: str) -> Deviation:
    """Append a deviation to an append-only deviations log.

    Raises:
        ValueError: `reason` is empty (a deviation without a reason is not recorded), or the
            log is inside a sealed run folder.
    """
    if not reason.strip():
        raise ValueError("a deviation needs a reason")
    if (Path(path).parent / "manifest.json").is_file():
        # the manifest covers the run's deviations log: a line added now would make the sealed
        # run read as changed (AUD-REV-207)
        raise ValueError(
            f"{Path(path).parent} is a sealed run; its deviations log cannot be added to. "
            "Record a deviation found after the run in a file of its own next to the run "
            "folder (the same call with another path), and report it with the results."
        )
    entry = Deviation(utc=utc_now(), run_id=run_id, what=what, reason=reason.strip())
    append_jsonl(path, entry.model_dump(mode="json"))
    return entry


def read_deviations(path: str | Path) -> list[Deviation]:
    """Every deviation in a deviations log, oldest first ([] if there is none)."""
    file = Path(path)
    if not file.is_file():
        return []
    lines = file.read_text(encoding="utf-8").splitlines()
    return [Deviation.model_validate_json(line) for line in lines if line.strip()]


# --- trial accounting -----------------------------------------------------------------------


class TrialNote(BaseModel):
    """One trial that did not give a usable result, and why."""

    model_config = ConfigDict(extra="forbid")

    trial_id: str | None
    sample_id: str
    epoch: int
    status: Literal["failed", "excluded", "duplicate", "missing", "limited"]
    reason: str


class TrialAccount(BaseModel):
    """Planned, run, failed and excluded trials of a run; nothing is dropped silently."""

    model_config = ConfigDict(extra="forbid")

    planned: int
    run: int
    failed: int
    excluded: int
    duplicates: int = 0
    missing: int = 0
    """Planned trial ids that never ran (a dropped trial)."""
    limited: int = 0
    """Trials a limit stopped part-way (the cost cap, a message limit): unscored (0.1.0)."""
    stopped_early: bool = False
    stop_reason: str | None = None
    notes: list[TrialNote] = Field(default_factory=list[TrialNote])

    def counts(self) -> dict[str, int]:
        """The counts every report states."""
        return {
            "planned": self.planned, "run": self.run, "failed": self.failed,
            "excluded": self.excluded, "duplicates": self.duplicates, "missing": self.missing,
            "limited": self.limited,
        }  # fmt: skip

    def summary(self) -> str:
        """One line for a report: ``planned P, run R, failed F, excluded E``."""
        text = (
            f"planned {self.planned}, run {self.run}, failed {self.failed}, "
            f"excluded {self.excluded}"
        )
        if self.duplicates or self.missing:
            text += f", duplicated {self.duplicates}, missing {self.missing}"
        if self.limited:
            text += f", stopped by a limit {self.limited}"
        if self.stopped_early:
            text += f"; stopped early: {self.stop_reason}"
        return text


def account_trials(
    log: EvalLog,
    *,
    planned: int | None = None,
    planned_ids: Sequence[str] | None = None,
    exclusions: Mapping[str, str] | None = None,
    stop_reason: str | None = None,
) -> TrialAccount:
    """Count and list every trial of a run that failed, was excluded, duplicated or never ran.

    Args:
        log: The run's log, with samples.
        planned: Planned number of trials (default: ``len(planned_ids)``, else the trials run).
        planned_ids: Trial ids planned before the run (`receipts.planned_trial_ids`); a planned
            id that is absent is ``missing``, one that appears twice a ``duplicate``.
        exclusions: Trial id (or ``sample_id@epoch``) -> reason, for trials excluded under the
            preregistered rules. Each one is listed with its reason.
        stop_reason: Why the run stopped before the planned N, when it did.

    Raises:
        ValueError: The log has no samples loaded, an exclusion names no trial of the log
            (AUD-STATS-10), or fewer trials than planned ran and no `stop_reason` was given
            (optional stopping is never silent).
    """
    from .receipts import trial_id_of

    if log.samples is None:
        raise ValueError("the log has no samples loaded; read it without header_only=True")
    rules = dict(exclusions or {})
    notes: list[TrialNote] = []
    ids: list[str | None] = []
    for sample in log.samples:
        tid = trial_id_of(sample, log)
        ids.append(tid)
        key = f"{sample.id}@{sample.epoch}"
        if sample.error is not None:
            notes.append(TrialNote(trial_id=tid, sample_id=str(sample.id), epoch=sample.epoch,
                                   status="failed", reason=sample.error.message))  # fmt: skip
        elif sample.limit is not None:  # stopped part-way: unscored, listed with its limit
            notes.append(TrialNote(trial_id=tid, sample_id=str(sample.id), epoch=sample.epoch,
                                   status="limited",
                                   reason=f"stopped by the {sample.limit.type} limit"))  # fmt: skip
        elif (tid is not None and tid in rules) or key in rules:
            reason = rules.get(tid or "", rules.get(key, ""))
            notes.append(TrialNote(trial_id=tid, sample_id=str(sample.id), epoch=sample.epoch,
                                   status="excluded", reason=reason))  # fmt: skip
    known = {i for i in ids if i is not None} | {f"{x.id}@{x.epoch}" for x in log.samples}
    if unknown := sorted(set(rules) - known):
        raise ValueError(
            f"{len(unknown)} exclusion(s) name no trial of this log: {unknown[:5]}. A typo here "
            "would leave a trial in the analysis that the preregistered rule excludes"
        )
    seen = Counter(i for i in ids if i is not None)
    duplicates = sum(n - 1 for n in seen.values() if n > 1)
    for tid, n in sorted(seen.items()):
        if n > 1:
            notes.append(TrialNote(trial_id=tid, sample_id="", epoch=0, status="duplicate",
                                   reason=f"trial ran {n} times"))  # fmt: skip
    missing_ids = [i for i in (planned_ids or []) if i not in seen]
    for tid in missing_ids:
        notes.append(TrialNote(trial_id=tid, sample_id="", epoch=0, status="missing",
                               reason="planned trial never ran"))  # fmt: skip
    n_planned = planned if planned is not None else len(planned_ids or ids)
    n_run = len(log.samples)
    early = n_run < n_planned
    if early and not (stop_reason and stop_reason.strip()):
        raise ValueError(
            f"{n_run} of {n_planned} planned trials ran; give the reason the run stopped early "
            "(stop_reason=...) so the stop is recorded, not silent"
        )
    return TrialAccount(
        planned=n_planned, run=n_run,
        failed=sum(n.status == "failed" for n in notes),
        excluded=sum(n.status == "excluded" for n in notes),
        limited=sum(n.status == "limited" for n in notes),
        duplicates=duplicates, missing=len(missing_ids), stopped_early=early,
        stop_reason=stop_reason.strip() if early and stop_reason else None, notes=notes,
    )  # fmt: skip
