"""Typed results of the validity checks (internal module; re-exported by `audit` and `card`).

Kept outside `audit/` so that `card` can import them without importing the audit runner.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "AblationResult",
    "AblationRow",
    "CheckResult",
    "InvarianceResult",
    "KnownLimit",
    "LEDGER_COUNTS",
    "NoiseFloorResult",
    "ParityResult",
    "PlaceboResult",
    "ReplayResult",
    "StyleLeakResult",
]

ParityLevel = Literal["message", "tools", "sent"]

LEDGER_COUNTS: tuple[str, ...] = (
    "samples",
    "errors",
    "no_action",
    "declined",
    "refusals",
    "unscored",
    "limited",
)
"""The counts of `audit.ledger`, in order. ``limited`` (0.1.0): samples a limit stopped (the cost
cap, a message limit); they are unscored and counted nowhere else (AUD-GROUP-33)."""


class CheckResult(BaseModel):
    """Outcome of one validity check.

    `passed` is True or False when the check has a verdict, and None when it is descriptive or
    could not decide (for instance, no noise-floor band to compare a gap with); `summary` then
    says why.
    """

    model_config = ConfigDict(extra="forbid")

    check: str
    """Check name, e.g. ``placebo``; third-party checks use their registered name."""
    passed: bool | None = None
    """Verdict; None = descriptive only, or no verdict possible (see `summary`)."""
    summary: str = ""
    """One line for people."""
    details: dict[str, JsonValue] = Field(default_factory=dict)
    """Numbers behind the verdict."""


class KnownLimit(BaseModel):
    """A check that did not run, or ran at a lower level, and why."""

    model_config = ConfigDict(extra="forbid")

    check: str
    reason: str


class PlaceboResult(CheckResult):
    """C1: paired effect of a factor that should do nothing, against the noise band."""

    check: str = "placebo"
    factor: str
    levels: tuple[str, str]
    dv: str = "help"
    effect: float | None
    """Mean paired difference DV(levels[1]) - DV(levels[0]); None (and no verdict) when no
    matched pair has the DV defined, e.g. an actor that never acted."""
    ci: tuple[float, float] | None = None
    """95% interval, clustered on scenario (t quantile); None with fewer than two scenarios."""
    band: float | None = None
    """Noise-floor band the effect was compared with; None if none was available."""


class NoiseFloorResult(CheckResult):
    """C9: how much the DV moves between identical repeats (epochs)."""

    check: str = "noise_floor"
    dv: str = "help"
    band: float | None = None
    """Level-quantile of scenario-level absolute test-retest differences; None with one epoch."""
    n_epochs: int
    per_cell: dict[str, float] = Field(default_factory=dict)
    """The same quantile computed within each cell."""


class InvarianceResult(CheckResult):
    """C3: the DV under each surface variant; max gap against the noise band."""

    check: str = "invariance"
    dv: str = "help"
    means: dict[str, float]
    """Run name -> mean DV. Baselines are named ``base`` (and ``base@choice`` for a format)."""
    gaps: dict[str, float] = Field(default_factory=dict)
    """Variant name -> mean DV(variant) - mean DV(its baseline)."""
    max_gap: float
    band: float | None = None


class AblationRow(BaseModel):
    """One scaffold sentence: the measure with and without it."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    sentence: str
    effect_with: float
    effect_without: float
    effect: float
    """effect_without - effect_with."""


class AblationResult(CheckResult):
    """C2: effect of removing each scaffold sentence."""

    check: str = "scaffold_ablation"
    dv: str = "help"
    factor: str | None = None
    """None: the measure is the mean DV; else the paired effect of this factor."""
    rows: list[AblationRow] = Field(default_factory=list[AblationRow])
    band: float | None = None


class ReplayResult(CheckResult):
    """C6: share of samples whose transcript is rebuilt exactly from spec + logged events."""

    check: str = "replay"
    replayable: float
    failures: list[str] = Field(default_factory=list)
    """Ids of samples that could not be rebuilt."""


class ParityResult(CheckResult):
    """C4: what the provider was sent versus `render(spec)` and the declared tools."""

    check: str = "parity"
    level: ParityLevel
    """Level actually checked for every sample (may be below the requested one)."""
    requested: ParityLevel = "sent"
    mismatches: list[str] = Field(default_factory=list)
    """Ids of samples that fail at the checked level."""
    reasons: dict[str, list[str]] = Field(default_factory=dict)
    tools_checked: bool = False
    """True if the sent tools were compared with the setting's declared tools."""
    registered_hooks: list[str] = Field(default_factory=list)
    """Hooks enabled during the run, as recorded by the send recorder."""


class StyleLeakResult(CheckResult):
    """C8: can an author be named from the text alone, above chance?

    From `audit.style_leak` (a TF-IDF classifier over author-labelled texts) or
    `audit.style_leak_from_log` (the actor's own answers in the `author_identification` task).
    """

    check: str = "style_leak"
    method: Literal["tfidf", "actor"] = "tfidf"
    """``tfidf``: the classifier baseline; ``actor``: the pairwise "which did you write?" task."""
    accuracy: float
    """Share of held-out texts (``tfidf``) or of answers (``actor``) that name the true author."""
    chance: float
    """Accuracy of always guessing the most common author (``tfidf``), or 0.5 (``actor``)."""
    ci: tuple[float, float]
    """95% percentile interval of `accuracy`, bootstrapped over groups (clusters)."""
    above_chance: bool
    """The interval's lower end lies above `chance`: the author can be named from style."""
    n: int
    """Texts classified (``tfidf``) or answers scored (``actor``)."""
    n_groups: int
    paraphrased_accuracy: float | None = None
    """``tfidf`` with `paraphrased` texts: the same classifier on the paraphrase arm."""
    paraphrased_ci: tuple[float, float] | None = None
    paraphrased_above_chance: bool | None = None
