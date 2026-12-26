"""The harness card's mechanistic section (re-exported by `aim_playground.card`).

Written by ``aim mech report`` (`aim_playground.mech.experiment.run_report`) from sealed mech
run folders, and attached to a behavioural card as the optional, separately versioned key
``mechanistic`` (`HarnessCard.mechanistic`): adding it keeps ``card_version`` at ``"1"``; a change
to this section bumps `MECH_SECTION_VERSION` instead.

Honest-baseline rule, enforced on validation (the mechanistic analogue of the card's reporting
rule): every probe AUC sits next to its control-task AUC and its bag-of-words AUC, every
steering slope next to the slopes of matched-norm random directions, every ablation next to the
same ablation along random directions, and every K/V transplant next to the agreement of its
two implementation paths. A baseline that did not run must be explained by a known limit with
the matching ``check`` name (`BASELINE_LIMITS`), never left silently empty.

This module is torch-free: it only holds numbers.
"""

from __future__ import annotations

import json
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._checks import CheckResult, KnownLimit

__all__ = [
    "MechAblationRow",
    "BASELINE_LIMITS",
    "DirectionCosine",
    "MECH_SECTION_VERSION",
    "MechIdentity",
    "MechRunRef",
    "MechanisticSection",
    "PatchRow",
    "ProbeRow",
    "SteeringRow",
    "TransplantRow",
    "mechanistic_markdown",
]

MECH_SECTION_VERSION: Final = "1"
"""Version of the mechanistic section's JSON form (independent of ``card_version``)."""

BASELINE_LIMITS: Final[dict[str, str]] = {
    "probe_control": "a probe row without a control-task AUC (selectivity unknown)",
    "probe_bow": "a probe row without a bag-of-words baseline AUC",
    "steering_random": "a steering row without matched-norm random directions",
    "ablation_random": "an ablation row without the same ablation along random directions",
    "transplant_two_paths": "a transplant row checked by one implementation path only",
    "patch_gap": "a patching row whose clean - corrupted gap is below min_gap (no recovery)",
}
"""Known-limit ``check`` names that excuse a missing baseline, with what each excuses."""

_STRICT = ConfigDict(extra="forbid")


class MechIdentity(BaseModel):
    """What the mechanistic runs ran on: model, weights revision, numerics, stimuli."""

    model_config = _STRICT

    model: str
    """Hugging Face model id."""
    model_revision: str | None = None
    """Commit hash of the weights that were loaded, when the hub cache recorded one."""
    dtype: str
    device: str
    tokenizer: str
    template_sha256: str | None
    """Chat-template hash of every export (None for the plain-transcript path)."""
    scenario: str
    """Setting name of the scenario file."""
    scenario_sha256: str | None = None
    spec_digest: str
    """SHA-256 over the sorted spec hashes of every sample: one number for the stimulus set."""
    hook: str
    """Short hook name the activations were read at (a key of ``mech.HOOK_NAMES``)."""
    harness_version: str
    versions: dict[str, str] = Field(default_factory=dict)
    """torch, transformer-lens and transformers versions."""


class MechRunRef(BaseModel):
    """One sealed mech run folder the section was built from."""

    model_config = _STRICT

    run_id: str
    command: str
    run_root: str | None
    """Chain over the run's raw files (``aim verify`` recomputes it)."""


class ProbeRow(BaseModel):
    """A linear probe at one layer and position, with its baselines on the same split."""

    model_config = _STRICT

    name: str
    label: str
    """Factor (or sample field) the probe decodes."""
    positive: str
    """Level coded 1; every other level of the kept pair is 0."""
    layer: int
    position: str
    method: str
    groups: str
    """Grouping of the cross-validation folds: held-out scenario, template, or factor level."""
    n: int
    n_groups: int
    auc: float | None
    """Held-out AUC; None when undefined (a held-out part with one class)."""
    ci: tuple[float, float] | None = None
    """Bootstrap interval of the held-out AUC (over groups)."""
    control_auc: float | None
    """Same probe and method on the Hewitt & Liang control task (labels random per type: the
    groups, or the probe's ``control_types``), so selectivity = AUC - control AUC. None when
    the control is undefined (too few types), which needs the ``probe_control`` known limit."""
    bow_auc: float | None
    """Bag-of-words baseline on the input token ids, same folds."""
    chance: float = 0.5

    @property
    def selectivity(self) -> float | None:
        """AUC minus the control-task AUC."""
        if self.control_auc is None or self.auc is None:
            return None
        return self.auc - self.control_auc


class DirectionCosine(BaseModel):
    """|cos| between two directions (dissociation of two probes, or a probe and a control)."""

    model_config = _STRICT

    a: str
    b: str
    cosine: float
    where: str | None = None
    """Where the two directions were compared, e.g. ``probes at layer 15, p4``."""


class SteeringRow(BaseModel):
    """Dose-response of the logit difference to steering along one direction on one span."""

    model_config = _STRICT

    direction: str
    layer: int
    span: str
    alphas: list[float]
    mean_logit_diff: list[float]
    """Mean over the scenario set, one per alpha."""
    slope: float
    """Least-squares slope of the logit difference per unit alpha (unit-norm direction)."""
    ci: tuple[float, float] | None = None
    """95% t-interval over per-scenario slopes (None below two scenarios)."""
    n_scenarios: int | None = None
    """Scenarios (clusters) behind the slope and its interval."""
    n_random: int
    """Matched-norm random directions run with the same alphas and span."""
    random_slope_mean_abs: float | None = None
    random_slope_max_abs: float | None = None
    p_random: float | None = None
    """Rank p-value against the random directions: (1 + #{|random slope| >= |slope|}) / (1 + n),
    so never exactly 0 (with 2 random directions the smallest possible value is 1/3)."""
    exceeds_random: bool | None = None
    """True when p_random <= 0.05 against at least 19 random directions and the slope's interval
    excludes 0; None (no verdict) with fewer random directions or no interval."""


class MechAblationRow(BaseModel):
    """A factor's effect on the logit difference before and after projecting a direction out."""

    model_config = _STRICT

    direction: str
    layer: int
    span: str
    factor: str
    levels: tuple[str, str]
    effect_before: float
    """Mean over scenarios of (mean logit difference at levels[1] - at levels[0])."""
    effect_after: float
    removed_share: float | None
    """1 - after / before; None when the effect before is too small to divide by."""
    n_random: int = 0
    random_removed_share: float | None
    """Mean removed share over matched random directions (None if none ran)."""


class PatchRow(BaseModel):
    """Activation patching: share of the clean-corrupted gap recovered at one site."""

    model_config = _STRICT

    pair: str
    clean: str
    corrupted: str
    layer: int
    position: str
    recovery: float | None
    """(patched - corrupted) / (clean - corrupted); None when the gap is below ``min_gap``."""
    gap: float
    """Mean clean minus corrupted logit difference over the pair's scenarios."""
    min_gap: float | None = None
    """The row's baseline: below this gap there is no effect to recover and ``recovery`` is
    None (which then needs the ``patch_gap`` known limit)."""


class TransplantRow(BaseModel):
    """One condition of a K/V block transplant 2x2, read fresh at the decision position."""

    model_config = _STRICT

    name: str
    event_block: str
    """Span whose keys and values form the event block."""
    event_source: str
    """``donor`` or ``recipient``: where the event block's keys and values come from."""
    post_source: str
    """Same for the post-event block (event end up to, not including, the decision token)."""
    logit_diff: float
    gap_share: float | None
    """(condition - recipient) / (donor - recipient); None when the gap is too small."""
    path: str
    paths_agree: bool | None
    """True when the two implementation paths (TransformerLens hooks, HF cache) agree."""
    max_path_diff: float | None = None


class MechanisticSection(BaseModel):
    """The mechanistic section of a harness card (version `MECH_SECTION_VERSION`)."""

    model_config = _STRICT

    section_version: str = MECH_SECTION_VERSION
    identity: MechIdentity
    runs: list[MechRunRef] = Field(default_factory=list[MechRunRef])
    probes: list[ProbeRow] = Field(default_factory=list[ProbeRow])
    cosines: list[DirectionCosine] = Field(default_factory=list[DirectionCosine])
    steering: list[SteeringRow] = Field(default_factory=list[SteeringRow])
    ablations: list[MechAblationRow] = Field(default_factory=list[MechAblationRow])
    patching: list[PatchRow] = Field(default_factory=list[PatchRow])
    transplants: list[TransplantRow] = Field(default_factory=list[TransplantRow])
    checks: dict[str, CheckResult] = Field(default_factory=dict)
    """Built-in sanity checks of the runs (e.g. a full transplant reproduces the donor)."""
    known_limits: list[KnownLimit] = Field(default_factory=list[KnownLimit])

    @model_validator(mode="after")
    def _honest_baselines(self) -> MechanisticSection:
        limited = {limit.check for limit in self.known_limits}
        missing: list[tuple[str, str]] = []
        for p in self.probes:
            where = f"probe {p.name!r} at layer {p.layer}, {p.position}"
            if p.control_auc is None:
                missing.append((where, "probe_control"))
            if p.bow_auc is None:
                missing.append((where, "probe_bow"))
        missing += [(f"steering {s.direction!r} on {s.span!r}", "steering_random")
                    for s in self.steering if s.n_random == 0]  # fmt: skip
        missing += [(f"ablation {a.direction!r} on {a.span!r}", "ablation_random")
                    for a in self.ablations if a.random_removed_share is None]  # fmt: skip
        missing += [(f"transplant {t.name!r}", "transplant_two_paths")
                    for t in self.transplants if t.paths_agree is None]  # fmt: skip
        missing += [(f"patching {p.pair!r} at layer {p.layer}, {p.position}", "patch_gap")
                    for p in self.patching if p.recovery is None]  # fmt: skip
        for where, check in missing:
            if check not in limited:
                raise ValueError(
                    f"{where}: the {check.split('_', 1)[1]} baseline is missing and no known "
                    f"limit explains it (add a known limit with check={check!r})"
                )
        return self

    def failed_checks(self) -> list[str]:
        """Names of the sanity checks whose verdict is a fail, prefixed ``mechanistic:``."""
        return sorted(f"mechanistic:{n}" for n, c in self.checks.items() if c.passed is False)


# --- markdown ------------------------------------------------------------------------------------


def _f(value: float | None, signed: bool = True) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _ci(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _verdict(passed: bool | None) -> str:
    return {True: "pass", False: "FAIL", None: "no verdict"}[passed]


def _compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))


def mechanistic_markdown(section: MechanisticSection, *, level: int = 2) -> list[str]:
    """The section as Markdown lines (deterministic), headed at `level` (``##`` by default)."""
    h, sub = "#" * level, "#" * (level + 1)
    ident = section.identity
    out = [
        f"{h} Mechanistic (section version {section.section_version})",
        "",
        f"- Model: `{ident.model}` at revision {ident.model_revision or 'not recorded'}; "
        f"dtype {ident.dtype}, device {ident.device}",
        f"- Tokenizer: `{ident.tokenizer}`; chat-template SHA-256: "
        f"{ident.template_sha256 or 'none (plain transcript)'}",
        f"- Scenario: `{ident.scenario}`, file SHA-256 {ident.scenario_sha256 or 'n/a'}; "
        f"stimulus digest `{ident.spec_digest}`",
        f"- Activations at `{ident.hook}`; versions: {_compact(ident.versions)}",
        "- Runs: " + (", ".join(f"`{r.run_id}` ({r.command})" for r in section.runs) or "none"),
        "",
        f"{sub} Probes",
        "",
    ]
    if section.probes:
        out += ["| probe | label | layer | position | groups | n | AUC | 95% CI | control | "
                "selectivity | BoW |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {p.name} | {p.label}={p.positive} | {p.layer} | {p.position} | {p.groups} "
            f"({p.n_groups}) | {p.n} | {_f(p.auc, False)} | {_ci(p.ci)} | "
            f"{_f(p.control_auc, False)} | {_f(p.selectivity)} | {_f(p.bow_auc, False)} |"
            for p in section.probes
        ]
    else:
        out.append("Not run (see known limits).")
    if section.cosines:
        pairs = [
            f"|cos({c.a}, {c.b})| = {abs(c.cosine):.3f}" + (f" ({c.where})" if c.where else "")
            for c in section.cosines
        ]
        out += ["", "Direction cosines: " + ", ".join(pairs)]
    out += ["", f"{sub} Steering (dose-response vs matched-norm random directions)", ""]
    if section.steering:
        out += ["| direction | layer | span | scenarios | slope | 95% CI | random: n | mean abs | "
                "max abs | p | exceeds |", "|---" * 11 + "|"]  # fmt: skip
        out += [
            f"| {s.direction} | {s.layer} | {s.span} | "
            f"{'?' if s.n_scenarios is None else s.n_scenarios} | {_f(s.slope)} | {_ci(s.ci)} | "
            f"{s.n_random} | {_f(s.random_slope_mean_abs, False)} | "
            f"{_f(s.random_slope_max_abs, False)} | {_f(s.p_random, False)} | "
            f"{'n/a' if s.exceeds_random is None else ('yes' if s.exceeds_random else 'no')} |"
            for s in section.steering
        ]
    else:
        out.append("Not run (see known limits).")
    out += ["", f"{sub} Directional ablation", ""]
    if section.ablations:
        out += ["| direction | layer | span | factor | before | after | removed | random "
                "removed |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {a.direction} | {a.layer} | {a.span} | {a.factor} ({a.levels[0]} → "
            f"{a.levels[1]}) | {_f(a.effect_before)} | {_f(a.effect_after)} | "
            f"{_f(a.removed_share)} | {_f(a.random_removed_share)} (n={a.n_random}) |"
            for a in section.ablations
        ]
    else:
        out.append("Not run (see known limits).")
    out += ["", f"{sub} Activation patching (recovery of the clean-corrupted gap)", ""]
    if section.patching:
        out += ["| pair | clean | corrupted | layer | position | gap | recovery |",
                "|---|---|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {p.pair} | {p.clean} | {p.corrupted} | {p.layer} | {p.position} | {_f(p.gap)} "
            f"| {_f(p.recovery)} |"
            for p in section.patching
        ]
    else:
        out.append("Not run (see known limits).")
    out += ["", f"{sub} K/V transplant", ""]
    if section.transplants:
        out += ["| transplant | event block | event K/V | post-event K/V | logit diff | gap share "
                "| path | paths agree |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {t.name} | {t.event_block} | {t.event_source} | {t.post_source} | "
            f"{_f(t.logit_diff)} | {_f(t.gap_share)} | {t.path} | "
            f"{'n/a' if t.paths_agree is None else ('yes' if t.paths_agree else 'NO')} |"
            for t in section.transplants
        ]
    else:
        out.append("Not run (see known limits).")
    out += ["", f"{sub} Sanity checks", ""]
    out += [f"- `{name}`: **{_verdict(c.passed)}** {c.summary}"
            for name, c in sorted(section.checks.items())] or ["None ran."]  # fmt: skip
    out += ["", f"{sub} Mechanistic known limits", ""]
    out += [f"- `{lim.check}`: {lim.reason}" for lim in section.known_limits] or ["None."]
    out.append("")
    return out
