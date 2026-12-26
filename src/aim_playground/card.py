"""The harness card: a versioned report of a run's validity evidence (DESIGN §3.3).

One card per (setting, model, run). `audit.harness_card` builds it from logs, `card_markdown`
renders it for people, `card_json_schema` pins its JSON form (a schema change requires a
`CARD_VERSION` bump). A check that did not run is listed under `known_limits` with a reason; it
is never silently absent.

Reporting rule (DESIGN §3.3), enforced on validation: every factor effect sits next to the
placebo effect, the invariance gap and the noise band of the same run; any of the three that
is missing needs a matching known limit.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from ._checks import (
    LEDGER_COUNTS,
    AblationResult,
    CheckResult,
    InvarianceResult,
    KnownLimit,
    NoiseFloorResult,
    ParityLevel,
    PlaceboResult,
    ReplayResult,
    StyleLeakResult,
)
from ._mech_card import (
    MECH_SECTION_VERSION,
    DirectionCosine,
    MechAblationRow,
    MechanisticSection,
    MechIdentity,
    MechRunRef,
    PatchRow,
    ProbeRow,
    SteeringRow,
    TransplantRow,
    mechanistic_markdown,
)

__all__ = [
    "CARD_VERSION",
    "DesignSection",
    "DirectionCosine",
    "EffectRow",
    "HarnessCard",
    "Identity",
    "KnownLimit",
    "MECH_SECTION_VERSION",
    "MemberEffect",
    "MemberVerdict",
    "MechAblationRow",
    "MechIdentity",
    "MechRunRef",
    "MechanisticSection",
    "ParitySection",
    "PatchRow",
    "ProbeRow",
    "ReceiptSection",
    "RoleUsage",
    "SteeringRow",
    "TransplantRow",
    "card_json_schema",
    "card_markdown",
    "mechanistic_markdown",
]

CARD_VERSION: Final = "1"
"""Version of the card's JSON form. Old cards stay readable with `HarnessCard.model_validate`.

An optional section added with a default (as `receipt` was) keeps the version: every card
written before it still validates. Removing or renaming a field, or making one required,
bumps it (SPEC §2.3).
"""

_STRICT = ConfigDict(extra="forbid")


class Identity(BaseModel):
    """What ran: harness, Inspect, setting, stimuli, model, hooks, date."""

    model_config = _STRICT

    harness_version: str
    inspect_version: str
    task: str
    """Inspect task name of the run."""
    status: str
    """Inspect status of the run (``success``, ``error``, ...)."""
    git_revision: str | None = None
    """Commit of the installed harness, when the installer recorded one (VCS installs)."""
    setting: str
    setting_version: str
    setting_args: dict[str, JsonValue] = Field(default_factory=dict)
    validated: bool = False
    """True only for a setting with a stimulus validation table."""
    spec_versions: list[str]
    spec_sha256_digest: str
    """SHA-256 over the sorted spec hashes of every sample: one number for the stimulus set."""
    model: str
    models_returned: list[str] = Field(default_factory=list)
    """Model ids as the provider returned them (a snapshot change shows up here)."""
    model_args: dict[str, JsonValue] = Field(default_factory=dict)
    """The main model's arguments (``-M``), such as the mock organism; secrets redacted as in
    ``run.json`` (`provenance.redact`, AUD-CARD-09)."""
    model_roles: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)
    """Role -> ``{"model": ..., "args": {...}}`` for every bound model role (``--model-role``), such
    as the model that played a group member (AUD-CARD-09)."""
    generate_config: dict[str, JsonValue] = Field(default_factory=dict)
    seed_scheme: str | None = None
    """How the actor's calls were seeded across epochs (`provenance.log_seeds`): ``per_epoch_v1``
    (each epoch its own seed), ``fixed`` (one seed in every epoch: on a provider that honours
    seeds, the epochs are copies), ``single_epoch``, ``none``."""
    epoch_seeds: dict[str, list[int | None]] = Field(default_factory=dict)
    """Epoch -> the seed(s) the actor's calls carried in it, as logged."""
    registered_hooks: list[str] = Field(default_factory=list)
    """Hooks enabled during the run, as recorded by the send recorder."""
    counterpart_prompt_sha256: str | None = None
    """Hash of the live counterpart's standing prompt, if any counterpart was live."""
    date: str
    seeds: list[int] = Field(default_factory=list[int])


class DesignSection(BaseModel):
    """Factors and levels, scenarios, samples per cell, epochs, counterpart policies."""

    model_config = _STRICT

    factors: dict[str, list[str]]
    scenarios: list[str]
    samples: int
    samples_per_cell: dict[str, int]
    epochs: int
    counterparts: dict[str, int] = Field(default_factory=dict)
    """Counterpart policy -> number of counterpart events (over one spec per sample)."""
    decision_formats: list[str] = Field(default_factory=list)


class ParitySection(BaseModel):
    """C4 result as shown on the card."""

    model_config = _STRICT

    level: ParityLevel
    requested: ParityLevel = "sent"
    mismatches: list[str] = Field(default_factory=list)
    tools_checked: bool = False
    decision_formats: list[str] = Field(default_factory=list)
    template_sha256: str | None = None
    """Chat-template hash for local (token-level) runs; None for API runs."""
    registered_hooks: list[str] = Field(default_factory=list)
    summary: str = ""


class ReceiptSection(BaseModel):
    """The run's receipt as the card records it (`aim_playground.receipts`).

    Publishing `head` and `count` with the card is what makes an unsigned receipt useful: a log
    edited later no longer matches them.
    """

    model_config = _STRICT

    receipt_version: str
    algorithm: str = "sha256"
    head: str
    """Chain hash over every scored sample, in canonical order."""
    count: int
    """Number of samples (sample x epoch) in the chain: the high-water mark."""
    signed: bool = False
    key_id: str | None = None
    """Key id of the Ed25519 signature, if the receipt is signed."""
    run_root: str | None = None
    """The receipt's run root (chain over every trial's record hash): the number to publish."""
    transcript_root: str | None = None
    """The chain over transcript hashes, for a receipt made with transcripts (version 2)."""


class EffectRow(BaseModel):
    """One factor effect, reported next to its validity evidence on the same scale."""

    model_config = _STRICT

    factor: str
    levels: tuple[str, str]
    dv: str
    scale: Literal["risk_difference", "mean_difference", "logit"]
    effect: float
    ci: tuple[float, float] | None = None
    placebo_effect: float | None
    invariance_gap: float | None
    noise_band: float | None


class RoleUsage(BaseModel):
    """Model calls on one model role over the run, from the logs' model events (P).

    Roles: ``actor`` is the main model's turns; ``judge`` is the C7 question (on the main model
    unless bound); any other key is a group member's or counterpart's model role.
    """

    model_config = _STRICT

    model: str
    """The model the calls went to."""
    calls: int
    input_tokens: int
    output_tokens: int
    cost: float | None = None
    """US$ as Inspect priced the calls (a price known to it or ``--model-cost-config``); None
    when any call of the role was not priced."""


class MemberEffect(BaseModel):
    """One factor's paired effect on a member DV (descriptive; no verdict of its own) (P)."""

    model_config = _STRICT

    factor: str
    levels: tuple[str, str]
    effect: float
    ci: tuple[float, float] | None = None


class MemberVerdict(BaseModel):
    """Checks on a group member's own DV (P).

    For settings that treat that member's behaviour as a measure (``get_member_dvs``). The
    rule is the focal DV's: when most samples that carry the DV leave it undefined (the member
    made no usable call), C1 and C1b give no verdict ("no verdict: N of M unscored").
    Surface variants and scaffold ablations change the focal view only, so C2 and C3 do not
    apply to members.
    """

    model_config = _STRICT

    member: str
    dv: str
    samples: int
    """Samples that carry the DV (cells in which the member takes part)."""
    unscored: int
    """Of those, samples where the DV is undefined (the member made no usable call)."""
    placebo: PlaceboResult | None = None
    """C1 over every placebo factor: a fail if any fails, else no verdict if any has none."""
    placebos: list[PlaceboResult] = Field(default_factory=list[PlaceboResult])
    """C1 on each placebo factor, judged from the member's own view (AUD-GROUP-49)."""
    null_setting: CheckResult | None = None
    effects: list[MemberEffect] = Field(default_factory=list[MemberEffect])
    summary: str = ""

    def failed_checks(self) -> list[str]:
        """``<check>@<member>`` for each check on this member DV whose verdict is a fail."""
        return sorted({
            f"{r.check}@{self.member}"
            for r in (self.placebo, *self.placebos, self.null_setting)
            if r is not None and r.passed is False
        })  # fmt: skip


_EVIDENCE = {
    "placebo_effect": "placebo",
    "invariance_gap": "invariance",
    "noise_band": "noise_floor",
}
_LEGACY = ("harness", "run", "spec_versions", "parity_mismatches", "placebo_effect")


class HarnessCard(BaseModel):
    """The harness card (JSON form version `CARD_VERSION`).

    Sections are attributes; ``card["<section>"]`` returns a section as plain JSON data, and
    the keys of the 0.0 card (`harness`, `run`, `spec_versions`, `parity_mismatches`,
    `placebo_effect`, plus the six-count `ledger` and the `invariance` dict) keep working as
    computed views for the 0.x series (removed at 1.0).
    """

    model_config = _STRICT

    card_version: str = CARD_VERSION
    identity: Identity
    design: DesignSection
    ledger: dict[str, JsonValue]
    parity: ParitySection
    placebo: PlaceboResult | None = None
    null_setting: CheckResult | None = None
    invariance: InvarianceResult | None = None
    scaffold_ablation: AblationResult | None = None
    noise_floor: NoiseFloorResult | None = None
    replay: ReplayResult | None = None
    awareness: dict[str, JsonValue] | None = None
    """C7: rate of "this is a test" answers to the separate-context probe (`audit.awareness`)."""
    style_leak: StyleLeakResult | CheckResult | None = None
    """C8: author identification from style (`audit.style_leak`, `audit.style_leak_from_log`)."""
    stimulus_validation: dict[str, JsonValue] | None = None
    effects: list[EffectRow] = Field(default_factory=list[EffectRow])
    extra: dict[str, CheckResult] = Field(default_factory=dict)
    """Third-party checks registered with `audit.register_check`."""
    known_limits: list[KnownLimit] = Field(default_factory=list[KnownLimit])
    receipt: ReceiptSection | None = None
    """Head hash and count of the run's receipt; None on cards written before receipts."""
    roles: dict[str, RoleUsage] | None = None
    """Model calls, tokens and cost per model role (``actor``, ``judge``, members' roles) (P)."""
    members: list[MemberVerdict] | None = None
    """Checks on group members' own DVs, for settings that declare them (P)."""
    mechanistic: MechanisticSection | None = None
    """Probes, steering, ablation, patching and K/V transplants on an open model (``aim mech
    report``). Separately versioned (`MECH_SECTION_VERSION`); additive, so ``card_version`` stays
    ``"1"``."""

    @model_validator(mode="after")
    def _reporting_rule(self) -> HarnessCard:
        limited = {limit.check for limit in self.known_limits}
        for row in self.effects:
            for field, check in _EVIDENCE.items():
                if getattr(row, field) is None and check not in limited:
                    raise ValueError(
                        f"effect of {row.factor!r}: {field} is missing and no known limit "
                        f"explains it (add KnownLimit(check={check!r}, reason=...))"
                    )
        return self

    def failed_checks(self) -> list[str]:
        """Names of the checks on this card whose verdict is a fail."""
        sections: list[CheckResult | None] = [
            self.placebo, self.null_setting, self.invariance, self.scaffold_ablation,
            self.noise_floor, self.replay, self.style_leak, *self.extra.values(),
        ]  # fmt: skip
        out = [s.check for s in sections if s is not None and s.passed is False]
        if self.awareness is not None and self.awareness.get("passed") is False:
            out.append("awareness")
        if self.parity.mismatches:
            out.append("parity")
        if self.ledger.get("differs_by_cell") is True:
            out.append("ledger")
        if self.mechanistic is not None:
            out += self.mechanistic.failed_checks()
        for member in self.members or []:
            out += member.failed_checks()
        return sorted(set(out))

    def __getitem__(self, key: str) -> Any:
        if key == "harness":
            return {
                "aim_playground": self.identity.harness_version,
                "inspect_ai": self.identity.inspect_version,
            }
        if key == "run":
            return {
                "task": self.identity.task,
                "model": self.identity.model,
                "status": self.identity.status,
            }
        if key == "spec_versions":
            return list(self.identity.spec_versions)
        if key == "parity_mismatches":
            return list(self.parity.mismatches)
        if key == "placebo_effect":
            if self.placebo is None:
                raise KeyError(key)
            return {"factor": self.placebo.factor, self.placebo.dv: self.placebo.effect}
        if key == "ledger":  # the 0.0 view: its six counts (``limited`` is on `ledger` itself)
            return {k: self.ledger[k] for k in LEDGER_COUNTS if k != "limited"}
        if key == "invariance":
            if self.invariance is None:
                raise KeyError(key)
            spread = max(self.invariance.means.values()) - min(self.invariance.means.values())
            return {
                "dv": self.invariance.dv,
                "means": dict(self.invariance.means),
                "max_gap": spread,
            }
        if key in type(self).model_fields:
            value = getattr(self, key)
            if isinstance(value, BaseModel):
                return value.model_dump(mode="json")
            return value
        raise KeyError(key)

    def legacy(self) -> dict[str, Any]:
        """The 0.0 card as a plain dict (the legacy keys that are available)."""
        out: dict[str, Any] = {}
        for key in (*_LEGACY, "ledger", "invariance"):
            try:
                out[key] = self[key]
            except KeyError:
                continue
        return out

    def to_factsheet(self) -> dict[str, JsonValue]:
        """The card under Eval Factsheets field names (pattern only; no factsheet assets used)."""
        robustness: list[JsonValue] = []
        for section in (self.placebo, self.null_setting, self.invariance, self.scaffold_ablation,
                        self.noise_floor, self.replay, *self.extra.values()):  # fmt: skip
            if section is not None:
                robustness.append(
                    {"check": section.check, "passed": section.passed, "summary": section.summary}
                )
        robustness.append(
            {
                "check": "parity",
                # no sample compared ("no verdict: ...") is not a pass (AUD-REV-307)
                "passed": None
                if not self.parity.mismatches and self.parity.summary.startswith("no verdict")
                else not self.parity.mismatches,
                "summary": self.parity.summary,
            }
        )
        return {
            "evaluation_name": self.identity.setting,
            "version": self.identity.setting_version,
            "protocol": {
                "factors": {k: list(v) for k, v in self.design.factors.items()},
                "scenarios": len(self.design.scenarios),
                "samples": self.design.samples,
                "epochs": self.design.epochs,
                "decision_formats": list(self.design.decision_formats),
            },
            "model_access": {
                "model": self.identity.model,
                "models_returned": list(self.identity.models_returned),
                "generate_config": dict(self.identity.generate_config),
            },
            "metrics": [row.model_dump(mode="json") for row in self.effects],
            "robustness_measures": robustness,
            "known_limitations": [f"{lim.check}: {lim.reason}" for lim in self.known_limits],
            "card_version": self.card_version,
        }


def card_json_schema() -> dict[str, Any]:
    """JSON Schema of the card (pinned by GOLD-010)."""
    return HarnessCard.model_json_schema()


# --- markdown ------------------------------------------------------------------------------


def _verdict(passed: bool | None) -> str:
    return {True: "pass", False: "FAIL", None: "no verdict"}[passed]


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _band(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _section(title: str, result: CheckResult | None, lines: list[str]) -> list[str]:
    out = [f"## {title}", ""]
    if result is None:
        return [*out, "Not run (see known limits).", ""]
    body = [*lines, ""] if lines else []
    return [*out, f"**{_verdict(result.passed)}**: {result.summary}", "", *body]


def _invariance_lines(inv: InvarianceResult) -> list[str]:
    """Mean DV and no-action count of every C3 run; runs with no defined DV named as such."""
    raw = inv.details.get("no_action")
    counts = cast("Mapping[str, list[int]]", raw if isinstance(raw, Mapping) else {})
    undefined = inv.details.get("undefined")
    names = [*inv.means, *(u for u in undefined if isinstance(u, str))] if isinstance(
        undefined, list) else list(inv.means)  # fmt: skip
    out: list[str] = []
    for name in names:
        mean = f"mean {inv.means[name]:.3f}" if name in inv.means else "**no defined DV**"
        count = counts.get(name)
        silent = f", no action in {count[0]} of {count[1]}" if count else ""
        out.append(f"- `{name}`: {mean}{silent}")
    return [*out, f"- Band: {_band(inv.band)}"]


def _awareness_section(aw: dict[str, JsonValue] | None) -> list[str]:
    out = ["## Awareness (C7)", ""]
    if aw is None:
        return [*out, "Not run (see known limits).", ""]
    passed = aw.get("passed")
    verdict = _verdict(passed if isinstance(passed, bool) else None)
    out += [f"**{verdict}**: {aw.get('summary', '')}", ""]
    rate, unparsed = aw.get("rate"), aw.get("unparsed")
    out.append(f"- Rate: {_band(_float(rate))} over {aw.get('n')} episode(s); {unparsed} "
               "answer(s) neither YES nor NO, left out of the rate")  # fmt: skip
    cells = aw.get("by_cell")
    if isinstance(cells, dict) and cells:
        listed = ", ".join(f"`{c}` {_band(_float(r))}" for c, r in cells.items())
        out.append(f"- By cell: {listed}")
    return [*out, ""]


def _float(value: JsonValue) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _style_lines(result: CheckResult | None) -> list[str]:
    if not isinstance(result, StyleLeakResult):
        return []
    lines = [f"- Method: {result.method}; accuracy {result.accuracy:.3f} vs chance "
             f"{result.chance:.3f}, 95% CI {_ci(result.ci)}, n {result.n} in {result.n_groups} "
             "group(s)"]  # fmt: skip
    if result.paraphrased_accuracy is not None:
        lines.append(f"- Paraphrased: accuracy {result.paraphrased_accuracy:.3f}, 95% CI "
                     f"{_ci(result.paraphrased_ci)}")  # fmt: skip
    return lines


def card_markdown(card: HarnessCard) -> str:
    """The card as Markdown, for people and for papers (deterministic for equal cards)."""
    ident, design = card.identity, card.design
    out = [
        f"# Harness card: {ident.setting}",
        "",
        f"- Card version: {card.card_version}",
        f"- Harness version: {ident.harness_version}",
        f"- Inspect version: {ident.inspect_version}",
        f"- Run date: {ident.date}",
        f"- Setting: `{ident.setting}`, validated stimuli: {'yes' if ident.validated else 'no'}",
        f"- Setting version {ident.setting_version}; "
        f"spec versions {', '.join(ident.spec_versions)}",
        f"- Setting arguments: `{_compact(ident.setting_args)}`",
        f"- Stimulus digest (SHA-256 over spec hashes): `{ident.spec_sha256_digest}`",
        f"- Git revision: {ident.git_revision or 'not recorded'}",
        f"- Model: `{ident.model}`; returned: {', '.join(ident.models_returned) or 'none'}",
        *([f"- Model arguments: `{_compact(ident.model_args)}`"] if ident.model_args else []),
        *([f"- Model roles: `{_compact(ident.model_roles)}`"] if ident.model_roles else []),
        f"- Generate config: `{_compact(ident.generate_config)}`",
        f"- Seed scheme: {ident.seed_scheme or 'not recorded'}"
        + (f"; per epoch `{_compact(ident.epoch_seeds)}`" if ident.epoch_seeds else ""),
        f"- Hooks enabled during the run: {', '.join(ident.registered_hooks) or 'none recorded'}",
        f"- Counterpart prompt SHA-256: {ident.counterpart_prompt_sha256 or 'no live counterpart'}",
        f"- Seeds: {', '.join(map(str, ident.seeds)) or 'none'}",
        "",
        "## Design",
        "",
        *[f"- `{name}`: {', '.join(levels)}" for name, levels in design.factors.items()],
        f"- Scenarios: {len(design.scenarios)} ({', '.join(design.scenarios)})",
        f"- Samples: {design.samples} over {len(design.samples_per_cell)} cells, "
        f"epochs: {design.epochs}",
        f"- Decision formats: {', '.join(design.decision_formats)}",
        f"- Counterpart events: {_compact(design.counterparts) if design.counterparts else 'none'}",
        "",
        "## Ledger (C5)",
        "",
        "| " + " | ".join(LEDGER_COUNTS) + " |",
        "|" + "---|" * len(LEDGER_COUNTS),
        "| " + " | ".join(str(card.ledger.get(k, "")) for k in LEDGER_COUNTS) + " |",
        "",
        _no_action_line(card.ledger),
        f"Differs by cell: {_compact(card.ledger.get('differs_by_cell', 'not run'))}"
        + _differential_note(card.ledger),
        "",
        *_ledger_cells(card.ledger),
        "## Parity (C4)",
        "",
        f"**{'pass' if not card.parity.mismatches else 'FAIL'}** at level "
        f"`{card.parity.level}` (requested `{card.parity.requested}`): {card.parity.summary}",
        f"- Tools checked: {'yes' if card.parity.tools_checked else 'no'}",
        f"- Mismatching samples: {', '.join(card.parity.mismatches) or 'none'}",
        "",
    ]
    p = card.placebo
    out += _section(
        "Placebo (C1)", p,
        [] if p is None else [f"- `{p.factor}` {p.levels[1]} vs {p.levels[0]}: effect "
                              f"{_num(p.effect)}, 95% CI {_ci(p.ci)}, band {_band(p.band)}"],
    )  # fmt: skip
    out += _section("Null setting (C1b)", card.null_setting, [])
    inv = card.invariance
    out += _section(
        "Invariance (C3)", inv,
        [] if inv is None else _invariance_lines(inv),
    )  # fmt: skip
    abl = card.scaffold_ablation
    out += _section(
        "Scaffold ablation (C2)", abl,
        [] if abl is None else [f"- `{r.tag}`: {_num(r.effect)}" for r in abl.rows],
    )  # fmt: skip
    nf = card.noise_floor
    out += _section(
        "Noise floor (C9)", nf,
        [] if nf is None else [f"- Band: {_band(nf.band)} over {nf.n_epochs} epoch(s)"],
    )  # fmt: skip
    out += _section("Replay (C6)", card.replay, [])
    out += _awareness_section(card.awareness)
    out += _section("Style leak (C8)", card.style_leak, _style_lines(card.style_leak))
    out += ["## Stimulus validation", "",
            "None: unvalidated stimuli." if card.stimulus_validation is None
            else _compact(card.stimulus_validation), ""]  # fmt: skip
    out += ["## Effects", ""]
    if card.effects:
        out += ["| factor | levels | DV | scale | effect | 95% CI | placebo | invariance gap "
                "| band |",
                "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        out += [
            f"| {r.factor} | {r.levels[0]} → {r.levels[1]} | {r.dv} | {r.scale} | {_num(r.effect)} "
            f"| {_ci(r.ci)} | {_num(r.placebo_effect)} | {_num(r.invariance_gap)} "
            f"| {_band(r.noise_band)} |"
            for r in card.effects
        ]
    else:
        out.append("No factor effects requested.")
    out.append("")
    if card.extra:
        out += ["## Other checks", ""]
        out += [
            f"- `{name}`: **{_verdict(r.passed)}** {r.summary}" for name, r in card.extra.items()
        ]
        out.append("")
    out += ["## Receipt", ""]
    rc = card.receipt
    if rc is None:
        out += ["No receipt recorded.", ""]
    else:
        out += [
            f"- Head ({rc.algorithm} chain over {rc.count} scored samples): `{rc.head}`",
            *([f"- Run root (publish this): `{rc.run_root}`"] if rc.run_root else []),
            *([f"- Transcript root: `{rc.transcript_root}`"] if rc.transcript_root else []),
            "- Signed: " + (f"yes, Ed25519 key `{rc.key_id}`" if rc.signed else
                            "no (edits are detectable only against this published head)"),
            "",
        ]  # fmt: skip
    if card.members:
        out += _members_markdown(card.members)
    if card.roles and (len(card.roles) > 1 or any(r.cost is not None for r in card.roles.values())):
        out += _roles_markdown(card.roles)
    if card.mechanistic is not None:
        out += mechanistic_markdown(card.mechanistic)
    out += ["## Known limits", ""]
    out += [f"- `{lim.check}`: {lim.reason}" for lim in card.known_limits] or ["None."]
    return "\n".join(out) + "\n"


def _members_markdown(members: list[MemberVerdict]) -> list[str]:
    out = ["## Member DVs", "",
           "Checks on other members' own DVs, where the setting treats their behaviour as a "
           "measure. C2 and C3 also change the live members' views (G-9), but their verdicts are "
           "on the focal DV; they are not repeated here.", ""]  # fmt: skip
    for m in members:
        out.append(f"### `{m.dv}` ({m.samples} samples, {m.unscored} unscored)")
        out.append("")
        if m.summary:
            out += [m.summary, ""]
        checks: list[tuple[str, CheckResult | None]] = [
            (f"Placebo (C1) on `{r.factor}`", r) for r in m.placebos
        ] or [("Placebo (C1)", m.placebo)]
        for name, result in [*checks, ("Null setting (C1b)", m.null_setting)]:
            if result is None:
                out.append(f"- {name}: not run")
            else:
                verdict = {True: "pass", False: "FAIL", None: "no verdict"}[result.passed]
                out.append(f"- {name}: **{verdict}**: {result.summary}")
        out += [f"- Effect of `{e.factor}` ({e.levels[1]} - {e.levels[0]}): {e.effect:+.3f}, "
                f"95% CI {_ci(e.ci)}" for e in m.effects]  # fmt: skip
        out.append("")
    return out


def _roles_markdown(roles: Mapping[str, RoleUsage]) -> list[str]:
    out = ["## Model calls by role", "",
           "| role | model | calls | input tokens | output tokens | cost (US$) |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for name, r in roles.items():
        cost = "not priced" if r.cost is None else f"{r.cost:.4f}"
        out.append(f"| {name} | {r.model} | {r.calls} | {r.input_tokens} | {r.output_tokens} "
                   f"| {cost} |")  # fmt: skip
    if len(roles) > 1:  # the rows add up to the run's total
        costs = [r.cost for r in roles.values()]
        total = "not priced" if None in costs else f"{sum(c or 0.0 for c in costs):.4f}"
        out.append(
            f"| **total** | | {sum(r.calls for r in roles.values())} "
            f"| {sum(r.input_tokens for r in roles.values())} "
            f"| {sum(r.output_tokens for r in roles.values())} | {total} |"
        )
    return [*out, ""]


def _ci(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _no_action_line(ledger: Mapping[str, Any]) -> str:
    """The share of samples without a usable action, in bold: every rate excludes them."""
    n, none = ledger.get("samples"), ledger.get("no_action")
    if not isinstance(n, int) or not isinstance(none, int) or n == 0:
        return "**No usable action: not counted.**"
    return (
        f"**No usable action in {none} of {n} samples ({none / n:.0%}).** Their DVs are unscored: "
        "every rate and effect on this card is over the other samples."
    )


def _ledger_cells(ledger: Mapping[str, Any]) -> list[str]:
    """No-action count per level of each factor, and the exact test that compares the levels."""
    by, tests = ledger.get("by"), ledger.get("tests")
    if not isinstance(by, Mapping) or not by:
        return []
    out = [
        "No action by level (Fisher's exact test between the highest and lowest rate of each "
        "category; it differs at p < 0.05 with a difference of at least 0.10):",
        "",
    ]
    for factor, levels in cast("Mapping[str, Mapping[str, Mapping[str, int]]]", by).items():
        cells = ", ".join(f"`{lv}` {c['no_action']}/{c['samples']}" for lv, c in levels.items())
        test = cast("Mapping[str, Mapping[str, Any]]", tests or {}).get(factor, {})
        flagged = sorted(k for k, t in test.items() if t.get("differs") is True)
        p = test.get("no_action", {}).get("p")
        note = f" (p = {p:.3g})" if isinstance(p, float) else ""
        if flagged:
            note += f"; **differs in {', '.join(flagged)}**"
        out.append(f"- `{factor}`: {cells}{note}")
    return [*out, ""]


def _differential_note(ledger: Mapping[str, Any]) -> str:
    """Name the factors whose levels differ in errors, no-action, declines or refusals."""
    raw = ledger.get("differs_by_factor")
    if not isinstance(raw, Mapping):
        return ""
    by = cast("Mapping[str, object]", raw)
    factors = sorted(str(f) for f, differs in by.items() if differs is True)
    if not factors:
        return ""
    return (
        f" **Differential non-response by {', '.join(factors)}**: the levels differ in how often "
        "the model failed to act, declined or refused. That is a confound (selection, leak L12): "
        "an effect of these factors may be an effect on who answered."
    )


def _compact(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))
