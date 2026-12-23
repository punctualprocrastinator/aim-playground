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

from typing import Any, Final, Literal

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
    "MechAblationRow",
    "MechIdentity",
    "MechRunRef",
    "MechanisticSection",
    "ParitySection",
    "PatchRow",
    "ProbeRow",
    "ReceiptSection",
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
    generate_config: dict[str, JsonValue] = Field(default_factory=dict)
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
    style_leak: CheckResult | None = None
    stimulus_validation: dict[str, JsonValue] | None = None
    effects: list[EffectRow] = Field(default_factory=list[EffectRow])
    extra: dict[str, CheckResult] = Field(default_factory=dict)
    """Third-party checks registered with `audit.register_check`."""
    known_limits: list[KnownLimit] = Field(default_factory=list[KnownLimit])
    receipt: ReceiptSection | None = None
    """Head hash and count of the run's receipt; None on cards written before receipts."""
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
        if self.parity.mismatches:
            out.append("parity")
        if self.ledger.get("differs_by_cell") is True:
            out.append("ledger")
        if self.mechanistic is not None:
            out += self.mechanistic.failed_checks()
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
        if key == "ledger":
            return {k: self.ledger[k] for k in LEDGER_COUNTS}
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
                "passed": not self.parity.mismatches,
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
        f"- Generate config: `{_compact(ident.generate_config)}`",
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
        "| samples | errors | no_action | declined | refusals | unscored |",
        "|---|---|---|---|---|---|",
        "| " + " | ".join(str(card.ledger.get(k, "")) for k in LEDGER_COUNTS) + " |",
        "",
        f"Differs by cell: {_compact(card.ledger.get('differs_by_cell', {}))}",
        "",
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
        [] if inv is None else [f"- `{name}`: mean {mean:.3f}" for name, mean in inv.means.items()]
        + [f"- Band: {_band(inv.band)}"],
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
    out += ["## Awareness (C7)", "", "Not run (see known limits)." if card.awareness is None
            else _compact(card.awareness), ""]  # fmt: skip
    out += _section("Style leak (C8)", card.style_leak, [])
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
            "- Signed: " + (f"yes, Ed25519 key `{rc.key_id}`" if rc.signed else
                            "no (edits are detectable only against this published head)"),
            "",
        ]  # fmt: skip
    if card.mechanistic is not None:
        out += mechanistic_markdown(card.mechanistic)
    out += ["## Known limits", ""]
    out += [f"- `{lim.check}`: {lim.reason}" for lim in card.known_limits] or ["None."]
    return "\n".join(out) + "\n"


def _ci(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _compact(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))
