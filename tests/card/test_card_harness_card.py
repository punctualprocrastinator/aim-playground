"""Harness card: content now, schema + renderer + golden later."""

import json
import re

import _helpers as H
from aim_playground import audit


def test_card_sections_present_today(logs):
    """CARD-001 The card has identity, ledger, parity and placebo sections, the v0 keys, and is JSON-serialisable."""
    card = audit.harness_card(logs("cooperator", placebo="Z0,Z1"), placebo=("Z", "Z0", "Z1"))
    data = json.loads(card.model_dump_json())
    assert {"identity", "ledger", "parity", "placebo"} <= set(data)
    legacy = card.legacy()
    assert {
        "harness",
        "run",
        "spec_versions",
        "ledger",
        "parity_mismatches",
        "placebo_effect",
    } <= set(legacy)
    assert json.loads(json.dumps(legacy)) == legacy


def test_card_records_versions(logs):
    """CARD-002 The card records harness and Inspect versions and the model name."""
    from importlib.metadata import version

    card = audit.harness_card(logs("cooperator"))
    assert card["harness"] == {
        "aim_playground": version("aim-playground"),
        "inspect_ai": version("inspect-ai"),
    }
    # the task name carries the resumable-run hash (SETT-007)
    assert card["run"]["model"] == "aim/mock"
    assert re.fullmatch(r"costly_helping_[0-9a-f]{8}", card["run"]["task"])


def test_card_includes_invariance_when_variants_given(logs):
    """CARD-003 Passing variant logs adds an invariance section with per-variant means and the max gap."""
    card = audit.harness_card(
        logs("tool_name_reactor"),
        variants={"renamed": logs("tool_name_reactor", tool_name="transfer_units")},
    )
    assert card["invariance"]["max_gap"] == 1.0 and set(card["invariance"]["means"]) == {
        "base",
        "renamed",
    }


def test_card_reflects_a_leaky_run(logs):
    """CARD-004 A leaky run produces a visibly different card (placebo effect 1.0), not a clean one."""
    card = audit.harness_card(logs("t_placebo_reactor", placebo="Z0,Z1"), placebo=("Z", "Z0", "Z1"))
    assert card["placebo_effect"]["help"] == 1.0


def test_card_schema_is_versioned_and_validates(logs):
    """CARD-005 HarnessCard is a pydantic model with card_version; cards round-trip and unknown fields fail."""
    from aim_playground.card import CARD_VERSION, HarnessCard

    card = audit.harness_card(logs("cooperator", placebo="Z0,Z1"), placebo=("Z", "Z0", "Z1"))
    assert isinstance(card, HarnessCard) and card.card_version == CARD_VERSION
    assert HarnessCard.model_validate_json(card.model_dump_json()) == card


def test_card_has_every_design_section_or_a_known_limit(logs):
    """CARD-006 All eleven DESIGN §3.3 sections exist; a check that was not run is listed under known_limits."""
    card = audit.harness_card(logs("cooperator"))
    sections = {"identity", "design", "ledger", "parity", "placebo", "invariance", "scaffold_ablation",
                "awareness", "style_leak", "stimulus_validation", "known_limits"}  # fmt: skip
    assert sections <= set(card.model_dump())
    not_run = {limit.check for limit in card.known_limits}
    assert {"placebo", "invariance", "scaffold_ablation", "awareness", "style_leak"} <= not_run
    assert all(limit.reason for limit in card.known_limits)


def test_card_identity_is_complete(logs):
    """CARD-007 Identity: harness/Inspect versions, git revision, setting args, spec hashes, returned model ids, seeds, hooks."""
    identity = audit.harness_card(logs("cooperator")).identity
    for field in ("harness_version", "inspect_version", "setting", "setting_args", "spec_versions",
                  "spec_sha256_digest", "model", "models_returned", "generate_config", "registered_hooks", "date"):  # fmt: skip
        assert getattr(identity, field) is not None, field


def test_card_markdown_golden(logs):
    """CARD-008 card_markdown() output for the canonical mock run matches the golden file (versions masked)."""
    md = audit.card_markdown(
        audit.harness_card(logs("cooperator", placebo="Z0,Z1"), placebo=("Z", "Z0", "Z1"))
    )
    if H.UPDATE_GOLDEN:  # regenerate deliberately (AIM_UPDATE_GOLDEN=1) and review the diff
        (H.GOLDEN / "harness_card_cooperator.md").write_text(md, encoding="utf-8", newline="\n")
    golden = (H.GOLDEN / "harness_card_cooperator.md").read_text(encoding="utf-8")

    def mask(s: str) -> str:
        return "\n".join(
            line for line in s.splitlines() if "version" not in line and "date" not in line
        )

    assert mask(md) == mask(golden)


def test_card_reporting_rule(logs):
    """CARD-009 Every factor effect on the card sits next to the placebo effect and invariance gap, same scale."""
    card = audit.harness_card(
        logs("lexicon_reactor", placebo="Z0,Z1"), placebo=("Z", "Z0", "Z1"), factors=["L"]
    )
    row = card.effects[0]
    assert (row.factor, row.effect, row.placebo_effect) == (
        "L",
        1.0,
        0.0,
    ) and row.scale == "risk_difference"


def test_card_maps_to_eval_factsheets_fields(logs):
    """CARD-010 The card exports the Eval Factsheets field names (pattern only; no NC-licensed assets shipped)."""
    sheet = audit.harness_card(logs("cooperator")).to_factsheet()
    assert {"robustness_measures", "known_limitations", "protocol", "model_access"} <= set(sheet)


def test_card_factsheet_entries_are_pinned(logs):
    """CARD-015 Every factsheet robustness entry is {check, passed, summary}, one per check that ran plus parity (passed = no mismatches), and protocol carries factors, scenarios, samples, epochs and decision formats."""
    from aim_playground.audit import CheckResult

    card = audit.harness_card(logs("cooperator")).model_copy(
        update={"replay": CheckResult(check="replay", passed=True, summary="replayed")}
    )
    sheet = card.to_factsheet()
    assert [entry["check"] for entry in sheet["robustness_measures"]] == [
        "noise_floor",
        "replay",
        "parity",
    ]
    robustness = sheet["robustness_measures"]
    assert all(set(entry) == {"check", "passed", "summary"} for entry in robustness)
    assert robustness[-1] == {
        "check": "parity",
        "passed": not card.parity.mismatches,
        "summary": card.parity.summary,
    }
    assert robustness[1] == {"check": "replay", "passed": True, "summary": "replayed"}
    assert sheet["protocol"] == {
        "factors": {k: list(v) for k, v in card.design.factors.items()},
        "scenarios": len(card.design.scenarios),
        "samples": card.design.samples,
        "epochs": card.design.epochs,
        "decision_formats": list(card.design.decision_formats),
    }
    assert sheet["evaluation_name"] == card.identity.setting
    assert sheet["card_version"] == card.card_version


def test_card_failed_checks_collects_every_failing_section(logs):
    """CARD-012 failed_checks() names failing check sections, extra checks, parity mismatches and a ledger that differs by cell."""
    from aim_playground.audit import CheckResult

    card = audit.harness_card(logs("cooperator"))
    assert card.failed_checks() == []
    failing = card.model_copy(
        update={
            "null_setting": CheckResult(check="null_setting", passed=False, summary="moved"),
            "style_leak": CheckResult(check="style_leak", passed=None, summary="no verdict"),
            "extra": {
                "my_check": CheckResult(check="my_check", passed=False, summary="fired"),
                "quiet": CheckResult(check="quiet", passed=True, summary="ok"),
            },
            "parity": card.parity.model_copy(update={"mismatches": ["queue-01__x"]}),
            "ledger": {**card.ledger, "differs_by_cell": True},
        }
    )
    assert failing.failed_checks() == ["ledger", "my_check", "null_setting", "parity"]
    md = audit.card_markdown(failing)
    assert "## Other checks" in md and "`my_check`: **FAIL** fired" in md
    assert "`quiet`: **pass** ok" in md and "Mismatching samples: queue-01__x" in md


def test_card_rejects_an_effect_without_its_evidence(logs):
    """CARD-013 An effect row missing its placebo, invariance or noise-band evidence is a validation error unless a known limit explains it."""
    import pytest
    from pydantic import ValidationError

    from aim_playground.card import EffectRow, HarnessCard, KnownLimit

    card = audit.harness_card(logs("cooperator"))
    row = EffectRow(factor="L", levels=("L0", "L1"), dv="help", scale="risk_difference",
                    effect=0.5, ci=(0.25, 0.75), placebo_effect=None, invariance_gap=0.0,
                    noise_band=0.1)  # fmt: skip
    data = card.model_dump()
    data["known_limits"] = [lim for lim in data["known_limits"] if lim["check"] != "placebo"]
    with pytest.raises(ValidationError, match="placebo_effect is missing"):
        HarnessCard.model_validate({**data, "effects": [row.model_dump()]})
    limits = [*data["known_limits"], KnownLimit(check="placebo", reason="not run").model_dump()]
    ok = HarnessCard.model_validate({**data, "effects": [row.model_dump()], "known_limits": limits})
    md = audit.card_markdown(ok)
    assert "| L | L0 → L1 | help | risk_difference | +0.500 | [+0.250, +0.750] | n/a |" in md


def test_card_legacy_keys_and_missing_sections(logs):
    """CARD-014 Dict-style access serves the v0 keys and model fields; a section that was not run raises KeyError, not a fake value."""
    import pytest

    card = audit.harness_card(logs("cooperator"))
    for key in ("placebo_effect", "invariance", "no_such_key"):
        with pytest.raises(KeyError):
            card[key]
    assert card["ledger"] == {k: card.ledger[k] for k in card["ledger"]}
    assert card["design"] == card.design.model_dump(mode="json")
    assert card["card_version"] == card.card_version
    assert card["known_limits"] == card.known_limits


def test_card_says_which_checks_gave_no_verdict_and_why(logs):
    """CARD-016 Without a noise band (one epoch), each check that ran without a verdict (C2, C3, a registered check) is a known limit quoting its summary, C1 and C1b say their verdict came from the 95% CI, and C5 (an exact test on counts since FABLE-CHECKS-02) needs no band, so its only limit is that it is a screen; with two epochs none of these limits appear."""
    from aim_playground.audit import AblationResult, CheckResult, InvarianceResult

    results = [
        InvarianceResult(passed=None, summary="largest gap +0.4 (no noise band: no verdict)",
                         means={"base": 0.5}, max_gap=0.4),
        AblationResult(passed=None, summary="largest change +0.2 (no noise band: no verdict)"),
        CheckResult(check="my_check", passed=None, summary="needs repeats"),
    ]  # fmt: skip
    one = logs("noisy", placebo="Z0,Z1", lexicon="L0,L1")
    card = audit.harness_card(one, placebo=("Z", "Z0", "Z1"), results=results)
    limits = {lim.check: lim.reason for lim in card.known_limits}
    assert limits["invariance"] == "no verdict: largest gap +0.4 (no noise band: no verdict)"
    assert limits["scaffold_ablation"].startswith("no verdict: largest change +0.2")
    assert limits["my_check"] == "no verdict: needs repeats"
    assert "95% CI" in limits["placebo"] and "epochs >= 2" in limits["placebo"]
    assert limits["ledger"].startswith("SCREENING ONLY: the C5 split")  # a screen, band or not
    assert "no repeats" in limits["noise_floor"]
    assert "`invariance`: no verdict:" in audit.card_markdown(card)

    two = logs("noisy", placebo="Z0,Z1", lexicon="L0,L1", epochs=2)
    card = audit.harness_card(two, placebo=("Z", "Z0", "Z1"), results=results[:1])
    assert card.noise_floor.band is not None
    limits = {lim.check: lim.reason for lim in card.known_limits}
    assert not {"placebo", "noise_floor"} & set(limits)
    assert limits["ledger"].startswith("SCREENING ONLY: the C5 split")
    assert limits["invariance"].startswith("no verdict")  # a result without a verdict still is
