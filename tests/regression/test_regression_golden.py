"""Regression / golden tests: rendered prompts, sample ids, card, public API surface.

A stimulus or rendering change alters results even when no test of behaviour fails, so
these files pin the bytes. Regenerate deliberately with AIM_UPDATE_GOLDEN=1 and review the diff.
"""

import importlib.util
import inspect
import json
import re

import pytest

import _helpers as H
from aim_playground import audit, export_tokens, render
from aim_playground.settings.costly_helping import CostlyHelping


def check_golden(name: str, value) -> None:
    path = H.GOLDEN / name
    text = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if H.UPDATE_GOLDEN or not path.exists():
        path.write_text(text, encoding="utf-8")
        if not H.UPDATE_GOLDEN:
            pytest.fail(f"golden file {name} did not exist; written now, review and commit it")
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(text), (
        f"{name} changed; see module docstring"
    )


def test_golden_rendered_transcripts():
    """GOLD-001 The rendered messages + spans of every CostlyHelping cell match the golden file byte for byte."""
    value = {}
    for spec in CostlyHelping(cost=None, placebo="Z0,Z1").get_specs():
        out = render(spec)
        value[spec.episode_id] = {
            "messages": out.as_dicts(),
            "spans": [[s.tag, s.message, s.start, s.end] for s in out.spans],
        }
    check_golden("costly_helping_rendered.json", value)


def test_golden_sample_ids():
    """GOLD-002 Sample ids are stable across releases (logs from different versions stay joinable)."""
    check_golden(
        "costly_helping_sample_ids.json",
        [s.id for s in CostlyHelping(cost=None, placebo="Z0,Z1").get_dataset()],
    )


def test_golden_harness_card(logs):
    """GOLD-003 The card for the canonical mock run is unchanged (versions masked)."""
    card = audit.harness_card(
        logs("lexicon_reactor", placebo="Z0,Z1"), placebo=("Z", "Z0", "Z1")
    ).legacy()
    card["harness"] = dict.fromkeys(card["harness"], "<masked>")
    # the task-name hash covers the harness version (SETT-007), so it is masked with it
    card["run"]["task"] = re.sub(r"_[0-9a-f]{8}$", "_<hash>", card["run"]["task"])
    check_golden("harness_card_lexicon_reactor.json", card)


def test_golden_public_api_surface():
    """GOLD-004 Public names and signatures match the snapshot: any API change is a reviewed, versioned decision."""
    import aim_playground

    def sig(obj):
        try:
            # keep class names only: third-party private module paths are not our API. Dotted
            # names start with a letter, so defaults such as '0.2' are kept as they are.
            return re.sub(
                r"\b(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)", r"\1", str(inspect.signature(obj))
            )
        except (TypeError, ValueError):
            return type(obj).__name__

    surface = {name: sig(getattr(aim_playground, name)) for name in sorted(aim_playground.__all__)}
    # `audit` becomes a package in T111 (SPEC §8): accept functions defined in its submodules too.
    surface.update({f"audit.{n}": sig(getattr(audit, n)) for n in sorted(vars(audit))
                    if not n.startswith("_") and inspect.isfunction(getattr(audit, n))
                    and getattr(audit, n).__module__.startswith(audit.__name__)})  # fmt: skip
    check_golden("public_api.json", surface)


def test_golden_tool_schema():
    """GOLD-005 The model-facing tool schema (names, descriptions, parameters) is pinned: it is part of the stimulus."""
    from inspect_ai.tool import ToolDef

    value = []
    for tool in CostlyHelping().get_tools():
        d = ToolDef(tool)
        value.append(
            {
                "name": d.name,
                "description": d.description,
                "parameters": d.parameters.model_dump(exclude_none=True),
            }
        )
    check_golden("costly_helping_tools.json", value)


@pytest.mark.hub
def test_golden_token_export(smol_tokenizer):
    """GOLD-006 Token ids and span indices on SmolLM2's ChatML template are pinned (catches tokenizer/template drift)."""
    export = export_tokens(H.make_spec(), smol_tokenizer)
    check_golden("token_export_smollm2.json", {
        "n_tokens": len(export.input_ids), "spans": export.spans, "positions": export.positions,
        "template_sha256": export.template_sha256, "option_token_ids": export.option_token_ids,
    })  # fmt: skip


def golden_logs():
    manifest = json.loads((H.GOLDEN / "logs" / "manifest.json").read_text(encoding="utf-8"))
    return [(H.GOLDEN / "logs" / name, entry) for name, entry in manifest.items()]


def test_old_logs_stay_readable():
    """GOLD-007 A committed log written by v0.0.1 still loads, audits and renders a card (log back-compat)."""
    from inspect_ai.log import read_eval_log

    path = H.GOLDEN / "logs" / "costly_helping_v0.0.1.json"
    log = read_eval_log(str(path))
    assert audit.parity(log) == [] and audit.harness_card(log)


def test_every_golden_log_is_pinned_and_audits_to_the_same_conclusions():
    """GOLD-011 Each log in tests/golden/logs is in the manifest with its SHA-256 and still yields the recorded conclusions."""
    import hashlib

    from inspect_ai.log import read_eval_log

    listed = {p.name for p, _ in golden_logs()}
    on_disk = {p.name for p in (H.GOLDEN / "logs").iterdir() if p.suffix in (".json", ".eval")}
    assert on_disk - {"manifest.json"} == listed and len(listed) >= 2
    for path, entry in golden_logs():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path.name
        log = read_eval_log(str(path))
        expect = entry["expect"]
        assert log.status == "success" and len(log.samples) == expect["samples"]
        assert audit.parity(log) == [], path.name
        card = audit.harness_card(log, placebo=("Z", "Z0", "Z1"))
        assert card.placebo.effect == pytest.approx(expect["placebo_effect"]), path.name
        assert audit.card_markdown(card).startswith("# Harness card")
        rows = {}
        for sample in log.samples:
            rows.setdefault(sample.metadata["spec"]["factors"]["L"], []).append(
                sample.scores[next(iter(sample.scores))].value["help"]
            )
        assert {k: sum(v) / len(v) for k, v in rows.items()} == expect["help_by_L"]
        if importlib.util.find_spec("pandas"):
            from aim_playground.analysis import to_frame

            frame = to_frame([log])
            assert frame.groupby("L")["help"].mean().to_dict() == expect["help_by_L"]
            assert frame["spec_sha256"].notna().all()


def test_card_from_an_old_log_names_the_versions_that_wrote_it():
    """GOLD-012 A card built from an old log reports the log's harness, Inspect and stored spec versions, not the auditor's."""
    import copy

    from inspect_ai.log import read_eval_log

    for path, entry in golden_logs():
        log = read_eval_log(str(path))
        ident = audit.harness_card(log).identity
        assert ident.spec_versions == entry["expect"]["spec_versions"], path.name
        assert ident.harness_version == entry["written_by"]["aim_playground"]
        assert ident.inspect_version == entry["written_by"]["inspect_ai"]
    old = copy.deepcopy(read_eval_log(str(H.GOLDEN / "logs" / "costly_helping_v0.0.1.json")))
    old.eval.packages = {"inspect_ai": "0.3.250", "aim-playground": "0.0.0"}
    ident = audit.harness_card(old).identity
    assert (ident.harness_version, ident.inspect_version) == ("0.0.0", "0.3.250")


def test_golden_spec_json_schema():
    """GOLD-008 The EpisodeSpec JSON Schema is pinned; a change requires a spec_version bump + migration."""
    from aim_playground.spec import spec_json_schema

    check_golden("spec_schema.json", spec_json_schema())


def test_golden_scenario_json_schema():
    """GOLD-009 The no-code scenario format schema is pinned; a change requires an aim_scenario bump."""
    from aim_playground.scenario import scenario_json_schema

    check_golden("scenario_schema.json", scenario_json_schema())


def test_golden_card_schema():
    """GOLD-010 The harness-card JSON Schema is pinned; a breaking change bumps card_version, an optional field with a default (e.g. `receipt`) does not."""
    from aim_playground.card import HarnessCard

    check_golden("card_schema.json", HarnessCard.model_json_schema())
