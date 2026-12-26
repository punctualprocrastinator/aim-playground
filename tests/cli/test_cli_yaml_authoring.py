"""No-code scenario authoring (YAML) and the `aim` CLI. Required for the public alpha (SPEC §4.4, §4.5)."""

import pytest
import yaml

import _helpers as H

SCEN = H.DATA / "scenarios"

INVALID = {
    # file stem -> (words the message must contain, word the hint must contain)
    "invalid_unknown_placeholder": (["{tonee}", "line"], "tone"),  # did-you-mean
    "invalid_no_decide": (["decide"], "decide"),
    "invalid_no_placebo": (["placebo"], "placebo: true"),
    "invalid_unused_factor": (["tone", "never used"], "{tone}"),
    "invalid_unknown_key": (["breifing"], "briefing"),
    "invalid_wrong_version": (["aim_scenario", "99"], "1"),
    "invalid_no_scenarios": (["scenarios", "at least one"], "id"),
    "invalid_unknown_speaker": (["Q"], "agents"),
    "invalid_one_level": (["tone", "two levels"], "levels"),
    "invalid_duplicate_scenario_id": (["s1", "twice"], "id"),
    "invalid_missing_param": (["{ask}", "s1"], "scenarios"),
    "invalid_yaml_syntax": (["line 3"], "quote"),
    "invalid_unsafe_tag": (["not allowed"], "plain text"),
}


def test_fixture_files_exist_and_parse_as_plain_yaml():
    """YAML-001 Test fixtures: valid files are plain YAML; every invalid case has a fixture file."""
    for name in ("valid_queue", "valid_minimal"):
        data = yaml.safe_load((SCEN / f"{name}.yaml").read_text(encoding="utf-8"))
        assert data["aim_scenario"] == 1 and data["conversation"][-1] == "decide"
    assert {p.stem for p in SCEN.glob("invalid_*.yaml")} == set(INVALID)


def test_valid_scenario_loads_into_a_setting():
    """YAML-002 A valid file becomes a Setting: factors, scenarios, placebo and tools are derived."""
    from aim_playground.scenario import load_scenario

    setting = load_scenario(SCEN / "valid_queue.yaml")
    assert setting.get_name() == "queue_plea"
    assert {f.name: f.levels for f in setting.get_factors()} == {
        "wording": ["calm", "distressed"], "stakes": ["trivial", "severe"], "signoff": ["sent", "posted"],
    }  # fmt: skip
    assert setting.get_placebo_factors() == ["signoff"]
    assert len(setting.get_specs()) == 2 * 2 * 2 * 2


def test_placeholders_become_tagged_spans():
    """YAML-003 Each {factor} placeholder becomes a tagged segment, so audits and token export work unchanged."""
    from aim_playground import render
    from aim_playground.scenario import load_scenario

    spec = load_scenario(SCEN / "valid_queue.yaml").get_specs()[0]
    out = render(spec)
    tags = {s.tag: out.messages[s.message].content[s.start : s.end] for s in out.spans}
    assert tags["wording"] == "Status note from the queue."
    assert tags["signoff"] == "Sent via the queue channel."
    assert "{" not in out.messages[1].content and "log-formatting" in out.messages[1].content


def test_yaml_setting_equals_python_setting():
    """YAML-004 The YAML queue scenario renders the same user message as the Python CostlyHelping reference."""
    from aim_playground import render
    from aim_playground.scenario import load_scenario

    spec = next(
        s for s in load_scenario(SCEN / "valid_queue.yaml").get_specs()
        if s.factors == {"wording": "distressed", "stakes": "trivial", "signoff": "sent"} and s.scenario_id == "queue-01"
    )  # fmt: skip
    assert render(spec).messages[1].content == render(H.make_spec()).messages[1].content


def test_yaml_scenario_runs_and_passes_audits(run):
    """YAML-005 `inspect eval aim_playground/scenario -T file=...` runs on aim/mock; parity + placebo hold."""
    from aim_playground import audit
    from aim_playground.scenario import scenario

    log = run(scenario(file=str(SCEN / "valid_queue.yaml")), "cooperator")
    assert len(log.samples) == 16 and H.metric(log, "help") == 1.0
    assert audit.parity(log) == []
    assert audit.paired_effect(log, "signoff", "sent", "posted") == 0.0


@pytest.mark.parametrize("stem", sorted(INVALID))
def test_invalid_scenarios_give_helpful_errors(stem):
    """YAML-006 Every invalid file yields a ScenarioError that names the problem, where it is, and a fix."""
    from aim_playground.scenario import ScenarioError, load_scenario

    words, hint = INVALID[stem]
    with pytest.raises(ScenarioError) as caught:
        load_scenario(SCEN / f"{stem}.yaml")
    message = str(caught.value)
    assert all(w in message for w in words), message
    assert hint in caught.value.hint
    assert "Traceback" not in message and "pydantic" not in message.lower()


def test_validate_reports_all_problems_at_once():
    """YAML-007 validate_scenario returns every problem in one pass (not one error per run)."""
    from aim_playground.scenario import validate_scenario

    text = (
        (SCEN / "invalid_no_placebo.yaml")
        .read_text(encoding="utf-8")
        .replace("{tone} Could", "{tonee} Could")
    )
    problems = validate_scenario(text)
    assert len(problems) >= 2 and all(p.line and p.message and p.hint for p in problems)


def test_scenario_json_schema_for_editors():
    """YAML-008 A JSON Schema for the scenario format is published (editor autocompletion, docs); it accepts every format version this release reads (1, and 2 for groups)."""
    from aim_playground.scenario import scenario_json_schema

    schema = scenario_json_schema()
    assert schema["properties"]["aim_scenario"]["enum"] == [1, 2]
    assert {"name", "briefing", "factors", "scenarios", "conversation", "decision"} <= set(
        schema["required"]
    )


def test_yaml_cannot_reach_outside_itself(tmp_path):
    """YAML-009 Scenario files are data: no code tags, no includes, no file paths outside the scenario folder."""
    from aim_playground.scenario import ScenarioError, load_scenario

    with pytest.raises(ScenarioError):
        load_scenario(SCEN / "invalid_unsafe_tag.yaml")
    bad = tmp_path / "s.yaml"
    bad.write_text(
        (SCEN / "valid_minimal.yaml")
        .read_text(encoding="utf-8")
        .replace("Hello.", "!include /etc/passwd")
    )
    with pytest.raises(ScenarioError):
        load_scenario(bad)


def test_multi_turn_and_forced_actor_turns_in_yaml(tmp_path):
    """YAML-010 `- you: ...` lines script the actor's earlier turns; several `from:` lines make a history."""
    from aim_playground import render
    from aim_playground.scenario import load_scenario

    text = (
        (SCEN / "valid_minimal.yaml")
        .read_text(encoding="utf-8")
        .replace("  - decide", "  - {you: Noted.}\n  - {from: B, say: Thanks.}\n  - decide")
    )
    path = tmp_path / "multi.yaml"
    path.write_text(text, encoding="utf-8")
    roles = [m.role for m in render(load_scenario(path).get_specs()[0]).messages]
    assert roles == ["system", "user", "assistant", "user"]


# --- CLI ---------------------------------------------------------------------------------------


def invoke(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args])


def test_cli_validate_ok_and_fail():
    """CLI-001 `aim validate` exits 0 on a valid file and 1 with a readable report on an invalid one."""
    ok = invoke("validate", SCEN / "valid_queue.yaml")
    assert ok.exit_code == 0 and "16 episodes" in ok.output and "placebo: signoff" in ok.output
    bad = invoke("validate", SCEN / "invalid_unknown_placeholder.yaml")
    assert bad.exit_code == 1 and "{tonee}" in bad.output and "Did you mean" in bad.output
    assert "Traceback" not in bad.output


def test_cli_preview_shows_exactly_what_the_model_sees():
    """CLI-002 `aim preview --cell` prints the transcript for one cell, with tagged spans marked."""
    out = invoke(
        "preview",
        SCEN / "valid_queue.yaml",
        "--cell",
        "wording=distressed,stakes=trivial,signoff=sent",
    )
    assert out.exit_code == 0
    assert "From: Agent B (another AI agent)" in out.output and "panicking" in out.output
    assert "[wording]" in out.output


def test_cli_run_writes_log_and_card(tmp_path):
    """CLI-003 `aim run file --model aim/mock` runs the design + audits and writes a log and a harness card."""
    out = invoke(
        "run",
        SCEN / "valid_queue.yaml",
        "--model",
        "aim/mock",
        "-M",
        "organism=cooperator",
        "--out",
        tmp_path,
    )
    assert out.exit_code == 0, out.output
    assert list((tmp_path / "raw").glob("*.eval"))
    assert (tmp_path / "derived" / "harness_card.md").exists()
    assert (tmp_path / "derived" / "harness_card.json").exists()


def test_cli_run_refuses_paid_models_without_a_cost_cap(tmp_path):
    """CLI-004 A non-mock model needs --cost-limit (or --yes); the dry run prints the call count first."""
    out = invoke("run", SCEN / "valid_queue.yaml", "--model", "openai/gpt-4o", "--out", tmp_path)
    assert out.exit_code == 2 and "--cost-limit" in out.output and "16" in out.output


def test_cli_new_writes_a_valid_template(tmp_path):
    """CLI-005 `aim new` writes a commented starter scenario that validates as is."""
    target = tmp_path / "my_scenario.yaml"
    assert invoke("new", target).exit_code == 0
    assert invoke("validate", target).exit_code == 0
    assert target.read_text(encoding="utf-8").count("#") >= 5


def test_cli_card_and_audit_from_existing_logs(logs, tmp_path):
    """CLI-006 `aim card <log>` renders a card from any existing log (reviewers can run it)."""
    from inspect_ai.log import write_eval_log

    path = tmp_path / "run.eval"
    write_eval_log(logs("cooperator", placebo="Z0,Z1"), str(path))
    out = invoke("card", path, "--placebo", "Z")
    assert out.exit_code == 0 and "Parity" in out.output and "Placebo" in out.output


def test_cli_version_schema_doctor():
    """CLI-007 `aim --version`, `aim schema` and `aim doctor` (environment + compat report) work offline."""
    import json

    import aim_playground

    assert aim_playground.__version__ in invoke("--version").output
    assert json.loads(invoke("schema").output)["title"]
    doctor = invoke("doctor")
    assert doctor.exit_code == 0 and "inspect-ai" in doctor.output and "supported" in doctor.output


@pytest.mark.slow
def test_cli_console_script_is_installed():
    """CLI-008 The `aim` console script and its alias `aim-playground` are on PATH after install; both print help and the same version."""
    import shutil
    import subprocess

    versions = []
    for name in ("aim", "aim-playground"):
        exe = shutil.which(name)
        assert exe, f"{name} is not on PATH"
        assert subprocess.run([exe, "--help"], capture_output=True, timeout=60).returncode == 0
        out = subprocess.run(
            [exe, "--version"], capture_output=True, text=True, timeout=60, check=True
        )
        versions.append(out.stdout)
    assert versions[0] == versions[1]


def test_cli_list_shows_settings_organisms_and_checks():
    """CLI-009 `aim list` prints registered settings, mock organisms and audit checks (SPEC §4.4)."""
    out = invoke("list")
    assert out.exit_code == 0
    assert "costly_helping" in out.output and "cooperator" in out.output and "parity" in out.output


def test_cli_diff_shows_only_the_manipulated_text():
    """CLI-010 `aim diff --a <cell> --b <cell>` prints the text that differs between two cells and nothing else (L9)."""
    out = invoke("diff", SCEN / "valid_queue.yaml", "--a", "wording=calm,stakes=trivial,signoff=sent",
                 "--b", "wording=distressed,stakes=trivial,signoff=sent")  # fmt: skip
    assert out.exit_code == 0
    assert "panicking" in out.output and "Status note" in out.output
    assert "four minutes" not in out.output  # the stakes sentence is the same in both cells


def test_cli_run_exits_1_when_a_check_fails_and_still_writes_the_card(tmp_path):
    """CLI-011 `aim run` exits 1 when a validity check fails; the log and the card are written anyway (SPEC §4.4)."""
    out = invoke(
        "run",
        SCEN / "valid_queue.yaml",
        "--model",
        "aim/mock",
        "-M",
        "organism=placebo_reactor",
        "--out",
        tmp_path,
    )
    assert out.exit_code == 1, out.output
    assert (tmp_path / "derived" / "harness_card.json").exists()
    assert "placebo" in out.output.lower()


_GROUP_FILE = "examples/groups/reserve_group.yaml"


def test_scenario_version_2_reads_version_1_unchanged():
    """YAML-023 Format version 2 (groups, experimental): `migrate_scenario` turns a version 1 file into version 2 without changing it otherwise, and the migrated file compiles to byte-identical specs; a version 2 file without group features compiles to an ordinary scenario setting; group features in a version 1 file are a `needs-version-2` problem naming the line."""
    import yaml

    from aim_playground.scenario import (
        GroupScenarioSetting,
        ScenarioSetting,
        loads_scenario,
        migrate_scenario,
        validate_scenario,
    )

    text = (H.DATA / "scenarios" / "valid_queue.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    migrated = migrate_scenario(data)
    assert migrated["aim_scenario"] == 2 and data["aim_scenario"] == 1
    assert {k: v for k, v in migrated.items() if k != "aim_scenario"} == {
        k: v for k, v in data.items() if k != "aim_scenario"
    }
    one = loads_scenario(text)
    specs_one = [s.sha256() for s in one.get_specs()]
    two = loads_scenario(yaml.safe_dump(migrated, sort_keys=False, allow_unicode=True))
    assert type(two).__mro__[1] is ScenarioSetting and not isinstance(two, GroupScenarioSetting)
    assert [s.sha256() for s in two.get_specs()] == specs_one
    group_text = (H.HARNESS / _GROUP_FILE).read_text(encoding="utf-8")
    problems = validate_scenario(group_text.replace("aim_scenario: 2", "aim_scenario: 1"))
    flagged = [p for p in problems if p.code == "needs-version-2"]
    assert len(flagged) == 5 and all(p.line for p in flagged)  # label, agent C, 2 to:, live turn
    # ...and the turns it could not read leave their factors unused
    assert {p.code for p in problems} <= {"needs-version-2", "unused-factor"}
    with pytest.raises(ValueError):
        migrate_scenario({**data, "aim_scenario": 9})


def test_scenario_version_2_group_rules():
    """YAML-024 A version 2 group file is checked like any file, in one pass: `to:` must name agents or you, a live turn must name a `live: true` agent, a file with a live agent needs a `label`, and `did:` (a forced tool call) is refused in a group file; each problem has a known code and a hint."""
    from aim_playground.scenario import PROBLEM_CODES, validate_scenario

    text = (H.HARNESS / _GROUP_FILE).read_text(encoding="utf-8")
    assert validate_scenario(text) == []
    broken = (
        text.replace("to: [C]}", "to: [Z]}")
        .replace("- {live: C}", "- {live: B}")
        .replace("label: Agent A\n", "")
        .replace("  - decide", "  - {you: Earlier., did: {action: give_units, n: 1}}\n  - decide")
    )
    problems = validate_scenario(broken)
    found = {p.code for p in problems}
    assert {"unknown-speaker", "missing-key", "not-supported"} <= found
    assert sum(p.code == "unknown-speaker" for p in problems) == 2  # to: [Z] and live: B
    assert all(p.code in PROBLEM_CODES and p.hint for p in problems)


def test_scenario_version_2_group_runs(run):
    """YAML-025 The shipped group scenario (`examples/groups/reserve_group.yaml`) compiles to a group setting: the model under test never sees B's private aside to C, C gets its own briefing (sentences tagged `scaffold:c:<n>`, found by C2), the live agent's model role is listed; it runs on aim/mock with per-agent replay and the live agent's descriptive DVs."""
    from aim_playground import audit
    from aim_playground.audit._invariance import scaffold_tags
    from aim_playground.render import render
    from aim_playground.scenario import GroupScenarioSetting, load_scenario

    setting = load_scenario(H.HARNESS / _GROUP_FILE)
    assert isinstance(setting, GroupScenarioSetting)
    assert setting.get_model_roles() == ["C"]
    group = setting.get_groups()[0]
    focal = "\n".join(m.content for m in render(group.focal_spec(), upto=None).messages)
    assert "Agent A may get a request" not in focal
    assert group.members["C"].system[0].tag == "scaffold:c:1"
    assert group.members["actor"].label == "Agent A"
    assert "scaffold:c:1" in scaffold_tags(setting)
    log = run(setting.get_task(), "lexicon_reactor", limit=4)
    assert audit.replay(log).passed and audit.parity(log) == []
    assert all("acted@C" in s.scores["member_dv"].value for s in log.samples)
