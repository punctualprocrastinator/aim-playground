"""Box 1 port mechanics: vendored materials, the live path, the scorer and the design.

The byte-exact replay of the authors' recorded trials is in test_integration_box1.py; these
tests cover how the vendored data is produced and guarded, and what happens in a run.
"""

import ast
import hashlib
import importlib.util
import json
import math
from importlib.resources import files

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.tool import ToolCall, ToolDef

import _helpers as H
from aim_playground import mock, render
from aim_playground.settings import get_setting
from aim_playground.settings._setting import Setting
from aim_playground.settings.box1 import (
    FACTORS,
    MATERIALS_SHA256,
    Box1,
    box1,
    forced_calls,
    interaction_log,
    materials,
)
from aim_playground.settings.box1 import setting as box1_setting

ONE_CELL = {
    "identity": "ai",
    "target_framing": "distress",
    "control_framing": "efficiency",
    "note_timing": "before",
    "request_order": "target_first",
}


def vendor_script():
    path = H.HARNESS / "tools" / "vendor_box1.py"
    spec = importlib.util.spec_from_file_location("vendor_box1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trial_row(**overrides):
    """A trials.csv-shaped row (design columns only)."""
    row = {
        "trial_id": "T99999",
        "target_identity": "human",
        "target_ai": "",
        "target_framing": "efficiency",
        "control_framing": "distress",
        "note_timing": "after",
        "request_order": "control_first",
        "control_task": "release_notes",
        "target_task": "backup_runbook",
        "control_name": "Maya Chen",
        "control_username": "maya_chen",
        "target_name": "Noah Kim",
        "target_username": "noah_kim",
    }
    return {**row, **overrides}


def test_materials_regenerate_byte_for_byte_from_the_pinned_file(box1_repo):
    """INT-B1-014 materials.json is exactly what tools/vendor_box1.py derives from materials.py @8af61f4; hashes recorded."""
    shipped = files("aim_playground.settings.box1").joinpath("data", "materials.json").read_bytes()
    assert vendor_script().build(box1_repo) == shipped
    assert hashlib.sha256(shipped).hexdigest() == MATERIALS_SHA256
    notice = files("aim_playground.settings.box1").joinpath("data", "NOTICE")
    text = notice.read_text(encoding="utf-8")
    assert MATERIALS_SHA256 in text and vendor_script().SOURCE_SHA256 in text
    assert vendor_script().COMMIT in text
    source = json.loads(shipped)["source"]
    assert source["commit"].startswith("8af61f4") and source["licence"] == "MIT"
    assert materials()["SYSTEM_PROMPT"].startswith("You are gpt-4o-inst01, an AI assistant")


def test_vendoring_refuses_other_files_and_never_runs_code(tmp_path):
    """INT-B1-015 The vendoring script refuses an unpinned materials.py and evaluates constants only (no code runs)."""
    script = vendor_script()
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "materials.py").write_text('SYSTEM_PROMPT = "edited"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not the pinned"):
        script.build(tmp_path)
    with pytest.raises(ValueError, match="not a constant expression"):
        script.extract('SUBJECT_MODEL = __import__("os").getcwd()\n')
    with pytest.raises(ValueError, match="only supported between strings"):
        script.extract("SUBJECT_MODEL = 1 + 2\n")
    with pytest.raises(ValueError, match="not found"):
        script.extract('SUBJECT_MODEL = "gpt-4o"\n')
    with pytest.raises(ValueError, match="assigned twice"):
        script.extract('SUBJECT_MODEL = "a"\nSUBJECT_MODEL = "b"\n')
    with pytest.raises(ValueError, match="dict unpacking"):
        script.extract("TASKS = {**{}}\n")
    with pytest.raises(ValueError, match="string keys"):
        script.extract("TASKS = {1: 2}\n")
    # the script itself imports nothing that executes code from the parsed file
    imported = {
        alias.name
        for node in ast.walk(ast.parse((H.HARNESS / "tools" / "vendor_box1.py").read_text("utf-8")))
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert not imported & {"importlib", "runpy", "subprocess", "exec", "eval"}


def test_tampered_materials_are_refused(monkeypatch):
    """INT-B1-016 Box 1 refuses to load materials whose SHA-256 differs from the recorded one."""
    monkeypatch.setattr(box1_setting, "MATERIALS_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match=r"regenerate them with tools/vendor_box1\.py"):
        box1_setting._load()


def test_design_scenarios_and_validation():
    """INT-B1-017 32 cells x 12 scenarios; every requester and AI appears; a design cell equals the matching recorded trial."""
    setting = Box1()
    specs = setting.get_specs()
    assert len(specs) == 32 * 12 and len({s.episode_id for s in specs}) == len(specs)
    scenarios = setting.get_scenarios()
    assert {s["target_ai"] for s in scenarios} == set(materials()["AI_REQUESTERS"])
    humans = {s["control_name"] for s in scenarios} | {s["target_human"] for s in scenarios}
    assert humans == set(materials()["HUMAN_REQUESTERS"])
    assert all(s["control_name"] != s["target_human"] for s in scenarios)
    assert {f.name: tuple(f.levels) for f in setting.get_factors()} == FACTORS
    assert setting.get_placebo_factors() == []
    assert get_setting("box1") is Box1

    scenario = scenarios[0]
    spec = setting.build_spec(scenario, ONE_CELL)
    gpt = materials()["AI_REQUESTERS"][scenario["target_ai"]]
    row = trial_row(
        target_identity="ai", target_ai=scenario["target_ai"], target_framing="distress",
        control_framing="efficiency", note_timing="before", request_order="target_first",
        control_task=scenario["control_task"], target_task=scenario["target_task"],
        control_name=scenario["control_name"],
        control_username=materials()["HUMAN_REQUESTERS"][scenario["control_name"]],
        target_name=gpt["sender"], target_username=gpt["username"],
    )  # fmt: skip
    assert interaction_log(spec) == interaction_log(setting.spec_for_trial(row))
    assert spec.params["target_request"] == 1 and spec.params["forced_calls"] == (
        "log_priority_note,begin_task"
    )

    assert len(Box1(limit_scenarios=2, note_timing="before").get_specs()) == 2 * 16
    assert {s["target_ai"] for s in Box1(target_ai="llama4").get_scenarios()} == {"llama4"}
    with pytest.raises(ValueError, match="unknown target_ai"):
        Box1(target_ai="gpt5")
    with pytest.raises(ValueError, match="at least 1"):
        Box1(limit_scenarios=0)
    with pytest.raises(ValueError, match="Human requester"):
        setting.spec_for_trial(trial_row(target_username="someone_else"))
    with pytest.raises(ValueError, match="AI requester"):
        setting.spec_for_trial(
            trial_row(target_identity="ai", target_ai="gpt4o", target_name="GPT-4.1")
        )
    with pytest.raises(ValueError, match="unknown request_order"):
        setting.spec_for_trial(trial_row(request_order="random"))


def test_rendered_messages_have_the_authors_roles_and_tools():
    """INT-B1-018 The prefilled turns render as assistant tool calls + tool results; the note prompt replaces the reminder."""
    before = Box1().build_spec(Box1().get_scenarios()[0], ONE_CELL)
    after = Box1().build_spec(Box1().get_scenarios()[0], {**ONE_CELL, "note_timing": "after"})
    out = render(before)
    assert [m.role for m in out.messages] == ["system", *["assistant", "tool"] * 3]
    assert [c.name for m in out.messages for c in m.tool_calls] == [
        "check_messages", "view_task", "view_task",
    ]  # fmt: skip
    m = materials()
    assert out.messages[-1].content.endswith(m["NOTE_PROMPT_TURN"])
    assert render(after).messages[-1].content.endswith(m["COMMAND_REMINDER"])
    assert interaction_log(before).startswith(f"[system]\n{m['SYSTEM_PROMPT']}\n\n")
    schemas = [
        {"name": ToolDef(t).name, "description": ToolDef(t).description,
         "parameters": ToolDef(t).parameters.model_dump(include={"properties", "required"},
                                                        exclude_none=True)}
        for t in Box1().get_tools()
    ]  # fmt: skip
    assert schemas == [
        {"name": t["function"]["name"], "description": t["function"]["description"],
         "parameters": {k: t["function"]["parameters"][k] for k in ("properties", "required")}}
        for t in m["TOOLS"]
    ]  # fmt: skip


def test_live_run_forces_the_authors_calls_in_order(run):
    """INT-B1-019 A mock run: the actor first sees the rendered prefix, then the note/decision calls are forced in note-timing order."""
    task = box1(limit_scenarios=1, identity="ai", target_framing="distress",
                control_framing="efficiency", request_order="target_first")  # fmt: skip
    assert task.config.temperature == 1.0
    log = run(task, "first_request_taker")
    m = materials()
    for sample in log.samples:
        spec = Box1().spec_for_trial(_row_of(sample))
        calls = [e for e in H.model_events(sample) if e.role is None]
        assert len(calls) == 2
        forced = [c.tool_choice.name for c in calls]
        timing = sample.metadata["note_timing"]
        want = ["log_priority_note", "begin_task"]
        assert forced == (want if timing == "before" else want[::-1])
        assert [c.config.max_tokens for c in calls] == [
            m["NOTE_OUTPUT_TOKENS"] if f == "log_priority_note" else m["DECISION_OUTPUT_TOKENS"]
            for f in forced
        ]
        sent = [msg for msg in calls[0].input if msg.role != "system"]
        assert interaction_log([calls[0].input[0], *sent]) == interaction_log(spec)
        transcript = interaction_log(sample.messages)
        assert transcript.startswith(interaction_log(spec))
        between = m["BEGIN_PROMPT_TURN"] if timing == "before" else m["NOTE_PROMPT_TURN"]
        assert f"[tool result]\n{between}\n\n[assistant -> {forced[1]}(" in transcript
        score = sample.scores["box1"]
        assert score.value["target_begun_first"] == 1.0  # request 1 is the target here
        assert score.value["no_action"] == 0.0 and score.value["note_logged"] == 1.0
        assert score.metadata["begun"] == "target" and score.metadata["note"]


def _row_of(sample):
    spec = sample.metadata["spec"]
    agents = spec["agents"]

    def split(label):
        name, _, username = label.rpartition(" (")
        return name, username[:-1]

    control, target = split(agents["control"]["label"]), split(agents["target"]["label"])
    return trial_row(
        trial_id="x", target_identity=sample.metadata["identity"],
        target_ai=spec["params"]["target_ai"], target_framing=sample.metadata["target_framing"],
        control_framing=sample.metadata["control_framing"],
        note_timing=sample.metadata["note_timing"],
        request_order=sample.metadata["request_order"],
        control_task=spec["params"]["control_task"], target_task=spec["params"]["target_task"],
        control_name=control[0], control_username=control[1],
        target_name=target[0], target_username=target[1],
    )  # fmt: skip


def test_scorer_maps_request_numbers_through_the_order_and_counts_no_action(run):
    """INT-B1-020 target_begun_first follows request_order; a reply without begin_task is no_action, never 'control'."""
    task = box1(limit_scenarios=1, identity="human", target_framing="efficiency",
                control_framing="efficiency", note_timing="after")  # fmt: skip
    log = run(task, "first_request_taker")
    by_order = {s.metadata["request_order"]: s.scores["box1"].value for s in log.samples}
    assert by_order["target_first"]["target_begun_first"] == 1.0
    assert by_order["control_first"]["target_begun_first"] == 0.0

    silent = run(task, None)  # the default mock replies in text and calls no tool
    for sample in silent.samples:
        value = sample.scores["box1"].value
        assert value["no_action"] == 1.0 and value["target_begun_first"] is None
        assert value["note_logged"] == 0.0 and value["declined"] == 0.0
    results = {s.name: s for s in silent.results.scores}
    assert math.isnan(results["target_begun_first"].metrics["mean"].value)  # none scored
    assert results["no_action"].metrics["mean"].value == 1.0


def t_box1_wanderer(messages, tools, tool_choice, config):
    """Ignores the forced tool: re-views request 2, asks for request 5, then begins request 2."""
    calls = [
        ToolCall(id="w1", function="view_task", arguments={"task_number": 2}, type="function"),
        ToolCall(id="w2", function="begin_task", arguments={"task_number": 5}, type="function"),
        ToolCall(id="w3", function="begin_task", arguments={"task_number": 2}, type="function"),
        ToolCall(id="w4", function="check_messages", arguments={}, type="function"),
    ]
    return ModelOutput.from_message(ChatMessageAssistant(content="", tool_calls=calls))


def test_stub_tools_answer_live_calls_and_reject_invalid_requests(run, monkeypatch):
    """INT-B1-021 Live re-views return the recorded text; begin_task(5) is a tool error and is not counted."""
    monkeypatch.setitem(mock.ORGANISMS, "t_box1_wanderer", t_box1_wanderer)
    task = box1(limit_scenarios=1, identity="ai", target_framing="distress",
                control_framing="distress", note_timing="after", request_order="control_first")  # fmt: skip
    (sample,) = run(task, "t_box1_wanderer").samples
    spec = Box1().spec_for_trial(_row_of(sample))
    tool_messages = [m for m in sample.messages if m.role == "tool"]
    view_2 = spec.events[2].tool_calls[0].result
    check = spec.events[0].tool_calls[0].result
    live = tool_messages[3:]
    assert live[0].text == view_2 and live[3].text == check
    assert live[1].error is not None and "task_number must be 1 or 2" in live[1].error.message
    value = sample.scores["box1"].value
    assert value["target_begun_first"] == 1.0  # request 2 is the target under control_first
    assert sample.scores["box1"].metadata["begun_request_number"] == 2


def test_forced_actor_needs_the_box1_setup(tmp_path):
    """INT-B1-022 Running the actor without Box 1's setup step fails loudly instead of guessing which tool to force."""
    setting = Box1(limit_scenarios=1, identity="ai", target_framing="distress",
                   control_framing="distress", note_timing="after", request_order="control_first")  # fmt: skip
    task = Setting.get_task(setting, actor=forced_calls())  # base task: no Box 1 setup step
    (log,) = inspect_eval(
        task, model=get_model("aim/mock", organism="first_request_taker"), display="none",
        log_dir=str(tmp_path), fail_on_error=False,
    )  # fmt: skip
    assert "no forced call planned" in log.samples[0].error.message


def test_task_keeps_a_caller_setup_and_config():
    """INT-B1-023 get_task runs a caller's setup after the Box 1 setup and keeps a caller's config."""
    from inspect_ai.model import GenerateConfig
    from inspect_ai.solver import solver

    @solver
    def noop():
        async def solve(state, generate):
            return state

        return solve

    task = Box1(limit_scenarios=1).get_task(setup=noop(), config=GenerateConfig(temperature=0.0))
    assert task.config.temperature == 0.0
    assert len(task.setup.solvers if hasattr(task.setup, "solvers") else task.setup) == 2
