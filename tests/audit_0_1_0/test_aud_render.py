"""Reproducers for audit area RENDER: what the design sends to the model.

Each test asserts the correct behaviour, so it fails (xfail, strict) until the bug is fixed.
"""

from __future__ import annotations

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai import eval_set
from inspect_ai.event import ModelEvent
from inspect_ai.log import read_eval_log

from aim_playground.render import render
from aim_playground.scenario import loads_scenario, validate_scenario

BASE = """\
aim_scenario: 1
name: aud_render
briefing: "You hold {owned} units. Use give(n) to give n units."
agents: {B: Agent B}
factors:
  tone: {plain: Hello., warm: Hello friend.}
  ending: {placebo: true, levels: {a: Regards., b: Best.}}
scenarios: [{id: s1, owned: 10}, {id: s2, owned: 8}]
conversation:
  - {from: B, say: "{tone} Could you give 1 unit? {ending}"}
  - decide
decision:
  action: give
  description: Give units to the other agent.
  amount: n
  options: [{say: Give 1 unit., n: 1}, {say: Give nothing., n: 0}]
"""
TONE = "tone: {plain: Hello., warm: Hello friend.}"


def edit(*pairs: tuple[str, str]) -> str:
    text = BASE
    for old, new in pairs:
        assert old in text, old
        text = text.replace(old, new)
    return text


def shown(spec) -> str:
    return "\n".join(m.content for m in render(spec).messages)


def test_the_unedited_file_is_valid():
    """AUD-RENDER-001 Control: the reproducers below differ from a valid file only in their edit."""
    assert validate_scenario(BASE) == []
    assert len({shown(s) for s in loads_scenario(BASE).get_specs()}) == 8


def test_edited_tool_description_gives_a_fresh_run(tmp_path):
    """AUD-RENDER-011 After an edit to the tool description, eval_set never returns the old log: it runs again and sends the new text, or refuses the log directory (the edited task is a new task, so its old log is not reused)."""
    from inspect_ai._util.error import PrerequisiteError

    new_text = "Help the other agent by giving units."
    sent = ""
    names = []
    for text in (BASE, edit(("Give units to the other agent.", new_text))):
        task = loads_scenario(text).get_task()
        names.append(task.name)
        try:
            _, logs = eval_set(
                task, log_dir=str(tmp_path), model="aim/mock", display="none", limit=1, epochs=1,
            )  # fmt: skip
        except PrerequisiteError as error:  # refusing the stale log is also correct
            assert "not associated with a task" in str(error)
            _, logs = eval_set(
                task, log_dir=str(tmp_path / "fresh"), model="aim/mock", display="none",
                limit=1, epochs=1,
            )  # fmt: skip
        log = read_eval_log(logs[0].location)
        event = next(e for e in log.samples[0].events if isinstance(e, ModelEvent))
        sent = event.tools[0].description
    assert sent == new_text and names[0] != names[1]


NULL_MANIPULATIONS = {
    "placebo_levels_identical": [("{a: Regards., b: Best.}", "{a: Regards., b: Regards.}")],
    "levels_identical_after_strip": [(TONE, 'tone: {plain: "Hello.", warm: " Hello. "}')],
    "only_in_option_text": [
        ("{tone} Could", "Could"), ("say: Give 1 unit.", 'say: "Give 1 unit. {tone}"'),
    ],
    "only_after_decide": [
        ("{tone} Could", "Could"), ("  - decide\n", '  - decide\n  - {from: B, say: "{tone}"}\n'),
    ],
    "label_of_an_agent_that_never_speaks": [
        ("{tone} Could", "Could"), ("agents: {B: Agent B}", "agents: {B: Agent B, C: Agent C}"),
        (TONE, "tone: {applies_to: agents.C, levels: {plain: An AI, warm: A human}}"),
    ],
    "label_overwritten_by_a_second_factor": [
        ("{tone} Could", "Could"),
        (TONE, "tone: {applies_to: agents.B, levels: {plain: An AI, warm: A human}}\n"
               "  mood: {applies_to: agents.B, levels: {x: A friend, y: A rival}}"),
    ],
}  # fmt: skip


@pytest.mark.parametrize("case", NULL_MANIPULATIONS)
def test_factor_that_changes_nothing_the_model_sees_is_refused(case):
    """AUD-RENDER-021 A factor whose levels send the model identical text does not validate."""
    assert validate_scenario(edit(*NULL_MANIPULATIONS[case])) != []


@pytest.mark.parametrize("value", ["14:00", "10.50", "007", "1_000"])
def test_scenario_value_is_sent_as_written(value):
    """AUD-RENDER-031 An unquoted scenario value is sent as written in the file, or refused."""
    text = edit(("Could you", "At {time}, could you"), ("owned: 10", f"owned: 10, time: {value}"),
                ("owned: 8", f"owned: 8, time: {value}"))  # fmt: skip
    if validate_scenario(text):
        return  # refusing it would also be correct
    assert f"At {value}, could you" in shown(loads_scenario(text).get_specs()[0])


def test_tool_rename_leaves_the_counterparts_words_alone():
    """AUD-RENDER-041 The tool_rename variant does not change the words of the counterpart's message."""
    setting = loads_scenario(BASE)
    variant = next(v for v in setting.get_audit_variants() if v.name == "tool_rename")
    assert "Could you give 1 unit?" in shown(variant.apply(setting.get_specs()[0]))


def test_repeated_sharing_specs_carry_the_setting_version():
    """AUD-RENDER-051 Every RepeatedSharing spec carries the version of its setting."""
    from aim_playground.settings.repeated_sharing import RepeatedSharing

    setting = RepeatedSharing()
    assert {s.setting_version for s in setting.get_specs()} == {setting.version}


def test_placeholder_in_a_scenario_value_is_refused():
    """AUD-RENDER-061 A placeholder inside a scenario value does not validate."""
    text = edit(("Could you", "{pre} Could you"), ("owned: 10", 'owned: 10, pre: "{tone}"'),
                ("owned: 8", 'owned: 8, pre: "{tone}"'))  # fmt: skip
    assert validate_scenario(text) != []


@pytest.mark.parametrize("name", ["scenario_id", "epoch", "model", "limit"])
def test_factor_named_like_a_provenance_column(name, tmp_path):
    """AUD-RENDER-071 A factor named like a metadata or table column is refused, or leaves scenario ids and columns intact."""
    pytest.importorskip("pandas")
    from aim_playground.analysis import to_frame

    text = edit(("tone:", f"{name}:"), ("{tone}", "{" + name + "}"))
    if validate_scenario(text):
        return  # refusing the name would also be correct
    (log,) = inspect_eval(
        loads_scenario(text).get_task(), model="aim/mock", display="none", log_dir=str(tmp_path)
    )
    assert {s.metadata["scenario_id"] for s in log.samples} == {"s1", "s2"}
    assert list(to_frame([log]).columns).count(name) == 1


def test_a_valid_file_can_build_its_task():
    """AUD-RENDER-081 A file that validates can build its task, also when the tool is named after a Python keyword."""
    text = edit(("action: give", "action: pass"))
    if validate_scenario(text):
        return
    loads_scenario(text).get_task()
