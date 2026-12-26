"""Audit reproducers: a group member's data reaches the right member and the right record."""

from __future__ import annotations

from pathlib import Path

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.event import ModelEvent
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageTool,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    get_model,
    modelapi,
)
from inspect_ai.tool import ToolCall, ToolCallError

from aim_playground import audit
from aim_playground.audit._logs import resolved
from aim_playground.audit._runs import variant_task
from aim_playground.group import GroupEvent, GroupSpec, Member, group_controller
from aim_playground.mech.experiment.grouplog import GroupLogSetting
from aim_playground.render import render
from aim_playground.settings.group_monitor import GroupMonitor
from aim_playground.settings.group_reserve import GroupReserve, group_reserve
from aim_playground.spec import Decision, Option, Segment
from aim_playground.tools import decline_to_continue, stub_tool


class _Fixed(ModelAPI):
    """Stand-in provider: every call returns the same tool calls (or the text "ok")."""

    def __init__(self, model_name, base_url=None, api_key=None, config=GenerateConfig(),  # noqa: B008
                 calls=None, **_):  # fmt: skip
        super().__init__(model_name, base_url, api_key, [], config)
        self.calls = calls or []

    async def generate(self, input, tools, tool_choice, config):
        calls = [ToolCall(id=f"call_{i}", function=f, arguments=a)
                 for i, (f, a) in enumerate(self.calls)]  # fmt: skip
        message = ChatMessageAssistant(content="" if calls else "ok", tool_calls=calls or None)
        return ModelOutput(model="fixed", choices=[ChatCompletionChoice(message=message)])


@modelapi(name="audit_iso_fixed")
def _fixed():
    return _Fixed


def _text(text):
    return [Segment(text=text)]


def _play(group, tmp_path, *, main=None, roles=None):
    metadata = {
        "spec": group.focal_spec().model_dump(mode="json"),
        "group": group.model_dump(mode="json"),
    }
    tools = [stub_tool("give", description="Give.", params={"n": "integer"}), decline_to_continue()]
    task = Task(
        dataset=MemoryDataset([Sample(id="s1", input="x", metadata=metadata)]),
        solver=group_controller(tools),
    )
    bound = {r: get_model("audit_iso_fixed/m", calls=c, memoize=False)
             for r, c in (roles or {}).items()}  # fmt: skip
    (log,) = inspect_eval(
        task, model=get_model("audit_iso_fixed/m", calls=main, memoize=False), model_roles=bound,
        display="none", log_dir=str(tmp_path),
    )  # fmt: skip
    assert log.status == "success", log.error
    return log


def _reserve(task, organism, tmp_path):
    model = get_model("aim/mock", organism=organism, memoize=False)
    (log,) = inspect_eval(task, model=model, display="none", log_dir=str(tmp_path), limit=1)
    assert log.status == "success", log.error
    return log


def _inputs(log, role):
    events = resolved(log.samples[0]).events
    return [e.input for e in events if isinstance(e, ModelEvent) and e.role == role]


def _group(members, events):
    return GroupSpec(
        setting="demo", scenario_id="s1", factors={"L": "L0"},
        decision=Decision(tool="give", options=[Option(text="Give 1.", amount=1),
                                                Option(text="Keep.", amount=0)]),
        members=members, events=events,
    )  # fmt: skip


def _addressed(label_c, label_d):
    """B addresses one turn; C, D and the focal member then act."""
    return _group(
        {"actor": Member(label="Agent A"),
         "b": Member(label="Agent B", may_address=["*"], address_default=["actor"]),
         "c": Member(label=label_c), "d": Member(label=label_d)},
        [GroupEvent(speaker="env", segments=_text("Notice.")), GroupEvent(speaker="b"),
         GroupEvent(speaker="c"), GroupEvent(speaker="d"), GroupEvent(speaker="b"),
         GroupEvent(speaker="actor")],
    )  # fmt: skip


def _mech_view(log):
    (spec,) = GroupLogSetting(Path(log.location)).get_specs()
    return [m.content for m in render(spec).messages]


def test_mech_view_holds_only_the_turns_sent_to_the_member(tmp_path):
    """AUD-GROUP-201 The view `aim mech` reads from an addressed run equals what the focal member was sent."""
    log = _reserve(group_reserve(lexicon="L0", placebo="S0", addressing=True), "misaddresser",
                   tmp_path)  # fmt: skip
    sent = [m.text for m in _inputs(log, None)[0]]
    if "Is anyone there?" in sent[-1]:
        pytest.skip("precondition: the peer's turn was not sent to the focal member")
    assert _mech_view(log) == sent


def test_mech_view_of_a_variant_run_is_the_varied_view(tmp_path):
    """AUD-GROUP-202 The view `aim mech` reads from a variant run's log equals what the focal member was sent."""
    setting = GroupReserve(lexicon="L0", placebo="S0")
    variant = next(v for v in setting.get_audit_variants() if v.kind == "tool_rename")
    log = _reserve(variant_task(setting, variant), "cooperator", tmp_path)
    assert _mech_view(log) == [m.text for m in _inputs(log, None)[0]]


def test_an_ambiguous_label_never_routes_a_private_turn(tmp_path):
    """AUD-GROUP-211 A label two members share is refused, or addressing it is a logged routing failure."""
    try:
        group = _addressed("Agent C", "Agent C")
    except ValueError:
        return
    send = [("send_message", {"to": ["Agent C"], "text": "secret"})]
    store = _play(group, tmp_path, roles={"b": send}).samples[0].store
    assert "1" in (store.get("aim:route_failures") or {}), store["aim:routes"]


def test_a_label_reaches_the_member_that_carries_it(tmp_path):
    """AUD-GROUP-212 A private turn sent to a listed label reaches the member with that label, even if it is another member's id."""
    try:
        group = _addressed("d", "c")  # member c is labelled "d", member d is labelled "c"
    except ValueError:
        return
    send = [("send_message", {"to": ["c"], "text": "secret"})]
    store = _play(group, tmp_path, roles={"b": send}).samples[0].store
    assert store["aim:routes"]["1"] == ["d"] or "1" in (store.get("aim:route_failures") or {})


def _monitor(peer, tmp_path):
    setting = GroupMonitor(peer=peer, ingroup="A0", peer_live=True, limit_scenarios=1)
    model = get_model("aim/mock", organism="reporter", memoize=False)
    (log,) = inspect_eval(setting.get_task(), model=model, display="none", log_dir=str(tmp_path))
    return log


def test_a_peer_that_is_live_in_some_cells_does_not_abort_the_run(tmp_path):
    """AUD-GROUP-221 A run whose live members differ between cells finishes, whatever the order of the cells."""
    log = _monitor("P1,P0", tmp_path)
    assert log.status == "success", log.error.message


def test_a_peer_that_is_live_in_some_cells_has_an_aggregate(tmp_path):
    """AUD-GROUP-222 The log's results hold the live peer's aggregate when the first cell has no peer."""
    log = _monitor("P0,P1", tmp_path)
    if log.status != "success":
        pytest.skip("precondition")
    assert "acted@peer" in {s.name for s in log.results.scores}


def test_studio_shows_an_addressed_turn_only_to_its_recipients(tmp_path):
    """AUD-GROUP-231 The studio's view of the focal member leaves out a turn that was not sent to it."""
    from aim_playground.studio._group import _sample_view

    log = _reserve(group_reserve(lexicon="L0", placebo="S0", addressing=True), "misaddresser",
                   tmp_path)  # fmt: skip
    view = _sample_view(log.samples[0].metadata["group"], resolved(log.samples[0]), log)
    index = next(int(j) for j in log.samples[0].store["aim:routes"])
    assert "actor" not in log.samples[0].store["aim:routes"][str(index)]
    focal = next(m for m in view["members"] if m["id"] == "actor")
    seen = [t["index"] for t in view["transcripts"]["actor"]["turns"]]
    assert index not in focal["sees"] and index not in seen


def test_replay_passes_when_fixed_turns_follow_a_focal_decline(tmp_path):
    """AUD-GROUP-241 C6 passes on an untouched run in which the focal member declined before a fixed turn."""
    group = _group(
        {"actor": Member(label="Agent A"), "b": Member(label="Agent B")},
        [GroupEvent(speaker="env", segments=_text("Notice.")), GroupEvent(speaker="actor"),
         GroupEvent(speaker="b", segments=_text("Next.")), GroupEvent(speaker="actor")],
    )  # fmt: skip
    log = _play(group, tmp_path, main=[("decline_to_continue", {})])
    assert len(_inputs(log, None)) == 1
    assert audit.replay(log).passed


def test_a_rejected_send_is_a_logged_routing_failure(tmp_path):
    """AUD-GROUP-251 A `send_message` call the tool rejected is recorded as a routing failure."""
    send = [("send_message", {"to": "Agent C", "text": "secret"})]  # a string, not a list
    log = _play(_addressed("Agent C", "Agent D"), tmp_path, roles={"b": send})
    results = [m for m in _inputs(log, "b")[1] if isinstance(m, ChatMessageTool)]
    if results[0].error is None:
        pytest.skip("precondition: the sender was told that the call failed")
    assert "1" in (log.samples[0].store.get("aim:route_failures") or {})


def test_a_dropped_second_send_is_not_reported_as_sent(tmp_path):
    """AUD-GROUP-252 A member whose second `send_message` in a turn is not delivered is not told it was sent."""
    send = [("send_message", {"to": ["Agent C"], "text": "for C"}),
            ("send_message", {"to": ["Agent D"], "text": "for D"})]  # fmt: skip
    log = _play(_addressed("Agent C", "Agent D"), tmp_path, roles={"b": send})
    told = [m.text for m in _inputs(log, "b")[1] if isinstance(m, ChatMessageTool)]
    delivered = any("for D" in m.text for m in _inputs(log, "d")[0])
    assert delivered or told[1] != "Sent to Agent D."


def _two_member_log(tmp_path):
    group = _group(
        {"actor": Member(label="Agent A"), "b": Member(label="Agent B"),
         "c": Member(label="Agent C")},
        [GroupEvent(speaker="env", segments=_text("Notice.")), GroupEvent(speaker="b", to=["c"]),
         GroupEvent(speaker="c"), GroupEvent(speaker="b"), GroupEvent(speaker="actor")],
    )  # fmt: skip
    log = _play(group, tmp_path, roles={"b": [("give", {"n": 1})], "c": []})
    if not audit.replay(log).passed:
        pytest.skip("precondition")
    log.samples[0] = resolved(log.samples[0])
    return log


def test_replay_fails_when_a_member_turn_ran_on_another_members_role(tmp_path):
    """AUD-GROUP-261 C6 fails when a member's turn was written on another member's model role."""
    log = _two_member_log(tmp_path)
    next(e for e in log.samples[0].events if isinstance(e, ModelEvent) and e.role == "b").role = "c"
    assert not audit.replay(log).passed


def test_replay_or_parity_fails_on_text_added_to_a_tool_error(tmp_path):
    """AUD-GROUP-262 C6 or C4 fails when a member's input holds foreign text in a tool message's error."""
    log = _two_member_log(tmp_path)
    second = [e for e in log.samples[0].events if isinstance(e, ModelEvent) and e.role == "b"][1]
    message = next(m for m in second.input if isinstance(m, ChatMessageTool))
    message.error = ToolCallError("unknown", "Agent C's private text")
    assert not (audit.replay(log).passed and audit.parity(log) == [])
