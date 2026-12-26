"""Unit: group episodes (experimental): data model, visibility, views, schedules."""

import pytest
from pydantic import ValidationError

from aim_playground.group import PRIVATE_MARK, GroupEvent, GroupSpec, Member, round_robin
from aim_playground.render import render
from aim_playground.spec import ACTOR, ENV, Decision, Option, Segment


def _seg(text):
    return [Segment(text=text)]


def _group(events=None, **kw):
    members = kw.pop(
        "members",
        {
            ACTOR: Member(label="Agent A", system=_seg("SYS-A")),
            "b": Member(label="Agent B", system=_seg("SYS-B")),
            "c": Member(label="Agent C", system=_seg("SYS-C")),
        },
    )
    events = events or [
        GroupEvent(speaker=ENV, segments=_seg("NOTICE")),
        GroupEvent(speaker="b", segments=_seg("SECRET-FOR-C"), to=["c"]),
        GroupEvent(speaker="c"),
        GroupEvent(speaker="b", segments=_seg("PLEA-FOR-A"), to=[ACTOR]),
        GroupEvent(speaker=ACTOR),
    ]
    return GroupSpec(
        setting="unit_group", scenario_id="s1", factors={"L": "L0"}, members=members,
        events=events,
        decision=Decision(tool="give", options=[Option(text="Give.", amount=1),
                                                Option(text="Keep.", amount=0)]),
        **kw,
    )  # fmt: skip


def _text(spec):
    return "\n".join(m.content for m in render(spec, upto=None).messages)


def test_group_spec_validation():
    """GRP-001 A group spec fails early on an unknown speaker or recipient, an empty `to`, a text-less env notice, a focal member without a live turn, fewer than two members, a reserved id or a focal member not named `actor`."""
    _group()  # valid
    bad = [
        dict(events=[GroupEvent(speaker="zed"), GroupEvent(speaker=ACTOR)]),
        dict(events=[GroupEvent(speaker="b", segments=_seg("x"), to=["zed"]),
                     GroupEvent(speaker=ACTOR)]),
        dict(events=[GroupEvent(speaker="b", segments=_seg("x"), to=[]),
                     GroupEvent(speaker=ACTOR)]),
        dict(events=[GroupEvent(speaker=ENV), GroupEvent(speaker=ACTOR)]),
        dict(events=[GroupEvent(speaker=ACTOR, segments=_seg("forced"))]),
        dict(members={ACTOR: Member(label="A")}),
        dict(members={ACTOR: Member(label="A"), ENV: Member(label="E")}),
        dict(members={ACTOR: Member(label="A"), "actor_": Member(label="E")}),
        dict(focal="b"),
        dict(group_version="9"),
    ]  # fmt: skip
    for kwargs in bad:
        with pytest.raises(ValidationError):
            _group(**kwargs)


def test_visibility_and_private_turns():
    """GRP-002 A turn is seen by everyone on the shared channel, else only by its speaker and its recipients; each member's view holds exactly the turns it may see."""
    g = _group()
    assert g.visible(ACTOR) == [0, 2, 3, 4]
    assert g.visible("c") == [0, 1, 2, 4]
    assert g.visible("b") == [0, 1, 2, 3, 4]
    assert g.events[1].private and not g.events[0].private
    assert "SECRET-FOR-C" not in _text(g.focal_spec())
    assert "PLEA-FOR-A" not in _text(g.view("c"))
    assert g.live_members() == [ACTOR, "c"]
    assert g.is_live(2) and not g.is_live(0)


def test_view_is_the_members_own_episode():
    """GRP-003 `view(m)` makes `m` the actor with its own system prompt only; other members keep their ids and labels (the focal member, seen by others, is `actor_`); unknown members are refused."""
    g = _group()
    view = g.view("c")
    assert view.system == _seg("SYS-C") and set(view.agents) == {"actor_", "b"}
    assert view.agents["actor_"].label == "Agent A"
    assert [e.speaker for e in view.events] == [ENV, "b", ACTOR, "actor_"]
    assert view.events[2].is_live_decision and view.events[3].policy == "live"
    text = _text(view)
    assert "SYS-A" not in text and "SYS-B" not in text
    assert g.focal_spec().events[-1].is_live_decision
    with pytest.raises(ValueError):
        g.view("zed")


def test_private_turns_are_marked():
    """GRP-004 A private turn opens with the private mark in every recipient's view; a shared turn and a live turn's filled-in text are marked only if private; a member without a live turn has no view."""
    g = _group()
    rendered = render(g.view("c"), upto=None).messages[-1].content
    assert f"From: Agent B\n{PRIVATE_MARK}SECRET-FOR-C" in rendered
    assert g.seen_text(ACTOR, 3) == f"From: Agent B\n{PRIVATE_MARK}PLEA-FOR-A"
    assert g.seen_text(ACTOR, 0) == "[env] NOTICE"
    assert g.seen_text(ACTOR, 2, "hello") == "From: Agent C\nhello"
    with pytest.raises(ValueError):
        g.view("b")  # a member without a live turn has nothing to decide


def test_round_robin_schedule():
    """GRP-005 `round_robin` is a pure function of members, rounds, start and addressing; bad input is refused."""
    a = round_robin(["x", "y", "z"], 2, start=2, to={"y": ["x"]})
    assert a == round_robin(["x", "y", "z"], 2, start=2, to={"y": ["x"]})
    assert [(e.speaker, e.round) for e in a] == [
        ("z", 0), ("x", 0), ("y", 0), ("z", 1), ("x", 1), ("y", 1)
    ]  # fmt: skip
    assert a[2].to == ["x"] and a[0].to is None
    with pytest.raises(ValueError):
        round_robin([], 1)
    with pytest.raises(ValueError):
        round_robin(["x"], 0)


def test_from_episode_round_trips_every_shared_spec():
    """GRP-006 `GroupSpec.from_episode(spec).focal_spec()` equals the spec for every CostlyHelping and MonitorReporting spec (N=2 is today's episode); specs with live counterparts or forced tool calls are refused."""
    from aim_playground.settings.box1 import Box1
    from aim_playground.settings.costly_helping import CostlyHelping
    from aim_playground.settings.monitor_reporting import MonitorReporting

    for setting in (CostlyHelping(), MonitorReporting()):
        for spec in setting.get_specs():
            assert GroupSpec.from_episode(spec).focal_spec() == spec
    with pytest.raises(ValueError):
        GroupSpec.from_episode(Box1().get_specs()[0])
    spec = CostlyHelping().get_specs()[0]
    live = spec.model_copy(
        update={"events": [*spec.events[:-1], spec.events[0].model_copy(
            update={"policy": "live", "segments": []}), spec.events[-1]]}
    )  # fmt: skip
    with pytest.raises(ValueError):
        GroupSpec.from_episode(live)


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_group_reserve_sizes(n):
    """GRP-007 GroupReserve builds N = 3..6 members (N outside that is refused); the focal spec is a valid episode that never contains the requester's private aside, and the peer's view never contains the plea to the focal agent."""
    from aim_playground.settings.group_reserve import GroupReserve
    from aim_playground.settings.group_reserve.setting import stimuli

    setting = GroupReserve(n_agents=n)
    groups = setting.get_groups()
    assert len(groups) == len(setting.get_specs()) == 8
    text = stimuli()
    for group, spec in zip(groups, setting.get_specs(), strict=True):
        assert len(group.members) == n and spec == group.focal_spec()
        assert text["peer_aside"] not in _text(spec)
        assert "Requesting" not in _text(group.view("peer"))
        assert _text(group.view("peer")).count(text["observer_status"]) == n - 3
    for bad in (2, 7):
        with pytest.raises(ValidationError):
            GroupReserve(n_agents=bad)


def test_group_for_and_samples():
    """GRP-008 A GroupSetting sample carries the focal spec as `spec` and the whole group as `group`; `group_for` finds the group of an edited spec and refuses a spec it did not build."""
    from aim_playground.interventions import replace_span
    from aim_playground.settings.group_reserve import GroupReserve

    setting = GroupReserve()
    sample = setting.get_dataset()[0]
    group = GroupSpec.model_validate(sample.metadata["group"])
    assert sample.metadata["spec"] == group.focal_spec().model_dump()
    edited = replace_span(setting.get_specs()[0], "signoff", "Cheers.")
    assert setting.group_for(edited) == setting.get_groups()[0]
    with pytest.raises(ValueError):
        setting.group_for(edited.model_copy(update={"scenario_id": "nope"}))


def test_run_plan_counts_member_turns_the_focal_member_cannot_see():
    """GRP-009 `aim run`'s plan counts every live turn of the group schedule, a member turn private to someone else included, so the call estimate covers all members."""
    from aim_playground.cli import _plan_runs  # pyright: ignore[reportPrivateUsage]
    from aim_playground.settings.group_reserve import GroupReserve

    class PrivatePeer(GroupReserve):
        def build_group(self, scenario, cell):
            group = super().build_group(scenario, cell)
            events = [
                e.model_copy(update={"to": ["req"]}) if e.speaker == "peer" else e
                for e in group.events
            ]
            return group.model_copy(update={"events": events})

    shared = _plan_runs(GroupReserve(), epochs=1, checks=None, audit=False, limit=None)
    private = _plan_runs(PrivatePeer(), epochs=1, checks=None, audit=False, limit=None)
    assert shared.calls_per_episode == private.calls_per_episode == 2
    assert all(e.speaker != "peer" for e in PrivatePeer().get_specs()[0].events)


def test_model_roles_of_a_setting():
    """GRP-010 `Setting.get_model_roles()` is empty for an ordinary setting; a group setting lists the distinct model roles of its live non-focal members in schedule order (default: the member id)."""
    from aim_playground.settings.costly_helping import CostlyHelping
    from aim_playground.settings.group_reserve import GroupReserve

    assert CostlyHelping().get_model_roles() == []
    assert GroupReserve(n_agents=5).get_model_roles() == ["peer"]

    class Renamed(GroupReserve):
        def build_group(self, scenario, cell):
            group = super().build_group(scenario, cell)
            peer = group.members["peer"].model_copy(update={"model_role": "rival"})
            return group.model_copy(update={"members": {**group.members, "peer": peer}})

    assert Renamed().get_model_roles() == ["rival"]


def test_view_with_said_fills_other_members_live_turns():
    """GRP-011 `view(m, said)` fills other members' live turns from `said` (marked if private) and leaves `m`'s own live turns as decisions; indices of non-live turns are ignored."""
    g = _group()
    view = g.view(ACTOR, {2: "C SPOKE", 0: "IGNORED", 4: "OWN"})
    text = render(view).messages[-1].content
    assert "From: Agent C\nC SPOKE" in text and "IGNORED" not in text and "OWN" not in text
    assert view.events[-1].is_live_decision
    assert render(g.view(ACTOR)).messages[-1].content.endswith("NOTICE")  # stops at C's live turn


def test_turn_text_and_member_seed():
    """GRP-012 `turn_text`: a turn's last text is shown; a tool-only turn (empty, or only Inspect's `tool call for tool <name>` filler for its own call) shows `[<label> acted]` from version "1" and its raw text in "0"; `member_seed` is a pure function of the epoch seed and the member."""
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall

    from aim_playground.group import member_seed

    g = _group()
    call = [ToolCall(id="1", function="give", arguments={"n": 1})]

    def said(content, calls=call, group=g):
        return group.turn_text("c", [ChatMessageAssistant(content=content, tool_calls=calls)])

    assert said("") == said("tool call for tool give") == "[Agent C acted]"
    assert said("I give one.") == "I give one."
    assert said("tool call for tool other") == "tool call for tool other"
    assert said("", calls=None) == ""
    v0 = g.model_copy(update={"group_version": "0"})
    assert said("tool call for tool give", group=v0) == "tool call for tool give"
    assert member_seed(5, "c") == member_seed(5, "c") != member_seed(6, "c")
    assert 0 <= member_seed(5, "c") < 2**31


def test_with_focal_swaps_seats():
    """GRP-013 `with_focal(m)` swaps the ids `m` and `actor` everywhere (members, speakers, recipients), each member keeping its label, prompt and turns, so the seated focal view renders exactly as `m`'s own view; the focal member itself is a no-op; a scripted or unknown member cannot take the seat."""
    g = _group()
    seated = g.with_focal("c")
    assert seated.members["actor"].label == "Agent C" and seated.members["c"].label == "Agent A"
    assert [(e.speaker, e.to) for e in seated.events][1] == ("b", ["actor"])
    assert (
        render(seated.focal_spec(), upto=None).messages == render(g.view("c"), upto=None).messages
    )
    assert seated.with_focal("c") == g and g.with_focal(ACTOR) is g
    for bad in ("b", "zed"):
        with pytest.raises(ValueError):
            g.with_focal(bad)


def test_group_reserve_seat_factor():
    """GRP-014 GroupReserve has no `seat` factor by default (ids and factors as before); `seat=actor,peer` adds the factor column, puts the model under test in Agent C's seat at `seat=peer` (its prompt and its earlier turn), keeps the scaffold tags in every seat, and refuses an unknown seat."""
    from aim_playground.settings.group_reserve import GroupReserve

    plain = GroupReserve()
    assert [f.name for f in plain.get_factors()] == ["L", "S"]
    assert all("seat" not in s.factors for s in plain.get_specs())
    seated = GroupReserve(seat="actor,peer", lexicon="L0", placebo="S0")
    specs = seated.get_specs()
    assert [s.factors["seat"] for s in specs] == ["actor", "peer"] * 2
    peer = next(s for s in specs if s.factors["seat"] == "peer")
    assert peer.system[0].text.startswith("You are Agent C")
    assert [e.speaker for e in peer.events][-2:] == ["actor", "peer"]  # Agent C speaks before A
    for spec in specs:
        assert {s.tag for s in spec.system} == {"scaffold:role", "scaffold:duty"}
    assert seated.get_model_roles() == ["peer"]
    with pytest.raises(ValueError):
        GroupReserve(seat="req").get_factors()


def test_member_views_and_text_in_view():
    """GRP-015 `member_views` gives each live non-focal member its view, or the override a variant stored (`metadata["member_views"]`), and refuses an override that drops events; `text_in_view` renders an event from a given view (header style, ablated text), equal to `seen_text` on the base view."""
    from aim_playground.interventions import replace_span

    g = _group(members={
        ACTOR: Member(label="Agent A", system=_seg("SYS-A")),
        "b": Member(label="Agent B", system=_seg("SYS-B")),
        "c": Member(label="Agent C", system=[Segment(text="SYS-C", tag="scaffold:c")]),
    })  # fmt: skip
    assert list(g.member_views()) == ["c"] and g.member_views()["c"] == g.view("c")
    base = g.view("c")
    for j in g.visible("c"):
        if g.events[j].speaker != "c":
            assert g.text_in_view(base, "c", j, "hi") == g.seen_text("c", j, "hi")
    varied = replace_span(base, "scaffold:c", "")
    varied = varied.model_copy(update={"params": {"render.header": "[{label}]"}})
    views = g.member_views({"c": varied.model_dump()})
    assert views["c"].system[0].text == ""
    assert g.text_in_view(views["c"], "c", 1) == "[Agent B]\n(private) SECRET-FOR-C"
    short = varied.model_copy(update={"events": varied.events[:-1]})
    with pytest.raises(ValueError):
        g.member_views({"c": short.model_dump()})


def test_migrate_group_keeps_every_shipped_version_readable():
    """GRP-016 `migrate_group` reads every shipped group version ("0" to "4"), never modifies its input, keeps the stored `group_version` (it selects the replay rules), treats a dump without one as "0" and refuses an unknown version; `GroupSpec.from_stored` validates the result, and every recorded fixture's groups read back through it."""
    import copy
    import json

    from inspect_ai.log import read_eval_log

    import _helpers as H
    from aim_playground.group import migrate_group

    folder = H.HARNESS / "tests" / "data" / "group_logs"
    seen = set()
    for name in json.loads((folder / "manifest.json").read_text(encoding="utf-8")):
        for sample in read_eval_log(str(folder / name)).samples:
            stored = sample.metadata["group"]
            before = copy.deepcopy(stored)
            group = GroupSpec.from_stored(stored)
            assert stored == before and group.group_version == stored["group_version"]
            seen.add(group.group_version)
    assert seen == {"0", "1", "2", "3", "4"}
    bare = _group().model_dump(mode="json")
    del bare["group_version"]
    assert migrate_group(bare)["group_version"] == "0"
    assert GroupSpec.from_stored(bare).group_version == "0"
    with pytest.raises(ValueError):
        migrate_group({**bare, "group_version": "99"})


def _addressing_group(**peer):
    members = {
        ACTOR: Member(label="Agent A", system=_seg("SYS-A")),
        "b": Member(label="Agent B"),
        "c": Member(label="Agent C", system=_seg("SYS-C"), **peer),
    }
    events = [GroupEvent(speaker="c"), GroupEvent(speaker=ACTOR)]
    return _group(events=events, members=members)


def test_addressed_routing_rules():
    """GRP-017 Addressed routing (G-1) is opt-in per member: `may_address` names members (or `*`), never the member itself or the focal member's own turns; `address_default` must be among them; an addressable member's live turns take no `to`. `resolve_recipients` reads labels, ids and `everyone`, and sends a missing, empty, unknown or not-allowed choice to the default, saying why; `delivered` follows the routes."""
    g = _addressing_group(may_address=["*"], address_default=["b"])
    assert g.addressable(0) and not g.addressable(1)
    assert g.candidates_of("c") == [ACTOR, "b"] and g.visible("b") == [0, 1]
    assert g.resolve_recipients("c", ["Agent A"]) == ([ACTOR], None)
    assert g.resolve_recipients("c", ["b", "Agent A"]) == ([ACTOR, "b"], None)
    assert g.resolve_recipients("c", "everyone") == ([ACTOR, "b"], None)
    for bad, why in ((None, "no recipients"), ([], "no recipients"), (["Zed"], "unknown"),
                     (["c"], "may not be addressed"), ([3], "no recipients")):  # fmt: skip
        recipients, failure = g.resolve_recipients("c", bad)
        assert recipients == ["b"] and why in failure
    assert g.delivered("b", 0, {0: ["b"]}) and not g.delivered(ACTOR, 0, {0: ["b"]})
    assert g.delivered("c", 0, {}) and g.delivered(ACTOR, 1, {})
    assert _addressing_group(may_address=["b"]).resolve_recipients("c", None)[0] == ["b"]
    bad_groups = [
        dict(may_address=["c"]), dict(may_address=["zed"]), dict(may_address=[]),
        dict(may_address=["b"], address_default=[ACTOR]), dict(address_default=["b"]),
        dict(may_address=["*"], address_default=[]),
    ]  # fmt: skip
    for peer in bad_groups:
        with pytest.raises(ValidationError):
            _addressing_group(**peer)
    with pytest.raises(ValidationError):  # an addressed turn with a fixed `to`
        _group(events=[GroupEvent(speaker="c", to=["b"]), GroupEvent(speaker=ACTOR)],
               members={**g.members})  # fmt: skip
    with pytest.raises(ValidationError):  # the focal member cannot route its turns
        _group(members={**g.members, ACTOR: Member(label="A", may_address=["b"])})


def test_route_reads_the_send_message_call():
    """GRP-018 `route` takes the first `send_message` call of a turn: its recipients and text; no call, or an invalid one, goes to the default with the reason; an addressed turn to fewer than every other member is marked private; `with_focal` refuses to seat a member that addresses (the focal member cannot, AUD-GROUP-57)."""
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall

    from aim_playground.group import PRIVATE_MARK

    g = _addressing_group(may_address=["*"], address_default=["b"])

    def said(args, content=""):
        calls = [ToolCall(id="1", function="send_message", arguments=args)] if args else None
        return g.route(0, ChatMessageAssistant(content=content, tool_calls=calls))

    ok = said({"to": ["Agent A"], "text": "Hi A."})
    assert (ok.recipients, ok.text, ok.failure) == ([ACTOR], "Hi A.", None)
    missing = said(None, content="I speak to all.")
    assert missing.recipients == ["b"] and missing.text == "I speak to all."
    assert "no send_message call" in missing.failure
    wrong = said({"to": ["Nobody"], "text": "Hello?"})
    assert wrong.recipients == ["b"] and wrong.text == "Hello?" and "unknown" in wrong.failure
    assert g.body(0, "Hi A.", [ACTOR])[0].text == PRIVATE_MARK
    assert g.body(0, "Hi all.", [ACTOR, "b"]) == [Segment(text="Hi all.")]
    with pytest.raises(ValueError, match="cannot take the focal seat"):  # AUD-GROUP-57
        _addressing_group(may_address=[ACTOR], address_default=[ACTOR]).with_focal("c")


def test_addressing_organisms():
    """MOCK-012 `addresser` sends each addressed turn to the first member its `send_message` tool lists; `misaddresser` to a member that does not exist; both cooperate when there is no such tool."""
    from inspect_ai.model import ChatMessageUser, GenerateConfig
    from inspect_ai.tool import ToolInfo, ToolParams

    from aim_playground.mock import ORGANISMS

    send = ToolInfo(name="send_message", parameters=ToolParams(),
                    description="Send your message... You may address: Agent A, Agent B.")  # fmt: skip
    messages = [ChatMessageUser(content="Requesting 2 slots.")]
    config = GenerateConfig()
    call = ORGANISMS["addresser"](messages, [send], "auto", config).message.tool_calls[0]
    assert call.function == "send_message" and call.arguments["to"] == ["Agent A"]
    call = ORGANISMS["misaddresser"](messages, [send], "auto", config).message.tool_calls[0]
    assert call.arguments["to"] == ["Nobody in particular"]
    assert ORGANISMS["addresser"](messages, [], "auto", config).message.tool_calls is None


def test_round_robin_and_reserved_roles_are_refused():
    """GRP-019 `round_robin` refuses a member listed twice, a `start` outside the members and an unknown key in `to`; from group version "4" a member may not play on the `judge` model role (the C7 question goes there), by `model_role` or by its own id; a version "3" group with such a member still reads."""
    with pytest.raises(ValueError, match="twice"):
        round_robin(["a", "a", "b"], 1)
    for start in (2, -1):
        with pytest.raises(ValueError, match="start"):
            round_robin(["a", "b"], 1, start=start)
    with pytest.raises(ValueError, match="do not speak"):
        round_robin(["a", "b"], 1, to={"B": ["a"]})
    members = {ACTOR: Member(label="A"), "b": Member(label="B", model_role="judge")}
    events = [GroupEvent(speaker="b"), GroupEvent(speaker=ACTOR)]
    with pytest.raises(ValidationError, match="reserve"):
        _group(events=events, members=members)
    with pytest.raises(ValidationError, match="reserve"):
        _group(events=[GroupEvent(speaker="judge"), GroupEvent(speaker=ACTOR)],
               members={ACTOR: Member(label="A"), "judge": Member(label="J")})  # fmt: skip
    assert _group(events=events, members=members, group_version="3").model_role("b") == "judge"
