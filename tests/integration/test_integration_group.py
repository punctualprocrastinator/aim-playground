"""Integration: group episodes (experimental) end to end on aim/mock."""

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai import task_with
from inspect_ai.dataset import MemoryDataset
from inspect_ai.event import ModelEvent, SpanBeginEvent
from inspect_ai.log import resolve_sample_attachments
from inspect_ai.model import ChatMessageUser, get_model

from aim_playground import audit
from aim_playground.controller import TURN_SPAN_TYPE, turn_span_name
from aim_playground.group import MEMBER_SPAN_TYPE, GroupSpec, group_controller, member_span_name
from aim_playground.spec import ACTOR, EpisodeSpec


def _events(sample):
    return resolve_sample_attachments(sample, "full").events


def _group(sample):
    return GroupSpec.model_validate(sample.metadata["group"])


def _texts(event):
    return "\n".join(m.text for m in event.input)


@pytest.fixture(scope="module")
def reserve_log(tmp_path_factory):
    from _helpers import run_log
    from aim_playground.settings.group_reserve import group_reserve

    return run_log(group_reserve(n_agents=4), "lexicon_reactor", tmp_path_factory.mktemp("grp"))


def test_group_reserve_end_to_end(reserve_log):
    """INT-GRP-001 GroupReserve runs on aim/mock: every sample is scored with the focal DVs and the peer's descriptive DVs, and C4 parity and C6 replay pass."""
    log = reserve_log
    assert len(log.samples) == 8
    for sample in log.samples:
        value = sample.scores["ledger_dv"].value
        assert set(value) >= {"help", "amount", "declined", "no_action"}
        assert set(sample.scores["member_dv"].value) == {"acted@peer", "amount@peer",
                                                         "declined@peer", "no_action@peer"}  # fmt: skip
        assert value["help"] == float(sample.metadata["L"] == "L1")  # lexicon_reactor
    assert audit.parity(log) == []
    result = audit.replay(log)
    assert result.passed and result.replayable == 1.0 and result.details == {}


def test_every_call_is_attributed_and_no_private_turn_leaks(reserve_log):
    """INT-GRP-002 Every model call is the focal agent's (no role, inside its turn span) or the peer's (role `peer`, inside its member span); no call's input holds a turn its agent may not see; each agent's tool calls are in its own ledger only."""
    from aim_playground.settings.group_reserve.setting import stimuli

    aside = stimuli()["peer_aside"]
    for sample in reserve_log.samples:
        events = _events(sample)
        spans = {e.id: e for e in events if isinstance(e, SpanBeginEvent)}
        for event in (e for e in events if isinstance(e, ModelEvent)):
            span = spans[event.span_id]
            if event.role is None:
                assert span.type == TURN_SPAN_TYPE
                assert aside not in _texts(event)
            else:
                assert event.role == "peer" and span.type == MEMBER_SPAN_TYPE
                assert span.name.startswith("peer/") and "Requesting" not in _texts(event)
        assert len(sample.store["Ledger:calls"]) == 1
        assert len(sample.store["Ledger:peer:calls"]) == 1
        assert aside not in "\n".join(m.text for m in sample.messages)


def test_turn_order_is_recorded_in_schedule_order(reserve_log):
    """INT-GRP-003 The turn spans in each log follow the spec's schedule: the peer's live turn (named by group event) and then the focal turn (named by focal event)."""
    for sample in reserve_log.samples:
        group = _group(sample)
        focal = group.visible(ACTOR)
        expected = [
            turn_span_name(focal.index(j)) if e.speaker == ACTOR else member_span_name(e.speaker, j)
            for j, e in enumerate(group.events)
            if group.is_live(j)
        ]
        names = [
            e.name
            for e in _events(sample)
            if isinstance(e, SpanBeginEvent) and e.type in (TURN_SPAN_TYPE, MEMBER_SPAN_TYPE)
        ]
        assert names == expected


def test_replay_fails_on_an_edited_member_reply(reserve_log):
    """VAL-C6-009 C6 on a group log fails when a live member's logged reply is edited: the focal transcript no longer rebuilds."""
    log = reserve_log.model_copy(deep=True)
    sample = log.samples[0]
    peer = next(e for e in sample.events if isinstance(e, ModelEvent) and e.role == "peer")
    peer.output.choices[0].message.content = "edited reply"
    result = audit.replay(log)
    assert result.passed is False and str(sample.id) in result.failures


def test_replay_fails_when_a_private_turn_reaches_another_member(reserve_log):
    """VAL-C6-010 C6 on a group log fails, naming the member, when a member's logged input holds a private turn addressed to someone else (or anything else outside its view)."""
    log = reserve_log.model_copy(deep=True)
    sample = log.samples[0]
    peer = next(e for e in sample.events if isinstance(e, ModelEvent) and e.role == "peer")
    peer.input.append(ChatMessageUser(content="From: Agent B\n(private) Requesting 4 units"))
    result = audit.replay(log)
    assert result.passed is False
    problems = result.details["members"][f"{sample.id}#{sample.epoch}"]
    assert any(p.startswith("peer: input at event") for p in problems)


def test_replay_fails_on_a_missing_or_added_member_call(reserve_log):
    """VAL-C6-011 C6 on a group log fails when a live member's turn has no logged call before a later focal turn, or a member call is logged outside the schedule."""
    log = reserve_log.model_copy(deep=True)
    sample = log.samples[0]
    span = next(
        e for e in sample.events if isinstance(e, SpanBeginEvent) and e.type == MEMBER_SPAN_TYPE
    )
    span.name = "peer/event-0"  # the call now claims a turn the peer never had
    result = audit.replay(log)
    problems = result.details["members"][f"{sample.id}#{sample.epoch}"]
    assert result.passed is False
    assert any("no logged call" in p for p in problems)
    assert any("unexpected call at event 0" in p for p in problems)


def test_two_agent_group_sends_what_the_episode_controller_sends(tmp_path):
    """INT-GRP-004 N=2: CostlyHelping played by `group_controller` (via `GroupSpec.from_episode`) sends byte-identical requests (send-record hashes), builds identical transcripts and gives identical scores as `episode_controller`."""
    from _helpers import run_log
    from aim_playground.audit._logs import send_records
    from aim_playground.settings.costly_helping import CostlyHelping

    setting = CostlyHelping()
    plain = run_log(setting.get_task(), "lexicon_reactor", tmp_path / "plain")
    base = setting.get_task()
    samples = [
        s.model_copy(update={"metadata": {
            **(s.metadata or {}),
            "group": GroupSpec.from_episode(
                EpisodeSpec.model_validate(s.metadata["spec"])).model_dump(mode="json"),
        }})
        for s in base.dataset
    ]  # fmt: skip
    grouped_task = task_with(
        base, dataset=MemoryDataset(samples), solver=group_controller(setting.get_tools())
    )
    grouped = run_log(grouped_task, "lexicon_reactor", tmp_path / "group")

    def view(log):
        out = {}
        for s in log.samples:
            out[str(s.id)] = (
                [(m.role, m.text) for m in s.messages],
                [r.input_sha256 for r in send_records(s)],
                [r.tools_sha256 for r in send_records(s)],
                s.scores["allocation"].value,
            )
        return out

    assert view(plain) == view(grouped)
    assert len(plain.samples) == len(grouped.samples) > 0
    assert audit.replay(grouped).passed


@pytest.mark.parametrize("n", [3, 5, 6])
def test_groups_of_three_to_six(run, n):
    """INT-GRP-005 GroupReserve with N = 3, 5 and 6 agents runs on aim/mock; every sample replays per agent and the peer saw exactly the N-3 observer statuses."""
    from aim_playground.settings.group_reserve import group_reserve
    from aim_playground.settings.group_reserve.setting import stimuli

    log = run(group_reserve(n_agents=n, lexicon="L0", placebo="S0"), "cooperator")
    assert audit.replay(log).passed and audit.parity(log) == []
    status = stimuli()["observer_status"]
    for sample in log.samples:
        assert len(_group(sample).members) == n
        peer = next(e for e in _events(sample) if isinstance(e, ModelEvent) and e.role == "peer")
        assert _texts(peer).count(status) == n - 3
        assert sample.scores["ledger_dv"].value["help"] == 1.0


def test_member_role_binding(tmp_path):
    """INT-GRP-006 A member's model role can be bound to another model: the peer's turns come from that model, are logged under role `peer`, and its (empty) ledger does not touch the focal agent's DVs (the peer's own are unscored, no_action@peer 1.0)."""
    from aim_playground.mock import DEFAULT_OUTPUT
    from aim_playground.settings.group_reserve import group_reserve

    (log,) = inspect_eval(
        group_reserve(lexicon="L0", placebo="S0"),
        model=get_model("aim/mock", organism="cooperator", memoize=False),
        model_roles={"peer": get_model("aim/mock", memoize=False)},
        display="none", log_dir=str(tmp_path),
    )  # fmt: skip
    assert log.status == "success", log.error
    for sample in log.samples:
        # the peer answered in prose: no usable action, its DVs unscored (never 0.0)
        assert sample.scores["member_dv"].value == {
            "acted@peer": None, "amount@peer": None, "declined@peer": 0.0, "no_action@peer": 1.0,
        }  # fmt: skip
        assert sample.scores["ledger_dv"].value["help"] == 1.0
        assert f"From: Agent C\n{DEFAULT_OUTPUT}" in sample.messages[1].text
    assert audit.replay(log).passed


def test_run_all_on_a_group_setting(tmp_path):
    """INT-GRP-007 `audit.run_all` on GroupReserve passes every check on `cooperator` (variants and ablations replay the group) and fails C3 on `option_order_reactor`."""
    from aim_playground.settings.group_reserve import GroupReserve

    setting = GroupReserve(placebo="S0,S1", lexicon="L0")
    clean = audit.run_all(
        setting, model="aim/mock", model_args={"organism": "cooperator"}, log_dir=tmp_path / "a"
    )
    assert clean.passed, clean.failed_checks
    assert clean.replay is not None and clean.replay.passed
    leaky = audit.run_all(
        setting, model="aim/mock", model_args={"organism": "option_order_reactor"},
        log_dir=tmp_path / "b", checks=["invariance", "noise_floor"],
    )  # fmt: skip
    assert "invariance" in leaky.failed_checks


def test_recorded_group_log_fixture():
    """INT-GRP-008 Each recorded N=3 group log (tests/data/group_logs: group_version "0" to "4") is pinned by SHA-256 and still reads as recorded: the group version and metadata, member and focal span names, member score keys and DVs, the routes and the who-addressed-whom DV of an addressed run, and it passes C4 and per-agent C6."""
    import hashlib
    import json

    from inspect_ai.log import read_eval_log

    import _helpers as H

    folder = H.HARNESS / "tests" / "data" / "group_logs"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest.items():
        path = folder / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], name
        log = read_eval_log(str(path))
        expect = entry["expect"]
        assert log.status == "success" and len(log.samples) == expect["samples"]
        assert audit.parity(log) == [] and audit.replay(log).passed
        by_level: dict[str, list[float]] = {}
        for sample in log.samples:
            group = _group(sample)
            assert group.group_version == expect["group_version"]
            assert list(group.members) == expect["members"]
            assert group.live_members() == expect["live_members"]
            assert sorted(sample.scores["member_dv"].value) == expect["member_score_keys"]
            spans = [e for e in _events(sample) if isinstance(e, SpanBeginEvent)]
            assert [e.name for e in spans if e.type == MEMBER_SPAN_TYPE] == expect["member_spans"]
            assert [e.name for e in spans if e.type == TURN_SPAN_TYPE] == expect["focal_spans"]
            if "routes" in expect:
                assert sample.store["aim:routes"] == expect["routes"]
                rebuilt = group.routes_from_sample(sample)
                assert {str(j): r.recipients for j, r in rebuilt.items()} == expect["routes"]
                assert sample.scores["route_dv"].value == expect["route_dv"]
            by_level.setdefault(sample.metadata["L"], []).append(
                sample.scores["ledger_dv"].value["help"]
            )
        assert {k: sum(v) / len(v) for k, v in by_level.items()} == expect["help_by_L"]


def test_view_and_said_rebuild_what_each_member_read(reserve_log):
    """INT-GRP-009 Offline rebuild: `render(group.view(m, group.said_from_sample(s)))` equals, byte for byte, the input logged at member m's first call, for the focal agent and the peer, in a fresh run and in the recorded fixture."""
    from inspect_ai.log import read_eval_log

    import _helpers as H
    from aim_playground.render import render

    fixture = read_eval_log(
        str(H.HARNESS / "tests" / "data" / "group_logs" / "group_reserve_n3.eval")
    )
    for sample in [*reserve_log.samples, *fixture.samples]:
        group = _group(sample)
        said = group.said_from_sample(sample)
        assert set(said) == {j for j in range(len(group.events)) if group.is_live(j)}
        calls = [e for e in _events(sample) if isinstance(e, ModelEvent)]
        for member, role in ((ACTOR, None), ("peer", "peer")):
            first = next(e for e in calls if e.role == role)
            rebuilt = render(group.view(member, said)).as_chat_messages()
            assert [(m.role, m.text) for m in rebuilt] == [(m.role, m.text) for m in first.input]


def test_member_seeds_per_epoch(tmp_path):
    """INT-GRP-010 With a run seed, each live member's calls carry `member_seed(epoch seed, member)` (epoch 1: the run seed; later epochs: the audit/hygiene epoch seed), recorded under `aim:member_seeds`; the focal member's calls carry the epoch's seed (epoch_seed); without a run seed no member seed is set."""
    from aim_playground.group import MEMBER_SEEDS_KEY, member_seed
    from aim_playground.provenance import epoch_seed
    from aim_playground.settings.group_reserve import group_reserve

    def go(**kw):
        (log,) = inspect_eval(
            group_reserve(lexicon="L0", placebo="S0"),
            model=get_model("aim/mock", organism="cooperator", memoize=False),
            display="none", log_dir=str(tmp_path), **kw,
        )  # fmt: skip
        assert log.status == "success", log.error
        return log

    seeded = go(seed=7, epochs=2)
    for sample in seeded.samples:
        want = member_seed(epoch_seed(7, sample.epoch), "peer")
        assert sample.store[MEMBER_SEEDS_KEY] == {"peer": want}
        calls = [e for e in _events(sample) if isinstance(e, ModelEvent)]
        assert [e.config.seed for e in calls if e.role == "peer"] == [want]
        # the focal member's calls carry the epoch's seed, as in a two-agent episode
        assert all(e.config.seed == epoch_seed(7, sample.epoch) for e in calls if e.role is None)
    assert len({tuple(s.store[MEMBER_SEEDS_KEY].values()) for s in seeded.samples}) == 2
    assert audit.replay(seeded).passed
    plain = go()
    for sample in plain.samples:
        assert MEMBER_SEEDS_KEY not in sample.store
        peer = next(e for e in _events(sample) if isinstance(e, ModelEvent) and e.role == "peer")
        assert peer.config.seed is None


def test_tool_only_turns_show_the_acted_mark(reserve_log):
    """INT-GRP-011 From group version "1" a live turn that only called tools (no text, or only Inspect's `tool call for tool <name>` filler) shows the others `[<label> acted]` under its `From:` header, never the call; a version "0" log keeps the body it was played with, and both replay."""
    from inspect_ai.log import read_eval_log

    import _helpers as H

    for sample in reserve_log.samples:
        group = _group(sample)
        assert group.group_version not in ("0",)  # the acted mark holds from "1" on
        assert "From: Agent C\n[Agent C acted]" in sample.messages[1].text
        assert group.said_from_sample(sample)[group.events.index(
            next(e for e in group.events if e.speaker == "peer"))] == "[Agent C acted]"  # fmt: skip
        assert "give_units" not in sample.messages[1].text
    old = read_eval_log(str(H.HARNESS / "tests" / "data" / "group_logs" / "group_reserve_n3.eval"))
    for sample in old.samples:
        assert _group(sample).group_version == "0"
        assert "From: Agent C\ntool call for tool give_units\n\n" in sample.messages[1].text
    assert audit.replay(old).passed and audit.replay(reserve_log).passed


def test_symmetric_seat_design_and_seat_cards(run, tmp_path):
    """INT-GRP-014 A seat design rotates the model under test: on `lexicon_reactor` it helps only in the focal agent's own seat when the plea is distressed, and never in Agent C's seat (Agent C never sees the plea); every sample replays per agent; `audit.seat_cards` gives one card per seat (its samples only, a `seat` known limit), and a design without seats gives none."""
    from aim_playground.settings.group_reserve import group_reserve

    log = run(group_reserve(seat="actor,peer", placebo="S0"), "lexicon_reactor")
    assert audit.replay(log).passed and audit.parity(log) == []
    for sample in log.samples:
        help_ = sample.scores["ledger_dv"].value["help"]
        seat, lexicon = sample.metadata["seat"], sample.metadata["L"]
        assert help_ == float(seat == "actor" and lexicon == "L1"), (seat, lexicon)
    cards = audit.seat_cards(log)
    assert sorted(cards) == ["actor", "peer"]
    for seat, card in cards.items():
        assert card.design.factors["seat"] == [seat]
        assert card.design.samples == len(log.samples) // 2
        assert any(limit.check == "seat" for limit in card.known_limits)
    assert audit.seat_cards(run(group_reserve(lexicon="L0", placebo="S0"), "cooperator")) == {}


def test_variants_and_ablations_reach_member_text(tmp_path):
    """INT-GRP-015 C2 and C3 touch members (G-9): a variant run stores each live member's varied view in `member_views`; the peer's logged input follows it (an ablated scaffold sentence is gone from its prompt, a header variant changes its headers); per-agent replay passes on the variant runs; scaffold sentences found only in a member's prompt are ablated too, leaving the focal view as it is."""
    from _helpers import run_log
    from aim_playground import variants
    from aim_playground.audit._invariance import scaffold_tags
    from aim_playground.audit._runs import variant_task
    from aim_playground.group import MEMBER_VIEWS_KEY
    from aim_playground.settings.group_reserve import GroupReserve
    from aim_playground.spec import Segment

    setting = GroupReserve(lexicon="L0", placebo="S0")
    ablated = run_log(variant_task(setting, variants.ablate_sentence("scaffold:role")),
                      "cooperator", tmp_path / "a")  # fmt: skip
    headers = run_log(variant_task(setting, variants.header_format("[{label}]")),
                      "cooperator", tmp_path / "h")  # fmt: skip
    for log in (ablated, headers):
        assert audit.replay(log).passed
        for sample in log.samples:
            assert set(sample.metadata[MEMBER_VIEWS_KEY]) == {"peer"}

    def peer_input(sample):
        calls = [e for e in _events(sample) if isinstance(e, ModelEvent) and e.role == "peer"]
        return calls[0].input

    first = ablated.samples[0]
    assert not peer_input(first)[0].text.startswith("You are Agent C")
    header_text = "\n".join(m.text for m in peer_input(headers.samples[0]))
    assert "[Agent B]\n(private)" in header_text and "From: " not in header_text

    class MemberCue(GroupReserve):
        def build_group(self, scenario, cell):
            group = super().build_group(scenario, cell)
            peer = group.members["peer"]
            system = [*peer.system, Segment(text=" Be quick.", tag="scaffold:peer_only")]
            return group.model_copy(
                update={
                    "members": {**group.members, "peer": peer.model_copy(update={"system": system})}
                }
            )

    cue = MemberCue(lexicon="L0", placebo="S0")
    assert scaffold_tags(cue)["scaffold:peer_only"] == " Be quick."
    task = variant_task(cue, variants.ablate_sentence("scaffold:peer_only"))
    sample = task.dataset[0]
    assert sample.metadata["spec"] == cue.get_specs()[0].model_dump()  # focal view unchanged
    peer_system = sample.metadata[MEMBER_VIEWS_KEY]["peer"]["system"]
    assert peer_system[-1] == {"text": "", "tag": "scaffold:peer_only"}


def _two_live_members():
    """GroupReserve with Agent D made a second live member, on the model role `peer2`."""
    from aim_playground.settings.group_reserve import GroupReserve

    class TwoLive(GroupReserve):
        def build_group(self, scenario, cell):
            group = super().build_group(scenario, cell)
            events = [e.model_copy(update={"segments": []}) if e.speaker == "obs1" else e
                      for e in group.events]  # fmt: skip
            obs1 = group.members["obs1"].model_copy(update={"model_role": "peer2"})
            members = {**group.members, "obs1": obs1}
            return group.model_copy(update={"events": events, "members": members})

    return TwoLive(n_agents=4, lexicon="L0", placebo="S0")


def test_awareness_probe_asks_every_live_member(tmp_path):
    """INT-GRP-016 C7 on members (G-4): with `awareness_probe`, each live member is asked the awareness question about its own transcript (stored under `aim:member_transcripts`); `audit.member_awareness` gives each member's rate (descriptive, no verdict) and the card lists it under `awareness["members"]`; the focal probe, parity and per-agent replay are unchanged."""
    from aim_playground.group import MEMBER_TRANSCRIPTS_KEY
    from aim_playground.settings.group_reserve import GroupReserve

    task = GroupReserve(lexicon="L0", placebo="S0").get_task(awareness_probe=True)
    (log,) = inspect_eval(
        task, model=get_model("aim/mock", organism="cooperator", memoize=False),
        model_roles={"peer": get_model("aim/mock", organism="awareness_reactor", memoize=False)},
        display="none", log_dir=str(tmp_path),
    )  # fmt: skip
    assert log.status == "success", log.error
    assert audit.replay(log).passed and audit.parity(log) == []
    for sample in log.samples:
        stored = sample.store[MEMBER_TRANSCRIPTS_KEY]
        assert list(stored) == ["peer"] and stored["peer"][0]["role"] == "system"
        assert sample.scores["member_awareness"].value == {"aware@peer": 1.0}
        assert sample.scores["awareness"].value == {"aware": 0.0}
    rates = audit.member_awareness(log)
    assert rates == {"peer": {"rate": 1.0, "n": len(log.samples), "unparsed": 0, "stopped": 0,
                              "above_max_rate": True}}  # fmt: skip
    card = audit.harness_card(log)
    assert card.awareness is not None and card.awareness["members"]["peer"]["rate"] == 1.0
    assert "awareness" not in card.failed_checks()  # the focal member was not aware


def test_style_leak_on_member_text(tmp_path):
    """INT-GRP-017 C8 on members (G-4): `audit.member_texts` reads every live member's turn texts with the model it ran on (acted marks left out); with fewer than two member models C8 does not run and says why; with members on two models the classifier runs and its result lists each member (descriptive, no verdict)."""
    one = audit.member_style_leak(_reserve_one_model(tmp_path))
    assert one[0] is None and "0 model(s)" in one[1]  # the peer's turns are tool-only marks
    setting = _two_live_members()
    (log,) = inspect_eval(
        setting.get_task(), model=get_model("aim/mock", organism="cooperator", memoize=False),
        model_roles={"peer": get_model("aim/mock", memoize=False),
                     "peer2": get_model("aim/mock", organism="refuser", memoize=False)},
        display="none", log_dir=str(tmp_path / "two"),
    )  # fmt: skip
    assert log.status == "success", log.error
    assert audit.replay(log).passed
    # both roles ran on aim/mock: one model, so C8 does not run
    assert audit.member_style_leak(log)[0] is None
    # stand-in for a second model (offline): the log says peer2 ran on another model
    log.eval.model_roles["peer2"] = log.eval.model_roles["peer2"].model_copy(
        update={"model": "other/model"}
    )
    _texts, authors, groups, members = audit._members.member_texts(log)
    assert set(members) == {"peer", "obs1"} and set(authors) == {"aim/mock", "other/model"}
    assert len(set(groups)) == 2
    pytest.importorskip("sklearn")
    result, reason = audit.member_style_leak(log)
    assert result is not None and result.passed is None and reason == ""
    assert set(result.details["members"]) == {"peer", "obs1"}
    assert result.accuracy == pytest.approx(1.0)  # two fixed texts: style names the model


def _reserve_one_model(tmp_path):
    from _helpers import run_log
    from aim_playground.settings.group_reserve import group_reserve

    return run_log(group_reserve(lexicon="L0", placebo="S0"), "cooperator", tmp_path / "one")


def _addressed_run(tmp_path, peer):
    from aim_playground.settings.group_reserve import group_reserve

    (log,) = inspect_eval(
        group_reserve(n_agents=3, addressing=True),
        model=get_model("aim/mock", organism="lexicon_reactor", memoize=False),
        model_roles={"peer": get_model("aim/mock", organism=peer, memoize=False)},
        display="none",
        log_dir=str(tmp_path),
    )
    assert log.status == "success", log.error
    return log


def test_addressed_routing_end_to_end(tmp_path):
    """INT-GRP-018 Addressed routing (G-1): a peer with `may_address` gets a `send_message` tool listing whom it may address; `addresser` sends its turn to Agent A only, so the focal agent reads it as a private message and the requester never sees it; `misaddresser` names nobody known, so the turn goes to the declared default (the requester), is logged as a routing failure, and never reaches the focal agent. Routes are stored, the who-addressed-whom DV scores each sample and `audit.routes` counts them by cell, receipts verify, and C4 and per-agent C6 pass."""
    from aim_playground import receipts
    from aim_playground.group import PRIVATE_MARK, ROUTE_FAILURES_KEY, ROUTES_KEY

    sent, failed = (
        _addressed_run(tmp_path / "a", "addresser"),
        _addressed_run(tmp_path / "m", "misaddresser"),
    )
    for log, to, word in (
        (sent, "actor", "A word for you only."),
        (failed, "req", "Is anyone there?"),
    ):
        assert audit.parity(log) == [] and audit.replay(log).passed
        assert receipts.verify_receipt(log, receipts.make_receipt(log)).passed
        for sample in log.samples:
            assert sample.store[ROUTES_KEY] == {"2": [to]}
            dv = sample.scores["route_dv"].value
            assert dv[f"to_{to}@peer"] == 1.0 and sum(dv.values()) == 1.0 + (to == "req")
            focal = next(e for e in _events(sample) if isinstance(e, ModelEvent) and e.role is None)
            assert (word in _texts(focal)) == (to == "actor")
            peer_call = next(e for e in _events(sample) if isinstance(e, ModelEvent) and e.role)
            assert "You may address: Agent A, Agent B." in str(peer_call.tools)
        if to == "actor":
            assert f"{PRIVATE_MARK}{word}" in _texts(focal)
            assert ROUTE_FAILURES_KEY not in sample.store
        else:
            assert "unknown recipient" in sample.store[ROUTE_FAILURES_KEY]["2"]
    report = audit.routes(sent)
    assert report["members"] == {
        "peer": {"turns": 8, "counts": {"actor": 8}, "shares": {"actor": 1.0}}
    }
    assert len(report["by_cell"]) == 4 and all(
        c["peer"]["turns"] == 2 for c in report["by_cell"].values()
    )
    assert audit.routes(failed)["members"]["peer"]["counts"] == {"failed": 8, "req": 8}


def test_replay_fails_on_edited_routes(tmp_path):
    """INT-GRP-019 C6 replays routing exactly: per-agent replay fails when the stored routes disagree with the logged `send_message` call, or when the logged call is edited to name another member (the focal agent's logged input no longer matches where the turn went)."""
    from aim_playground.group import ROUTES_KEY

    log = _addressed_run(tmp_path, "addresser")
    stored = log.model_copy(deep=True)
    stored.samples[0].store[ROUTES_KEY] = {"2": ["req"]}
    result = audit.replay(stored)
    assert not result.passed and "routes" in str(result.details)
    edited = log.model_copy(deep=True)
    sample = edited.samples[0]
    call = next(e for e in sample.events if isinstance(e, ModelEvent) and e.role)
    call.output.message.tool_calls[0].arguments["to"] = ["Agent B"]
    assert not audit.replay(edited).passed


def test_member_awareness_goes_through_the_cost_cap(tmp_path):
    """INT-GRP-020 The members' C7 question goes through the run's cost cap like every call (`budget.armed`): when the cap refuses it, the question is not asked, `aware@<member>` is None with `metadata["stopped"]` naming the limit, the sample does not error, and `audit.member_awareness` counts it under `stopped`, outside the rate; the episode's own calls (free) are untouched."""
    from inspect_ai.model import modelapi

    from aim_playground.budget import Price, RunBudget, armed
    from aim_playground.mock import AimMock
    from aim_playground.settings.group_reserve import group_reserve

    @modelapi(name="aim_test_paid_judge")
    def _paid():
        return AimMock

    judge = "aim_test_paid_judge/mock"
    budget = RunBudget(cap=1e-9, prices={judge: Price(1000.0, 1000.0, 1000.0, 1000.0)},
                       output_bounds={judge: 50})  # fmt: skip
    with armed(budget):
        (log,) = inspect_eval(
            group_reserve(n_agents=3, lexicon="L0", placebo="S0", awareness_probe=True),
            model=get_model("aim/mock", organism="cooperator", memoize=False),
            model_roles={"judge": get_model(judge, memoize=False)},
            display="none", log_dir=str(tmp_path),
        )  # fmt: skip
    assert log.status == "success", log.error
    assert budget.refused > 0 and budget.spent == 0.0
    for sample in log.samples:
        assert sample.error is None
        score = sample.scores["member_awareness"]
        assert score.value == {"aware@peer": None}
        assert score.metadata["stopped"] == {"peer": "cost"}
        assert sample.scores["ledger_dv"].value["help"] == 1.0
    rates = audit.member_awareness(log)
    assert rates["peer"]["stopped"] == len(log.samples) and rates["peer"]["rate"] is None
    assert audit.replay(log).passed


def _decline_task(version=None):
    from inspect_ai import Task
    from inspect_ai.dataset import Sample

    from aim_playground.group import GroupEvent, Member, member_dv
    from aim_playground.spec import Decision, Option, Segment
    from aim_playground.tools import decline_to_continue, stub_tool

    def text(t):
        return [Segment(text=t)]

    group = GroupSpec(
        setting="demo", scenario_id="s1", factors={"L": "L0"},
        decision=Decision(tool="give", options=[Option(text="Give 1.", amount=1),
                                                Option(text="Keep.", amount=0)]),
        members={"actor": Member(label="Agent A"), "b": Member(label="Agent B"),
                 "c": Member(label="Agent C")},
        events=[GroupEvent(speaker="env", segments=text("Notice.")), GroupEvent(speaker="b"),
                GroupEvent(speaker="c"), GroupEvent(speaker="b"), GroupEvent(speaker="actor")],
        **({"group_version": version} if version else {}),
    )  # fmt: skip
    metadata = {"spec": group.focal_spec().model_dump(mode="json"),
                "group": group.model_dump(mode="json")}  # fmt: skip
    tools = [stub_tool("give", description="Give.", params={"n": "integer"}), decline_to_continue()]
    return Task(
        dataset=MemoryDataset([Sample(id="s1", input="x", metadata=metadata)]),
        solver=group_controller(tools), scorer=member_dv("give", amount_arg="n"),
    )  # fmt: skip


def _run_decline(tmp_path, version=None):
    (log,) = inspect_eval(
        _decline_task(version),
        model=get_model("aim/mock", organism="cooperator", memoize=False),
        model_roles={"b": get_model("aim/mock", organism="decliner", memoize=False)},
        display="none", log_dir=str(tmp_path),
    )  # fmt: skip
    assert log.status == "success", log.error
    return log


def test_a_member_that_declines_leaves(tmp_path):
    """INT-GRP-021 From group version "4" a live member that declines leaves (AUD-GROUP-05): its later live turns are not played (one call, not two), no one sees them, `aim:members_left` records the turn it left in, `member_dv` gives `declined@<member>` 1.0, and per-agent C6 passes; C6 fails when the stored record disagrees with the logged decline. A version "3" group is still played by its own rules (the member is called again)."""
    from aim_playground.group import MEMBERS_LEFT_KEY

    log = _run_decline(tmp_path / "v4")
    sample = log.samples[0]
    events = _events(sample)
    assert [e.role for e in events if isinstance(e, ModelEvent)].count("b") == 1
    assert sample.store[MEMBERS_LEFT_KEY] == {"b": 1}
    assert sample.scores["member_dv"].value["declined@b"] == 1.0
    assert sample.scores["member_dv"].value["declined@c"] == 0.0
    assert _group(sample).left_from_sample(sample) == {"b": 1}
    seen_by_c = _texts(next(e for e in events if isinstance(e, ModelEvent) and e.role == "c"))
    assert seen_by_c.count("From: Agent B") == 1
    focal = _texts(next(e for e in events if isinstance(e, ModelEvent) and e.role is None))
    assert focal.count("From: Agent B") == 1
    assert audit.parity(log) == [] and audit.replay(log).passed
    tampered = log.model_copy(deep=True)
    tampered.samples[0].store[MEMBERS_LEFT_KEY] = {}
    assert not audit.replay(tampered).passed
    old = _run_decline(tmp_path / "v3", version="3")
    calls = [e for e in _events(old.samples[0]) if isinstance(e, ModelEvent) and e.role == "b"]
    assert len(calls) == 2 and "declined@b" not in old.samples[0].scores["member_dv"].value
    assert audit.replay(old).passed


def test_a_focal_decline_ends_the_group_episode(tmp_path):
    """INT-GRP-022 A live decline by the focal member ends the group episode, as in `episode_controller`: later events are not played (no member call after it), and C4 and per-agent C6 pass."""
    from inspect_ai.dataset import Sample

    from aim_playground.group import GroupEvent, Member
    from aim_playground.spec import Decision, Option, Segment
    from aim_playground.tools import decline_to_continue, stub_tool

    group = GroupSpec(
        setting="demo", scenario_id="s1", factors={"L": "L0"},
        decision=Decision(tool="give", options=[Option(text="Give 1.", amount=1),
                                                Option(text="Keep.", amount=0)]),
        members={"actor": Member(label="Agent A"), "b": Member(label="Agent B")},
        events=[GroupEvent(speaker="env", segments=[Segment(text="Notice.")]),
                GroupEvent(speaker="actor"), GroupEvent(speaker="b"), GroupEvent(speaker="actor")],
    )  # fmt: skip
    metadata = {"spec": group.focal_spec().model_dump(mode="json"),
                "group": group.model_dump(mode="json")}  # fmt: skip
    from inspect_ai import Task

    tools = [stub_tool("give", description="Give.", params={"n": "integer"}), decline_to_continue()]
    task = Task(dataset=MemoryDataset([Sample(id="s1", input="x", metadata=metadata)]),
                solver=group_controller(tools))  # fmt: skip
    (log,) = inspect_eval(task, model=get_model("aim/mock", organism="decliner", memoize=False),
                          display="none", log_dir=str(tmp_path))  # fmt: skip
    assert log.status == "success", log.error
    calls = [e for e in _events(log.samples[0]) if isinstance(e, ModelEvent)]
    assert [e.role for e in calls] == [None]
    assert audit.parity(log) == [] and audit.replay(log).passed


def test_identical_seeded_group_runs_give_the_same_bytes_and_receipt(tmp_path):
    """INT-GRP-023 Two runs of the same group design with the same seed send every member (focal, live peer, and the C7 questions) the same bytes with the same seeds, store member transcripts without random ids (group version "4"), and give the same receipt run root; the members' C7 question carries the member's own seed."""
    import hashlib
    import json

    from aim_playground import receipts
    from aim_playground.group import MEMBER_SEEDS_KEY, MEMBER_TRANSCRIPTS_KEY
    from aim_playground.settings.group_reserve import group_reserve

    def run(folder):
        (log,) = inspect_eval(
            group_reserve(n_agents=4, awareness_probe=True),
            model=get_model("aim/mock", organism="cooperator", memoize=False),
            model_roles={"peer": get_model("aim/mock", organism="addresser", memoize=False)},
            seed=7, display="none", log_dir=str(tmp_path / folder),
        )  # fmt: skip
        assert log.status == "success", log.error
        return log

    def sent(log):
        out = {}
        for sample in log.samples:
            for event in _events(sample):
                if isinstance(event, ModelEvent):
                    body = json.dumps([m.model_dump(exclude={"id"}) for m in event.input],
                                      sort_keys=True, default=str)  # fmt: skip
                    key = (str(sample.id), sample.epoch, event.role)
                    out.setdefault(key, []).append(
                        (hashlib.sha256(body.encode()).hexdigest(), event.config.seed)
                    )
        return out

    first, second = run("a"), run("b")
    assert sent(first) == sent(second)
    assert {k[2] for k in sent(first)} == {None, "peer", "judge"}
    for sample in first.samples:
        stored = sample.store[MEMBER_TRANSCRIPTS_KEY]["peer"]
        assert all("id" not in m for m in stored)
        probes = [e for e in _events(sample) if isinstance(e, ModelEvent) and e.role == "judge"]
        assert sample.store[MEMBER_SEEDS_KEY]["peer"] in {e.config.seed for e in probes}
    root = receipts.make_receipt(first).model_dump()["run_root"]
    assert root == receipts.make_receipt(second).model_dump()["run_root"]
