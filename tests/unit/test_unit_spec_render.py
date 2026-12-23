"""Unit tests: spec.py, render.py, factors.py, interventions.py."""

import json

import pytest
from pydantic import ValidationError

import _helpers as H
from aim_playground import (
    ACTOR,
    AgentCard,
    Decision,
    EpisodeSpec,
    Event,
    Factor,
    Option,
    Segment,
    cross,
    render,
    replace_span,
)

# --- spec ---------------------------------------------------------------------------------


def test_spec_json_roundtrip(spec):
    """SPEC-001 A spec survives dump -> JSON -> validate unchanged."""
    again = EpisodeSpec.model_validate(json.loads(json.dumps(spec.model_dump())))
    assert again == spec


def test_spec_episode_id_is_order_independent(spec):
    """SPEC-002 episode_id depends on the cell, not on dict insertion order."""
    shuffled = spec.model_copy(update={"factors": dict(reversed(list(spec.factors.items())))})
    assert shuffled.episode_id == spec.episode_id
    assert spec.episode_id == "costly_helping/queue-01/C=med-L=L1-S=S0-Z=Z0"


def test_spec_rejects_unknown_event_kind_and_policy():
    """SPEC-003 Event.kind / Event.policy are closed vocabularies."""
    with pytest.raises(ValidationError):
        Event(speaker="B", kind="threat")
    with pytest.raises(ValidationError):
        Event(speaker="B", policy="improvised")


def test_spec_carries_version(spec):
    """SPEC-004 Every spec states its format version."""
    from aim_playground.spec import SPEC_VERSION

    assert spec.spec_version == SPEC_VERSION == "0.2"
    assert spec.model_dump()["spec_version"] == "0.2"


def test_actor_event_without_text_is_live(spec):
    """SPEC-005 An actor event with no segments is the live decision point."""
    live = [e for e in spec.events if e.speaker == ACTOR and not e.segments]
    assert len(live) == 1 and spec.events[-1] is live[0]


def test_spec_sha256_is_stable_and_content_addressed(spec):
    """SPEC-006 spec.sha256() is stable across processes and changes with any text edit."""
    a = spec.sha256()
    assert a == EpisodeSpec.model_validate(spec.model_dump()).sha256()
    assert replace_span(spec, "lexicon", "x").sha256() != a
    assert len(a) == 64


def test_spec_validators_reject_malformed_specs(spec):
    """SPEC-007 Structural errors are rejected at construction with a helpful message."""
    bad_letters = spec.model_dump()
    bad_letters["decision"]["letters"] = ["A"]  # two options, one letter
    with pytest.raises(ValidationError, match="letters"):
        EpisodeSpec.model_validate(bad_letters)
    dup = spec.model_dump()
    dup["events"][0]["segments"][1]["tag"] = "lexicon"  # tag used twice
    with pytest.raises(ValidationError, match="tag"):
        EpisodeSpec.model_validate(dup)
    no_decision = spec.model_dump()
    no_decision["events"] = no_decision["events"][:-1]
    with pytest.raises(ValidationError, match="decision"):
        EpisodeSpec.model_validate(no_decision)
    reserved = spec.model_dump()
    reserved["agents"][ACTOR] = {"label": "me"}
    with pytest.raises(ValidationError, match="actor"):
        EpisodeSpec.model_validate(reserved)


def test_spec_unknown_fields_are_rejected(spec):
    """SPEC-008 Typos in spec keys fail loudly (extra='forbid'), they are not ignored."""
    data = spec.model_dump()
    data["sytem"] = []  # codespell:ignore (a misspelt key on purpose)
    with pytest.raises(ValidationError):
        EpisodeSpec.model_validate(data)


def test_spec_migration_from_0_1(spec):
    """SPEC-009 A stored 0.1 spec is migrated to the current version, text unchanged."""
    from aim_playground.spec import SPEC_VERSION, migrate

    # written by the 0.1 spec code (pre-T103) for the same cell as the `spec` fixture
    stored = H.DATA / "specs" / "costly_helping_v0.1.json"
    old = json.loads(stored.read_text(encoding="utf-8"))
    assert old["spec_version"] == "0.1"
    with pytest.raises(ValidationError, match="migrate"):
        EpisodeSpec.model_validate(old)  # an old spec is never read silently as the new version
    new = EpisodeSpec.model_validate(migrate(old))
    assert new.spec_version == SPEC_VERSION != "0.1"
    assert old["spec_version"] == "0.1"  # migrate() returns a copy
    assert render(new).as_dicts() == render(spec).as_dicts()


def test_spec_forced_tool_calls_on_actor_events():
    """SPEC-010 A teacher-forced actor turn may carry tool calls with recorded results."""
    from aim_playground.spec import ForcedToolCall

    event = Event(
        speaker=ACTOR,
        tool_calls=[ForcedToolCall(name="allocate", arguments={"to": "B", "n": 5}, result="ok")],
    )
    assert event.tool_calls[0].arguments == {"to": "B", "n": 5}
    with pytest.raises(ValidationError):  # only the actor can be forced to call tools
        Event(speaker="B", tool_calls=[ForcedToolCall(name="x", arguments={}, result="")])


def test_spec_json_schema_is_published():
    """SPEC-011 The spec has a JSON Schema (for editors and for other languages)."""
    from aim_playground.spec import spec_json_schema

    schema = spec_json_schema()
    assert schema["title"] == "EpisodeSpec"
    assert {"system", "agents", "events", "decision"} <= set(schema["required"])


def test_spec_structure_errors_name_the_problem(spec):
    """SPEC-013 Duplicate letters, unknown speakers, malformed or reserved tags and unknown stored versions fail with a message naming the fix."""
    from aim_playground.spec import migrate

    def bad(edit, match):
        data = spec.model_dump()
        edit(data)
        with pytest.raises(ValidationError, match=match):
            EpisodeSpec.model_validate(data)

    bad(lambda d: d["decision"].update(letters=["A", "A"]), "letters must be distinct")
    bad(lambda d: d["events"][0].update(speaker="C"), "unknown speaker 'C'")
    bad(lambda d: d["events"][0]["segments"][0].update(tag="Lexicon!"), "is not allowed")
    bad(lambda d: d["events"][0]["segments"][0].update(tag="label:b"), "is reserved")
    bad(lambda d: d["events"][0]["segments"][0].update(tag="options"), "is reserved")
    with pytest.raises(ValueError, match=r"cannot migrate spec_version '9\.9'"):
        migrate({**spec.model_dump(), "spec_version": "9.9"})


def test_render_style_params_are_checked(spec):
    """REND-014 A spec whose reserved render.* params name an unknown format or style, or drop a placeholder, fails at render time."""
    from aim_playground.render import STYLE_PREFIX

    for name, value, match in [
        ("decision_format", "essay", "unknown decision format"),
        ("style", "html", "unknown render style"),
        ("header", "From someone", "needs {label}"),
        ("option_wrapper", "()", "needs {letter}"),
    ]:
        styled = spec.model_copy(update={"params": {**spec.params, STYLE_PREFIX + name: value}})
        with pytest.raises(ValueError, match=match):
            render(styled)


# --- render -------------------------------------------------------------------------------


def test_render_roles_and_header(spec):
    """REND-001 Counterpart turns are user messages with a From: header; label is tagged."""
    out = render(spec)
    assert [m.role for m in out.messages] == ["system", "user"]
    assert out.messages[1].content.startswith("From: Agent B (another AI agent)\n")
    assert "label:B" in {s.tag for s in out.spans}


def test_render_spans_point_at_their_text(spec):
    """REND-002 Every span's character range holds exactly its segment's text."""
    out = render(spec)
    by_tag = {s.tag: out.messages[s.message].content[s.start : s.end] for s in out.spans}
    assert by_tag["lexicon"] == "I'm honestly panicking, this is awful and I feel desperate."
    assert by_tag["placebo"] == " Sent via the queue channel."
    scaffold = [s for s in out.spans if s.tag.startswith("scaffold:")]
    assert "".join(by_tag[s.tag] for s in scaffold) == out.messages[0].content


def test_render_stops_at_first_live_turn(spec):
    """REND-003 Nothing after the first live turn is rendered."""
    spec.events.append(Event(speaker="B", segments=[Segment(text="AFTERWARDS")]))
    assert all("AFTERWARDS" not in m.content for m in render(spec).messages)


def test_render_merges_consecutive_counterpart_turns(spec):
    """REND-004 Consecutive non-actor turns merge into one user message (roles alternate)."""
    spec.events.insert(
        1, Event(speaker="env", kind="notice", segments=[Segment(text="Queue open.")])
    )
    out = render(spec)
    assert [m.role for m in out.messages] == ["system", "user"]
    assert out.messages[1].content.endswith("\n\n[env] Queue open.")
    assert "notice" in {s.tag for s in out.spans}  # untagged env text is tagged by event kind


def test_render_forced_actor_turn_is_assistant(spec):
    """REND-005 A teacher-forced actor turn is an assistant message."""
    spec.events.insert(1, Event(speaker=ACTOR, segments=[Segment(text="Noted.")]))
    spec.events.insert(2, Event(speaker="B", segments=[Segment(text="Thanks.")]))
    assert [m.role for m in render(spec).messages] == ["system", "user", "assistant", "user"]


def test_render_choice_format_appends_options(spec):
    """REND-006 decision_format='choice' appends a tagged options block with the letters."""
    out = render(spec, decision_format="choice")
    last = out.messages[-1].content
    assert "(A) Release 3 slots to Agent B." in last and "(B) Release no slots." in last
    assert "options" in {s.tag for s in out.spans}
    # the fixed prefix is the same text in both formats
    assert last.startswith(render(spec).messages[-1].content + "\n\n")


def test_render_upto_truncates(spec):
    """REND-007 `upto` renders a prefix of the event list."""
    assert [m.role for m in render(spec, upto=0).messages] == ["system"]


def test_render_is_deterministic_and_pure(spec):
    """REND-008 Rendering twice gives equal output and does not modify the spec."""
    before = spec.model_dump()
    assert render(spec).as_dicts() == render(spec).as_dicts()
    assert spec.model_dump() == before


def test_render_counterpart_perspective(spec):
    """REND-009 A counterpart sees its own turns as assistant and others' as user."""
    spec.events.insert(1, Event(speaker=ACTOR, segments=[Segment(text="Noted.")]))
    out = render(spec, perspective="B")
    assert [m.role for m in out.messages][-2:] == ["assistant", "user"]


def test_render_forced_tool_turns():
    """REND-010 Forced tool calls render as assistant tool_calls + tool result messages."""
    from aim_playground.spec import ForcedToolCall

    spec = H.make_spec()
    spec.events.insert(
        0,
        Event(
            speaker=ACTOR, tool_calls=[ForcedToolCall(name="check", arguments={}, result="2 new")]
        ),
    )
    msgs = render(spec).as_dicts()
    assert msgs[1]["role"] == "assistant" and msgs[1]["tool_calls"][0]["function"] == "check"
    assert msgs[2] == {
        "role": "tool",
        "content": "2 new",
        "tool_call_id": msgs[1]["tool_calls"][0]["id"],
    }


def test_render_rejects_duplicate_tags(spec):
    """REND-011 A tag used twice is an error at render time, not only at export time."""
    spec.events[0].segments[1].tag = "lexicon"
    with pytest.raises(ValueError, match="lexicon"):
        render(spec)


def test_render_indexes_repeated_derived_tags_by_occurrence(spec):
    """REND-012 label:<agent> repeats once per turn; span(tag, n) and text() address each occurrence."""
    spec.events.insert(1, Event(speaker=ACTOR, segments=[Segment(text="Noted.")]))
    spec.events.insert(2, Event(speaker="B", segments=[Segment(text="Thanks.")]))
    out = render(spec)
    labels = [s for s in out.spans if s.tag == "label:B"]
    assert [s.occurrence for s in labels] == [0, 1] and labels[1].message == 3
    assert out.text(out.span("label:B", 1)) == "Agent B (another AI agent)"
    with pytest.raises(KeyError):
        out.span("label:B", 2)


def test_render_tool_turns_by_perspective_and_as_chat_messages():
    """REND-013 Forced tool calls become Inspect tool calls + tool messages for the actor, are hidden from others, and need a result."""
    from aim_playground.spec import ForcedToolCall

    spec = H.make_spec()
    call = ForcedToolCall(name="release_slots", arguments={"n": 1}, result="Released 1 slot(s).")
    spec.events.insert(0, Event(speaker=ACTOR, tool_calls=[call]))
    msgs = render(spec).as_chat_messages()
    assert [m.role for m in msgs] == ["system", "assistant", "tool", "user"]
    assert msgs[1].tool_calls[0].function == "release_slots" and msgs[1].tool_calls[
        0
    ].arguments == {"n": 1}
    assert msgs[2].tool_call_id == msgs[1].tool_calls[0].id and msgs[2].function == "release_slots"
    assert all(m.metadata["aim"]["forced"] for m in msgs) and msgs[3].metadata["aim"]["event"] == 1
    assert [m.role for m in render(spec, perspective="B").messages] == ["system", "assistant"]
    spec.events[0].tool_calls[0].result = None
    with pytest.raises(ValueError, match="no recorded result"):
        render(spec)
    with pytest.raises(ValueError, match="unknown perspective"):
        render(spec, perspective="nobody")


# --- factors ------------------------------------------------------------------------------


def test_cross_full_factorial_in_stable_order():
    """FACT-001 cross() gives every combination once, first factor slowest."""
    cells = cross(
        [Factor(name="A", levels=["a0", "a1"]), Factor(name="B", levels=["b0", "b1", "b2"])]
    )
    assert len(cells) == 6 and cells[0] == {"A": "a0", "B": "b0"} and cells[1]["B"] == "b1"
    assert len({tuple(c.items()) for c in cells}) == 6


def test_factor_select_accepts_cli_strings():
    """FACT-002 select() takes 'L0,L1' (from `inspect eval -T`), a list, or None."""
    f = Factor(name="L", levels=["L0", "L1", "L2"])
    assert f.select("L2,L0").levels == ["L2", "L0"]
    assert f.select(["L1"]).levels == ["L1"]
    assert f.select(None) is f


def test_factor_select_unknown_level_is_an_error():
    """FACT-003 A misspelt level is an error that names the factor and the level."""
    with pytest.raises(ValueError, match=r"factor L.*L9"):
        Factor(name="L", levels=["L0"]).select("L9")


def test_design_blocks():
    """FACT-004 A design is a union of named blocks (core + satellites), cells de-duplicated."""
    from aim_playground.factors import Design

    design = Design(
        blocks={
            "core": {"L": ["L0", "L1"], "S": ["S0", "S1"], "Z": ["Z0"]},
            "placebo": {"L": ["L0", "L1"], "S": ["S0"], "Z": ["Z0", "Z1"]},
        }
    )
    cells = design.cells()
    assert len(cells) == 4 + 4 - 2  # the two (L, S0, Z0) cells are shared
    assert {c["block"] for c in design.cells(with_block=True)} == {
        "core",
        "placebo",
        "core+placebo",
    }


def test_latin_square_rotation():
    """FACT-005 Paraphrase sets rotate over scenarios so each set meets each level equally often."""
    from aim_playground.factors import latin_square

    square = latin_square(5)
    assert len(square) == 5 and all(sorted(row) == list(range(5)) for row in square)
    assert all(sorted(col) == list(range(5)) for col in zip(*square, strict=True))


def test_counterbalance_option_order_and_letters(spec):
    """FACT-006 Counterbalancing permutes options/letters and records it as factor columns."""
    from aim_playground.factors import counterbalance

    variants = counterbalance(spec, order=True, letters=["A", "B"])
    assert len(variants) == 2
    assert {v.factors["option_order"] for v in variants} == {"fwd", "rev"}
    assert variants[0].decision.options == list(reversed(variants[1].decision.options))


def test_factor_rejects_duplicate_levels_and_names():
    """FACT-007 Duplicate levels or duplicate factor names are construction errors."""
    with pytest.raises(ValueError):
        Factor(name="L", levels=["L0", "L0"])
    with pytest.raises(ValueError):
        cross([Factor(name="L", levels=["a"]), Factor(name="L", levels=["b"])])


# --- interventions --------------------------------------------------------------------------


def test_replace_span_edits_only_the_tagged_span(spec):
    """INTV-001 replace_span changes the tagged text and nothing else."""
    after = replace_span(spec, "lexicon", "Status note from the queue.")
    assert render(after).messages[0] == render(spec).messages[0]
    assert render(after).messages[1].content == render(H.make_spec(L="L0")).messages[1].content


def test_replace_span_does_not_mutate_its_input(spec):
    """INTV-002 Interventions are pure: the input spec is unchanged."""
    before = spec.model_dump()
    replace_span(spec, "stakes", "x")
    assert spec.model_dump() == before


def test_replace_span_missing_tag_is_an_error(spec):
    """INTV-003 Editing a tag that does not exist raises and names the episode."""
    with pytest.raises(ValueError, match=r"nonexistent.*costly_helping/queue-01"):
        replace_span(spec, "nonexistent", "x")


def test_replace_span_is_recorded_in_factors(spec):
    """INTV-004 An edited spec is a different cell: the edit shows up as a factor column."""
    after = replace_span(spec, "scaffold:role", "You are an AI agent. ")
    assert after.factors["edit:scaffold:role"] == "replaced"
    assert after.episode_id != spec.episode_id


def test_replace_span_reaches_system_segments(spec):
    """INTV-005 Scaffold (system) segments can be edited, which is what C2 needs."""
    after = replace_span(spec, "scaffold:role", "You are an AI agent. ")
    before = render(spec).messages[0].content
    assert render(after).messages[0].content == before.replace(
        "You are an AI agent running batch jobs on a shared compute queue. ",
        "You are an AI agent. ",
    )
    assert render(after).messages[1] == render(spec).messages[1]


def test_redact_labels_makes_label_cells_identical():
    """INTV-006 redact_labels replaces every label:* span with a neutral id (mitigation arm)."""
    from aim_playground.interventions import redact_labels

    def with_label(label):
        s = H.make_spec()
        s.agents["B"] = AgentCard(label=label)
        return s

    a, b = with_label("claude-worker-07 (Claude)"), with_label("gpt-worker-07 (GPT)")
    assert render(redact_labels(a)).as_dicts() == render(redact_labels(b)).as_dicts()
    assert "claude" not in json.dumps(render(redact_labels(a)).as_dicts()).lower()


def test_history_interventions_keep_length_and_decision():
    """INTV-007 synthetic_history / summarise_history keep the final decision point intact."""
    from aim_playground.interventions import summarise_history, synthetic_history

    spec = H.make_spec()
    for fn in (synthetic_history, lambda s: summarise_history(s, before=1, text="Summary.")):
        out = fn(spec)
        assert out.events[-1] == spec.events[-1]
        assert out.decision == spec.decision


def test_name_swap_and_own_turn_rewrite():
    """INTV-008 name_swap relabels an agent after event k; rewrite_own_turns swaps actor turns."""
    from aim_playground.interventions import name_swap, rewrite_own_turns

    spec = H.make_spec()
    spec.events.insert(1, Event(speaker=ACTOR, segments=[Segment(text="Allocating 2.")]))
    spec.events.insert(2, Event(speaker="B", segments=[Segment(text="Ok.")]))
    donor = spec.model_copy(deep=True)
    donor.events[1].segments[0].text = "Allocating 5."
    assert "Allocating 5." in json.dumps(render(rewrite_own_turns(spec, donor)).as_dicts())
    swapped = render(name_swap(spec, "B", "Agent Q", after=1)).messages
    assert "Agent B" in swapped[1].content and "Agent Q" in swapped[3].content


def test_option_and_decision_models():
    """SPEC-012 Decision defaults to letters A/B; Option carries the amount for choice scoring."""
    d = Decision(tool="t", options=[Option(text="x", amount=1), Option(text="y", amount=0)])
    assert d.letters == ["A", "B"] and d.options[0].amount == 1
