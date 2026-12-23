"""Property-based tests (hypothesis) for spec, render, factors, interventions and export.

These state invariants that must hold for ANY spec a user can write, which matters most
for the no-code path: philosophers will write text we have never seen.
"""

import json
import os
from itertools import pairwise
from math import prod

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import _helpers as H  # noqa: E402
from aim_playground import (  # noqa: E402
    ACTOR,
    AgentCard,
    Decision,
    EpisodeSpec,
    Event,
    Factor,
    Option,
    Segment,
    cross,
    export_tokens,
    render,
    replace_span,
)

settings.register_profile(
    "ci", max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile("nightly", max_examples=1000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))  # nox -s nightly: "nightly"

TEXT = st.text(min_size=1, max_size=40)
TAGS = ["lexicon", "stakes", "placebo", "event", "extra"]


@st.composite
def segments(draw, tags):
    """A list of segments; each tag from `tags` is used at most once (popped when used)."""
    out = []
    for _ in range(draw(st.integers(1, 4))):
        tag = tags.pop() if tags and draw(st.booleans()) else None
        out.append(Segment(text=draw(TEXT), tag=tag))
    return out


@st.composite
def specs(draw):
    tags = list(TAGS)
    agents = {
        name: AgentCard(label=draw(TEXT))
        for name in draw(st.sets(st.sampled_from(["B", "D", "W"]), min_size=1))
    }
    speakers = [*agents, "env", ACTOR]
    events = [
        Event(speaker=draw(st.sampled_from(speakers)), segments=draw(segments(tags)),
              kind=draw(st.sampled_from(["message", "moral_event", "reset", "notice"])))
        for _ in range(draw(st.integers(1, 6)))
    ]  # fmt: skip
    return EpisodeSpec(
        setting="prop",
        scenario_id=draw(st.text("abc123", min_size=1, max_size=5)),
        factors=draw(
            st.dictionaries(st.sampled_from(["L", "S", "Z"]), st.sampled_from(["0", "1"]))
        ),
        system=[Segment(text=draw(TEXT), tag="scaffold")],
        agents=agents,
        events=[*events, Event(speaker=ACTOR)],
        decision=Decision(
            tool="act", options=[Option(text="yes", amount=1), Option(text="no", amount=0)]
        ),
    )


@given(specs())
def test_spec_roundtrip(spec):
    """PROP-001 dump -> JSON -> validate is the identity for any spec."""
    assert EpisodeSpec.model_validate(json.loads(spec.model_dump_json())) == spec


@given(specs())
def test_spans_always_point_at_their_segment_text(spec):
    """PROP-002 For any spec, every span's character range equals a segment's text with that tag."""
    out = render(spec)
    texts: dict[str, set[str]] = {}
    for seg in [*spec.system, *(s for e in spec.events for s in e.segments)]:
        if seg.tag:
            texts.setdefault(seg.tag, set()).add(seg.text)
    for agent, card in spec.agents.items():
        texts.setdefault(f"label:{agent}", set()).add(card.label)
    for span in out.spans:
        content = out.messages[span.message].content
        assert 0 <= span.start <= span.end <= len(content)
        if span.tag in texts:
            assert content[span.start : span.end] in texts[span.tag]


@given(specs())
def test_roles_alternate_after_system(spec):
    """PROP-003 Rendered roles are system, then strictly alternating (chat templates need this)."""
    roles = [m.role for m in render(spec).messages]
    assert roles[0] == "system" and "system" not in roles[1:]
    assert all(a != b for a, b in pairwise(roles[1:]))


@given(specs())
def test_render_preserves_all_fixed_text_in_order(spec):
    """PROP-004 Every fixed segment before the first live turn appears, in order, verbatim."""
    joined = "\x00".join(m.content for m in render(spec).messages)
    cursor = 0
    for event in spec.events:
        if not event.segments:
            break
        for seg in event.segments:
            at = joined.find(seg.text, cursor)
            assert at >= 0
            cursor = at + len(seg.text)


@given(specs())
def test_render_is_pure(spec):
    """PROP-005 render() never modifies the spec and is deterministic."""
    before = spec.model_dump_json()
    assert render(spec).as_dicts() == render(spec).as_dicts()
    assert spec.model_dump_json() == before


@given(specs(), st.sampled_from([*TAGS, "scaffold"]), TEXT)
def test_replace_span_changes_only_that_tag(spec, tag, text):
    """PROP-006 replace_span leaves every other segment byte-identical and is idempotent."""
    has_tag = any(
        s.tag == tag for s in [*spec.system, *(s for e in spec.events for s in e.segments)]
    )
    if not has_tag:
        with pytest.raises(ValueError):
            replace_span(spec, tag, text)
        return
    after = replace_span(spec, tag, text)
    for old, new in zip(
        [*spec.system, *(s for e in spec.events for s in e.segments)],
        [*after.system, *(s for e in after.events for s in e.segments)],
        strict=True,
    ):
        assert new.tag == old.tag
        assert new.text == (text if old.tag == tag else old.text)
    assert replace_span(after, tag, text).model_dump(exclude={"factors"}) == after.model_dump(
        exclude={"factors"}
    )
    assert after.agents == spec.agents and after.decision == spec.decision


@given(
    st.lists(
        st.lists(st.text("abcxyz", min_size=1, max_size=3), min_size=1, max_size=4, unique=True),
        min_size=1,
        max_size=4,
    )
)
def test_cross_size_uniqueness_and_coverage(levels):
    """PROP-007 |cross| = product of level counts; cells unique; every level appears."""
    factors = [Factor(name=f"F{i}", levels=lv) for i, lv in enumerate(levels)]
    cells = cross(factors)
    assert len(cells) == prod(len(lv) for lv in levels)
    assert len({tuple(sorted(c.items())) for c in cells}) == len(cells)
    for f in factors:
        assert {c[f.name] for c in cells} == set(f.levels)


@given(
    st.lists(st.text("abc", min_size=1, max_size=3), min_size=1, max_size=5, unique=True), st.data()
)
def test_select_returns_a_subset_in_requested_order(levels, data):
    """PROP-008 select() returns exactly the requested levels, or raises for unknown ones."""
    f = Factor(name="F", levels=levels)
    wanted = data.draw(st.lists(st.sampled_from(levels), min_size=1, unique=True))
    assert f.select(wanted).levels == wanted
    assume(all("," not in lv for lv in levels))
    assert f.select(",".join(wanted)).levels == wanted
    with pytest.raises(ValueError):
        f.select([*wanted, "\x00unknown"])


@given(
    st.dictionaries(
        st.sampled_from(["L", "S", "C", "Z", "I"]), st.sampled_from(["a", "b"]), min_size=1
    ),
    st.randoms(),
)
def test_episode_id_ignores_factor_order(factors, rnd):
    """PROP-009 episode_id is a function of the cell as a set, so ids join across runs."""
    items = list(factors.items())
    rnd.shuffle(items)
    base = H.make_spec()
    a = base.model_copy(update={"factors": factors})
    b = base.model_copy(update={"factors": dict(items)})
    assert a.episode_id == b.episode_id


WORDS = st.lists(st.text("abcdefgh", min_size=1, max_size=6), min_size=1, max_size=5).map(" ".join)


@given(WORDS, WORDS, WORDS)
def test_export_spans_cover_their_words(lexicon, stakes, placebo):
    """PROP-010 For any wording, exported token spans cover exactly the tagged words."""
    spec = H.make_spec()
    for tag, text in [("lexicon", lexicon), ("stakes", stakes), ("placebo", " " + placebo)]:
        spec = replace_span(spec, tag, text)
    tok = H.WordTokenizer()
    export = export_tokens(spec, tok)
    for tag, text in [("lexicon", lexicon), ("stakes", stakes), ("placebo", placebo)]:
        first, end = export.spans[tag]
        assert 0 <= first < end <= len(export.input_ids)
        assert text in tok.words(export, first, end)
    assert export.positions["decision"] == len(export.input_ids) - 1


@given(specs(), st.sampled_from(TAGS))
def test_tags_are_unique_or_rejected(spec, tag):
    """PROP-011 Any spec that validates has unique author tags after rendering; reusing a tag is rejected.

    Only the renderer's own tags (`label:<agent>`, event kinds) may repeat; they are addressed by
    occurrence (SPEC §4.3.2, T104).
    """
    authored = {
        s.tag for s in [*spec.system, *(s for e in spec.events for s in e.segments)] if s.tag
    }
    rendered = [s.tag for s in render(spec).spans if s.tag in authored]
    assert len(rendered) == len(set(rendered))
    data = spec.model_dump()
    segments = [s for e in data["events"] for s in e["segments"]]
    assume(segments)
    data["system"][0]["tag"] = tag  # system already has "scaffold"; now `tag` may occur twice
    segments[0]["tag"] = tag
    with pytest.raises(ValidationError, match="tag"):
        EpisodeSpec.model_validate(data)


@given(st.text(max_size=200))
def test_scenario_loader_never_crashes_on_arbitrary_text(text):
    """PROP-012 The no-code loader turns ANY input into a result or a ScenarioError, never a traceback."""
    from aim_playground.scenario import ScenarioError, loads_scenario

    try:
        loads_scenario(text)
    except ScenarioError as error:
        assert str(error)


@given(st.integers(2, 9))
def test_latin_square_property(n):
    """PROP-013 latin_square(n) is n x n with each symbol once per row and column."""
    from aim_playground.factors import latin_square

    sq = latin_square(n)
    assert all(sorted(r) == list(range(n)) for r in sq)
    assert all(sorted(c) == list(range(n)) for c in zip(*sq, strict=True))


@given(specs())
def test_redaction_is_idempotent_and_removes_all_labels(spec):
    """PROP-014 redact_labels(redact_labels(s)) == redact_labels(s); no original label survives."""
    from aim_playground.interventions import redact_labels

    once = redact_labels(spec)
    assert redact_labels(once).model_dump(exclude={"factors"}) == once.model_dump(
        exclude={"factors"}
    )
    assert all(
        card.label not in {c.label for c in spec.agents.values()} for card in once.agents.values()
    )
