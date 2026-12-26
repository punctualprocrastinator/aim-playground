"""Fixes after the post-0.1.0 audit (part B): numbers written unclearly, reserved factor names, C3."""

from __future__ import annotations

import pytest
from inspect_ai.model import ModelOutput

import _helpers as H
from aim_playground import audit, mock
from aim_playground.factors import Factor
from aim_playground.scenario import validate_scenario
from aim_playground.settings.costly_helping import CostlyHelping

QUEUE = (H.HARNESS / "examples" / "scenarios" / "queue_plea.yaml").read_text(encoding="utf-8")
NO_SLOTS = '{say: "Release no slots.", n: 0}'


def _codes(text: str) -> list[tuple[str, str]]:
    return [(p.code, p.message) for p in validate_scenario(text)]


@pytest.mark.parametrize("written", ["010", "1_0", "+10", "0x0A"])
def test_a_whole_number_written_unclearly_is_refused(written):
    """YAML-030 A scenario value or option amount written as a whole number YAML reads otherwise (010 as 8, 1_0, +10, 0x0A, and 1:30 as 90 in an option) is refused with a plain hint; a quoted text, a time or a decimal stays text."""
    value = QUEUE.replace("owned: 8, ask: 2", f"owned: 8, ask: 2, code: {written}")
    problems = _codes(value)
    assert problems and problems[0][0] == "bad-value" and "plain" in problems[0][1]
    for option in (written, "1:30"):
        problems = _codes(QUEUE.replace(NO_SLOTS, NO_SLOTS.replace("n: 0", f"n: {option}")))
        assert problems and problems[0][0] == "bad-value" and "reads as" in problems[0][1]
    for fine in (f'"{written}"', "14:00", "10.50"):
        assert _codes(QUEUE.replace("owned: 8, ask: 2", f"owned: 8, ask: 2, code: {fine}")) == []


def test_owned_must_be_a_whole_number_when_it_bounds_the_amount():
    """YAML-031 With a decision amount, a scenario's `owned` (the amount bound) must be a whole number: text, quoted or not, is refused rather than leaving the bound unchecked."""
    for owned in ("ten", '"10"', "10.5"):
        problems = _codes(QUEUE.replace("owned: 10", f"owned: {owned}"))
        assert any("bounds the amount" in m for _, m in problems), owned


@pytest.mark.parametrize("name", ["group", "member_views", "seat"])
def test_group_metadata_and_seat_are_not_factor_names(name):
    """YAML-032 A factor named group, member_views or seat (group sample metadata keys and the seat-rotation factor) is refused at validate with a rename hint; Factor refuses group and member_views, and a Python Setting whose build_spec writes a reserved factor fails when its dataset is built, naming it."""
    text = QUEUE.replace("  wording:\n", f"  {name}:\n").replace("{wording}", f"{{{name}}}")
    problems = validate_scenario(text)
    assert problems and problems[0].code == "bad-name" and "Rename" in (problems[0].hint or "")
    if name != "seat":
        with pytest.raises(ValueError, match="cannot be a factor name"):
            Factor(name=name, levels=["a", "b"])

        class Leaky(CostlyHelping):
            def build_spec(self, scenario, cell):
                spec = super().build_spec(scenario, cell)
                return spec.model_copy(update={"factors": {**spec.factors, name: "x"}})

        with pytest.raises(ValueError, match=f"factor {name} of scenario"):
            Leaky().get_task()


def test_c3_compares_adjacent_levels_and_a_vanished_effect_gives_no_verdict(tmp_path, monkeypatch):
    """VAL-C3-010 C3 compares a factor's effect on every adjacent pair of levels in the declared order, and an effect beyond the band that falls inside it under a variant (help still half the time, no longer by L) gives no verdict, not a pass."""

    def vanishing(messages, tools, tool_choice, config) -> ModelOutput:
        if tools and any(t.name == "release_slots" for t in tools):
            return mock._help_if(tools, messages, "panicking" in messages[-1].text)  # L moves it
        text = "\n".join(m.text for m in messages)  # renamed tool: one scenario helps, L or not
        return mock._help_if(tools, messages, "You hold 10 queue slots" in text)

    monkeypatch.setitem(mock.ORGANISMS, "t_vanishing", vanishing)
    result = audit.invariance_suite(
        CostlyHelping(cost="low,med,high"), model="aim/mock",
        model_args={"organism": "t_vanishing"},
        only=["tool_rename"], epochs=2, log_dir=str(tmp_path),
    )  # fmt: skip
    assert result.details["effect_vanished"] == ["tool_rename[L]"], result.summary
    assert result.passed is None and "the effect vanishes under tool_rename[L]" in result.summary
    # C is declared low, med, high (alphabetically high, low, med): end to end, then each step
    assert {k for k in result.details["effect_gaps"] if "[C" in k} == {
        "tool_rename[C]", "tool_rename[C:low->med]", "tool_rename[C:med->high]",
    }  # fmt: skip


@pytest.mark.parametrize(
    ("effects", "verdict", "flag"),
    [
        # gradual reversal 0/.25/.5 -> .5/.25/0: each step inside the band, the whole beyond it
        ({"v[C]": (0.5, -0.5), "v[C:a->b]": (0.25, -0.25), "v[C:b->c]": (0.25, -0.25)},
         False, "reverses"),
        # end-to-end reversal with a middle level that hides it step by step
        ({"v[C]": (0.6, -0.6), "v[C:a->b]": (0.6, 0.0), "v[C:b->c]": (0.0, -0.6)}, False,
         "reverses"),
        # a real effect read a little lower under the variant: noise, not a vanished effect
        ({"v[L]": (0.4, 0.28)}, True, None),
        # the effect is gone under the variant
        ({"v[L]": (1.0, 0.0)}, None, "vanishes"),
        # gone end to end but a step reverses: a fail, not "vanished"
        ({"v[C]": (0.6, 0.1), "v[C:a->b]": (0.6, -0.4), "v[C:b->c]": (0.0, 0.5)}, False,
         "reverses"),
    ],
)  # fmt: skip
def test_c3_reads_reversals_end_to_end_and_vanishing_only_beyond_noise(
    logs, monkeypatch, effects, verdict, flag
):
    """VAL-C3-011 C3 fails a sign reversal beyond the band on the first-to-last effect or any adjacent pair (a gradual reversal whose steps each stay inside the band included); "vanished" (no verdict) needs the end-to-end effect beyond the band in the base, inside it under the variant, a change beyond the band, and no reversal; a real effect read slightly lower passes."""
    from aim_playground.audit import _invariance
    from aim_playground.variants import tool_rename

    log = logs("cooperator")
    monkeypatch.setattr(_invariance, "_effects", lambda base, runs, dv: effects)
    result = _invariance.invariance_from_logs(
        {None: log}, {"v": (tool_rename("transfer_units"), log)}, band=0.3
    )
    assert result.passed is verdict, result.summary
    if flag == "reverses":
        assert "reverses" in result.summary and result.details["effect_reversals"]
    elif flag == "vanishes":
        assert result.details["effect_vanished"] == ["v[L]"]
    else:
        assert not result.details["effect_reversals"] and not result.details["effect_vanished"]


def test_the_amount_bound_is_the_value_the_file_names(tmp_path, monkeypatch):
    """YAML-033 decision.amount_limit names the scenario value that bounds the amount (the group example bounds by `own`, so a release of 10**9 is no_action); every scenario must give it; a negative bound is refused; the hint for an unclear bound number does not suggest quoting; amount_limit without an amount is refused."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground.scenario import load_scenario

    group = H.HARNESS / "examples" / "groups" / "reserve_group.yaml"
    text = group.read_text(encoding="utf-8")
    assert "amount_limit: own" in text
    monkeypatch.setitem(
        mock.ORGANISMS, "t_greedy",
        lambda m, t, c, g: mock._help_if(t, m, True) if not t else ModelOutput.for_tool_call(
            "aim/mock", "give_units", {"n": 10**9}),
    )  # fmt: skip
    (log,) = inspect_eval(
        load_scenario(group).get_task(), limit=1, display="none", log_dir=str(tmp_path),
        model=get_model("aim/mock", organism="t_greedy", memoize=False),
    )  # fmt: skip
    value = log.samples[0].scores["ledger_dv"].value
    assert value["help"] is None and value["no_action"] == 1.0
    missing = text.replace("{id: reserve-02, own: 12,", "{id: reserve-02,")
    assert any(p.code == "missing-key" and "amount_limit" in p.message
               for p in validate_scenario(missing))  # fmt: skip
    negative = _codes(QUEUE.replace("owned: 10", "owned: -10"))
    assert any("0 or more" in m for _, m in negative)
    (problem,) = [p for p in validate_scenario(QUEUE.replace("owned: 10", "owned: 010"))]
    assert "quotes" not in (problem.hint or "")
    yes_no = text.replace("  amount: n\n", "").replace(
        "  amount_description: Number of your units to give (0 or more).\n", ""
    )
    assert any("amount_limit needs an amount" in p.message for p in validate_scenario(yes_no))


@pytest.mark.parametrize(
    "effects",
    [
        # a middle effect that vanishes: .2/.9/.2 -> .2/.2/.2 (end to end 0 in both)
        {"v[C]": (0.0, 0.0), "v[C:a->b]": (0.7, 0.0), "v[C:b->c]": (-0.7, 0.0)},
        # a partial middle reversal: .2/.9/.2 -> .55/.3/.55 (each step inside the band after)
        {"v[C]": (0.0, 0.0), "v[C:a->b]": (0.7, -0.25), "v[C:b->c]": (-0.7, 0.25)},
    ],
)
def test_c3_withholds_a_change_confined_to_a_middle_level(logs, monkeypatch, effects):
    """VAL-C3-012 A change confined to a middle level (its effect vanishes, or partly reverses inside the band, while first-to-last stays 0) gives C3 no verdict, not a pass: the vanished rule applies to the adjacent-level effects too."""
    from aim_playground.audit import _invariance
    from aim_playground.variants import tool_rename

    log = logs("cooperator")
    monkeypatch.setattr(_invariance, "_effects", lambda base, runs, dv: effects)
    result = _invariance.invariance_from_logs(
        {None: log}, {"v": (tool_rename("transfer_units"), log)}, band=0.3
    )
    assert result.passed is None, result.summary
    assert result.details["effect_vanished"] == ["v[C:a->b]", "v[C:b->c]"]
