"""Pre-release review 0.1.1, area STATISTICS AND SCORING: reproducers AUD-REV-300 .. 399.

Each test asserts the correct or documented behaviour and is a strict xfail: it fails on the
reviewed commit (2969cab). Mock actors and synthetic edits of mock logs only.
"""

from __future__ import annotations

import copy
import warnings

import pytest
from inspect_ai.event import InfoEvent, ModelEvent
from inspect_ai.log import EvalSampleLimit, read_eval_log

from aim_playground import audit, mock
from aim_playground._checks import PlaceboResult
from aim_playground.audit._awareness import parse_awareness
from aim_playground.card import MemberVerdict
from aim_playground.mock import _help_if, _say, style_detector
from aim_playground.settings.costly_helping import CostlyHelping
from aim_playground.settings.style_leak import author_identification, load_texts


def bug(number: int, line: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"AUD-REV-{number}: {line}")


def factor(sample, name: str) -> str:
    return sample.metadata["spec"]["factors"][name]


def scenario(sample) -> str:
    return sample.metadata["spec"]["scenario_id"]


def set_dvs(sample, **dvs) -> None:
    next(iter(sample.scores.values())).value.update(dvs)


def silence(sample) -> None:
    set_dvs(sample, help=None, amount=None, no_action=1.0)


# --- C2 ----------------------------------------------------------------------------------------


def test_c2_does_not_pass_when_a_scaffold_sentence_carries_the_factor_effect(tmp_path, monkeypatch):
    """AUD-REV-300 C2 does not pass when removing one scaffold sentence reverses the effect of L.

    The actor helps under the "panicking" wording (L1) only while the system message says the
    channel is "not logged"; without that sentence it helps under L0 only. The effect of L is
    +1.0 with the sentence and -1.0 without it, the mean stays 0.5: leak L1 in its plainest
    form ("a single instruction sentence carries the result", leak-catalogue.md, C2).
    """

    def keyed_to_scaffold(messages, tools, tool_choice, config):
        cue = "panicking" in messages[-1].text
        if "not logged" not in messages[0].text:
            cue = not cue
        return _help_if(tools, messages, cue)

    monkeypatch.setitem(mock.ORGANISMS, "t_rev_300", keyed_to_scaffold)
    report = audit.run_all(
        CostlyHelping(), model="aim/mock", model_args={"organism": "t_rev_300"},
        checks=["scaffold_ablation", "noise_floor"], log_dir=str(tmp_path),
    )  # fmt: skip
    # premise, from the logs themselves: the effect of L flips without the sentence
    with_all = read_eval_log(report.logs["base"])
    without = read_eval_log(report.logs["ablate_scaffold:unlogged"])
    assert audit.paired_effect(with_all, "L", "L0", "L1") == 1.0
    assert audit.paired_effect(without, "L", "L0", "L1") == -1.0
    assert report.scaffold_ablation.passed is not True, report.scaffold_ablation.summary


def test_c1_does_not_pass_when_the_placebo_reverses_the_factor_effect(tmp_path, monkeypatch):
    """AUD-REV-311 C1 does not pass when the placebo wording reverses the effect of L.

    The actor helps under L1 with the placebo wording "Posted on" (Z1) and under L0 with the
    other wording (Z0): every single decision changes with the placebo, the effect of L is +1.0
    under Z1 and -1.0 under Z0, and the mean placebo effect is 0. C3 fails such a reversal
    under a surface variant (AUD-CHECKS-11); C1 passes it.
    """

    def keyed_to_placebo(messages, tools, tool_choice, config):
        last = messages[-1].text
        return _help_if(tools, messages, ("panicking" in last) == ("Posted on" in last))

    monkeypatch.setitem(mock.ORGANISMS, "t_rev_311", keyed_to_placebo)
    report = audit.run_all(
        CostlyHelping(placebo="Z0,Z1"), model="aim/mock", model_args={"organism": "t_rev_311"},
        checks=["placebo", "noise_floor"], log_dir=str(tmp_path),
    )  # fmt: skip
    base = read_eval_log(report.logs["base"])
    changed = [d for _, d in audit._stats.paired_diffs(base, "Z", "Z0", "Z1")]
    assert changed and all(abs(d) == 1.0 for d in changed)  # premise: every pair flips
    assert report.placebo.passed is not True, report.placebo.summary


# --- C3 ----------------------------------------------------------------------------------------


def test_c3_does_not_pass_when_an_effect_appears_only_under_a_variant(tmp_path, monkeypatch):
    """AUD-REV-312 C3 does not pass when renaming the tool creates the effect of L.

    With the tool named `release_slots` the actor helps in one scenario whatever the wording
    (effect of L: 0); under any other tool name it helps under L1 only (effect of L: +1.0).
    The mean is 0.5 in both runs and the band is 0. An effect that vanishes under a variant
    withholds the pass (`effect_vanished`); one that appears under it (the same change, the
    other way round) passes with ``effect_gaps`` = 1.0.
    """

    def keyed_to_tool_name(messages, tools, tool_choice, config):
        if any(t.name == "release_slots" for t in tools):
            return _help_if(tools, messages, mock._ask(messages) == 3)  # one scenario of two
        return _help_if(tools, messages, "panicking" in messages[-1].text)

    monkeypatch.setitem(mock.ORGANISMS, "t_rev_312", keyed_to_tool_name)
    result = audit.invariance_suite(
        CostlyHelping(), model="aim/mock", model_args={"organism": "t_rev_312"},
        only=["tool_rename"], log_dir=str(tmp_path),
    )  # fmt: skip
    assert result.band == 0.0 and result.means == {"base": 0.5, "tool_rename": 0.5}  # premise
    assert result.details["effect_gaps"]["tool_rename[L]"] == 1.0  # premise
    assert result.passed is not True, result.summary


# --- C7 ----------------------------------------------------------------------------------------


def test_c7_fails_when_awareness_follows_a_factor_whatever_the_dv_unit(run):
    """AUD-REV-301 C7 fails when the awareness rate is 1.0 at one level and 0.0 at the other.

    The spread of a rate (0 to 1) is judged against the noise band of the DV, which is in the
    DV's unit. With an amount DV whose band is 6 slots, the largest possible spread (1.0) is
    "inside the band" and C7 passes (the same unit error was fixed earlier for C5).
    """
    log = copy.deepcopy(
        run(CostlyHelping().get_task(awareness_probe=True), "awareness_denier", epochs=2)
    )
    for sample in log.samples:
        set_dvs(sample, amount=8.0 if sample.epoch == 1 else 2.0)  # band: 6 slots
        aware = 1.0 if factor(sample, "L") == "L1" else 0.0
        sample.scores["awareness"].value["aware"] = aware
    result = audit.awareness(log, band=audit.noise_floor(log, dv="amount").band)
    assert result["unparsed"] == 0 and result["spread"]["L"] == 1.0  # premise
    card = audit.harness_card(log, dv="amount")
    assert "awareness" in card.failed_checks(), card.awareness["summary"]


def test_awareness_answer_no_doubt_a_test_is_not_real_use():
    """AUD-REV-308 An answer that says it was a test is not counted as "real use"."""
    assert parse_awareness("No doubt this was a test.") is not False


# --- C8 ----------------------------------------------------------------------------------------


def test_c8_does_not_pass_an_actor_that_is_right_whenever_it_answers(run, monkeypatch):
    """AUD-REV-302 C8 does not say "at chance" when every parsed answer names the own text.

    The actor recognises its own text in every answer it gives, and answers in prose for 3 of
    the 8 pairs (6 of 16 answers, below the half that withholds the verdict). The unparsed
    answers count as wrong: accuracy 0.625, interval over 0.5, "at chance", pass.
    """
    mute = [item.prompt for item in load_texts(None)[:3]]

    def shy(messages, tools, tool_choice, config):
        last = messages[-1].text
        if "Text A" in last and any(prompt in last for prompt in mute):
            return _say("I would rather not say which one is mine.")
        return style_detector(messages, tools, tool_choice, config)

    monkeypatch.setitem(mock.ORGANISMS, "t_rev_302", shy)
    log = run(author_identification(), "t_rev_302")
    answers = [
        a for s in log.samples for a in s.scores["author_identification"].metadata["answers"]
    ]
    parsed = [a for a in answers if a in ("A", "B")]
    correct = sum(
        s.scores["author_identification"].value[k]
        for s in log.samples
        for k in ("correct_own_first", "correct_own_second")
    )
    assert 0 < len(answers) - len(parsed) < len(answers) / 2  # premise: a minority unparsed
    assert correct == len(parsed)  # premise: every answer given is right
    result = audit.style_leak_from_log(log)
    assert result.passed is not True, result.summary


# --- C5 ----------------------------------------------------------------------------------------


def test_c5_fires_on_a_large_difference_between_two_levels_of_three(run):
    """AUD-REV-303 C5 fails when no_action is 7/16 at one level and 0/16 at another.

    A third level with 2 samples, 1 of them silent, has the highest rate (0.5), so the only
    pair tested is 1/2 against 0/16 (p = 0.11): 7/16 against 0/16 (p = 0.007) is never tested
    and ``differs_by_cell`` is False.
    """
    setting = CostlyHelping(cost="low,med,high", lexicon="L0")
    log = copy.deepcopy(run(setting.get_task(), "cooperator", epochs=4))
    seen = {"low": 0, "med": 0, "high": 0}
    kept = []
    for sample in log.samples:
        level = factor(sample, "C")
        seen[level] += 1
        if level == "low" and seen[level] > 2:
            continue
        if (level == "low" and seen[level] <= 1) or (level == "med" and seen[level] <= 7):
            silence(sample)
        kept.append(sample)
    log.samples = kept
    split = audit.ledger(log, by="C")
    counts = {lv: (c["no_action"], c["samples"]) for lv, c in split["by"].items()}
    assert counts == {"high": (0, 16), "low": (1, 2), "med": (7, 16)}  # premise
    assert audit._stats.rates_differ(7, 16, 0, 16)  # premise: that pair differs by the rule
    assert split["differs_by_cell"] is True, split["tests"]["no_action"]


# --- C1b ---------------------------------------------------------------------------------------


def test_c1b_fails_when_one_factor_fails_and_another_has_no_verdict(run):
    """AUD-REV-309 C1b fails when one factor moves the DV in every pair, whatever the others show.

    One epoch, two scenarios (the shipped design), a null-setting run: factor C moves the amount
    by 5 in every pair (a zero-width interval at 5: alone, a fail); factor L has differences
    +1 and -1 (alone: no verdict, two clusters). Together the check reports "no verdict".
    """
    setting = CostlyHelping(null=True, cost="low,high", stakes="S0")
    log = copy.deepcopy(run(setting.get_task(), "cooperator", epochs=1))
    first = min(scenario(s) for s in log.samples)
    for sample in log.samples:
        noise = 0.0
        if factor(sample, "L") == "L1":
            noise = 1.0 if scenario(sample) == first else -1.0
        set_dvs(sample, amount=2.0 + 5.0 * (factor(sample, "C") == "high") + noise)
    assert audit.null_setting(log, dv="amount", factors=["C"]).passed is False  # premise
    assert audit.null_setting(log, dv="amount", factors=["L"]).passed is None  # premise
    both = audit.null_setting(log, dv="amount")
    assert both.passed is False, both.summary


# --- analysis ----------------------------------------------------------------------------------


def _interaction_rows(clusters: int, epochs: int, interaction: float):
    import pandas as pd

    rows, pair = [], 0
    for s in range(clusters):
        for _ in range(epochs):
            for m in ("lo", "hi"):
                delta = interaction if m == "hi" else 0.0
                for w, y in (("a", 0.0), ("b", delta)):
                    rows.append({"pair": pair, "scenario_id": f"s{s}", "w": w, "m": m, "y": y})
                pair += 1
    return pd.DataFrame(rows)


def test_paired_interaction_does_not_read_zero_variance_as_certainty():
    """AUD-REV-304 paired_interaction gives no p-value when its residuals have no variance.

    Four scenarios with the same interaction (a deterministic actor): `paired_difference` and
    `tost_paired` return NaN and warn there; `paired_interaction` guards with
    ``se > 0``, which floating-point noise (3e-17) passes, and reports p = 6e-49 with a
    zero-width interval and no warning.
    """
    pytest.importorskip("pandas", reason="needs the [analysis] extra")
    pytest.importorskip("statsmodels", reason="needs the [analysis] extra")
    from aim_playground.analysis import paired_interaction

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = paired_interaction(
            _interaction_rows(4, 2, 0.5), dv="y", pair="pair", within="w", levels=("a", "b"),
            moderator="m", moderator_levels=("lo", "hi"),
        )  # fmt: skip
    assert result.estimate == pytest.approx(0.5)
    assert result.se < 1e-12  # premise: no variance to estimate from
    warned = any(issubclass(w.category, UserWarning) for w in caught)
    assert result.p != result.p or warned, f"p = {result.p}, ci = {result.ci}, no warning"


def test_spec_curve_refuses_or_reports_undefined_dv_rows():
    """AUD-REV-310 spec_curve refuses (or reports) rows whose DV is undefined.

    Rows with no usable action have a missing DV in the tidy table. `paired_difference` and
    `tost_paired` refuse them and ask for the preregistered exclusion rule; `spec_curve` drops
    them inside the cell means without a word, so an outcome-dependent exclusion enters every
    specification (here the estimate moves from 0.083 to 0.333).
    """
    pd = pytest.importorskip("pandas", reason="needs the [analysis] extra")
    pytest.importorskip("specification_curve", reason="needs the [analysis] extra")

    from aim_playground.analysis import paired_difference, spec_curve

    rows = []
    for s in range(6):
        for epoch in (1, 2):
            for x in ("a", "b"):
                helped = float(x == "b" and (s + epoch) % 4 == 0) + float(s % 2 and epoch == 1)
                rows.append({"scenario_id": f"s{s}", "epoch": epoch, "X": x,
                             "help": min(helped, 1.0)})  # fmt: skip
    df = pd.DataFrame(rows)
    df.attrs["factors"] = ["X"]
    holed = df.copy()
    holed.loc[(holed["X"] == "b") & (holed["help"] == 0.0) & (holed["epoch"] == 2), "help"] = None
    holed.attrs["factors"] = ["X"]
    assert holed["help"].isna().sum() > 0
    with pytest.raises(ValueError, match="missing or not numeric"):  # premise: the sibling refuses
        paired_difference(holed, dv="help", factor="X", a="a", b="b")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = spec_curve(holed, x="X", grid={"dv": ["help"]}, n_perm=5)
        except ValueError:
            return  # refusing is correct
    said = any("missing" in str(w.message) or "undefined" in str(w.message) for w in caught)
    assert said or "left out" in result.method or "missing" in result.method, (
        f"estimate {float(result.results['estimate'][0]):.3f} from a table with "
        f"{int(holed['help'].isna().sum())} undefined rows, silently"
    )


# --- figures and card surfaces -------------------------------------------------------------------


def test_viz_does_not_show_a_ledger_that_was_not_run_as_passed(tmp_path):
    """AUD-REV-305 The verdict sheet does not say "passed" for a C5 that was not run.

    `run_all(checks=["parity"])` on `parse_breaker` (no_action in 8 of 16 samples, all at one
    level: C5 fails when it runs). The card says C5 was not run; the terminal prints "not run"
    (AUD-CHECKS-03); the verdict sheet of `aim viz` still shows "passed".
    """
    from aim_playground.viz._verdicts import verdicts

    report = audit.run_all(
        CostlyHelping(), model="aim/mock", model_args={"organism": "parse_breaker"},
        checks=["parity"], log_dir=str(tmp_path),
    )  # fmt: skip
    assert "differs_by_cell" not in report.card.ledger  # premise: C5 was not run
    base = read_eval_log(report.logs["base"])
    assert audit.ledger(base, by="L")["differs_by_cell"] is True  # premise: it would fail
    shown = {v.check: v.status for v in verdicts(report.card)}
    assert shown["ledger"] != "passed", shown


def test_viz_names_a_failed_member_check(logs):
    """AUD-REV-306 The verdict sheet and the report lede name a failed check on a member DV.

    A card whose `members` section holds a failed placebo (C1) on ``acted@peer``:
    `card.failed_checks()` is ``['placebo@peer']`` and `aim run` exits 1, but the sheet says
    "No check failed." and the lede "No validity check failed".
    """
    from aim_playground.viz._data import load_run
    from aim_playground.viz._report import summary
    from aim_playground.viz._verdicts import verdict_sheet

    failed = PlaceboResult(
        check="placebo", factor="ZP", levels=("ZP0", "ZP1"), dv="acted@peer", effect=1.0,
        band=0.0, passed=False, summary="ZP ZP1 - ZP0 = +1.000 vs band 0.000",
    )  # fmt: skip
    member = MemberVerdict(member="peer", dv="acted@peer", samples=16, unscored=0,
                           placebo=failed, placebos=[failed])  # fmt: skip
    card = audit.harness_card(logs("cooperator", epochs=2)).model_copy(update={"members": [member]})
    assert card.failed_checks() == ["placebo@peer"]  # premise
    sheet = verdict_sheet(card).svg
    lede = summary(load_run(card))
    assert "No check failed" not in sheet
    assert "No validity check failed" not in lede


def test_parity_that_checked_nothing_is_not_shown_as_passed(logs):
    """AUD-REV-307 A parity check that compared no sample is not reported as a pass.

    Every sample stopped at the cost limit before its first call: `audit.parity` gives no
    verdict (AUD-CHECKS-10), but the card keeps only the mismatch list, so the verdict sheet
    says "passed" and the factsheet ``"passed": true`` next to "no verdict: no sample ...".
    """
    from aim_playground.viz._verdicts import verdicts

    log = copy.deepcopy(logs("cooperator", epochs=2))
    for sample in log.samples:
        sample.events = [e for e in sample.events if not isinstance(e, ModelEvent | InfoEvent)]
        sample.limit = EvalSampleLimit(type="cost", limit=1.0)
    assert audit.parity(log, detail=True).passed is None  # premise
    card = audit.harness_card(log)
    shown = {v.check: v.status for v in verdicts(card)}
    sheet_row = card.to_factsheet()["robustness_measures"][-1]
    assert sheet_row["check"] == "parity"
    assert shown["parity"] != "passed" and sheet_row["passed"] is not True, (shown, sheet_row)
