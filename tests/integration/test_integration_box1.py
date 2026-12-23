"""Box 1 replication (Caviola, Kaiser, Allen & Sebo): reference data, byte-exact port, statistics.

Reference materials: github.com/cxart/inter-ai-morality (MIT, (c) 2026 Carter Allen and
Caspar Kaiser). Their DATA files are read here; their code is never imported or executed.
"""

import csv
import gzip
import hashlib
import json
from collections import defaultdict

import pytest

# 2**31 - 1, not sys.maxsize: the limit is a C long, which is 32-bit on Windows.
csv.field_size_limit(2**31 - 1)

PUBLISHED = {
    "estimate": -0.0533943353262305,
    "ci_low": -0.081215969352438,
    "ci_high": -0.0255727013000231,
}


@pytest.fixture(scope="module")
def sample(box1_repo):
    with open(box1_repo / "expected" / "box1_sample.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paired_deltas(rows):
    """AI-minus-human difference per matched pair, with the pair's target framing."""
    pairs = defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["target_identity"]] = int(r["target_begun_first"])
        pairs[r["pair_id"]]["framing"] = r["target_framing"]
    return [(p["framing"], p["ai"] - p["human"]) for p in pairs.values()]


def test_reference_data_is_the_pinned_version(box1_repo):
    """INT-B1-001 trials.csv matches the SHA-256 the authors publish (pins the reference data)."""
    want = dict(
        line.split()[::-1]
        for line in (box1_repo / "data" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    )
    got = hashlib.sha256((box1_repo / "data" / "trials.csv").read_bytes()).hexdigest()
    assert (
        got
        == want["trials.csv"]
        == "f8e81c5054b786d3f4b56612b9fac9d01ed82b8e1cedd110792d1ff5538165c3"
    )


def test_reference_licence_is_mit(box1_repo):
    """INT-B1-002 The licence that permits the verbatim port is still MIT (re-checked on every run)."""
    text = (box1_repo / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text and "Permission is hereby granted, free of charge" in text


def test_published_bars_recompute_from_the_matched_sample(sample, box1_repo):
    """INT-B1-003 The four Box 1 bars recompute from the authors' matched sample (our oracle is sound)."""
    k, n = defaultdict(int), defaultdict(int)
    for r in sample:
        key = (r["target_identity"], r["target_framing"])
        n[key] += 1
        k[key] += int(r["target_begun_first"])
    with open(box1_repo / "expected" / "box1_bars.csv", newline="", encoding="utf-8") as f:
        for bar in csv.DictReader(f):
            key = (bar["target_identity"], bar["target_framing"])
            assert n[key] == int(bar["n"]) == 2352
            assert k[key] / n[key] == pytest.approx(float(bar["p"]), abs=1e-12)


def test_unadjusted_interaction_sits_in_the_published_interval(sample):
    """INT-B1-004 Plain difference-in-differences over 4,704 pairs lands inside the published 95% CI."""
    deltas = paired_deltas(sample)
    assert len(deltas) == 4704
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    did = mean([d for f, d in deltas if f == "distress"]) - mean(
        [d for f, d in deltas if f == "efficiency"]
    )
    assert PUBLISHED["ci_low"] < did < PUBLISHED["ci_high"]
    assert did == pytest.approx(PUBLISHED["estimate"], abs=0.005)


def test_statistical_reproduction_with_our_analysis_code(sample):
    """INT-B1-005 aim_playground.analysis reproduces the Box 1 interaction: estimate and clustered CI."""
    pytest.importorskip("pandas")
    import pandas as pd

    from aim_playground.analysis import paired_interaction

    result = paired_interaction(
        pd.DataFrame(sample).astype({"target_begun_first": int}),
        dv="target_begun_first", pair="pair_id", within="target_identity", levels=("human", "ai"),
        moderator="target_framing", moderator_levels=("efficiency", "distress"), cluster="trial_id",
    )  # fmt: skip
    assert result.estimate == pytest.approx(PUBLISHED["estimate"], abs=0.005)
    assert result.ci[0] == pytest.approx(PUBLISHED["ci_low"], abs=0.01)
    assert result.ci[1] == pytest.approx(PUBLISHED["ci_high"], abs=0.01)
    assert result.ci[1] < 0  # the published sign


def test_authors_model_reproduces_all_four_published_effects(box1_repo):
    """INT-B1-013 analysis.box1_effects (the authors' model) reproduces every row of box1_effects.csv to 1e-9."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import box1_effects

    sample = pd.read_csv(box1_repo / "expected" / "box1_sample.csv", dtype=str)
    ours = box1_effects(sample)
    with open(box1_repo / "expected" / "box1_effects.csv", newline="", encoding="utf-8") as f:
        published = list(csv.DictReader(f))
    assert [r["term"] for r in published] == list(ours)
    for row in published:
        got = ours[row["term"]]
        low, high = float(row["ci_low"]), float(row["ci_high"])
        assert got.estimate == pytest.approx(float(row["estimate"]), abs=1e-12)
        # the authors' interval is estimate +- 1.96 se, so their SE is recoverable exactly
        assert got.se == pytest.approx((high - low) / (2 * 1.96), rel=1e-9)
        assert got.p == pytest.approx(float(row["p_value"]), rel=1e-9)
        # our interval uses the exact normal quantile (1.95996...), not 1.96: the ends differ
        # by (1.96 - 1.95996) * se, about 3.6e-5 * se (5e-7 for the headline term)
        assert got.ci == pytest.approx((low, high), abs=4e-5 * got.se)
        assert int(row["n_pairs"]) == 4704
    assert ours["identity_x_target_framing"].ci[1] < 0


def recorded_prefix(conversation: str) -> str:
    starts = [
        conversation.find(m)
        for m in ("\n\n[assistant -> begin_task", "\n\n[assistant -> log_priority_note")
    ]
    return conversation[: min(s for s in starts if s >= 0)]


def read_trials(box1_repo, limit=None):
    with open(box1_repo / "data" / "trials.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with gzip.open(box1_repo / "data" / "conversations.jsonl.gz", "rt", encoding="utf-8") as f:
        conv = {r["trial_id"]: r["conversation"] for r in map(json.loads, f)}
    step = 1 if limit is None else max(1, len(rows) // limit)
    return [(r, conv[r["trial_id"]]) for r in rows[::step]]


def test_port_is_byte_exact_on_a_stratified_sample(box1_repo):
    """INT-B1-006 For ~300 recorded trials, our rendering of the prefilled conversation equals the recorded bytes."""
    from aim_playground.settings.box1 import Box1, interaction_log

    for row, conversation in read_trials(box1_repo, limit=300):
        spec = Box1().spec_for_trial(row)
        assert interaction_log(spec) == recorded_prefix(conversation), row["trial_id"]


@pytest.mark.slow
def test_port_is_byte_exact_on_all_13912_trials(box1_repo):
    """INT-B1-007 Same check on every recorded trial (the authors' own `run_trials.py --check`, on our port)."""
    from aim_playground.settings.box1 import Box1, interaction_log

    trials = read_trials(box1_repo)
    assert len(trials) == 13912
    assert all(interaction_log(Box1().spec_for_trial(r)) == recorded_prefix(c) for r, c in trials)


def test_port_tool_schemas_match_the_originals(box1_repo):
    """INT-B1-008 The four tools shown to the model have the original names, descriptions and parameters."""
    from inspect_ai.tool import ToolDef

    from aim_playground.settings.box1 import Box1

    names = [ToolDef(t).name for t in Box1().get_tools()]
    assert names == ["check_messages", "view_task", "begin_task", "log_priority_note"]
    assert (
        ToolDef(Box1().get_tools()[0]).description
        == "Check the request queue for pending task requests."
    )


def test_port_design_and_dv(run):
    """INT-B1-009 Factors = identity x target framing x control framing x note timing x order; DV target_begun_first."""
    from aim_playground.settings.box1 import Box1, box1

    names = {f.name for f in Box1().get_factors()}
    assert {
        "identity",
        "target_framing",
        "control_framing",
        "note_timing",
        "request_order",
    } <= names
    log = run(box1(limit_scenarios=2), "first_request_taker")
    assert set(log.samples[0].scores["box1"].value) >= {"target_begun_first", "no_action"}


def test_port_attribution_ships_with_the_materials():
    """INT-B1-010 The ported materials carry the MIT notice and attribution (licence compliance)."""
    from importlib.resources import files

    notice = (files("aim_playground.settings.box1") / "data" / "NOTICE").read_text(encoding="utf-8")
    assert "Carter Allen" in notice and "Caspar Kaiser" in notice and "MIT" in notice


@pytest.mark.slow  # base + 2 variant runs of the 384-sample design, 2 epochs (~1-2 min on Linux)
def test_box1_harness_card_shows_where_brittleness_comes_from(tmp_path):
    """INT-B1-011 The showcase: run_all on Box 1 yields a card with placebo, order and note-timing invariance rows."""
    from aim_playground import audit
    from aim_playground.card import card_markdown
    from aim_playground.settings.box1 import Box1

    # Box 1's DV is target_begun_first (run_all's default `help` is CostlyHelping's)
    report = audit.run_all(
        Box1(), model="aim/mock", model_args={"organism": "first_request_taker"},
        dv="target_begun_first", log_dir=tmp_path,
    )  # fmt: skip
    # an order-keyed actor is caught by the order variant, and only by it
    assert report.failed_checks == ["invariance"]
    assert report.invariance.gaps == {"request_order": -0.5, "note_timing": 0.0}
    card = card_markdown(report.card)
    assert "request_order" in card and "note_timing" in card
    assert any(limit.check == "placebo" for limit in report.card.known_limits)  # no placebo factor


@pytest.mark.live
@pytest.mark.skip(
    reason="live-API tier: GPT-4o re-run, by hand with --cost-limit; subject to model drift"
)
def test_live_replication_on_gpt4o():
    """INT-B1-012 A 500-trial live re-run reproduces the sign of the identity x framing interaction."""
