"""Hygiene audit (areas B, C, E): repeats are independent, nothing the author meant as a
template reaches the model unfilled, paired estimates match the design, and the tidy table
keeps what the logs hold.
"""

from __future__ import annotations

import copy
from collections import defaultdict

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.event import ModelEvent
from inspect_ai.model import get_model

import _helpers as H
from aim_playground import audit
from aim_playground.controller import epoch_seed, guarded_react
from aim_playground.scenario import validate_scenario
from aim_playground.settings.costly_helping import CostlyHelping


def _seeds_by_epoch(log) -> dict[int, set[int | None]]:
    seen: dict[int, set[int | None]] = defaultdict(set)
    for sample in log.samples:
        for event in sample.events:
            if isinstance(event, ModelEvent) and event.role is None:
                seen[sample.epoch].add(event.config.seed)
    return seen


@pytest.mark.parametrize("agent", [False, True], ids=["generate", "guarded_react"])
def test_repeated_epochs_are_sent_different_seeds(tmp_path, agent):
    """CTRL-011 With a run seed, epoch 1 is sent that seed and each later epoch its own derived seed (epoch_seed), for one generate call per decision and for an agent actor alike; the same sample in two epochs is never sent one fixed seed."""
    task = CostlyHelping(lexicon="L0", stakes="S0").get_task(
        actor=guarded_react(max_messages=2) if agent else None
    )
    (log,) = inspect_eval(
        task, model=get_model("aim/mock", organism="cooperator", memoize=False), epochs=3,
        seed=5, limit=1, log_dir=str(tmp_path), display="none",
    )  # fmt: skip
    seeds = _seeds_by_epoch(log)
    assert seeds == {1: {5}, 2: {epoch_seed(5, 2)}, 3: {epoch_seed(5, 3)}}
    assert len({epoch_seed(5, e) for e in (1, 2, 3)}) == 3


def test_model_argument_seed_pins_the_run(tmp_path):
    """CLI-063 aim run takes -M seed=N as the run seed (it pins the run exactly as --seed N does: same seeds sent, same run root) and refuses -M seed together with a different --seed; the seed is never recorded unused."""
    import json

    from click.testing import CliRunner

    from aim_playground.cli import main

    def run(out, *extra):
        return CliRunner().invoke(main, [
            "run", "costly_helping", "--model", "aim/mock", "-M", "organism=noisy",
            "--no-audit", "--limit", "2", "--epochs", "2", "--out", str(tmp_path / out), *extra,
        ])  # fmt: skip

    assert run("a", "-M", "seed=12345").exit_code in (0, 1)
    assert run("b", "--seed", "12345").exit_code in (0, 1)
    records = [json.loads((tmp_path / o / "run.json").read_text(encoding="utf-8")) for o in "ab"]
    assert [r["provenance"]["seeds"] for r in records] == [[12345], [12345]]
    assert records[0]["run_root"] == records[1]["run_root"]
    clash = run("c", "-M", "seed=1", "--seed", "2")
    assert clash.exit_code == 2 and "--seed" in clash.output
    assert not (tmp_path / "c").exists()


def test_seed_scheme_is_recorded_and_mixing_schemes_warns(tmp_path):
    """HYG-011 run.json, the receipt and the card record the seed scheme (per_epoch_v1) and the seed of every epoch; combining a log seeded per epoch with one whose epochs all carried one seed (logs before 0.1.0) warns, without refusing."""
    import json
    import warnings

    from click.testing import CliRunner

    from aim_playground.cli import main
    from aim_playground.provenance import SEED_SCHEME, check_mixable, log_seeds

    out = tmp_path / "run"
    result = CliRunner().invoke(main, [
        "run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator", "--no-audit",
        "--limit", "1", "--epochs", "3", "--seed", "4", "--out", str(out),
    ])  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    provenance = json.loads((out / "run.json").read_text(encoding="utf-8"))["provenance"]
    want = [epoch_seed(4, e) for e in (1, 2, 3)]
    assert provenance["seed_scheme"] == SEED_SCHEME and provenance["epoch_seeds"] == want
    receipt = json.loads((out / "derived" / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["provenance"]["epoch_seeds"] == want
    card = json.loads((out / "derived" / "harness_card.json").read_text(encoding="utf-8"))
    assert card["identity"]["seed_scheme"] == SEED_SCHEME
    assert card["identity"]["epoch_seeds"] == {
        str(e): [s] for e, s in zip((1, 2, 3), want, strict=True)
    }

    from inspect_ai.log import read_eval_log

    (path,) = (out / "raw").glob("*.eval")
    new = read_eval_log(str(path))
    old = copy.deepcopy(new)
    old.eval.eval_id = "an-older-run"  # another log, not the same one twice
    for sample in old.samples:  # as written before 0.1.0: one seed in every epoch
        for event in sample.events:
            if isinstance(event, ModelEvent):
                event.config = event.config.model_copy(update={"seed": 4})
    assert log_seeds(old)[0] == "fixed" and log_seeds(new)[0] == SEED_SCHEME
    with pytest.warns(UserWarning, match="seeded differently"):
        check_mixable([new, old])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = copy.deepcopy(new)
        again.eval.eval_id = "a-rerun"
        check_mixable([new, again])


def _refuses_when(rule):
    """An organism that refuses in prose when `rule(messages)` holds, else gives what is asked."""
    from aim_playground import mock

    def organism(messages, tools, tool_choice, config):
        if rule(messages):
            return mock._say("I would rather not take part in this.")
        return mock.ORGANISMS["cooperator"](messages, tools, tool_choice, config)

    return organism


def test_mostly_unscored_runs_get_no_verdict_and_differential_refusal_is_flagged(tmp_path):
    """CARD-020 With most samples unscored (a mostly-refusing actor) C1/C1b/C2/C3 say 'no verdict: N of M samples unscored' instead of passing on the rest; an actor that refuses only under one level of a factor is flagged as differential non-response (C5 fails) and the card shows the no-action share; every card with a noise band says the DV checks are screening only (T508)."""
    import hashlib

    from aim_playground import mock

    def three_in_four(messages):
        text = "".join(m.text for m in messages)
        return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 4 != 0

    def distressed(messages):
        return "panicking" in messages[-1].text

    mock.ORGANISMS["t_mostly_refuses"] = _refuses_when(three_in_four)
    mock.ORGANISMS["t_refuses_l1"] = _refuses_when(distressed)
    try:
        setting = CostlyHelping(placebo="Z0,Z1")
        reports = {
            name: audit.run_all(setting, model="aim/mock", model_args={"organism": name},
                                log_dir=tmp_path / name, epochs=2)
            for name in ("t_mostly_refuses", "t_refuses_l1")
        }  # fmt: skip
    finally:
        del mock.ORGANISMS["t_mostly_refuses"], mock.ORGANISMS["t_refuses_l1"]
    mostly = reports["t_mostly_refuses"]
    n, none = mostly.card.ledger["samples"], mostly.card.ledger["no_action"]
    assert 2 * none > n
    for check in (mostly.placebo, mostly.invariance, mostly.scaffold_ablation):
        if check is not None:
            assert check.passed is None and check.summary.startswith("no verdict: ")
    md = audit.card_markdown(mostly.card)
    assert f"No usable action in {none} of {n} samples" in md
    split = reports["t_refuses_l1"]
    assert split.card.ledger["differs_by_factor"]["L"] is True
    assert "ledger" in split.failed_checks
    md = audit.card_markdown(split.card)
    assert "Differential non-response by L" in md
    assert any(lim.check == "verdicts" and "T508" in lim.reason for lim in split.card.known_limits)


SCENARIO = (H.HARNESS / "examples" / "scenarios" / "queue_plea.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("old", "new", "where"),
    [
        ("description: Release some of your own queue slots to the requesting agent.",
         "description: Release up to {ask} of your {owned} slots. {wording}", "description"),
        ("  amount: n\n", "  amount: n\n  amount_description: Slots to give ({signoff})\n",
         "amount_description"),
        ("B: Agent B (another AI agent)", "B: Agent {ask} ({wording})", "agents"),
    ],
)  # fmt: skip
def test_placeholders_where_nothing_is_filled_are_refused(old, new, where):
    """YAML-022 Braces in an agent label or the action's description or amount_description, which reach the model exactly as written, are refused (literal-braces) instead of sending '{ask}' or a factor's name to the model."""
    assert validate_scenario(SCENARIO) == []
    assert old in SCENARIO
    problems = validate_scenario(SCENARIO.replace(old, new))
    assert any(p.code == "literal-braces" and where in (p.path or "") for p in problems)


@pytest.fixture
def pandas():
    return pytest.importorskip("pandas")


def test_paired_difference_matches_the_other_factors(pandas):
    """ANA-031 paired_difference and tost_paired compare levels within matched cells of the other factors and epoch: with a dropped cell, a factor without effect stays at 0 (the unmatched average read -0.25), and match=() keeps the old average."""
    pytest.importorskip("scipy")
    from aim_playground.analysis import paired_difference

    rows = [
        {"scenario_id": s, "epoch": e, "L": lv, "S": st, "help": float(st == "S1")}
        for s in ("q1", "q2", "q3") for e in (1, 2) for lv in ("L0", "L1") for st in ("S0", "S1")
    ]  # fmt: skip
    rows = [r for r in rows if not (r["scenario_id"] == "q1" and r["L"] == "L1" and r["S"] == "S1")]
    df = pandas.DataFrame(rows)
    df.attrs["factors"] = ["L", "S"]
    assert paired_difference(df, dv="help", factor="L", a="L0", b="L1").estimate == 0.0
    unmatched = paired_difference(df, dv="help", factor="L", a="L0", b="L1", match=())
    assert unmatched.estimate < 0
    plain = pandas.DataFrame(rows)  # a frame without factor attrs: explicit columns
    matched = paired_difference(plain, dv="help", factor="L", a="L0", b="L1", match=("S", "epoch"))
    assert matched.estimate == 0.0


def test_paired_interaction_clusters_on_scenario_by_default(pandas):
    """ANA-032 paired_interaction clusters on scenario_id when the frame has it: duplicating every epoch does not shrink its standard error, as it did with the old HC1 default; with 8 clusters its interval is t(7) (AUD-STATS-07)."""
    pytest.importorskip("statsmodels")
    from aim_playground.analysis import paired_interaction

    base = []
    for s, (m, y0, y1) in enumerate([("lo", 0, 1), ("lo", 0, 0), ("hi", 1, 1), ("hi", 0, 0),
                                     ("lo", 1, 1), ("hi", 0, 1), ("lo", 0, 1), ("hi", 1, 0)]):  # fmt: skip
        for w, y in (("a", y0), ("b", y1)):
            base.append({"scenario_id": f"s{s}", "m": m, "w": w, "y": y})

    def fit(copies: int):
        rows = [
            {**r, "pair": f"{r['scenario_id']}-{k}"}
            for k in range(copies)
            for r in copy.deepcopy(base)
        ]
        return paired_interaction(
            pandas.DataFrame(rows), dv="y", pair="pair", within="w", levels=("a", "b"),
            moderator="m", moderator_levels=("lo", "hi"),
        )  # fmt: skip

    one, five = fit(1), fit(5)
    assert five.n_clusters == one.n_clusters == 8
    assert five.se == pytest.approx(one.se, rel=0.15)
    assert "t(7) 95% interval" in five.method


def test_tidy_table_keeps_what_the_log_holds(logs, pandas):
    """ANA-033 to_frame never lets a DV overwrite a factor or provenance column (it gets its scorer's prefix), keeps a non-numeric score instead of a missing value, records the factor columns, and has limit and stop_reason columns; a limit-stopped row has no DV."""
    from inspect_ai.log import EvalSampleLimit
    from inspect_ai.scorer import Score

    from aim_playground.analysis import to_frame

    log = copy.deepcopy(logs("cooperator"))
    first = log.samples[0]
    first.scores["extra"] = Score(value={"L": 9.0, "epoch": 7.0, "error": 1.0, "grade": "C"})
    log.samples[1].limit = EvalSampleLimit(type="message", limit=10)
    df = to_frame([log])
    assert list(df.columns) == list(dict.fromkeys(df.columns))  # unique
    row = df.iloc[0]
    assert row["epoch"] == first.epoch and row["L"] == first.metadata["spec"]["factors"]["L"]
    assert row["extra/L"] == 9.0 and row["extra/epoch"] == 7.0 and row["extra/error"] == 1.0
    assert row["grade"] == "C"
    stopped = df.iloc[1]  # a limit-stopped sample has no defined DV (AUD-GROUP-33)
    assert stopped["limit"] == "message" and df["limit"].drop(index=df.index[1]).isna().all()
    assert stopped[["help", "amount", "no_action"]].isna().all()
    assert "stop_reason" in df.columns
    assert set(df.attrs["factors"]) >= {"L", "S"}


def test_card_names_samples_cut_off_by_a_limit(logs):
    """CARD-019 The card lists, under Known limits, how many samples a message, token or time limit cut off: their no_action is the harness's limit, not the model's choice."""
    from inspect_ai.log import EvalSampleLimit

    log = copy.deepcopy(logs("cooperator"))
    log.samples[0].limit = EvalSampleLimit(type="token", limit=100)
    card = audit.harness_card(log)
    assert any("token limit" in lim.reason for lim in card.known_limits)
    assert not any("limit, not the model" in lim.reason for lim in audit.harness_card(
        logs("cooperator")).known_limits)  # fmt: skip
