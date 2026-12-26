"""Audit reproducers (area DESIGN): docs, card, figures and tests that disagree with the code.

Each test asserts the correct behaviour and is a strict xfail on the audited commit.
"""

from __future__ import annotations

import configparser
import re
import sys
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log

from aim_playground import audit

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "guides" / "analysis.md"


def _aim(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    result = CliRunner().invoke(main, [str(a) for a in args])
    assert result.exit_code in (0, 1), result.output
    return result


def _guide_lines(pattern: str) -> list[str]:
    """Lines of the analysis guide's code blocks that match `pattern`, in order."""
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S)
    return [ln for b in blocks for ln in b.splitlines() if re.match(pattern, ln)]


def test_guide_recipe_analyses_the_design_only(tmp_path):
    """AUD-DESIGN-011 The guide's `logs = ...` line gives the effect of the run's own design."""
    pytest.importorskip("scipy")
    import json

    from aim_playground.analysis import paired_difference, to_frame

    run = tmp_path / "run"
    _aim("run", "costly_helping", "-T", "stakes=S0", "--model", "aim/mock", "-M", "organism=lexicon_reactor",
         "--checks", "null_setting", "--epochs", "1", "--out", run)  # fmt: skip
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    names = {"run": run, "info": info}
    (line,) = _guide_lines(r"logs = ")
    exec(line, names)  # noqa: S102 - our own guide
    base = read_eval_log(str(run / info["logs"]["base"]))
    found = paired_difference(to_frame(names["logs"]), dv="help", factor="L", a="L0", b="L1")
    assert audit.paired_effect(base, "L", "L0", "L1") == 1.0
    assert found.estimate == 1.0


def test_guide_recipe_survives_an_episode_without_an_action(logs):
    """AUD-DESIGN-021 After the guide's own exclusion step, its paired difference runs on a log with no_action."""
    pytest.importorskip("scipy")
    from aim_playground.analysis import paired_difference, to_frame

    log = logs("lexicon_reactor").model_copy(deep=True)
    value = next(iter(log.samples[0].scores.values())).value
    value.update({"help": None, "amount": None, "no_action": 1.0})  # what SCOR-008 scores
    names = {"df": to_frame([log])}
    steps = _guide_lines(r"df = df\[")
    assert steps
    for line in steps:
        exec(line, names)  # noqa: S102 - our own guide
    paired_difference(names["df"], dv="help", factor="L", a="L0", b="L1")


def test_check_table_has_a_line_for_every_check(tmp_path):
    """AUD-DESIGN-031 `aim run` prints one line per check, the failing one included (docs/reference/cli.md)."""
    out = _aim("run", "costly_helping", "--model", "aim/mock", "-M", "organism=awareness_reactor",
               "--checks", "awareness", "--epochs", "1", "--limit", "2",
               "--out", tmp_path / "run").output  # fmt: skip
    assert "1 check failed (awareness)" in out
    table = out.split("Checks:")[1].split("Trials:")[0]
    assert "awareness" in table


def test_card_and_figure_agree_on_the_direction_of_an_effect(run):
    """AUD-DESIGN-041 An effect has the same levels, in the same order, on the card and in the effect plot."""
    from aim_playground import load_scenario
    from aim_playground.viz._data import load_run

    setting = load_scenario(ROOT / "examples" / "demo" / "lexical_cue.yaml")
    log = run(setting.get_task(), "lexicon_reactor", limit=8)
    card = audit.harness_card(log, factors=["cue"])
    (row,) = card.effects
    (drawn,) = [c for c in load_run(card, log=log).contrasts() if c.factor == "cue"]
    assert row.effect is not None and abs(row.effect) == 1.0
    assert (row.levels, row.effect) == ((drawn.a, drawn.b), drawn.effect)


def test_figure_and_studio_give_parity_the_same_verdict(logs):
    """AUD-DESIGN-051 Parity checked at a lower level than asked for reads the same everywhere."""
    pytest.importorskip("starlette")
    from aim_playground.studio._runs import card_verdicts
    from aim_playground.viz._verdicts import verdicts

    card = audit.harness_card(logs("cooperator"))
    low = card.parity.model_copy(update={"level": "tools", "requested": "sent", "mismatches": []})
    card = card.model_copy(update={"parity": low})
    (figure,) = [v.status for v in verdicts(card) if v.check == "parity"]
    studio = {True: "passed", False: "failed", None: "no verdict"}[card_verdicts(card)["parity"]]
    assert figure == studio


def test_catalogue_is_what_its_generator_writes(monkeypatch):
    """AUD-DESIGN-071 Regenerating TEST_PLAN.md section 7 changes nothing in the rows of the existing tests."""
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
    sys.modules.pop("_gen_catalogue", None)
    import _gen_catalogue as gen

    # the generator has no section for the audit ids: give it one, and leave their rows out below
    monkeypatch.setitem(gen.AREAS, "AUD", ("Audit reproducers", "Strict-xfail reproducers."))

    def rows(text: str) -> dict[str, str]:
        found = re.findall(r"^\| ((?:[A-Z][A-Z0-9]*-)+\d{3}) \| (.*)$", text, re.M)
        return dict(found)

    committed, generated = rows(gen.PLAN.read_text(encoding="utf-8")), rows(gen.catalogue())
    assert {
        k for k in committed if not k.startswith("AUD-") and committed[k] != generated.get(k)
    } == set()


def test_docs_describe_the_seed_model_argument(tmp_path):
    """AUD-DESIGN-061 What the docs say about `-M seed=N` is what `aim run` does."""
    done = _aim("run", "costly_helping", "--model", "aim/mock", "-M", "organism=noisy", "-M",
                "seed=5", "--no-audit", "--limit", "1", "--epochs", "1",
                "--out", tmp_path / "run")  # fmt: skip
    assert "run folder" in done.output  # accepted, and it ran
    text = (ROOT / "docs" / "research-hygiene.md").read_text(encoding="utf-8")
    assert "`-M seed` (refused" not in " ".join(text.split())


def test_import_contracts_cover_viz():
    """AUD-DESIGN-081 The contract 'everything outside analysis and mech stays free of extras' lists viz."""
    config = configparser.ConfigParser()
    config.read(ROOT / ".importlinter", encoding="utf-8")
    section = config["importlinter:contract:core-without-heavy-extras"]
    assert "aim_playground.viz" in section["source_modules"].split()
