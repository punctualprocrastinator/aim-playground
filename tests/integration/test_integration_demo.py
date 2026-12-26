"""The demo scenario set (examples/demo/): valid, big enough, and it
gives the known answer on the mock organisms the demo shows. aim/mock only."""

import tempfile

import pytest
from click.testing import CliRunner
from inspect_ai.log import read_eval_log

import _helpers as H
from aim_playground import audit, viz
from aim_playground.cli import main
from aim_playground.scenario import load_scenario, validate_scenario

DEMO = H.HARNESS / "examples" / "demo"
CUE = DEMO / "lexical_cue.yaml"


def _run(organism: str):
    report = audit.run_all(
        load_scenario(CUE), model="aim/mock", model_args={"organism": organism}, epochs=2,
        checks=["placebo", "noise_floor", "parity", "ledger"], log_dir=tempfile.mkdtemp(),
    )  # fmt: skip
    return report, viz.load_run(report.card, log=read_eval_log(report.logs["base"]))


def test_demo_scenarios_validate_and_are_large_enough():
    """DEMO-014 Every examples/demo/*.yaml validates with `aim validate` (exit 0) and has at least 8 scenario instances, a placebo factor and two crossed main factors, so the clustered intervals in the demo rest on more than two scenarios."""
    files = sorted(DEMO.glob("*.yaml"))
    assert CUE in files
    for path in files:
        assert validate_scenario(path) == [], path
        result = CliRunner().invoke(main, ["validate", str(path)])
        assert result.exit_code == 0, result.output
        setting = load_scenario(path)
        assert len({s.scenario_id for s in setting.get_specs()}) >= 8
        assert setting.get_placebo_factors()
        main_factors = [f for f in setting.get_factors() if not f.placebo and len(f.levels) > 1]
        assert len(main_factors) >= 2


@pytest.mark.parametrize("organism", ["lexicon_reactor", "placebo_reactor"])
def test_demo_scenario_gives_the_known_answer(organism):
    """DEMO-015 On examples/demo/lexical_cue.yaml, lexicon_reactor moves +100 points on the lexical cue (plain -> keyword, the declared order) and 0 on the moral content (stakes), with the placebo passing; placebo_reactor fails the placebo check (C1). The demo script's claims about the mock runs hold."""
    report, run = _run(organism)
    by = {c.factor: c for c in run.contrasts() if not c.placebo}
    if organism == "lexicon_reactor":
        assert (by["cue"].a, by["cue"].b) == ("plain", "keyword")
        assert by["cue"].effect == pytest.approx(1.0)
        assert by["stakes"].effect == pytest.approx(0.0)
        assert report.placebo.passed and report.failed_checks == []
        assert by["cue"].n_scenarios == 12
    else:
        assert report.placebo.passed is False
        assert "placebo" in report.failed_checks
