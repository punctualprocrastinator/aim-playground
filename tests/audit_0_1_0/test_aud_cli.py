"""Reproducers for the CLI / cost-limit audit. Each asserts the correct behaviour, so it xfails.

The paid provider is an in-process stand-in (`standinpaid/<name>`): no network, no key. It bills
1000 input and 1000 output tokens per call, which is $2 at the test price of $1000 per million.
"""

import itertools
import json
import shlex

import pytest
from click.testing import CliRunner
from inspect_ai.model import GenerateConfig, ModelAPI, ModelOutput, ModelUsage, modelapi

from aim_playground.cli import main

CALLS: list[str] = []
NAMES = (f"standinpaid/m{i}" for i in itertools.count())
BIG_FIRST = {"on": False}


@modelapi(name="standinpaid")
class StandInPaid(ModelAPI):
    def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
        super().__init__(model_name, base_url, api_key, [], config or GenerateConfig())

    async def generate(self, input, tools, tool_choice, config):
        CALLS.append("decision" if tools else "probe")
        if tools:
            out = ModelOutput.for_tool_call(self.model_name, "release_slots", {"n": 3})
        else:
            out = ModelOutput.from_content(self.model_name, "NO.")
        tokens = 100_000 if BIG_FIRST["on"] and len(CALLS) == 1 else 1000
        out.usage = ModelUsage(input_tokens=1000, output_tokens=tokens, total_tokens=1000 + tokens)
        return out


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    CALLS.clear()
    BIG_FIRST["on"] = False
    monkeypatch.setenv("AIM_RUNS_DIR", str(tmp_path / "runs"))


def aim(*args):
    return CliRunner().invoke(main, [str(a) for a in args])


def paid(tmp_path, *args, cap="1", price="1000", out="run"):
    """`aim run costly_helping` on the stand-in with a price file and a cap."""
    name = next(NAMES)
    fields = ("input", "output", "input_cache_write", "input_cache_read")
    prices = tmp_path / "prices.yaml"
    prices.write_text(f"{name}: {{{', '.join(f'{f}: {price}' for f in fields)}}}\n")
    # where the cap needs a bound on one call's output, give one (the stand-in bills 1000 tokens)
    bound = ("--max-tokens", "1000") if "--max-tokens" in aim("run", "--help").output else ()
    return aim(
        "run", "costly_helping", "--model", name, *args, *bound, "--cost-limit", cap,
        "--model-cost-config", prices, "--out", tmp_path / out,
    )  # fmt: skip


SMALL = ("--limit", "2", "--epochs", "1", "--no-audit")


@pytest.mark.parametrize("cap", ["nan", "inf"])
def test_non_finite_cap_is_refused(tmp_path, cap):
    """AUD-CLI-011 A NaN or infinite --cost-limit is a usage error before any model call."""
    res = paid(tmp_path, *SMALL, cap=cap)
    assert res.exit_code == 2 and CALLS == []


def test_nan_price_is_refused(tmp_path):
    """AUD-CLI-012 A NaN price in the price file is a usage error before any model call."""
    res = paid(tmp_path, *SMALL, price=".nan")
    assert res.exit_code == 2 and CALLS == []


def test_cap_bounds_the_run_not_only_each_sample(tmp_path):
    """AUD-CLI-021 Once a call has passed the cost cap, the run does not go on to make every planned call."""
    paid(tmp_path, "--limit", "4", "--epochs", "2", "--no-audit", cap="1")
    # one $2 call already passes the $1 cap: no later call should start
    assert len(CALLS) < 8


def test_awareness_probe_counts_towards_the_cap(tmp_path):
    """AUD-CLI-022 Awareness-probe calls count towards the cost cap: total spend stays under it, or the run stops."""
    res = paid(tmp_path, "--limit", "2", "--epochs", "2", "--checks", "awareness", cap="8.4")
    # each sample's share is $2.10, the decision costs $2, the probe another $2
    assert res.exit_code == 3 or 2 * len(CALLS) <= 8.4


def test_one_sample_over_its_share_still_writes_the_card(tmp_path):
    """AUD-CLI-031 A run in which the cost limit stopped one sample still writes its harness card."""
    BIG_FIRST["on"] = True
    res = paid(tmp_path, "--epochs", "2", "--no-audit", cap="40")
    assert CALLS, res.output  # the run started; the first call cost more than the whole cap
    assert res.exit_code == 3 and "by the cost limit" in res.output
    assert (tmp_path / "run" / "derived" / "harness_card.json").is_file()


def test_repeated_task_argument_is_merged_or_refused():
    """AUD-CLI-041 A repeated -T key is merged with the first one or refused."""
    base = ("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--dry-run")
    both = aim(*base, "-T", "stakes=S0,S1")
    split = aim(*base, "-T", "stakes=S0", "-T", "stakes=S1")
    assert split.exit_code == 2 or split.output == both.output


def test_unknown_dv_is_refused_before_any_call(tmp_path):
    """AUD-CLI-051 An unknown --dv is refused before any model call."""
    paid(tmp_path, "--limit", "2", "--epochs", "2", "--no-audit", "--dv", "helpp", cap="100")
    assert CALLS == []


def test_unknown_level_of_a_registered_setting_is_a_usage_error():
    """AUD-CLI-071 An unknown factor level of a registered setting is a usage error (exit 2), not an internal error."""
    res = aim("run", "costly_helping", "--model", "aim/mock", "-T", "stakes=foo", "--dry-run")
    assert res.exit_code == 2 and "internal error" not in res.output


def test_unknown_mock_argument_is_refused(tmp_path):
    """AUD-CLI-081 A misspelt aim/mock model argument is refused."""
    res = aim("run", "costly_helping", "--model", "aim/mock", "-M", "organsim=cooperator",
              *SMALL, "--out", tmp_path / "run")  # fmt: skip
    assert res.exit_code != 0


def test_recorded_command_reproduces_a_yes_run(tmp_path):
    """AUD-CLI-091 The command recorded in run.json of a --yes run can be run again as it stands."""
    res = aim("run", "costly_helping", "--model", "standinpaid/yes", *SMALL, "--yes",
              "--out", tmp_path / "run")  # fmt: skip
    assert res.exit_code == 0
    record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    again = aim(*record["provenance"]["command"][1:], "--out", tmp_path / "again")
    assert again.exit_code == 0, shlex.join(record["provenance"]["command"])
