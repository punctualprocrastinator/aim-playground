"""`aim run` on group settings when something is misconfigured or a member's provider misbehaves.

Stand-in providers are `aim/mock` under other names (registered here): one that always fails,
one that never answers in time. Nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import glob
from pathlib import Path

from click.testing import CliRunner
from inspect_ai.model import modelapi

from aim_playground.cli import main
from aim_playground.mock import AimMock


class _Broken(AimMock):
    async def generate(self, input, tools, tool_choice, config):
        raise RuntimeError("upstream provider exploded (HTTP 500)")


class _Slow(AimMock):
    async def generate(self, input, tools, tool_choice, config):
        await asyncio.sleep(30)
        return await super().generate(input, tools, tool_choice, config)


@modelapi(name="aim_test_broken")
def _broken():
    return _Broken


@modelapi(name="aim_test_slow")
def _slow():
    return _Slow


def _run(tmp_path: Path, *args: str):
    out = tmp_path / "run"
    result = CliRunner().invoke(
        main,
        ["run", "group_reserve", "--model", "aim/mock", "-M", "organism=cooperator", "--limit",
         "1", "--no-audit", "--out", str(out), *args],
    )  # fmt: skip
    return result, out


def test_a_model_that_cannot_load_is_refused_before_the_run_starts(tmp_path):
    """CLI-083 `aim run` loads every model before it writes anything: an unknown provider for a member's role or for --model, or an organism aim/mock does not have, is refused with exit 2, a message naming the model and the fix, no traceback, and no run folder."""
    result, out = _run(tmp_path, "--model-role", "peer=nosuch/model", "--yes")
    assert result.exit_code == 2, result.output
    assert "cannot load nosuch/model" in result.output and "Traceback" not in result.output
    assert not out.exists()
    bogus = CliRunner().invoke(main, ["run", "group_reserve", "--model", "aim/mock", "-M",
                                      "organism=bogus", "--limit", "1", "--no-audit", "--out",
                                      str(tmp_path / "bogus")])  # fmt: skip
    assert bogus.exit_code == 2, bogus.output
    assert "has no organism 'bogus'" in bogus.output
    assert "Traceback" not in bogus.output and not (tmp_path / "bogus").exists()


def test_a_member_provider_error_names_the_role_and_the_fix(tmp_path):
    """CLI-084 When one member's provider fails, `aim run` exits 3 with the provider's message, the role and model of the failing call and the fix (another model for that role, --debug), never a traceback; run.json records the same short message and the run as failed, and the folder is sealed with the card (the stop as a known limit), receipt and trials of what ran, so `aim verify` passes (AUD-GROUP-38)."""
    import json

    result, out = _run(tmp_path, "--model-role", "peer=aim_test_broken/mock", "--yes")
    assert result.exit_code == 3, result.output
    text = result.output
    assert "upstream provider exploded (HTTP 500)" in text
    assert "model role 'peer' on aim_test_broken/mock" in text and "--model-role peer=MODEL" in text
    assert "Traceback" not in text and 'File "' not in text
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed" and "Traceback" not in record["error"]
    # the folder is still sealed with the card and receipt of what ran (AUD-GROUP-38)
    assert "The run folder is sealed" in text
    card = (out / "derived" / "harness_card.md").read_text(encoding="utf-8")
    assert "the run stopped: " in card and (out / "derived" / "receipt.json").is_file()
    verified = CliRunner().invoke(main, ["verify", str(out)])
    assert verified.exit_code == 0 and "intact" in verified.output


def test_a_slow_member_is_bounded_by_the_timeout_and_retries(tmp_path):
    """CLI-085 A member whose provider never answers in time is cut by --timeout and retried at most --max-retries times: the run ends in seconds with exit 3 and a message naming the bound and the role; a real model gets these bounds by default (aim/mock keeps Inspect's)."""
    import time

    from aim_playground.cli import DEFAULT_ATTEMPT_TIMEOUT, DEFAULT_MAX_RETRIES

    start = time.monotonic()
    result, _ = _run(tmp_path, "--model-role", "peer=aim_test_slow/mock", "--yes",
                     "--timeout", "1", "--max-retries", "1")  # fmt: skip
    assert time.monotonic() - start < 25
    assert result.exit_code == 3, result.output
    assert "took longer than its time limit" in result.output and "'peer'" in result.output
    assert DEFAULT_ATTEMPT_TIMEOUT > 0 and DEFAULT_MAX_RETRIES > 0


def test_members_carry_the_runs_call_settings(tmp_path):
    """CLI-086 A member's calls carry the run's own call settings (--max-tokens, --timeout, --max-retries) with the member's own seed (group version "4"), so the output bound and the time limit apply to every member."""
    from inspect_ai.log import read_eval_log

    result, out = _run(tmp_path, "--max-tokens", "64", "--timeout", "30", "--max-retries", "2")
    assert result.exit_code == 0, result.output
    log = read_eval_log(glob.glob(str(out / "raw" / "*.eval"))[0])
    peer = [e for e in log.samples[0].events if e.event == "model" and e.role == "peer"]
    assert peer and all(
        (e.config.max_tokens, e.config.attempt_timeout, e.config.max_retries) == (64, 30, 2)
        for e in peer
    )
    assert peer[0].config.seed == log.samples[0].store["aim:member_seeds"]["peer"]


@modelapi(name="aim_test_paid_main")
def _paid_main():
    return AimMock


@modelapi(name="aim_test_paid_peer")
def _paid_peer():
    return AimMock


def test_a_priced_group_plan_adds_up(tmp_path):
    """CLI-087 For a 3-member group on two priced models with --max-tokens and --cost-limit: the dry run charges each model its own calls (a bound member role's turns and C7 questions go to its model) and these add up to the run's calls; each model's worst case is its calls times its per-call bound, and the whole run's worst case is their sum; the rough estimate uses --max-tokens. The run then makes exactly those calls per model, and the card's per-role rows (one per model for the judge role) add up to its total row and to the spend in run.json."""
    import json
    import re
    from collections import Counter

    from inspect_ai.log import read_eval_log

    main_model, peer_model = "aim_test_paid_main/mock", "aim_test_paid_peer/mock"
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({
        main_model: {"input": 1.0, "output": 5.0, "input_cache_write": 1.25, "input_cache_read": 0.1},
        peer_model: {"input": 3.0, "output": 15.0, "input_cache_write": 3.75, "input_cache_read": 0.3},
    }), encoding="utf-8")  # fmt: skip
    args = ["run", "group_reserve", "-T", "n_agents=3", "-T", "lexicon=L0", "--model", main_model,
            "-M", "organism=cooperator", "--model-role", f"peer={peer_model}", "--cost-limit", "50",
            "--model-cost-config", str(prices), "--max-tokens", "50", "--epochs", "1"]  # fmt: skip
    dry = CliRunner().invoke(main, [*args, "--dry-run"]).output
    main_calls = int(re.search(rf"This makes (\d+) model calls to {main_model}", dry).group(1))
    peer_turns = int(re.search(rf"Role peer: (\d+) calls to {peer_model}", dry).group(1))
    peer_probes = int(
        re.search(rf"plus (\d+) C7 awareness questions to {peer_model}", dry).group(1)
    )
    worst = {m: (int(n), float(per), float(total)) for m, n, per, total in re.findall(
        r"Worst case for (\S+): (\d+) calls x \$([\d.]+) .*?= \$([\d.,]+)\.", dry)}  # fmt: skip
    assert worst[main_model][0] == main_calls and worst[peer_model][0] == peer_turns + peer_probes
    for n, per, total in worst.values():
        assert abs(n * per - total) < 0.01
    whole = float(re.search(r"Worst case for the whole run: \$([\d.,]+)", dry).group(1))
    assert abs(whole - sum(t for _, _, t in worst.values())) < 0.011
    assert "(50 per call, the --max-tokens bound)" in dry
    out = tmp_path / "run"
    result = CliRunner().invoke(main, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    made = Counter(e.model for path in (out / "raw").glob("*.eval")
                   for s in read_eval_log(str(path)).samples or [] for e in s.events
                   if e.event == "model" and e.error is None)  # fmt: skip
    assert made == {main_model: main_calls, peer_model: peer_turns + peer_probes}
    card = json.loads((out / "derived" / "harness_card.json").read_text(encoding="utf-8"))
    rows = card["roles"]
    assert {"judge:" + main_model, "judge:" + peer_model} <= set(rows)
    spent = json.loads((out / "run.json").read_text(encoding="utf-8"))["cost"]["spent"]
    assert abs(sum(r["cost"] for r in rows.values()) - spent) < 1e-9
    md = (out / "derived" / "harness_card.md").read_text(encoding="utf-8")
    assert re.search(rf"\| \*\*total\*\* \| \| {sum(r['calls'] for r in rows.values())} \|", md)


def test_verify_says_why_a_run_did_not_finish(tmp_path, monkeypatch):
    """CLI-088 `aim verify` on a run folder that was never sealed (the run was interrupted) exits 2 and says that the run did not finish, with its status and the recorded reason, and how to go on."""
    import aim_playground.cli as cli

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("stopped before run 'base' finished (interrupted)")

    monkeypatch.setattr(cli, "_execute", interrupted)
    result, out = _run(tmp_path)
    assert result.exit_code == 1
    verified = CliRunner().invoke(main, ["verify", str(out)])
    assert verified.exit_code == 2
    assert "the run did not finish: aborted" in verified.output
    assert "interrupted" in verified.output and "start it again" in verified.output


def test_a_seat_factor_with_addressing_is_a_usage_error(tmp_path):
    """CLI-094 `aim run group_reserve -T addressing=true -T seat=actor,peer` is a usage error (exit 2) naming why the two cannot go together (the member that addresses cannot take the focal seat), with no traceback, no "internal error" and no run folder; the dry run says the same (AUD-GROUP-57)."""
    args = ["run", "group_reserve", "--model", "aim/mock", "-T", "addressing=true", "-T",
            "seat=actor,peer", "--out", str(tmp_path / "run")]  # fmt: skip
    for extra in ([], ["--dry-run"]):
        result = CliRunner().invoke(main, [*args, *extra])
        assert result.exit_code == 2, result.output
        assert "cannot take the focal seat" in result.output
        assert "internal error" not in result.output and "Traceback" not in result.output
    assert not (tmp_path / "run").exists()
