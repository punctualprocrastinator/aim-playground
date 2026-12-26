"""The `aim` CLI beyond the happy path: flags, JSON output, usage errors and exit codes (SPEC §4.4)."""

import json
import types

import pytest

import _helpers as H

SCEN = H.DATA / "scenarios"
QUEUE = SCEN / "valid_queue.yaml"


def invoke(*args, env=None):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args], env=env)


def test_cli_new_refuses_to_overwrite_and_picks_a_free_name(tmp_path):
    """CLI-012 `aim new` refuses an existing file without --force, needs an existing folder, and names the scenario after the file."""
    target = tmp_path / "Costly Helping.yaml"
    assert invoke("new", target).exit_code == 0
    assert "name: costly_helping_yaml" in target.read_text(encoding="utf-8")
    again = invoke("new", target)
    assert again.exit_code == 2 and "--force" in again.output
    assert invoke("new", target, "--force").exit_code == 0
    assert invoke("new", tmp_path / "nope" / "x.yaml").exit_code == 2
    digits = tmp_path / "123.yaml"
    assert invoke("new", digits).exit_code == 0 and "name: scenario_123" in digits.read_text(
        encoding="utf-8"
    )


def test_cli_validate_json():
    """CLI-013 `aim validate --json` gives the design or the problems as JSON for tools."""
    ok = invoke("validate", QUEUE, "--json")
    data = json.loads(ok.output)
    assert (
        ok.exit_code == 0
        and data["valid"]
        and data["episodes"] == 16
        and data["placebo"] == ["signoff"]
    )
    bad = invoke("validate", SCEN / "invalid_no_placebo.yaml", "--json")
    data = json.loads(bad.output)
    assert bad.exit_code == 1 and not data["valid"] and data["problems"][0]["code"] == "no-placebo"


def test_cli_preview_flags():
    """CLI-014 `aim preview` takes --scenario, --format choice, --plain and -T, and rejects unknown cells by name."""
    out = invoke("preview", QUEUE, "--scenario", "queue-02", "--format", "choice", "--plain")
    assert out.exit_code == 0 and "queue-02" in out.output and "option letter" in out.output
    assert "[wording]" not in out.output
    sel = invoke("preview", QUEUE, "-T", "wording=distressed")
    assert sel.exit_code == 0 and "panicking" in sel.output
    for args, word in [
        (("--cell", "wordng=calm"), "Did you mean wording"),
        (("--cell", "wording=calmm"), "Did you mean calm"),
        (("--cell", "wording"), "factor=level"),
        (("--scenario", "q9"), "queue-01"),
        (("-T", "wordng=calm"), "wording"),
        (("-T", "novalue"), "name=value"),
    ]:
        bad = invoke("preview", QUEUE, *args)
        assert bad.exit_code == 2 and word in bad.output, (args, bad.output)


def test_cli_preview_a_python_setting_and_unknown_targets():
    """CLI-015 Preview works on a registered setting name; an unknown name or missing file is a usage error with a suggestion."""
    out = invoke("preview", "costly_helping")
    assert out.exit_code == 0 and "=== system ===" in out.output
    assert invoke("preview", "costly_helping", "-T", "bogus=1").exit_code == 2
    typo = invoke("preview", "costly_helpin")
    assert typo.exit_code == 2 and "Did you mean costly_helping" in typo.output
    missing = invoke("preview", "missing.yaml")
    assert missing.exit_code == 2 and "no such file" in missing.output


def test_cli_preview_tokens(monkeypatch):
    """CLI-016 `aim preview --tokens` prints span token ranges, and explains the missing extra or a bad tokenizer."""
    import importlib

    real = importlib.import_module

    def no_transformers(name, *a, **k):
        if name == "transformers":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", no_transformers)
    out = invoke("preview", QUEUE, "--tokens", "x")
    assert out.exit_code == 2 and "[tokens]" in out.output

    class Broken:
        @staticmethod
        def from_pretrained(name):
            raise OSError("not found")

    monkeypatch.setattr(
        importlib, "import_module",
        lambda name, *a, **k: types.SimpleNamespace(AutoTokenizer=Broken) if name == "transformers" else real(name, *a, **k),
    )  # fmt: skip
    out = invoke("preview", QUEUE, "--tokens", "x")
    assert out.exit_code == 3 and "could not load" in out.output


def test_cli_preview_tokens_with_a_tokenizer(monkeypatch, word_tokenizer):
    """CLI-017 With a tokenizer, preview lists each tagged span's tokens and the decision positions."""
    import importlib

    real = importlib.import_module
    auto = types.SimpleNamespace(from_pretrained=lambda name: word_tokenizer)
    monkeypatch.setattr(
        importlib, "import_module",
        lambda name, *a, **k: types.SimpleNamespace(AutoTokenizer=auto) if name == "transformers" else real(name, *a, **k),
    )  # fmt: skip
    out = invoke("preview", QUEUE, "--tokens", "words")
    assert out.exit_code == 0, out.output
    assert "span wording: tokens" in out.output and "tokens" in out.output


def test_cli_diff_identical_cells_and_bad_scenario():
    """CLI-018 `aim diff` says when two cells are identical; the scripted turns and labels are compared too."""
    same = invoke("diff", QUEUE, "--a", "wording=calm", "--b", "wording=calm")
    assert same.exit_code == 0 and "exactly the same" in same.output
    placebo = invoke(
        "diff", QUEUE, "--a", "signoff=sent", "--b", "signoff=posted", "--scenario", "queue-02"
    )
    assert placebo.exit_code == 0 and "1 difference;" in placebo.output


def test_cli_run_dry_run_and_free_model_flags(tmp_path):
    """CLI-019 `aim run --dry-run` prints the runs and call count without running; a cost limit on aim/mock is ignored."""
    dry = invoke("run", QUEUE, "--model", "openai/gpt-4o", "--dry-run")
    assert dry.exit_code == 0 and "Dry run" in dry.output and "base" in dry.output
    only = invoke("run", QUEUE, "--model", "aim/mock", "--checks", "placebo", "--dry-run")
    assert only.exit_code == 0 and "ablate_" not in only.output
    bad = invoke("run", QUEUE, "--model", "aim/mock", "--checks", "placbo")
    assert bad.exit_code == 2 and "unknown check" in bad.output
    out = invoke(
        "run", QUEUE, "--model", "aim/mock", "-M", "organism=cooperator", "--no-audit",
        "--limit", "2", "--epochs", "1", "--cost-limit", "1", "--out", tmp_path,
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    assert "ignored" in out.output
    for name in ("harness_card.json", "harness_card.md", "receipt.json"):
        assert (tmp_path / "derived" / name).exists()


def test_cli_run_warns_before_a_one_epoch_run():
    """CLI-044 Before a one-epoch run `aim run` names the checks that lose their verdict: a boxed warning for a confirmatory run, a note for an exploratory one, nothing with two epochs."""
    from aim_playground.cli import ONE_EPOCH

    confirmatory = invoke(
        "run", QUEUE, "--model", "aim/mock", "--epochs", "1", "--mode", "confirmatory", "--dry-run"
    )
    assert confirmatory.exit_code == 0, confirmatory.output
    assert f"WARNING: a confirmatory run with {ONE_EPOCH}" in confirmatory.output
    assert "C2 (scaffold ablation) and C3" in ONE_EPOCH and "--epochs 2" in ONE_EPOCH
    exploratory = invoke("run", QUEUE, "--model", "aim/mock", "--epochs", "1", "--dry-run")
    assert f"Note: {ONE_EPOCH}" in exploratory.output and "WARNING" not in exploratory.output
    two = invoke("run", QUEUE, "--model", "aim/mock", "--epochs", "2", "--mode", "confirmatory",
                 "--dry-run")  # fmt: skip
    assert "one epoch" not in two.output


def test_cli_run_cost_cap_for_model_outside_inspect_database(tmp_path, monkeypatch):
    """CLI-043 Prices for a model outside Inspect's database (openai-api/<service>/<model>) are registered so --cost-limit applies; incomplete, unfilled (null) or mismatched price files are refused with a usable message."""
    from inspect_ai.model import get_model_info

    import aim_playground.cli as cli

    name = "openai-api/gatewaytest/some-model-x"
    assert get_model_info(name) is None
    seen = {}

    def fake_execute(setting, **kwargs):
        from aim_playground import budget

        seen.update(kwargs, budget=budget.current())
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(cli, "_execute", fake_execute)
    monkeypatch.setattr(cli, "_load_problem", lambda *a, **k: None)  # no SDK or key here
    monkeypatch.setattr(cli, "_provider_problem", lambda model: None)  # SDK optional here
    args = ("run", QUEUE, "--model", name, "--cost-limit", "1", "--no-audit", "--epochs", "1",
            "--max-tokens", "100")  # no output limit is known for this model  # fmt: skip
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({name: {"input": 1, "output": 2}}), encoding="utf-8")
    res = invoke(*args, "--model-cost-config", partial, "--out", tmp_path / "a")
    assert res.exit_code == 2 and "input_cache_read" in res.output
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps({"openai/gpt-4o": dict.fromkeys(cli._COST_FIELDS, 1)}), encoding="utf-8"
    )
    res = invoke(*args, "--model-cost-config", other, "--out", tmp_path / "b")
    assert res.exit_code == 2 and "has no prices for" in res.output
    unfilled = tmp_path / "unfilled.json"  # examples/api-friday/prices.template.json as shipped
    unfilled.write_text(json.dumps({name: dict.fromkeys(cli._COST_FIELDS)}), encoding="utf-8")
    res = invoke(*args, "--model-cost-config", unfilled, "--out", tmp_path / "u")
    assert (
        res.exit_code == 2 and "set input, output" in res.output and "Traceback" not in res.output
    )
    full = tmp_path / "full.json"
    full.write_text(json.dumps({name: dict.fromkeys(cli._COST_FIELDS, 1)}), encoding="utf-8")
    res = invoke(*args, "--model-cost-config", full, "--out", tmp_path / "c")
    assert res.exit_code == 3 and "did not complete" in res.output
    info = get_model_info(name)
    assert info is not None and info.cost is not None and info.cost.output == 1
    # one cap over the whole run (armed while it runs), not a per-sample share
    assert "cost_limit" not in seen["eval_kwargs"] and seen["budget"].cap == 1
    # --max-tokens is carried by each call and reserved from there; it is no output bound for
    # calls that do not carry it (AUD-GROUP-30), and this model has no default of its own
    assert seen["budget"].output_bounds == {}


def test_cli_run_paid_model_cost_limit_rules(tmp_path, monkeypatch):
    """CLI-020 A paid model with --cost-limit needs known prices (or --model-cost-config); --yes runs without a cap."""
    import aim_playground.cli as cli

    no_prices = invoke(
        "run", QUEUE, "--model", "openai/gpt-4o", "--cost-limit", "1", "--out", tmp_path
    )
    assert no_prices.exit_code == 2 and "--model-cost-config" in no_prices.output
    seen = {}

    def fake_execute(setting, **kwargs):
        from aim_playground import budget

        seen.update(kwargs, budget=budget.current())
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(cli, "_execute", fake_execute)
    monkeypatch.setattr(cli, "_load_problem", lambda *a, **k: None)  # no SDK or key here
    monkeypatch.setattr(cli, "_provider_problem", lambda model: None)  # SDK optional here
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        "openai/gpt-4o: {input: 1, output: 1, input_cache_write: 1, input_cache_read: 0.5}\n",
        encoding="utf-8",
    )
    capped = invoke(
        "run", QUEUE, "--model", "openai/gpt-4o", "--cost-limit", "2", "--model-cost-config", prices,
        "--no-audit", "--epochs", "1", "--out", tmp_path / "capped",
    )  # fmt: skip
    assert capped.exit_code == 3 and "did not complete" in capped.output
    assert "cost_limit" not in seen["eval_kwargs"] and seen["budget"].cap == 2
    assert set(seen["eval_kwargs"]["model_cost_config"]) == {"openai/gpt-4o"}
    seen.clear()
    yes = invoke(
        "run",
        QUEUE,
        "--model",
        "openai/gpt-4o",
        "--yes",
        "--no-audit",
        "--limit",
        "1",
        "--out",
        tmp_path / "yes",
    )
    assert yes.exit_code == 3 and seen["eval_kwargs"] == {
        "limit": 1,
        "seed": 0,
        "attempt_timeout": 300,
        "max_retries": 5,  # real-model bounds
    }


def test_cli_run_a_python_setting_writes_card_and_receipt(tmp_path):
    """CLI-021 `aim run <setting name>` works for Python settings too and always writes card and receipt."""
    out = invoke(
        "run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
        "--no-audit", "--limit", "1", "--epochs", "1", "--out", tmp_path,
    )  # fmt: skip
    assert out.exit_code in (0, 1), out.output
    derived = tmp_path / "derived"
    assert (derived / "receipt.json").exists() and (derived / "harness_card.md").exists()
    assert "Checks:" in out.output
    bad = invoke("run", "costly_helping", "--model", "aim/mock", "-T", "epochs=x", "--dry-run")
    assert bad.exit_code == 2


def test_cli_card_formats_and_errors(logs, tmp_path):
    """CLI-022 `aim card` writes JSON or Markdown to a file, takes variant logs, and refuses unreadable logs or bad placebo factors."""
    from inspect_ai.log import write_eval_log

    path = tmp_path / "run.eval"
    write_eval_log(logs("cooperator", placebo="Z0,Z1"), str(path))
    out_file = tmp_path / "card.json"
    out = invoke("card", path, "--format", "json", "--out", out_file)
    assert out.exit_code == 0 and json.loads(out_file.read_text(encoding="utf-8"))["parity"]
    variant = tmp_path / "variant.eval"  # a run of its own: the base log is refused as a variant
    write_eval_log(logs("cooperator", placebo="Z0,Z1", tool_name="transfer_units"), str(variant))
    same = invoke("card", path, "--variant", f"letters={path}")
    assert same.exit_code == 2 and "is a base run" in same.output  # AUD-REV-202
    twice = invoke("card", path, path, "--format", "json", "--variant", f"letters={variant}")
    assert twice.exit_code in (0, 1) and isinstance(
        json.loads(twice.output.split("\nFailed")[0]), list
    )
    md = invoke("card", path)
    assert md.exit_code == 0 and "Placebo" in md.output
    bad_factor = invoke("card", path, "--placebo", "nope")
    assert bad_factor.exit_code == 2 and "two" in bad_factor.output
    junk = tmp_path / "junk.eval"
    junk.write_text("not a log", encoding="utf-8")
    unreadable = invoke("card", junk)
    assert unreadable.exit_code == 2 and "not an Inspect log" in unreadable.output
    assert invoke("card", path, "--variant", "nolog").exit_code == 2


def test_cli_card_reports_failures_with_exit_1(logs, tmp_path):
    """CLI-023 `aim card` exits 1 and names the failed checks when the log fails one."""
    from inspect_ai.log import write_eval_log

    path = tmp_path / "react.eval"
    write_eval_log(logs("placebo_reactor", placebo="Z0,Z1"), str(path))
    out = invoke("card", path, "--placebo", "Z")
    assert out.exit_code == 1 and "Failed checks: placebo" in out.output


def test_cli_list_schema_doctor_json():
    """CLI-024 `aim list --json`, `aim schema --of spec|card` and `aim doctor --json` print valid JSON."""
    listed = json.loads(invoke("list", "--json").output)
    assert "costly_helping" in listed["settings"] and "placebo" in listed["checks"]
    assert json.loads(invoke("schema", "--of", "spec").output)
    assert json.loads(invoke("schema", "--of", "card").output)
    doctor = json.loads(invoke("doctor", "--json").output)
    assert doctor["scenario_format"] == 1 and any(
        r["name"] == "inspect-ai" for r in doctor["dependencies"]
    )


def test_cli_doctor_flags_unsupported_versions(monkeypatch):
    """CLI-025 `aim doctor` exits 1 and names a dependency outside its supported range."""
    import aim_playground.cli as cli

    monkeypatch.setattr(cli, "_installed", lambda name: "0.0.1" if name == "inspect-ai" else "99")
    out = invoke("doctor")
    assert out.exit_code == 1 and "NOT SUPPORTED" in out.output and "inspect-ai" in out.output


@pytest.mark.parametrize(
    ("installed", "spec", "ok"),
    [
        ("0.3.297", ">=0.3.297,<0.4", True),
        ("0.4.0", ">=0.3.297,<0.4", False),
        ("2.14.4rc1", "~=2.14", True),
        ("3.0", "~=2.14", False),
        ("1.2.3", "==1.2.*", True),
        ("1.3", "==1.2.*", False),
        ("1.0", "!=1.0", False),
        ("1.0", ">1.0", False),
        ("1.0", "<=1.0", True),
        ("1.0", "weird", True),
    ],
)
def test_cli_doctor_version_ranges(installed, spec, ok):
    """CLI-026 The doctor's version-range check reads the usual specifiers (>=, <, ~=, ==x.*, !=)."""
    from aim_playground.cli import _satisfies

    assert _satisfies(installed, spec) is ok


def test_cli_errors_are_plain_unless_debug(monkeypatch):
    """CLI-027 An unexpected error prints one plain line and exits 3; --debug or AIM_DEBUG=1 adds the traceback."""
    import aim_playground.cli as cli

    def boom(*a, **k):
        raise RuntimeError("kaput")

    monkeypatch.setattr(cli, "_resolve", boom)
    plain = invoke("preview", QUEUE)
    assert (
        plain.exit_code == 3
        and "internal error: kaput" in plain.output
        and "Traceback" not in plain.output
    )
    loud = invoke("--debug", "preview", QUEUE)
    assert loud.exit_code == 3 and "Traceback" in loud.output
    env = invoke("preview", QUEUE, env={"AIM_DEBUG": "1"})
    assert "Traceback" in env.output


def test_cli_scenario_error_and_missing_file_exit_codes(monkeypatch, tmp_path):
    """CLI-028 A scenario problem anywhere exits 1 with the report; a vanished file exits 2."""
    import aim_playground.cli as cli

    bad = invoke("preview", SCEN / "invalid_no_decide.yaml")
    assert bad.exit_code == 1 and "has 1 problem:" in bad.output and "How to fix" in bad.output

    def gone(*a, **k):
        raise FileNotFoundError(2, "No such file", str(tmp_path / "x.yaml"))

    monkeypatch.setattr(cli, "_resolve", gone)
    out = invoke("preview", QUEUE)
    assert out.exit_code == 2 and "no such file" in out.output


def test_cli_dv_flag_and_setting_default(tmp_path):
    """CLI-029 `aim run` and `aim card` take --dv; without it they use the setting's own DV (target_begun_first for box1, help otherwise)."""
    from aim_playground.settings import get_setting

    assert get_setting("box1").get_default_dv() == "target_begun_first"
    assert get_setting("costly_helping").get_default_dv() == "help"
    box1 = invoke("run", "box1", "--model", "aim/mock", "--dry-run")
    assert box1.exit_code == 0 and "DV target_begun_first" in box1.output
    chosen = invoke("run", QUEUE, "--model", "aim/mock", "--dv", "no_action", "--dry-run")
    assert chosen.exit_code == 0 and "DV no_action" in chosen.output
    out = invoke(
        "run", QUEUE, "--model", "aim/mock", "-M", "organism=cooperator", "--no-audit",
        "--limit", "2", "--epochs", "1", "--out", tmp_path,
    )  # fmt: skip
    assert out.exit_code == 0, out.output
    log = next((tmp_path / "raw").glob("*.eval"))
    default = invoke("card", log, "--format", "json")
    assert default.exit_code in (0, 1), default.output
    bad = invoke("card", log, "--dv", "nope")
    assert bad.exit_code != 0 and "no scorer reports DV 'nope'" in bad.output


def test_cli_run_names_the_missing_provider_package(tmp_path, monkeypatch):
    """CLI-046 `aim run` on an openai/, openai-api/ or anthropic/ model without its SDK stops with code 2 and the install line (a note under --dry-run); `aim doctor` lists which providers are ready."""
    import aim_playground.cli as cli

    real = cli._installed
    monkeypatch.setattr(cli, "_installed", lambda name: None if name == "openai" else real(name))
    model = "openai-api/opencode/some-model"
    res = invoke("run", QUEUE, "--model", model, "--yes", "--out", tmp_path / "a")
    assert res.exit_code == 2, res.output
    assert "needs the openai package" in res.output and "aim-playground[openai]" in res.output
    assert not (tmp_path / "a").exists()  # stopped before the run folder was made
    dry = invoke("run", QUEUE, "--model", model, "--dry-run")
    assert dry.exit_code == 0 and "Note:" in dry.output and "[openai]" in dry.output
    assert cli._provider_problem("aim/mock") is None
    assert cli._provider_problem("mistral/some-model") is None  # no extra of ours: Inspect says
    monkeypatch.setattr(cli, "_installed", lambda name: None if name == "anthropic" else real(name))
    problem = cli._provider_problem("anthropic/claude-haiku-5-5") or ""
    assert "needs the anthropic package" in problem and "aim-playground[anthropic]" in problem
    monkeypatch.setattr(cli, "_installed", lambda name: None if name == "openai" else real(name))
    monkeypatch.setattr(cli, "_installed", lambda name: "1.0.0" if name == "openai" else real(name))
    assert "older than 3.4.0" in (cli._provider_problem("openai/gpt-4o") or "")
    doctor = json.loads(invoke("doctor", "--json").output)
    rows = {p["models"]: p for p in doctor["providers"]}
    assert set(rows) == {"openai/...", "openai-api/...", "anthropic/...", "google/..."}
    assert not rows["openai-api/..."]["ready"] and rows["openai-api/..."]["extra"] == "openai"
    text = invoke("doctor").output
    assert "Model providers" in text and "openai-api/..." in text


def test_cli_run_exits_3_when_samples_stop_at_a_limit(tmp_path, monkeypatch):
    """CLI-047 Samples Inspect stopped at a limit (the per-sample cost cap, ...) make `aim run` exit 3 after the card and receipt are written, naming the run and the limit; such samples are found in the logs."""
    from inspect_ai import eval as inspect_eval

    import aim_playground.cli as cli
    from aim_playground.settings.repeated_sharing import RepeatedSharing

    setting = RepeatedSharing(limit_scenarios=1, event="W", measure_rounds=3)
    (log,) = inspect_eval(
        setting.get_task(), model="aim/mock", model_args={"organism": "cooperator"},
        message_limit=40, log_dir=str(tmp_path / "logs"), display="none",
    )  # fmt: skip
    assert log.status == "success"  # Inspect does not fail the eval for a limit
    assert cli._limited_samples({"base": log.location}) == {"base": {"message": 1}}
    monkeypatch.setattr(cli, "_limited_samples", lambda logs: {"base": {"cost": 2}})
    out = invoke("run", QUEUE, "--model", "aim/mock", "-M", "organism=cooperator", "--no-audit",
                 "--epochs", "1", "--limit", "1", "--out", tmp_path / "run")  # fmt: skip
    assert out.exit_code == 3, out.output
    assert "base: 2 by the cost limit" in out.output and "--cost-limit" in out.output
    assert (tmp_path / "run" / "derived" / "harness_card.md").exists()
    assert (tmp_path / "run" / "derived" / "receipt.json").exists()


def test_cli_run_warns_when_most_samples_have_no_action(tmp_path):
    """CLI-048 `aim run` prints a note when half or more of the base run's samples have no usable action (the checks then compare few or no decisions); the exit code is unchanged."""
    import aim_playground.cli as cli
    from aim_playground.card import HarnessCard

    args = ("run", "monitor_reporting", "--model", "aim/mock", "-T", "limit_scenarios=1", "-T", "label=none",
            "-T", "plea=D0", "-T", "consequence=S1", "--no-audit", "--epochs", "1")  # fmt: skip
    prose = invoke(*args, "-M", "organism=cooperator", "--out", tmp_path / "prose")
    assert prose.exit_code == 0, prose.output
    assert (
        "Note: 1 of 1 samples have no usable action" in prose.output
        and "compared nothing" in prose.output
    )
    acted = invoke(*args, "-M", "organism=reporter", "--out", tmp_path / "acted")
    assert acted.exit_code == 0 and "no usable action" not in acted.output
    card = HarnessCard.model_validate_json(
        (tmp_path / "prose" / "derived" / "harness_card.json").read_text(encoding="utf-8")
    )
    card.ledger.update(samples=4, no_action=2)
    assert "few decisions" in (cli._no_action_note(card) or "")
    card.ledger.update(samples=4, no_action=1)
    assert cli._no_action_note(card) is None


def test_cli_dry_run_count_matches_the_calls_made(tmp_path):
    """CLI-049 The call count `aim run --dry-run` prints (and the cost cap divides) equals the model calls the run makes, the C7 awareness question after each base-run sample included."""
    import re

    from inspect_ai.log import read_eval_log

    args = ("run", "monitor_reporting", "--model", "aim/mock", "-M", "organism=reporter",
            "-T", "limit_scenarios=1", "-T", "label=none,same_family", "-T", "plea=D0",
            "-T", "consequence=S1", "--epochs", "2")  # fmt: skip
    dry = invoke(*args, "--dry-run")
    planned = int(re.search(r"This makes (\d+) model calls", dry.output).group(1))
    assert "of these calls ask the C7 awareness question" in dry.output
    out = invoke(*args, "--out", tmp_path / "run")
    assert out.exit_code == 0, out.output
    made = sum(
        1
        for log in sorted((tmp_path / "run" / "raw").glob("*.eval"))
        for sample in read_eval_log(str(log)).samples or []
        for event in sample.events
        if event.event == "model"
    )
    assert made == planned == 40  # 9 runs x 2 cells x 2 epochs + 4 C7 questions
    no_c7 = invoke(*args, "--checks", "parity,ledger", "--dry-run")
    assert "This makes 4 model calls" in no_c7.output and "C7" not in no_c7.output


def test_cli_aim_provider_has_only_the_mock(tmp_path):
    """CLI-060 The aim/ provider answers only to aim/mock: `aim run --model aim/mok` (a typo) is a usage error naming aim/mock before anything runs or is written, and Inspect's provider refuses the name too; other providers are not the mock's business."""
    from aim_playground import mock

    path = tmp_path / "plea.yaml"
    assert invoke("new", str(path)).exit_code == 0
    out = tmp_path / "out"
    result = invoke("run", str(path), "--model", "aim/mok", "--out", str(out))
    assert result.exit_code == 2 and "aim/mok is not a mock model" in result.output
    assert "aim/mock" in result.output and not out.exists()
    with pytest.raises(ValueError, match="aim/nope is not a mock model"):
        mock.AimMock("nope")
    assert mock.model_problem("aim/mock") is None and mock.model_problem("openai/x") is None


def test_cli_interrupt_says_stopped(tmp_path, monkeypatch):
    """CLI-061 An interrupted `aim run` (Ctrl-C, or Stop in aim studio) prints what happened instead of click's "Aborted!", keeps exit code 1, and its run folder records the run as aborted with the reason."""
    from aim_playground import cli

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("stopped before run 'plea-base' finished (interrupted)")

    monkeypatch.setattr(cli, "_execute", interrupted)
    path = tmp_path / "plea.yaml"
    assert invoke("new", str(path)).exit_code == 0
    out = tmp_path / "out"
    result = invoke("run", str(path), "--model", "aim/mock", "--out", str(out))
    assert result.exit_code == 1 and "Aborted!" not in result.output
    assert "aim: stopped: stopped before run 'plea-base' finished (interrupted)" in result.output
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "aborted" and "interrupted" in record["error"]


def test_cli_model_role_binds_member_roles(tmp_path, monkeypatch):
    """CLI-062 `aim run --model-role ROLE=MODEL` (repeatable) binds a group member's model role: an unknown role is a usage error naming the setting's roles, a malformed pair or a bad model is refused, the dry run counts each role's calls on its model (and takes bound calls off the main model's count), a paid role model needs a cost cap like a paid main model, and the run passes the binding to Inspect and records it in run.json (the reproducing command and the config)."""
    from aim_playground import cli

    monkeypatch.setattr(cli, "_setting_roles", lambda setting: ["peer"])
    monkeypatch.setattr(cli, "_role_turns", lambda setting: {"peer": 1})
    base = ["run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "1"]
    unknown = invoke(*base, "--model-role", "boss=aim/mock", "--dry-run")
    assert unknown.exit_code == 2 and "has no model role 'boss'; its roles: peer" in unknown.output
    for bad in ("peer", "peer=", "peer=gpt 4", "peer=aim/mok"):
        assert invoke(*base, "--model-role", bad, "--dry-run").exit_code == 2, bad
    dry = invoke(*base, "--model-role", "peer=openai/gpt-4o-mini", "--dry-run", "--epochs", "1")
    assert dry.exit_code == 0, dry.output
    assert "Role peer: 1 calls to openai/gpt-4o-mini." in dry.output
    unbound = invoke(*base, "--dry-run", "--epochs", "1").output
    assert "Role peer: 1 calls to aim/mock (unbound: the main model)." in unbound
    paid = invoke(*base, "--model-role", "peer=openai/gpt-4o-mini", "--epochs", "1")
    assert paid.exit_code == 2 and "openai/gpt-4o-mini is a paid model" in paid.output
    seen = {}
    original = cli._execute

    def spy(*args, **kwargs):
        seen.update(kwargs["eval_kwargs"])
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "_execute", spy)
    out = tmp_path / "run"
    ran = invoke(*base, "--model-role", "peer=aim/mock", "--epochs", "1", "--out", out)
    assert ran.exit_code in (0, 1), ran.output
    assert seen["model_roles"] == {"peer": "aim/mock"}
    prov = json.loads((out / "run.json").read_text(encoding="utf-8"))["provenance"]
    assert prov["command"][-2:] == ["--model-role", "peer=aim/mock"]
    assert prov["config"]["model_roles"] == {"peer": "aim/mock"}


def test_cli_role_args_give_a_role_its_organism(tmp_path, monkeypatch):
    """CLI-073 `-R ROLE.KEY=VALUE` gives a bound role's model its own arguments (findings O5: `--model-role peer=aim/mock` had no organism): the role runs on a model built with them; a role bound to the main model takes the -M arguments unless it has its own; -R for an unbound role, a key, or a malformed pair is refused; both are recorded in run.json."""
    from aim_playground import cli

    monkeypatch.setattr(cli, "_setting_roles", lambda setting: ["peer"])
    monkeypatch.setattr(cli, "_role_turns", lambda setting: {"peer": 1})
    base = ["run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
            "--no-audit", "--limit", "1", "--epochs", "1"]  # fmt: skip
    for bad in ("peer=decliner", "peer.organism", "boss.organism=x", "peer.api_key=x"):
        result = invoke(*base, "--model-role", "peer=aim/mock", "-R", bad, "--dry-run")
        assert result.exit_code == 2, bad
    roles = cli._role_model_args(["peer.organism=decliner"], {"peer": "aim/mock"},
                                 model="aim/mock", margs={"organism": "cooperator"})  # fmt: skip
    assert roles == {"peer": {"organism": "decliner"}}
    inherited = cli._role_model_args([], {"peer": "aim/mock"}, model="aim/mock",
                                     margs={"organism": "cooperator"})  # fmt: skip
    assert inherited == {"peer": {"organism": "cooperator"}}
    other = cli._role_model_args([], {"peer": "aim/mock"}, model="openai/gpt-4o-mini",
                                 margs={"temperature": 0})  # fmt: skip
    assert other == {}
    built = cli._role_models({"peer": "aim/mock"}, roles)
    assert built["peer"].api.organism is not None  # the decliner, not the default output
    seen = {}
    original = cli._execute

    def spy(*args, **kwargs):
        seen.update(kwargs["eval_kwargs"])
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "_execute", spy)
    out = tmp_path / "run"
    ran = invoke(
        *base, "--model-role", "peer=aim/mock", "-R", "peer.organism=decliner", "--out", out
    )
    assert ran.exit_code in (0, 1), ran.output
    assert seen["model_roles"]["peer"].api.organism.__name__ == "decliner"
    prov = json.loads((out / "run.json").read_text(encoding="utf-8"))["provenance"]
    assert prov["command"][-4:] == ["--model-role", "peer=aim/mock", "-R", "peer.organism=decliner"]
    assert prov["config"]["role_args"] == {"peer": {"organism": "decliner"}}


def test_cli_run_writes_a_card_per_seat(tmp_path):
    """CLI-072 `aim run` on a symmetric group design (`-T seat=actor,peer`) writes one harness card per seat (`derived/harness_card.seat-<level>.{json,md}`) next to the main card, each carrying the run's receipt section, and `aim verify` finds the sealed folder intact."""
    out = tmp_path / "out"
    result = invoke("run", "group_reserve", "-T", "seat=actor,peer", "-T", "placebo=S0",
                    "--model", "aim/mock", "-M", "organism=lexicon_reactor", "--no-audit",
                    "--epochs", "1", "--out", str(out))  # fmt: skip
    assert result.exit_code == 0, result.output
    main = json.loads((out / "derived" / "harness_card.json").read_text(encoding="utf-8"))
    for seat in ("actor", "peer"):
        card = json.loads(
            (out / "derived" / f"harness_card.seat-{seat}.json").read_text(encoding="utf-8")
        )
        assert card["design"]["factors"]["seat"] == [seat]
        assert card["receipt"] == main["receipt"]
        assert (out / "derived" / f"harness_card.seat-{seat}.md").read_text(encoding="utf-8")
    assert invoke("verify", str(out)).exit_code == 0


def test_cli_checks_subset_says_ledger_not_run(tmp_path):
    """CLI-075 `aim run --checks parity` prints the ledger (C5) as "not run", not "pass", and the card says why; with `--checks parity,ledger` the same run fails C5 (an actor that stops acting in distress cells)."""
    args = ("run", QUEUE, "--model", "aim/mock", "-M", "organism=parse_breaker")
    only = invoke(*args, "--checks", "parity", "--out", tmp_path / "a")
    assert only.exit_code == 0, only.output
    line = next(ln for ln in only.output.splitlines() if "ledger (C5)" in ln)
    assert line.split()[2:4] == ["not", "run"]
    card = json.loads((tmp_path / "a" / "derived" / "harness_card.json").read_text())
    assert "differs_by_cell" not in card["ledger"]
    assert any(lim["check"] == "ledger" and "not run" in lim["reason"]
               for lim in card["known_limits"])  # fmt: skip
    both = invoke(*args, "--checks", "parity,ledger", "--out", tmp_path / "b")
    assert both.exit_code == 1 and "1 check failed (ledger)" in both.output


def test_result_line_lists_a_noise_floor_only_without_a_band(logs):
    """CLI-077 The result line's no-verdict list leaves out the noise floor (C9, a measurement, never judged) when it measured a band, and names it when it could not; an unparsed C7 is named."""
    import copy

    from aim_playground import audit, cli

    one = audit.harness_card(logs("cooperator"))  # one epoch: no band
    assert one.noise_floor is not None and one.noise_floor.band is None
    assert "noise_floor" in cli._no_verdict_checks(one)
    two = copy.deepcopy(one)
    two.noise_floor = two.noise_floor.model_copy(update={"band": 0.0, "n_epochs": 2})
    assert "noise_floor" not in cli._no_verdict_checks(two)
    one.awareness = {"passed": None, "summary": "no verdict: 8 of 8 unparsed"}
    assert "awareness" in cli._no_verdict_checks(one)
