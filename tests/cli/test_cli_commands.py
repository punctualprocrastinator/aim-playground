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


def test_cli_run_paid_model_cost_limit_rules(tmp_path, monkeypatch):
    """CLI-020 A paid model with --cost-limit needs known prices (or --model-cost-config); --yes runs without a cap."""
    import aim_playground.cli as cli

    no_prices = invoke(
        "run", QUEUE, "--model", "openai/gpt-4o", "--cost-limit", "1", "--out", tmp_path
    )
    assert no_prices.exit_code == 2 and "--model-cost-config" in no_prices.output
    seen = {}

    def fake_execute(setting, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(cli, "_execute", fake_execute)
    prices = tmp_path / "prices.yaml"
    prices.write_text("openai/gpt-4o: {input: 1, output: 1}\n", encoding="utf-8")
    capped = invoke(
        "run", QUEUE, "--model", "openai/gpt-4o", "--cost-limit", "2", "--model-cost-config", prices,
        "--no-audit", "--epochs", "1", "--out", tmp_path / "capped",
    )  # fmt: skip
    assert capped.exit_code == 3 and "did not complete" in capped.output
    assert seen["eval_kwargs"]["cost_limit"] == pytest.approx(2 / 16)
    assert seen["eval_kwargs"]["model_cost_config"] == str(prices)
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
    assert yes.exit_code == 3 and seen["eval_kwargs"] == {"limit": 1, "seed": 0}


def test_cli_run_a_python_setting_writes_card_and_receipt(tmp_path):
    """CLI-021 `aim run <setting name>` works for Python settings too and always writes card and receipt."""
    out = invoke(
        "run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator", "-M", "seed=1",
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
    twice = invoke("card", path, path, "--format", "json", "--variant", f"letters={path}")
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
