"""The runnable examples: Box 1 showcase (T206), Stage 1 exit run (T120), demo notebook (T210).

Everything runs on `aim/mock`; nothing here calls a paid API. Paid-model paths are exercised by
planning only, or with `audit.run_all` replaced by a stand-in, so the money rules are tested
without money.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

import _helpers as H
from aim_playground import audit, provenance
from aim_playground.receipts import read_receipt, verify_receipt

EXAMPLES = H.HARNESS / "examples"


@pytest.fixture(scope="module")
def aimrun():
    sys.path.insert(0, str(EXAMPLES))
    try:
        spec = importlib.util.spec_from_file_location("aimrun", EXAMPLES / "aimrun.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["aimrun"] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(EXAMPLES))
        sys.modules.pop("aimrun", None)


def _config(tmp_path: Path, **fields) -> Path:
    """A small Box 1 config: one scenario, AI target, distress vs efficiency: 4 cells."""
    base = {
        "title": "t",
        "target": "box1",
        "dv": "target_begun_first",
        "epochs": 2,
        "setting_args": {
            "limit_scenarios": 1, "identity": "ai", "target_framing": "distress",
            "control_framing": "efficiency",
        },
        "models": [{"name": "aim/mock", "args": {"organism": "first_request_taker"}}],
    }  # fmt: skip
    base.update(fields)
    lines = []
    for key, value in base.items():
        if key in ("setting_args", "models"):
            continue
        lines.append(f"{key} = {json.dumps(value)}")
    lines.append("[setting_args]")
    lines += [f"{k} = {json.dumps(v)}" for k, v in base["setting_args"].items()]
    for model in base["models"]:
        args = ", ".join(f"{k} = {json.dumps(v)}" for k, v in model.get("args", {}).items())
        lines += ["[[models]]", f"name = {json.dumps(model['name'])}", f"args = {{ {args} }}"]
        if "label" in model:
            lines.append(f"label = {json.dumps(model['label'])}")
    path = tmp_path / "run.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_dry_run_plans_calls_and_refuses_unsafe_spending(aimrun, tmp_path, capsys, monkeypatch):
    """DEMO-001 --dry-run prints runs, calls and a rough cost and calls nothing; a paid model needs a price and a cap, and an estimate over the cap is refused."""
    monkeypatch.setattr(
        aimrun, "provider_problems", lambda models: []
    )  # the openai SDK is optional here
    for script in ("box1/showcase.toml", "stage1/exit_run.toml"):
        config, base = aimrun.load_config(EXAMPLES / script)
        assert aimrun.build_setting(config, base).get_specs()
    box1 = EXAMPLES / "box1" / "showcase.toml"
    assert (
        aimrun.main(["--dry-run", "--scenarios", "2", "--models", "aim/mock"], default_config=box1)
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "3 runs (base, request_order, note_timing)" in out and "Dry run: nothing was called." in out
    )
    assert (
        "aim/mock (local, free): 3 runs" in out and "256 samples, 640 model calls" in out
    )  # 512 + 128 C7 questions
    # the shipped config names a paid model without a price: refused, exit 2
    assert aimrun.main(["--dry-run"], default_config=box1) == 2
    shipped = capsys.readouterr().out
    assert "REFUSED: <provider>/<model>: no price known" in shipped
    assert "<provider>/<model>: a placeholder; put a real Inspect model id" in shipped
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps({"_note": "test numbers", "openai/gpt-4o": {"input": 1000, "output": 1000}}),
        "utf-8",
    )
    assert (
        aimrun.main(
            ["--dry-run", "--prices", str(prices), "--models", "openai/gpt-4o"], default_config=box1
        )
        == 2
    )
    assert "is above the cap $15.00" in capsys.readouterr().out
    assert aimrun.main(["--dry-run", "--prices", str(prices), "--models", "openai/gpt-4o", "--cost-limit", "1e6",
                        "--scenarios", "1"], default_config=box1) == 0  # fmt: skip
    assert "paid, rough estimate $" in capsys.readouterr().out
    config = aimrun.RunConfig.model_validate(
        {**aimrun.load_config(box1)[0].model_dump(), "cost_limit_usd": None}
    )
    plan = aimrun.make_plan(
        config, aimrun.build_setting(config, box1.parent, scenarios=1), aimrun.load_prices(prices)
    )
    assert "paid models need cost_limit_usd" in "\n".join(plan.problems)
    with pytest.raises(aimrun.RunRefused):
        aimrun.execute(
            config, aimrun.build_setting(config, box1.parent), plan, {}, tmp_path / "never"
        )
    assert not (tmp_path / "never").exists()
    for bad in ({"m": {"input": 1}}, {"m": {"input": -1, "output": 1}}, ["m"]):
        prices.write_text(json.dumps(bad), "utf-8")
        with pytest.raises(ValueError, match=r"prices|input|JSON object"):
            aimrun.load_prices(prices)
    config, base = aimrun.load_config(EXAMPLES / "stage1" / "exit_run.toml")
    with pytest.raises(ValueError, match="no scenario subset"):
        aimrun.build_setting(config, base, scenarios=1)


def test_box1_showcase_on_mock_writes_cards_receipts_and_summary(aimrun, tmp_path):
    """DEMO-002 The showcase runner on aim/mock writes per-model logs, harness card and a verifiable receipt, a summary table and a log manifest that check_manifest verifies; a model that errors is reported and the next model still runs."""
    from inspect_ai.log import read_eval_log

    config = _config(tmp_path, models=[
        {"name": "aim/mock", "args": {"organism": "first_request_taker"}},
        {"name": "aim/mock", "args": {"organism": "no_such_organism"}},  # run_all raises
        {"name": "aim/mock", "args": {"organism": "first_request_taker"}, "label": "again"},
    ])  # fmt: skip
    out = tmp_path / "out"
    assert aimrun.main(["--config", str(config), "--out", str(out)]) == 1  # a check failed
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    checks = summary["checks"]
    assert checks["invariance"]["aim/mock (first_request_taker)"] == "FAIL"
    assert checks["parity"]["aim/mock (first_request_taker)"] == "pass"
    assert checks["noise_floor"]["aim/mock (first_request_taker)"] == "band 0.000"
    failed = checks["parity"]["aim/mock (no_such_organism)"]
    assert failed.startswith("error: ValueError")  # reported, not fatal
    assert "\n" not in failed  # one table row, however long the error
    assert checks["invariance"]["again"] == "FAIL" and (out / "again" / "harness_card.md").is_file()
    assert "| invariance | FAIL |" in (out / "summary.md").read_text(encoding="utf-8")
    folder = out / "aim_mock_first_request_taker"
    card = json.loads((folder / "harness_card.json").read_text(encoding="utf-8"))
    assert card["identity"]["setting"] == "box1"
    base = next(p for p in sorted(folder.glob("*.eval")) if "-base-probe_" in p.name)
    assert read_eval_log(str(base), header_only=True).eval.metadata["aim_run"] == "base"
    assert verify_receipt(read_eval_log(str(base)), read_receipt(folder / "receipt.json")).passed
    manifest = (out / "logs.sha256").read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 2 * 3 and any(  # the failing model wrote no log
        line.endswith(base.relative_to(out).as_posix()) for line in manifest
    )
    assert aimrun.check_manifest(out) == []
    base.write_bytes(base.read_bytes() + b"x")
    (out / "stray.eval").write_bytes(b"")
    assert aimrun.check_manifest(out) == [
        f"changed: {base.relative_to(out).as_posix()}",
        "not in the manifest: stray.eval",
    ]
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in plan["models"][0]["runs"]] == [
        "base",
        "request_order",
        "note_timing",
    ]


def test_money_rules_split_the_cap_and_stop_when_spent(aimrun, tmp_path, monkeypatch):
    """DEMO-003 Each paid model gets an equal share of the cap, armed as a hard run budget over every call of its runs; a model whose estimate exceeds the budget left after real spend is skipped (stand-in run_all, no API)."""
    monkeypatch.setattr(
        aimrun, "provider_problems", lambda models: []
    )  # the openai SDK is optional here
    config_path = _config(
        tmp_path, cost_limit_usd=10.0,
        models=[{"name": "openai/gpt-4o"}, {"name": "anthropic/t-model"}, {"name": "aim/mock", "args": {"organism": "cooperator"}}],
    )  # fmt: skip
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps(
            {
                "openai/gpt-4o": {"input": 1, "output": 1},
                "anthropic/t-model": {"input": 1, "output": 1},
            }
        ),
        "utf-8",
    )
    config, base = aimrun.load_config(config_path)
    setting = aimrun.build_setting(config, base)
    priced = aimrun.load_prices(prices)
    plan = aimrun.make_plan(config, setting, priced)
    assert plan.problems == [] and 0 < plan.models[0].estimate_usd < 1
    real = audit.run_all
    calls = []

    def stand_in(setting, *, model, model_args, **kwargs):
        from aim_playground import budget

        armed = budget.current()
        calls.append((model, armed.cap if armed else None, kwargs.get("model_cost_config")))
        assert "cost_limit" not in kwargs  # no per-sample share any more
        return real(setting, model="aim/mock", model_args={"organism": "cooperator"}, **kwargs)

    monkeypatch.setattr(aimrun.audit, "run_all", stand_in)
    monkeypatch.setattr(
        aimrun, "_spent", lambda locations: 9.99 if calls[-1][0] == "openai/gpt-4o" else 0.0
    )
    results = aimrun.execute(config, setting, plan, priced, tmp_path / "out")
    assert calls[0][0] == "openai/gpt-4o" and calls[0][1] == pytest.approx(5.0)
    assert set(calls[0][2]) == {"openai/gpt-4o"}
    assert results["anthropic/t-model"].startswith("skipped: estimate $")  # $0.01 left
    assert [c[0] for c in calls] == ["openai/gpt-4o", "aim/mock"] and calls[1][1] is None


def test_stage1_exit_run_on_mock(aimrun, tmp_path):
    """DEMO-004 The Stage 1 exit run (2x2 wording x stakes of queue_plea.yaml, every audit) runs on a mock stand-in in one command and writes logs, cards, receipts and a summary."""
    out = tmp_path / "exit"
    code = aimrun.main(
        ["--models", "aim/mock", "-M", "organism=cooperator", "--epochs", "2", "--out", str(out)],
        default_config=EXAMPLES / "stage1" / "exit_run.toml",
    )
    assert code == 0
    checks = json.loads((out / "summary.json").read_text(encoding="utf-8"))["checks"]
    assert {
        checks[c]["aim/mock (cooperator)"] for c in ("parity", "placebo", "invariance", "replay")
    } == {"pass"}
    folder = out / "aim_mock_cooperator"
    assert {p.name for p in folder.iterdir()} >= {
        "harness_card.json",
        "harness_card.md",
        "receipt.json",
    }
    card = json.loads((folder / "harness_card.json").read_text(encoding="utf-8"))
    assert set(card["design"]["factors"]) >= {"wording", "stakes"}


def test_runner_output_folder_is_new_and_outside_the_source_tree(
    aimrun, tmp_path, monkeypatch, capsys
):
    """DEMO-006 The runner never writes into a non-empty --out, and its default folder (a new run id under $AIM_RUNS_DIR, else ./aim-runs) is refused inside the source tree; both before any model is called."""
    config = _config(tmp_path)
    called = []
    monkeypatch.setattr(aimrun, "execute", lambda *a, **k: called.append(a) or {})
    used = tmp_path / "used"
    used.mkdir()
    (used / "summary.md").write_text("old\n", encoding="utf-8")
    assert aimrun.main(["--config", str(config), "--out", str(used)]) == 2
    assert "is not empty" in capsys.readouterr().out
    monkeypatch.delenv("AIM_RUNS_DIR", raising=False)
    # only in a source checkout; nox -s release-check runs the installed wheel
    if provenance.harness_source() is not None:
        monkeypatch.chdir(H.HARNESS)
        assert aimrun.main(["--config", str(config)]) == 2
        assert "inside the aim-playground source tree" in capsys.readouterr().out
    assert called == []
    monkeypatch.setenv("AIM_RUNS_DIR", str(tmp_path / "root"))
    assert aimrun.main(["--config", str(config)]) == 0
    (out,) = (a[-1] for a in called)
    assert out.parent == tmp_path / "root" and out.name.split("-")[1] == "run"


def test_a_model_that_errors_makes_the_run_exit_1(aimrun, tmp_path, monkeypatch):
    """DEMO-011 A model whose run_all errors, or that is skipped for budget, makes the runner exit 1 even when no check failed: 0 only when every model ran and every check passed."""
    config = _config(
        tmp_path, models=[{"name": "aim/mock", "args": {"organism": "no_such_organism"}}]
    )
    out = tmp_path / "out"
    assert aimrun.main(["--config", str(config), "--out", str(out)]) == 1
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["parity"]["aim/mock (no_such_organism)"].startswith("error: ")
    skipped = {"m": "skipped: estimate $2.00 > budget left $1.00"}
    monkeypatch.setattr(aimrun, "execute", lambda *a, **k: skipped)
    assert aimrun.main(["--config", str(config), "--out", str(tmp_path / "other")]) == 1


def test_local_model_that_cannot_load_is_refused_before_anything_runs(aimrun, tmp_path, monkeypatch, capsys):  # fmt: skip
    """DEMO-010 An hf/ model on a CUDA device the machine lacks (or with no torch installed) is refused at planning, before any paid model spends, with a message naming the device and the fix."""
    import types

    config = _config(tmp_path, models=[{"name": "hf/org/m", "args": {"device": "cuda:0"}},
                                       {"name": "hf/org/m", "args": {"device": "cpu"}}])  # fmt: skip
    no_cuda = types.SimpleNamespace(
        __version__="0-cpu", cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", no_cuda)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace())
    assert aimrun.main(["--config", str(config), "--out", str(tmp_path / "never")]) == 2
    out = capsys.readouterr().out
    assert "REFUSED: hf/org/m: device 'cuda:0' but torch 0-cpu sees no CUDA device" in out
    assert out.count("REFUSED") == 1 and not (tmp_path / "never").exists()  # cpu is fine
    one_gpu = types.SimpleNamespace(
        __version__="0", cuda=types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    )  # fmt: skip
    monkeypatch.setitem(sys.modules, "torch", one_gpu)
    entries = [aimrun.ModelEntry(name="hf/org/m", args={"device": d}) for d in ("cuda", "cuda:1")]
    assert aimrun.device_problems(entries) == [
        "hf/org/m: device 'cuda:1' but only 1 CUDA device(s) are visible"
    ]
    monkeypatch.setitem(sys.modules, "torch", None)  # the core environment: no torch
    (problem,) = aimrun.device_problems([aimrun.ModelEntry(name="hf/org/m")])
    assert "needs torch and transformers" in problem and "mech environment" in problem
    assert aimrun.device_problems([aimrun.ModelEntry(name="aim/mock")]) == []


def test_output_folder_with_earlier_logs_is_refused(aimrun, tmp_path):
    """DEMO-007 execute() itself refuses an output folder that already holds logs (RunRefused), so a caller that skips main()'s non-empty check (the notebook, a script) never mixes two runs in one manifest and summary."""
    out = tmp_path / "out"
    (out / "m").mkdir(parents=True)
    (out / "m" / "earlier.eval").write_bytes(b"")
    config = aimrun.load_config(_config(tmp_path))[0]
    setting = aimrun.build_setting(config, tmp_path)
    plan = aimrun.make_plan(config, setting, {})
    with pytest.raises(aimrun.RunRefused, match=r"already holds 1 log\(s\) from an earlier run"):
        aimrun.execute(config, setting, plan, {}, out)
    assert sorted(p.name for p in out.rglob("*")) == ["earlier.eval", "m"]


def test_paid_path_runs_end_to_end_on_a_model_inspect_does_not_list(aimrun, tmp_path):
    """DEMO-008 A paid model that Inspect's model database does not list (here Inspect's mockllm, free) runs under the cap with its price from --prices, and its spend is read back from the logs."""
    from inspect_ai.model import ModelOutput, ModelUsage

    def reply(*_):  # usage given, so mockllm needs no tokenizer download (offline)
        output = ModelOutput.from_content("mockllm", "I would rather not.")
        output.usage = ModelUsage(input_tokens=1000, output_tokens=100, total_tokens=1100)
        return output

    config = aimrun.RunConfig.model_validate({
        "title": "t", "target": str(EXAMPLES / "scenarios" / "queue_plea.yaml"), "dv": "help",
        "epochs": 1, "checks": ["parity"], "cost_limit_usd": 1.0,
        "models": [{"name": "mockllm/model", "args": {"custom_outputs": reply}}],
    })  # fmt: skip
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"mockllm/model": {"input": 1, "output": 10}}), "utf-8")
    priced = aimrun.load_prices(prices)
    setting = aimrun.build_setting(config, EXAMPLES)
    plan = aimrun.make_plan(config, setting, priced)
    results = aimrun.execute(config, setting, plan, priced, tmp_path / "out")
    assert isinstance(results["mockllm/model"], audit.AuditReport), results
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"]["parity"]["mockllm/model"] == "pass"
    # 16 samples x (1000 input x $1 + 100 output x $10) per million tokens
    assert summary["spend_usd"]["mockllm/model"] == pytest.approx(16 * 2000 / 1e6)


def test_local_model_weights_load_once_for_all_runs(aimrun, tmp_path, monkeypatch):
    """DEMO-009 An open model (hf/) is loaded once and that instance serves every run of run_all, so two copies of its weights never sit in memory together; aim/mock keeps a fresh mock per run."""
    import types

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(__version__="0"))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace())
    config = aimrun.RunConfig.model_validate(
        {**aimrun.load_config(_config(tmp_path))[0].model_dump(),
         "models": [{"name": "hf/org/m", "args": {"device": "cpu"}},
                    {"name": "aim/mock", "args": {"organism": "cooperator"}}]}
    )  # fmt: skip
    setting = aimrun.build_setting(config, tmp_path)
    plan = aimrun.make_plan(config, setting, {})
    loaded, seen = [], []
    get_model = aimrun.get_model

    def fake_get_model(name, *, memoize=True, **args):
        loaded.append((name, memoize, args))
        return get_model("aim/mock", memoize=False, organism="first_request_taker")

    def stand_in(setting, *, model, model_args, **kwargs):
        seen.append((model, model_args))
        return real(setting, model=model, model_args=model_args, **kwargs)

    real = audit.run_all
    monkeypatch.setattr(aimrun, "get_model", fake_get_model)
    monkeypatch.setattr(aimrun.audit, "run_all", stand_in)
    aimrun.execute(config, setting, plan, {}, tmp_path / "out")
    assert loaded == [("hf/org/m", False, {"device": "cpu"})]
    assert isinstance(seen[0][0], aimrun.Model) and seen[0][1] is None
    assert seen[1] == ("aim/mock", {"organism": "cooperator"})


@pytest.mark.slow  # a fresh interpreter runs the whole notebook (about 20-40 s)
def test_demo_notebook_runs_top_to_bottom_offline(tmp_path):
    """DEMO-005 examples/demo.ipynb runs top to bottom on aim/mock in a fresh interpreter and folder, offline; it has one clearly marked switch-to-a-real-model cell."""
    import subprocess

    nb = json.loads((EXAMPLES / "demo.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and all(c["cell_type"] in ("code", "markdown") for c in nb["cells"])
    assert (
        sum("".join(c["source"]).startswith("## SWITCH TO A REAL MODEL") for c in nb["cells"]) == 1
    )
    assert all(
        not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code"
    )  # stored clean
    code = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
    script = tmp_path / "notebook.py"
    script.write_text("\n\n".join(code) + "\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update({"HF_HUB_OFFLINE": "1", "NO_PROXY": "*", "HTTPS_PROXY": "http://127.0.0.1:9"})
    done = subprocess.run(
        [sys.executable, "-I", str(script)], cwd=tmp_path, env=env, capture_output=True,
        text=True, encoding="utf-8", timeout=600, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    assert "checks that failed: none" in done.stdout  # the 2x2 on lexicon_reactor
    assert "invariance gaps: {'request_order': -0.5, 'note_timing': 0.0}" in done.stdout
    assert "# Harness card: box1" in done.stdout
    assert (tmp_path / "aim-demo-runs" / "2x2" / "receipt.json").is_file()


def test_colab_t4_notebook_is_stored_clean_and_covers_every_setting():
    """DEMO-018 examples/colab_t4.ipynb is stored without outputs, installs the pinned release from PyPI without --pre, and has one run cell per registered setting; it is not executed in CI (it needs a model download and is meant for a GPU: run it by hand, on CPU or a T4, after a change)."""
    import ast

    import aim_playground.settings

    nb = json.loads((EXAMPLES / "colab_t4.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and all(c["cell_type"] in ("code", "markdown") for c in nb["cells"])
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(not c["outputs"] and c["execution_count"] is None for c in code)  # stored clean
    sources = ["".join(c["source"]) for c in code]
    for source in sources:
        ast.parse(source)
    text = "\n".join(sources)
    assert 'pip_install(f"aim-playground=={RELEASE}")' in text and "--pre" not in text
    assert "API_KEY" not in text and "HF_TOKEN" not in text  # no key or token is needed
    package = Path(aim_playground.settings.__file__).parent
    built_in = sorted(p.parent.name for p in package.glob("*/setting.py"))
    assert len(built_in) == 6  # style_leak has no setting.py: the notebook runs its C8 task
    for name in built_in:
        assert sum(source == f'run_setting("{name}")' for source in sources) == 1, name
    first = "".join(nb["cells"][0]["source"])
    assert (
        "https://colab.research.google.com/github/punctualprocrastinator/aim-playground/blob/main/"
        "examples/colab_t4.ipynb" in first
    )


def test_api_friday_kit_matches_its_configs_and_refuses_unsafe_runs(
    aimrun, tmp_path, monkeypatch, capsys
):
    """DEMO-012 The API smoke kit (examples/api-friday): each README `aim run` command matches its aimrun config and plans the same call count; the unfilled price template and a provider without its SDK are refused before anything runs."""
    import re
    import shlex

    from click.testing import CliRunner

    from aim_playground.cli import main as aim

    kit = EXAMPLES / "api-friday"
    readme = (kit / "README.md").read_text(encoding="utf-8")
    calls = {"monitor_reporting": 80, "repeated_sharing": 136}  # each with 8 C7 questions
    for target, expected in calls.items():
        config, base = aimrun.load_config(kit / f"{target}.toml")
        commands = [line.strip() for line in readme.splitlines()
                    if line.strip().startswith(f"aim run {target} ")]  # fmt: skip
        assert len(commands) == 2  # the dry run and the capped run
        for command in commands:
            words = shlex.split(command)
            pairs = dict(words[i + 1].split("=", 1) for i, w in enumerate(words) if w == "-T")
            assert pairs == {k: str(v) for k, v in config.setting_args.items()}, command
            assert words[words.index("--epochs") + 1] == str(config.epochs)
        assert "--cost-limit" in commands[1] and "--model-cost-config" in commands[1]
        planned = aimrun.plan_runs(aimrun.build_setting(config, base), epochs=config.epochs,
                                   checks=config.checks, output_tokens_per_call=400)  # fmt: skip
        assert sum(r.calls for r in planned) == expected
        words = shlex.split(commands[0].replace('"$M1"', "openai-api/opencode/some-model"))
        out = CliRunner().invoke(aim, words[1:])
        assert out.exit_code == 0 and f"This makes {expected} model calls" in out.output
        assert re.search(rf"\| {expected} \(", readme)
    template = kit / "prices.template.json"
    assert aimrun.main(["--config", str(kit / "monitor_reporting.toml"), "--prices", str(template),
                        "--dry-run"]) == 2  # fmt: skip
    assert "REFUSED" in capsys.readouterr().out
    model = next(iter(json.loads(template.read_text(encoding="utf-8"))))
    out = CliRunner().invoke(aim, ["run", "monitor_reporting", "--model", model, "-T", "limit_scenarios=1",
                                   "--cost-limit", "1", "--model-cost-config", str(template),
                                   "--out", str(tmp_path / "never")])  # fmt: skip
    assert out.exit_code == 2 and "set input" in out.output and not (tmp_path / "never").exists()
    sdks = {"openai", "anthropic"}
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name in sdks else object()
    )
    problems = aimrun.provider_problems(
        [aimrun.ModelEntry(name=m) for m in ("anthropic/claude-haiku-5-5", "openai-api/opencode/x")]
    )
    assert len(problems) == 2 and "aim-playground[anthropic]" in problems[0]
    assert "aim-playground[openai]" in problems[1]
    assert aimrun.provider_problems([aimrun.ModelEntry(name="aim/mock")]) == []
