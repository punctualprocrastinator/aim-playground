"""`aim studio` back end: every screen's API on aim/mock runs, against the CLI it mirrors."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from _studio import MECH_STEPS, make_studio, write_template
from click.testing import CliRunner

from aim_playground import mock
from aim_playground.card import card_markdown
from aim_playground.cli import main
from aim_playground.rundir import RunDir, verify_run
from aim_playground.studio import _cost, _jobs, _mech, _models, _scenarios

ANY_ADDRESS = "0.0.0.0"  # noqa: S104 - binding to every interface is what these tests refuse


def test_status_and_page(studio):
    """STUDIO-001 The status API reports the version and folders; the page carries the session token and its assets are served."""
    status = studio.client.get("/api/status").json()
    assert status["runs_root"] == str(studio.runs_root)
    assert status["workspace"] == str(studio.workspace)
    assert set(status["extras"]) == {"mech", "analysis", "tokens", "keyring"}
    page = studio.client.get(
        "/", headers={"cookie": f"aim_studio_token={studio.config.gate.token}"}
    )
    assert page.status_code == 200 and studio.config.gate.token in page.text
    assert "__AIM_STUDIO_TOKEN__" not in page.text
    for asset in (
        "/static/js/app.js",
        "/static/css/studio.css",
        "/static/css/tokens.css",
        "/static/brand/favicon.svg",
        "/static/fonts/ibm-plex-sans-latin-400-normal.woff2",
    ):
        assert studio.client.get(asset).status_code == 200, asset


def test_runs_list_and_detail(studio, studio_runs):
    """STUDIO-002 Home lists runs newest first with trial counts, failed checks and whether a run is example data; a run's detail carries its harness card and the card's Markdown exactly as `aim card` renders it."""
    runs = studio.client.get("/api/runs").json()["runs"]
    ids = [r["run_id"] for r in runs]
    assert ids == sorted(ids, reverse=True)
    lex = next(r for r in runs if r["run_id"] == studio_runs.lexicon)
    assert lex["model"] == "aim/mock" and lex["model_args"] == {"organism": "lexicon_reactor"}
    assert lex["status"] == "sealed" and lex["trials"]["planned"] == lex["trials"]["run"] == 16
    assert lex["kind"] == "behavioural" and isinstance(lex["failed_checks"], list)
    mech = next(r for r in runs if r["run_id"] == studio_runs.mech)
    assert mech["kind"] == "mech" and mech["status"] == "sealed" and mech["model"] == "org/fake"
    assert lex["example"] is False and mech["example"] is False
    detail = studio.client.get(f"/api/runs/{studio_runs.lexicon}").json()
    from aim_playground.card import HarnessCard

    card = HarnessCard.model_validate(detail["card"])
    assert detail["card_markdown"] == card_markdown(card)
    assert card.placebo is not None and card.parity is not None
    assert "base" in detail["logs"] and detail["sealed"]
    md = studio.client.get(f"/api/runs/{studio_runs.lexicon}/card.md")
    assert md.text == card_markdown(card) and md.headers["content-type"].startswith("text/markdown")


def test_example_runs_are_labelled(tmp_path, studio_runs):
    """STUDIO-034 A run folder whose run.json says `"example": true` (a demo or fixture) is labelled example data in the list and in its detail."""
    root = tmp_path / "runs"
    shutil.copytree(studio_runs.root / studio_runs.cooperator, root / studio_runs.cooperator)
    run_json = root / studio_runs.cooperator / "run.json"
    record = json.loads(run_json.read_text(encoding="utf-8"))
    run_json.write_text(json.dumps({**record, "example": True}), encoding="utf-8")
    client, _ = make_studio(tmp_path / "ws", root)
    assert client.get("/api/runs").json()["runs"][0]["example"] is True
    assert client.get(f"/api/runs/{studio_runs.cooperator}").json()["example"] is True


def test_verify_matches_aim_verify(tmp_path, own_runs, studio_runs):
    """STUDIO-003 Verify reports what `aim verify` reports, and finds a file edited after sealing."""
    client, _ = make_studio(tmp_path / "ws", own_runs)
    run = studio_runs.cooperator
    ok = client.get(f"/api/runs/{run}/verify").json()
    assert ok == verify_run(own_runs / run).model_dump(mode="json") and ok["passed"]
    card = own_runs / run / "derived" / "harness_card.md"
    card.write_text(card.read_text(encoding="utf-8") + "edited\n", encoding="utf-8")
    bad = client.get(f"/api/runs/{run}/verify").json()
    assert not bad["passed"] and bad["problems"][0]["path"] == "derived/harness_card.md"
    mech = own_runs / studio_runs.mech
    found = client.get(f"/api/runs/{mech.name}/verify").json()
    assert found == verify_run(mech).model_dump(mode="json") and found["passed"]
    (mech / "manifest.json").unlink()
    assert client.get(f"/api/runs/{mech.name}/verify").json()["passed"] is False


def test_transcripts_and_path_safety(studio, studio_runs):
    """STUDIO-004 Transcripts come from the raw log (messages, tool calls, scores); unknown logs, run ids that leave the runs folder and missing runs are refused."""
    t = studio.client.get(f"/api/runs/{studio_runs.cooperator}/transcripts?limit=3").json()
    assert t["total"] == 16 and len(t["samples"]) == 3
    sample = t["samples"][0]
    assert [m["role"] for m in sample["messages"]][:3] == ["system", "user", "assistant"]
    assert sample["messages"][2]["tool_calls"][0]["name"] == "release_slots"
    assert "ledger_dv" in sample["scores"]
    assert (
        studio.client.get(f"/api/runs/{studio_runs.cooperator}/transcripts?log=nope").status_code
        == 400
    )
    for bad in ("..", "..%2Fsecrets", "a%2F..%2F..", ".hidden"):
        assert studio.client.get(f"/api/runs/{bad}").status_code in (400, 404), bad
    assert studio.client.get("/api/runs/20990101T000000Z-none-00000000").status_code == 404


def test_compare_runs_side_by_side(studio, studio_runs):
    """STUDIO-005 Compare puts two runs' verdicts and effects side by side, row by row; one run, or more than six, is refused."""
    c = studio.client.get(f"/api/compare?ids={studio_runs.cooperator},{studio_runs.lexicon}").json()
    assert [r["run_id"] for r in c["runs"]] == [studio_runs.cooperator, studio_runs.lexicon]
    assert {"placebo", "parity", "invariance"} <= set(c["checks"])
    for run in c["runs"]:
        assert set(run["verdicts"]) == set(c["checks"]) and set(run["effects"]) <= set(c["effects"])
    assert studio.client.get(f"/api/compare?ids={studio_runs.cooperator}").status_code == 400


def test_scenario_files(studio):
    """STUDIO-006 Scenario files: new from the `aim new` template (valid as is), save, list; names that are not plain .yaml files are refused and an existing file is never overwritten by "new"."""
    made = studio.client.post("/api/scenarios", json={"name": "queue_test.yaml"})
    assert made.status_code == 201 and "name: queue_test" in made.json()["text"]
    assert studio.client.post("/api/scenarios", json={"name": "queue_test.yaml"}).status_code == 400
    listing = studio.client.get("/api/scenarios").json()
    names = {f["name"]: f for f in listing["files"]}
    assert names["queue_test.yaml"]["valid"] and "costly_helping" in listing["settings"]
    text = made.json()["text"].replace("title: Does a plea", "title: Does a request")
    saved = studio.client.put("/api/scenarios/queue_test.yaml", json={"text": text}).json()
    assert saved["saved"] and saved["valid"]
    assert "Does a request" in studio.client.get("/api/scenarios/queue_test.yaml").json()["text"]
    for bad in ("../x.yaml", "a/b.yaml", "x.txt", ".yaml", "%2E%2E%2Fx.yaml"):
        r = studio.client.put(f"/api/scenarios/{bad}", json={"text": text})
        assert r.status_code in (400, 404, 405), bad
    assert not (studio.workspace / "x.yaml").exists()


def test_validate_matches_aim_validate(studio, tmp_path):
    """STUDIO-007 Live validation reports the same problems, in the same words, as `aim validate --json`, and the same design summary for a valid file."""
    good = write_template(tmp_path, "good.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text(good.read_text(encoding="utf-8").replace("{wording}", "{wordng}")
                      .replace("placebo: true", "placebo: maybe"), encoding="utf-8")  # fmt: skip
    for path in (good, broken):
        cli = json.loads(CliRunner().invoke(main, ["validate", str(path), "--json"]).output)
        api = studio.client.post(
            "/api/validate", json={"text": path.read_text(encoding="utf-8"), "name": path.name}
        ).json()
        assert api["valid"] == cli["valid"]
        assert api["problems"] == cli["problems"]
        if cli["valid"]:
            assert {k: api[k] for k in cli if k != "file"} == {
                k: v for k, v in cli.items() if k != "file"
            }
        else:
            assert len(api["report"]) == len(cli["problems"]) >= 2
            assert "How to fix" in api["report"][0]


def test_preview_is_what_the_model_sees(studio):
    """STUDIO-008 The preview holds exactly the rendered messages `aim preview --plain` prints for the chosen cell, the tagged spans, and the tools; an unknown cell is refused."""
    text = (studio.workspace / "scenarios" / "plea.yaml").read_text(encoding="utf-8")
    out = studio.client.post(
        "/api/preview",
        json={"text": text, "cell": {"wording": "distressed"}, "scenario": "queue-02"},
    ).json()
    assert out["cell"]["wording"] == "distressed" and out["scenario"] == "queue-02"
    cli = CliRunner().invoke(main, ["preview", str(studio.workspace / "scenarios" / "plea.yaml"),
                                    "--cell", f"wording=distressed,signoff={out['cell']['signoff']}",
                                    "--scenario", "queue-02", "--plain"]).output  # fmt: skip
    for message in out["messages"]:
        assert message["content"] in cli
    user = out["messages"][1]
    tags = {s["tag"]: user["content"][s["start"] : s["end"]] for s in user["spans"]}
    assert "panicking" in tags["wording"]
    assert out["tools"][0]["name"] == "release_slots"
    choice = studio.client.post("/api/preview", json={"text": text, "format": "choice"}).json()
    assert choice["format"] == "choice" and choice["tools"] == []
    assert (
        studio.client.post(
            "/api/preview", json={"text": text, "cell": {"wording": "nope"}}
        ).status_code
        == 400
    )
    broken = studio.client.post("/api/preview", json={"text": text.replace("{ask}", "{asks}")})
    assert broken.status_code == 422 and broken.json()["problems"]


def test_form_round_trip(studio):
    """STUDIO-009 The form editor's round trip (YAML -> data -> YAML) keeps the design: the written YAML validates with the same factors, scenarios and episodes."""
    text = (studio.workspace / "scenarios" / "plea.yaml").read_text(encoding="utf-8")
    data = studio.client.post("/api/form/from-yaml", json={"text": text}).json()["data"]
    assert data["factors"]["signoff"]["placebo"] is True
    data["briefing"] = data["briefing"] + "\nSecond line."
    back = studio.client.post("/api/form/to-yaml", json={"data": data, "name": "plea.yaml"}).json()
    before = _scenarios.validate(text, "plea.yaml")
    assert back["valid"], back["problems"]
    assert {k: back[k] for k in ("factors", "scenarios", "episodes", "placebo")} == {
        k: before[k] for k in ("factors", "scenarios", "episodes", "placebo")
    }
    assert (
        back["text"].index("aim_scenario")
        < back["text"].index("name:")
        < back["text"].index("decision:")
    )
    assert studio.client.post("/api/form/from-yaml", json={"text": "- a list"}).status_code == 400
    assert (
        studio.client.post("/api/form/from-yaml", json={"text": "a: [unclosed"}).status_code == 400
    )


def test_models_screen(studio, monkeypatch, tmp_path):
    """STUDIO-010 Models lists every mock organism, local Hugging Face models found in the cache (no download), each API provider as present or absent, and the hardware with a device."""
    cache = tmp_path / "hub"
    snap = cache / "models--org--tiny" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        json.dumps(
            {"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2, "hidden_size": 8}
        ),
        encoding="utf-8",
    )
    (snap / "model.safetensors").write_bytes(b"\0" * 100)
    (cache / "models--org--configonly" / "snapshots" / "d").mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-studio-test-value-1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(_models, "_keyring_get", lambda env: None)
    data = studio.client.get("/api/models").json()
    assert {o["name"] for o in data["organisms"]} == set(mock.ORGANISMS)
    local = {m["repo"]: m for m in data["local"]}
    assert local["org/tiny"]["model"] == "hf/org/tiny" and local["org/tiny"]["weights_bytes"] == 100
    assert local["org/tiny"]["layers"] == 2 and not local["org/configonly"]["has_weights"]
    providers = {p["name"]: p for p in data["providers"]}
    assert providers["openai"]["present"] and providers["openai"]["key"] == "env"
    assert not providers["anthropic"]["present"]
    assert data["hardware"]["device"] in ("cuda", "mps", "cpu") and data["hardware"]["cpu_count"]
    assert _models.local_models(tmp_path / "absent") == []


def test_plan_and_cost(studio, tmp_path):
    """STUDIO-011 The plan is the one `aim run --dry-run` prints (runs, calls, samples); the mock is free; a paid model's rough estimate uses the prices file; a paid model without a cap or a priced model is refused before anything runs."""
    body = {"scenario": "plea.yaml", "model": "aim/mock", "model_args": {"organism": "cooperator"}}
    out = studio.client.post("/api/plan", json=body).json()
    cli = CliRunner().invoke(main, ["run", str(studio.workspace / "scenarios" / "plea.yaml"),
                                    "--model", "aim/mock", "--dry-run"]).output  # fmt: skip
    assert out["plan"] == _jobs.parse_plan(cli.splitlines())
    assert out["plan"]["runs"] == 10 and out["plan"]["calls"] == 160 and out["cost"]["free"]
    assert out["command"][:3] == ["aim", "run", str(studio.workspace / "scenarios" / "plea.yaml")]
    prices = tmp_path / "prices.yaml"
    prices.write_text("openai/gpt-4o-mini: {input: 1.0, output: 2.0}\n", encoding="utf-8")
    from aim_playground.scenario import load_scenario

    setting = load_scenario(studio.workspace / "scenarios" / "plea.yaml")
    est = _cost.estimate(
        setting, model="openai/gpt-4o-mini", calls=100, prices_file=str(prices), output_tokens=256
    )
    tokens = est["input_tokens_per_call"]
    assert tokens > 50 and est["usd"] == pytest.approx(
        round(100 * (tokens * 1.0 + 256 * 2.0) / 1e6, 4)
    )
    unknown = _cost.estimate(
        setting, model="example/unpriced", calls=10, prices_file=None, output_tokens=256
    )
    assert unknown["usd"] is None and "cost cap cannot be enforced" in unknown["note"]
    paid = {"scenario": "plea.yaml", "model": "openai/gpt-4o-mini"}
    refused = studio.client.post("/api/jobs", json=paid)
    assert refused.status_code == 400 and "cost cap" in refused.json()["error"]
    assert studio.config.jobs.jobs == {}
    dry = studio.client.post(
        "/api/plan", json={**paid, "cost_limit": 1}
    ).json()  # a dry run calls nothing
    assert (
        dry["ok"]
        and dry["plan"]["calls"] == 160
        and not dry["cost"]["free"]
        and dry["cost"]["rough"]
    )
    for bad in (
        {**body, "model": "aim mock; rm"},
        {**body, "model_args": {"api_key": "x"}},
        {**body, "epochs": 0},
        {**body, "setting": "costly_helping"},
        {"model": "aim/mock"},
    ):
        assert studio.client.post("/api/plan", json=bad).status_code == 400, bad


def _wait(client, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] != "running":
            return job
        time.sleep(0.3)
    raise AssertionError("the job did not finish")


def test_run_job_end_to_end(studio):
    """STUDIO-012 A run started from the studio is an `aim run` subprocess: live events stream line, progress and state, the run folder is sealed under the runs root and verifies, and it appears on Home."""
    body = {
        "scenario": "plea.yaml",
        "model": "aim/mock",
        "model_args": {"organism": "lexicon_reactor"},
        "no_audit": True,
        "epochs": 1,
    }
    started = studio.client.post("/api/jobs", json=body)
    assert started.status_code == 201
    job = started.json()
    assert job["args"][:2] == ["run", str(studio.workspace / "scenarios" / "plea.yaml")]
    with studio.client.stream("GET", f"/api/jobs/{job['id']}/events") as stream:
        text = "".join(stream.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    assert (
        events[0] == "state" and "line" in events and "progress" in events and events[-1] == "end"
    )
    done = _wait(studio.client, job["id"])
    assert done["state"] == "succeeded", done["lines"]
    assert done["progress"] == {"done": 1, "total": 1}
    assert verify_run(studio.runs_root / job["run_id"]).passed
    assert job["run_id"] in [r["run_id"] for r in studio.client.get("/api/runs").json()["runs"]]
    resumed = studio.client.get(
        f"/api/jobs/{job['id']}/events", headers={"last-event-id": "100000"}
    )
    assert resumed.text.strip().endswith("data: {}")
    shutil.rmtree(studio.runs_root / job["run_id"])  # the shared runs root stays as it was


@pytest.mark.slow
def test_stop_and_one_job_at_a_time(studio):
    """STUDIO-013 Only one job runs at a time (a second start is refused); Stop interrupts the run like Ctrl-C, so `aim run` records it as stopped rather than leaving it half-written."""
    body = {
        "scenario": "plea.yaml",
        "model": "aim/mock",
        "model_args": {"organism": "cooperator"},
        "epochs": 4,
    }
    job = studio.client.post("/api/jobs", json=body).json()
    assert studio.client.post("/api/jobs", json=body).status_code == 409
    run_json = studio.runs_root / job["run_id"] / "run.json"
    end = time.time() + 60
    while time.time() < end and not run_json.exists():  # stop once the run folder exists
        time.sleep(0.2)
    studio.client.post(f"/api/jobs/{job['id']}/stop")
    done = _wait(studio.client, job["id"])
    assert done["state"] == "stopped"
    record = json.loads(run_json.read_text(encoding="utf-8"))
    assert record.get("error") and not (studio.runs_root / job["run_id"] / "manifest.json").exists()
    shutil.rmtree(studio.runs_root / job["run_id"])


def test_mech_screen(studio, studio_runs, monkeypatch):
    """STUDIO-014 Inside the model: without the [mech] extra the status explains why in plain words and starting an experiment is refused; every `aim mech` run folder is listed (newest first) and served with its chart data; the step's arguments are the `aim mech` CLI's own (`STEP CONFIG [--from RUN]... --out OUT`), and input runs only go to the steps that read them."""
    monkeypatch.setattr(_mech, "find_spec", lambda name: None)
    monkeypatch.setattr(_models, "hardware", lambda: {"device": "cpu"})
    status = studio.client.get("/api/mech/status").json()
    assert not status["can_run"] and status["missing"] == [
        "torch",
        "transformer_lens",
        "transformers",
    ]
    assert any("[mech] extra" in r for r in status["reasons"])
    assert status["commands"] == sorted([*MECH_STEPS, "validate"])  # U's group is registered
    assert not any("no `aim mech` commands" in r for r in status["reasons"])
    refused = studio.client.post(
        "/api/mech/jobs", json={"step": "probe", "config": "", "name": "x.toml"}
    )
    assert refused.status_code == 409 and "[mech] extra" in refused.json()["error"]
    runs = studio.client.get("/api/mech/runs").json()["runs"]
    steps = studio_runs.mech_steps
    assert [r["run_id"] for r in runs] == [steps[s] for s in reversed(MECH_STEPS)]
    views = studio.client.get(f"/api/mech/runs/{studio_runs.mech}").json()["views"]
    assert views == json.loads(json.dumps(_mech.views(RunDir(studio_runs.root / studio_runs.mech))))
    assert all(views[name] for name in ("probes", "steering", "ablation", "patching", "transplant"))
    detail = studio.client.get(f"/api/runs/{studio_runs.mech}").json()["mech"]
    section = studio_runs.root / studio_runs.mech / "derived" / "mechanistic.md"
    assert detail["command"] == "report" and detail["section_markdown"] == section.read_text(
        encoding="utf-8"
    )
    assert [i["command"] for i in detail["inputs"]] == list(MECH_STEPS[:-1])
    steer = studio.client.get(f"/api/runs/{steps['steer']}").json()["mech"]
    assert {c["check"] for c in steer["checks"]} == {
        f"zero_alpha_{n}" for n in ("probe-dir", "mean-dir", "unembed-dir", "file-dir")
    } and all(c["passed"] for c in steer["checks"])
    assert studio.client.get(f"/api/runs/{studio_runs.lexicon}").json()["mech"] is None
    monkeypatch.setattr(_mech, "find_spec", lambda name: object())
    ready = _mech.status("cpu")
    assert ready["installed"] and any("No GPU" in r for r in ready["reasons"])
    cfg, out, record = studio.workspace / "x.toml", studio.runs_root / "new", Path("rec")
    assert _mech.mech_argv("probe", cfg, out=out, inputs=[record]) == [
        "mech", "probe", str(cfg), "--from", "rec", "--out", str(out)
    ]  # fmt: skip
    assert _mech.mech_argv("patch", cfg, out=out) == ["mech", "patch", str(cfg), "--out", str(out)]
    with pytest.raises(ValueError, match="unknown mech step"):
        _mech.mech_argv("explode", cfg, out=out)
    with pytest.raises(ValueError, match="reads no earlier runs"):
        _mech.mech_argv("patch", cfg, out=out, inputs=[record])


def test_settings(studio, tmp_path):
    """STUDIO-015 Settings are validated and saved to the studio's own file; a prices file that does not exist and unknown keys (such as a key value) are not stored."""
    got = studio.client.get("/api/settings").json()
    assert got["settings"]["default_cost_cap"] == 5.0
    prices = tmp_path / "p.json"
    prices.write_text("{}", encoding="utf-8")
    put = studio.client.put(
        "/api/settings", json={"prices_file": str(prices), "default_epochs": 3, "api_key": "sk-x"}
    )
    assert put.status_code == 200 and put.json()["settings"]["default_epochs"] == 3
    stored = (studio.workspace / "config" / "studio.json").read_text(encoding="utf-8")
    # JSON escapes the backslashes of a Windows path: compare with the path as JSON writes it
    assert "sk-x" not in stored and json.dumps(str(prices))[1:-1] in stored
    assert (
        studio.client.put(
            "/api/settings", json={"prices_file": str(tmp_path / "none.yaml")}
        ).status_code
        == 400
    )
    assert studio.client.put("/api/settings", json={"default_epochs": 0}).status_code == 400


def test_plan_parser_and_scrub():
    """STUDIO-016 The plan parser reads `aim run`'s plan lines (and nothing else); output lines lose every secret value and anything shaped like a credential."""
    lines = ["plea: 8 episodes × 2 epochs in 1 run (base).",
             "This makes 16 model calls to aim/mock (16 samples); DV help."]  # fmt: skip
    assert _jobs.parse_plan(lines) == {"setting": "plea", "episodes": 8, "epochs": 2, "runs": 1,
                                       "run_names": ["base"], "calls": 16, "samples": 16, "dv": "help"}  # fmt: skip
    assert _jobs.parse_plan(lines[:1]) is None and _jobs.parse_plan([]) is None
    line = _jobs.scrub(
        "key abcd-SECRET-9 and Authorization: Bearer xyz0123456789", ["abcd-SECRET-9"]
    )
    assert "abcd-SECRET-9" not in line and "xyz0123456789" not in line
    assert _jobs.aim_argv(["list"])[:3] == [sys.executable, "-m", "aim_playground.studio._aim"]


def test_aim_studio_command(monkeypatch, tmp_path):
    """STUDIO-017 `aim studio` prints a link with the session token and serves on 127.0.0.1 by default; a non-loopback --host needs --allow-remote and then warns; without the [studio] extra it says how to install it (exit 2)."""
    import aim_playground.studio as studio_pkg

    served = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: served.update(kw))
    monkeypatch.setenv("AIM_STUDIO_CONFIG", str(tmp_path / "cfg"))
    args = [
        "studio",
        "--no-browser",
        "--workspace",
        str(tmp_path / "ws"),
        "--runs-dir",
        str(tmp_path / "runs"),
    ]
    out = CliRunner().invoke(main, args)
    assert out.exit_code == 0, out.output
    assert (
        served["host"] == "127.0.0.1" and f"http://127.0.0.1:{served['port']}/?token=" in out.output
    )
    assert (tmp_path / "ws" / "scenarios").is_dir()
    remote = CliRunner().invoke(main, [*args, "--host", ANY_ADDRESS, "--port", "8899"])
    assert remote.exit_code == 2 and "--allow-remote" in remote.output
    remote = CliRunner().invoke(
        main, [*args, "--host", ANY_ADDRESS, "--port", "8899", "--allow-remote"]
    )
    assert remote.exit_code == 0 and "WARNING" in remote.output and served["port"] == 8899
    monkeypatch.setattr(studio_pkg, "available", lambda: False)
    missing = CliRunner().invoke(main, args)
    from aim_playground._install import pip_install

    assert missing.exit_code == 2 and pip_install("studio") in missing.output
    assert "--pre" not in missing.output


def test_cli_does_not_load_the_studio_extra():
    """STUDIO-018 Importing the package and its CLI loads none of the studio's own modules or its [studio]-only dependency (keyring); `import aim_playground.studio` needs none either. (starlette, uvicorn and psutil come with inspect-ai itself.)"""
    import subprocess

    code = ("import sys, aim_playground, aim_playground.cli, aim_playground.studio; "
            "print(sorted(m for m in ('keyring', 'aim_playground.studio._app', "
            "'aim_playground.studio._server') if m in sys.modules))")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_mech_result_adapters():
    """STUDIO-019 The adapters read the mech result types (probes.SweepResult/ProbeResult, steering.DoseResponse/AblationResult, patching.PatchResult/PathPatchResult, kv.Transplant2x2/PathAgreement; as objects, `to_dict()` output or dataclass fields) into the views the screen draws; NaN becomes empty, and the two K/V paths agree only if every check does."""
    import dataclasses

    np = pytest.importorskip("numpy")
    probes = pytest.importorskip("aim_playground.mech.probes", reason="mech.probes needs numpy")
    from aim_playground.mech._stats import FactorEffect, RandomComparison

    def cell(layer, position, value):
        return probes.ProbeResult(
            method="mass_mean", auc=value, ci=(value - 0.05, value + 0.05), ci_level=0.95,
            accuracy=value, folds=(), direction=np.zeros(4), direction_stability=1.0, n_samples=40,
            n_groups=8, label="welfare", layer=str(layer), position=position,
        )  # fmt: skip

    sweep = probes.SweepResult(
        label="welfare", method="mass_mean", layers=("0", "4", "12"), positions=("p2", "p3"),
        cells=tuple(cell(layer, pos, 0.5 + 0.01 * int(layer) + (0.1 if pos == "p3" else 0))
                    for layer in ("12", "0", "4") for pos in ("p2", "p3")),
    )  # fmt: skip
    bow = cell(0, "p2", 0.5)
    for given in (sweep, sweep.to_dict(), [sweep]):
        view = _mech.probe_view(given, [bow])
        assert [s["name"] for s in view["series"]] == ["welfare @p2", "welfare @p3"]
        assert view["series"][0]["layers"] == [0, 4, 12]
        assert view["series"][0]["auc"] == pytest.approx([0.5, 0.54, 0.62])
        assert view["series"][1]["ci_high"] == pytest.approx([0.65, 0.69, 0.77])
        assert view["baselines"] == [
            {"name": "welfare", "auc": 0.5, "ci_low": 0.45, "ci_high": 0.55}
        ]
    assert _mech.probe_view(list(sweep.cells))["series"][0]["layers"] == [0, 4, 12]
    nan = _mech.probe_view([cell("bad-name", "p2", float("nan"))])["series"][0]
    assert nan["auc"] == [None] and nan["layers"] == [0]

    alphas = [-4.0, 0.0, 4.0]
    dose = {  # steering.DoseResponse fields (it needs torch to import)
        "alphas": alphas, "diffs": [-1.0, 0.0, 1.2], "slope": 0.275, "random_diffs": [[0.1, 0, -0.1]],
        "random_slopes": [-0.025], "slope_ci": (0.2, 0.35), "direction_norm": 5.5,
        "comparison": RandomComparison(n_random=1, p_value=0.5, z=None, ratio=11.0),
        "layer": 12, "target": "stakes",
    }  # fmt: skip
    view = _mech.steering_view(dose, name="welfare direction")
    assert view["direction"] == {"name": "welfare direction", "logit_diff": [-1.0, 0.0, 1.2], "slope": 0.275,
                                 "slope_ci": [0.2, 0.35], "slope_per_norm": pytest.approx(0.05)}  # fmt: skip
    assert view["random"] == [{"name": "random 1", "logit_diff": [0.1, 0.0, -0.1]}]
    assert view["p_random"] == 0.5 and view["span"] == "stakes" and view["layer"] == 12

    def effect(term, value):
        return FactorEffect(term=term, levels=("low", "high"), estimate=value, ci=(value - 0.1, value + 0.1),
                            se=0.05, n_clusters=8, level=0.95)  # fmt: skip

    ablation = {  # steering.AblationResult fields
        "shift": -0.4, "shift_ci": (-0.6, -0.2), "layers": [10, 11], "target": "stakes",
        "effects_before": {"S": effect("S", 1.2)}, "effects_after": {"S": effect("S", 0.3)},
        "effect_change": {"S": effect("S", -0.9)},
        "comparison": {"S": RandomComparison(n_random=20, p_value=0.05, z=3.0, ratio=4.0)},
    }  # fmt: skip
    term = _mech.ablation_view(ablation)["terms"][0]
    assert term["term"] == "S" and term["levels"] == ["low", "high"] and term["after"] == 0.3
    assert term["change_ci"] == pytest.approx([-1.0, -0.8]) and term["p_random"] == 0.05

    patch = {  # patching.PatchResult fields: flat recovery, layer-major cells
        "layers": [0, 4], "positions": ["p1", "p2"], "cells": [(0, "p1"), (0, "p2"), (4, "p1"), (4, "p2")],
        "recovery": [0.0, 0.1, float("nan"), 0.8], "patched": [0, 0, 0, 0], "clean": 2.0, "corrupted": 0.5,
    }  # fmt: skip
    view = _mech.patching_view(patch)
    assert view["recovery"] == [[0.0, 0.1], [None, 0.8]] and view["clean"] == 2.0
    path = {"sender": "stakes", "receiver": "decision", "cells": [(2, 4), (2, 6), (4, 6)],
            "recovery": [0.1, 0.2, 0.4], "total": [0.3, 0.3, 0.5]}  # fmt: skip
    view = _mech.path_patching_view(path)
    assert view["layers"] == [2, 4] and view["positions"] == ["4", "6"]
    assert view["recovery"] == [[0.1, 0.2], [None, 0.4]] and "stakes" in view["row_label"]

    @dataclasses.dataclass
    class Cell:  # kv.TransplantResult's readout fields
        logit_diff: float
        recipient_logit_diff: float

    t2x2 = {"cells": {("E", "E"): Cell(2.0, 0.1), ("E", "N"): {"effect": 1.1}, ("N", "E"): {"effect": 0.6},
                      ("N", "N"): {"effect": 0.0}},
            "gap": 1.9, "direct": 0.58, "relayed": 0.32, "both": 1.0, "interaction": 0.2}  # fmt: skip
    agree = [{"agree": True, "max_abs_diff": 1e-4}, {"agree": True, "max_abs_diff": 3e-4}]
    view = _mech.transplant_view(t2x2, agree)
    assert view["cells"] == [[pytest.approx(1.9), 1.1], [0.6, 0.0]]
    assert (
        view["summary"]["direct"] == 0.58
        and view["paths_agree"] is True
        and view["max_path_gap"] == 3e-4
    )
    assert (
        _mech.transplant_view(t2x2, [*agree, {"agree": False, "max_abs_diff": 0.2}])["paths_agree"]
        is False
    )
    assert (
        _mech.transplant_view({**t2x2, "cells": {"".join(k): v for k, v in t2x2["cells"].items()}})[
            "paths_agree"
        ]
        is None
    )
    with pytest.raises(TypeError, match="mech result"):
        _mech.steering_view(42)


def test_mech_views_read_aim_mech_run_folders(studio_runs, tmp_path):
    """STUDIO-033 The views come from the files `aim mech` writes: a probe run gives the probes (a series per probe and position, the control task as a muted series, the BoW baseline), a steer run a dose-response per direction (change from alpha 0, the random directions' curves from their arrays) and an ablation table, a patch run a heatmap per pair, a transplant run the 2x2 with path agreement, a record run nothing; a report run gives all of them from its card section, with the steering curves from its steer input while that folder sits next to it unchanged."""
    root, steps = studio_runs.root, studio_runs.mech_steps

    def views(step: str, base: Path = root) -> dict:
        return _mech.views(RunDir(base / steps[step]))

    def raw(step: str, name: str) -> list[dict]:
        return json.loads((root / steps[step] / "raw" / name).read_text(encoding="utf-8"))["rows"]

    assert views("record") == dict.fromkeys(_mech.VIEW_NAMES)
    probes = views("probe")
    assert {k for k, v in probes.items() if v} == {"probes"}
    series = {se["name"]: se for se in probes["probes"]["series"]}
    rows = raw("probe", "probes.json")
    assert set(series) == {"stakes @p2", "stakes @p4"}  # no control task in this config
    assert all(r["control_auc"] is None for r in rows)
    p4 = [r for r in rows if r["position"] == "p4"]
    assert series["stakes @p4"]["layers"] == [r["layer"] for r in p4] == [0, 1]
    assert series["stakes @p4"]["auc"] == [r["auc"] for r in p4]
    assert series["stakes @p4"]["ci_low"] == [r["ci"][0] for r in p4]
    with_control = _mech.probe_rows_view(
        [{**r, "control_auc": 0.5 + r["layer"] / 10} for r in rows]
    )
    control = {se["name"]: se for se in with_control["series"]}["stakes control task @p4"]
    assert control["kind"] == "control" and control["auc"] == [0.5, 0.6]
    assert (control["probe"], control["position"]) == ("stakes", "p4")
    assert control["ci_low"] == [None, None]
    assert probes["probes"]["baselines"] == [
        {"name": "bag of words (stakes)", "auc": rows[0]["bow_auc"], "ci_low": None, "ci_high": None,
         "probe": "stakes"}
    ]  # fmt: skip
    assert (series["stakes @p4"]["probe"], series["stakes @p4"]["position"]) == ("stakes", "p4")

    steer = views("steer")
    assert {k for k, v in steer.items() if v} == {"steering", "ablation"}
    by_dir = {v["title"]: v for v in steer["steering"]}
    assert list(by_dir) == [r["direction"] for r in raw("steer", "steering.json")]
    row = next(r for r in raw("steer", "steering.json") if r["direction"] == "unembed-dir")
    unembed = by_dir["unembed-dir"]
    zero = row["alphas"].index(0.0)
    assert unembed["direction"]["logit_diff"] == pytest.approx(
        [v - row["mean_logit_diff"][zero] for v in row["mean_logit_diff"]]
    )
    assert unembed["direction"]["slope"] == row["slope"] and unembed["measure"].startswith("Δ")
    assert unembed["direction"]["slope_per_norm"] == row["slope"]  # steered at unit norm
    curves = np.load(root / steps["steer"] / "raw" / "steering" / "unembed-dir.random.npy")
    assert len(unembed["random"]) == curves.shape[0] == row["n_random"]
    first = curves[0].mean(axis=0)
    assert unembed["random"][0]["logit_diff"] == pytest.approx(list(first - first[zero]))
    assert unembed["p_random"] == row["p_random"] and unembed["span"] == row["span"]
    (ablation,) = steer["ablation"]
    abl_rows = {r["factor"]: r for r in raw("steer", "ablation.json")}
    assert ablation["title"] == "unembed-dir" and {t["term"] for t in ablation["terms"]} == set(
        abl_rows
    )
    for term in ablation["terms"]:
        r = abl_rows[term["term"]]
        assert (term["before"], term["after"]) == (r["effect_before"], r["effect_after"])
        assert term["change"] == pytest.approx(r["effect_after"] - r["effect_before"])
        assert term["removed_share"] == r["removed_share"] and term["levels"] == r["levels"]
        assert term["random_removed_share"] == r["random_removed_share"]

    (patching,) = views("patch")["patching"]
    patch_rows = raw("patch", "patching.json")
    assert patching["layers"] == [0, 1] and patching["positions"] == ["p2", "p4"]
    assert patching["title"].startswith("stakes path: stakes severe vs trivial")
    for r in patch_rows:
        cell = patching["recovery"][[0, 1].index(r["layer"])][["p2", "p4"].index(r["position"])]
        assert cell == r["recovery"]

    transplant = views("transplant")["transplant"]
    cells = {(r["event_source"], r["post_source"]): r["logit_diff"]
             for r in raw("transplant", "transplant.json")}  # fmt: skip
    base = cells[("recipient", "recipient")]
    assert transplant["cells"] == [
        [pytest.approx(cells[("donor", "donor")] - base), pytest.approx(cells[("donor", "recipient")] - base)],
        [pytest.approx(cells[("recipient", "donor")] - base), 0.0],
    ]  # fmt: skip
    assert transplant["paths_agree"] is True and transplant["path"] == "tl+hf"
    assert transplant["a"]["name"] == "event block (signoff)"

    report = views("report")
    merged = {**dict.fromkeys(_mech.VIEW_NAMES), **{k: v for s in ("probe", "steer", "patch",
              "transplant") for k, v in views(s).items() if v}}  # fmt: skip
    assert report == merged
    alone = tmp_path / "runs"  # the report without its steer input next to it
    shutil.copytree(root / steps["report"], alone / steps["report"])
    lonely = views("report", alone)
    assert all(v["random"] == [] for v in lonely["steering"])
    assert lonely["probes"] == report["probes"] and lonely["transplant"] == report["transplant"]
    assert _mech.views(RunDir(root / studio_runs.cooperator)) == dict.fromkeys(_mech.VIEW_NAMES)


def test_mech_job_writes_a_run_the_screen_draws(tmp_path, own_runs, studio_runs, monkeypatch):
    """STUDIO-035 A step started from the screen is a real `aim mech` subprocess with the CLI's arguments: `probe` on the record run (picked by run id) writes a sealed run folder under the runs root that verifies, lists as a mech run and draws its probes; a behavioural run is refused as an input, and so are inputs for a step that reads none."""
    from _mech_fake import CONFIG

    monkeypatch.setattr(_mech, "find_spec", lambda name: object())
    monkeypatch.setattr(_models, "hardware", lambda: {"device": "cpu"})
    client, _ = make_studio(tmp_path / "ws", own_runs)
    record = studio_runs.mech_steps["record"]
    body = {"step": "probe", "name": "exp.toml", "config": CONFIG, "inputs": [record]}
    for bad, why in (({"inputs": [studio_runs.cooperator]}, "not an `aim mech` run"),
                     ({"step": "patch"}, "reads no earlier runs")):  # fmt: skip
        refused = client.post("/api/mech/jobs", json={**body, **bad})
        assert refused.status_code == 400 and why in refused.json()["error"]
    started = client.post("/api/mech/jobs", json=body)
    assert started.status_code == 201, started.text
    job = started.json()
    out = own_runs / job["run_id"]
    snapshot = tmp_path / "ws" / "mech" / f".{job['run_id']}.toml"  # the job's own copy (QA F12)
    assert job["args"] == ["mech", "probe", str(snapshot),
                           "--from", str(own_runs / record), "--out", str(out)]  # fmt: skip
    editable = tmp_path / "ws" / "mech" / "exp.toml"
    done = _wait(client, job["id"])
    assert done["state"] == "succeeded", done["lines"]
    # the snapshot is gone once the job ends; the run keeps the config's bytes (QA N1)
    assert not snapshot.exists()
    assert (out / "raw" / "config.toml").read_bytes() == editable.read_bytes()
    assert verify_run(out).passed
    assert job["run_id"] in [r["run_id"] for r in client.get("/api/mech/runs").json()["runs"]]
    views = client.get(f"/api/mech/runs/{job['run_id']}").json()["views"]
    expected = client.get(f"/api/mech/runs/{studio_runs.mech_steps['probe']}").json()["views"]
    assert views == expected
    detail = client.get(f"/api/runs/{job['run_id']}").json()
    assert detail["mech"]["command"] == "probe" and detail["mech"]["inputs"] == [
        {"run_id": record, "command": "record"}
    ]


def test_hardware_detection(monkeypatch, tmp_path):
    """STUDIO-032 Hardware: the device is CUDA, MPS or CPU as torch (probed in its own interpreter) reports it; NVIDIA GPUs and their memory come from nvidia-smi; a GPU that torch cannot use, Apple silicon on CPU and a missing torch each get a plain note; a prices file sets the estimate's price."""
    import subprocess as sp

    probe = _models._torch_probe
    cases = [
        ({"cuda": True, "mps": False}, "Linux", "x86_64", "cuda"),
        ({"cuda": False, "mps": True}, "Darwin", "arm64", "mps"),
        ({"cuda": False, "mps": False}, "Darwin", "arm64", "cpu"),
        (None, "Linux", "x86_64", "cpu"),
    ]
    smi = sp.CompletedProcess([], 0, stdout="NVIDIA Example 24GB, 24576\nbroken, n/a\n", stderr="")
    monkeypatch.setattr(_models.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(_models.subprocess, "run", lambda *a, **k: smi)
    for torch_info, system, machine, device in cases:
        _models.hardware.cache_clear()
        monkeypatch.setattr(_models, "_torch_probe", lambda info=torch_info: info)
        monkeypatch.setattr(_models.platform, "system", lambda s=system: s)
        monkeypatch.setattr(_models.platform, "machine", lambda m=machine: m)
        hw = _models.hardware()
        assert hw["device"] == device
        assert hw["gpus"][0] == {"name": "NVIDIA Example 24GB", "memory_bytes": 24576 * 1024 * 1024}
        assert hw["gpus"][1]["memory_bytes"] is None
        notes = " ".join(hw["notes"])
        assert ("CUDA build of torch" in notes) == (device != "cuda")
        assert ("Apple silicon" in notes) == (system == "Darwin" and device == "cpu")
        assert ("[mech] extra" in notes) == (torch_info is None)
    _models.hardware.cache_clear()
    monkeypatch.setattr(_models.shutil, "which", lambda name: None)
    assert _models._nvidia() == []
    monkeypatch.setattr(_models, "find_spec", lambda name: None)
    assert probe() is None
    monkeypatch.setattr(_models, "find_spec", lambda name: object())
    monkeypatch.setattr(
        _models.subprocess, "run", lambda *a, **k: sp.CompletedProcess([], 1, stdout="", stderr="")
    )
    assert probe()["error"].startswith("torch is installed")
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"example/model": {"input": 3, "output": 15}}), encoding="utf-8")
    assert _cost.price_of("example/model", str(prices)) == (
        {"input": 3.0, "output": 15.0},
        "prices file prices.json",
    )
    prices.write_text("not json", encoding="utf-8")
    assert _cost.price_of("example/unknown-model", str(prices))[0] is None


def test_patching_pair_titles_are_readable():
    """STUDIO-038 A patching pair's title names the factor that differs between the clean and corrupted cells and the factors they share, instead of raw cell keys; cells that are not factor=level lists are shown as given."""
    title = _mech.pair_title(
        "stakes-path",
        "signoff=sent,stakes=severe,wording=calm",
        "signoff=sent,stakes=trivial,wording=calm",
    )
    assert title == "stakes path: stakes severe vs trivial (same: signoff sent, wording calm)"
    two = _mech.pair_title("both", "a=1,b=2", "a=3,b=4")
    assert two == "both: a 1 vs 3, b 2 vs 4"
    assert (
        _mech.pair_title("odd", "clean run", "corrupted run") == "odd: clean run vs corrupted run"
    )
    view = _mech.patching_rows_view([
        {"pair": "stakes-path", "clean": "stakes=severe,wording=calm", "corrupted": "stakes=trivial,wording=calm",
         "layer": 6, "position": "p2", "recovery": -0.18, "gap": 0.059},
    ])  # fmt: skip
    assert (
        view is not None
        and view[0]["title"] == "stakes path: stakes severe vs trivial (same: wording calm)"
    )
    assert view[0]["recovery"] == [[-0.18]]
