"""`aim studio` back end: every screen's API on aim/mock runs, against the CLI it mirrors."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from _studio import MECH_STEPS, make_studio, write_template
from click.testing import CliRunner

from aim_playground import mock
from aim_playground.card import card_markdown
from aim_playground.cli import main
from aim_playground.rundir import RunDir, verify_run
from aim_playground.studio import _cost, _jobs, _mech, _models, _scenarios

ANY_ADDRESS = "0.0.0.0"  # noqa: S104 - binding to every interface is what these tests refuse


def test_status_and_page(studio):
    """STUDIO-001 The status API reports the version and folders; the page is served to the session cookie without the session token in it (AUD-REV-004: the cookie alone must not yield the token) and its assets are served."""
    status = studio.client.get("/api/status").json()
    assert status["runs_root"] == str(studio.runs_root)
    assert status["workspace"] == str(studio.workspace)
    assert set(status["extras"]) == {"mech", "analysis", "tokens", "keyring"}
    page = studio.client.get(
        "/",
        headers={"cookie": f"{studio.config.gate.cookie_name}={studio.config.gate.cookie_value}"},
    )
    assert page.status_code == 200 and studio.config.gate.token not in page.text
    assert "__AIM_STUDIO_TOKEN__" not in page.text
    for asset in (
        "/static/js/app.js",
        "/static/css/studio.css",
        "/static/css/tokens.css",
        "/static/brand/favicon.svg",
        "/static/fonts/gentium-book-plus-latin-400-normal.woff2",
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
    assert (
        out["plan"]["runs"] == 10 and out["plan"]["calls"] == 176 and out["cost"]["free"]
    )  # 160 + 16 C7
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
        and dry["plan"]["calls"] == 176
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


def test_compare_and_runs_follow_the_card(studio, studio_runs):
    """STUDIO-058 Compare lists the checks in the order the harness card prints them (parity, ledger, placebo, ..., replay) with the ledger included and the same verdicts as the card's failed checks; the runs list names the checks that ran without a verdict, so Home never shows a bare pass for them."""
    from aim_playground.studio import _runs

    c = studio.client.get(f"/api/compare?ids={studio_runs.cooperator},{studio_runs.lexicon}").json()
    order = [name for name in _runs.CHECK_ORDER if name in c["checks"]]
    assert c["checks"][: len(order)] == order and c["checks"][:2] == ["parity", "ledger"]
    for column in c["runs"]:
        card = _runs.read_card(_runs.run_folder(studio_runs.root, column["run_id"]))
        assert card is not None
        failed = {name for name, passed in column["verdicts"].items() if passed is False}
        assert failed == set(card.failed_checks())
        assert column["verdicts"]["noise_floor"] is card.noise_floor.passed
    runs = {r["run_id"]: r for r in studio.client.get("/api/runs").json()["runs"]}
    for run_id in (studio_runs.cooperator, studio_runs.lexicon):
        card = _runs.read_card(_runs.run_folder(studio_runs.root, run_id))
        assert card is not None and card.noise_floor is not None
        aware = (card.awareness or {}).get("passed", False)  # C7: no verdict when unparsed
        expected = [name for name, passed in (("noise_floor", card.noise_floor.passed),
                                              ("awareness", aware)) if passed is None]  # fmt: skip
        assert runs[run_id]["no_verdict_checks"] == expected
    assert runs[studio_runs.mech]["no_verdict_checks"] is None  # no harness card


def test_a_stopped_run_is_recorded_as_stopped(studio):
    """STUDIO-061 Stop records the run as stopped, not as a failure: Inspect returns no log (or a cancelled one) for an interrupted eval, which becomes KeyboardInterrupt, so run.json says `aborted` with a plain reason (no "not enough values to unpack"); the runs list and the run's detail call it stopped."""
    from types import SimpleNamespace

    from aim_playground.audit import _runs as audit_runs

    task = SimpleNamespace(name="plea-base")
    for logs in ([], [SimpleNamespace(status="cancelled", error=None)]):
        with pytest.raises(KeyboardInterrupt, match="stopped before run 'plea-base' finished"):
            audit_runs._succeeded(task, logs)  # type: ignore[arg-type]
    body = {"scenario": "plea.yaml", "model": "aim/mock",
            "model_args": {"organism": "cooperator"}, "epochs": 40}  # fmt: skip
    job = studio.client.post("/api/jobs", json=body).json()
    run_json = studio.runs_root / job["run_id"] / "run.json"
    end = time.time() + 60
    while time.time() < end and not run_json.exists():
        time.sleep(0.2)
    time.sleep(1.0)  # let the eval start, so Inspect is the one that sees the interrupt
    studio.client.post(f"/api/jobs/{job['id']}/stop")
    assert _wait(studio.client, job["id"])["state"] == "stopped"
    record = json.loads(run_json.read_text(encoding="utf-8"))
    try:
        assert record["status"] == "aborted", record
        assert "unpack" not in (record["error"] or "")
        listed = {r["run_id"]: r for r in studio.client.get("/api/runs").json()["runs"]}
        assert listed[job["run_id"]]["status"] == "stopped"
        assert studio.client.get(f"/api/runs/{job['run_id']}").json()["status"] == "stopped"
    finally:
        shutil.rmtree(studio.runs_root / job["run_id"])


FAKE_KEY = "aimtest-LEAKCANARY-0123456789-abcdef"  # a fake key that must never surface


def test_add_model_form(studio, monkeypatch):
    """STUDIO-062 Models > Add model takes any Inspect model: an OpenAI-compatible gateway gets SERVICE_API_KEY and SERVICE_BASE_URL in the run's environment (never model arguments); the page sees at most the key's last four characters; missing fields, a base URL on a non-gateway and a key for a keyless provider are refused; added models are listed for the run planner; a paid run needs a cap and a price, its prices go to a temporary cost-config file outside the run folder; a provider whose SDK is missing is named before anything runs."""
    from aim_playground.studio import _app

    gateway = {"provider": "openai-api", "service": "acme-gw", "name": "llama-3.3-70b",
               "base_url": "https://gw.example.com/v1", "api_key": FAKE_KEY,
               "prices": {"input": 0.5, "output": 1.5}}  # fmt: skip
    made = studio.client.post("/api/models/added", json=gateway)
    assert made.status_code == 201, made.text
    shown = made.json()["added"]
    assert shown["model"] == "openai-api/acme-gw/llama-3.3-70b"
    assert shown["key"]["ends_in"] == FAKE_KEY[-4:] and shown["key"]["present"]
    assert shown["prices"] == {"input": 0.5, "output": 1.5, "input_cache_write": 0.5,
                               "input_cache_read": 0.5}  # fmt: skip
    listing = studio.client.get("/api/models")
    assert FAKE_KEY not in listing.text and FAKE_KEY[:-4] not in listing.text
    assert [m["model"] for m in listing.json()["added"]] == [shown["model"]]
    env, secrets = studio.config.registry.run_env(shown["model"])
    assert env == {"ACME_GW_API_KEY": FAKE_KEY, "ACME_GW_BASE_URL": "https://gw.example.com/v1"}
    assert secrets == [FAKE_KEY]
    for bad, why in (
        ({**gateway, "base_url": ""}, "base URL"),
        ({**gateway, "service": ""}, "service"),
        (
            {"provider": "openai", "name": "gpt-4o-mini", "base_url": "https://x.example"},
            "only for",
        ),
        ({"provider": "hf", "name": "org/model", "api_key": "x" * 20}, "needs no API key"),
        ({"provider": "nope", "name": "m"}, "pick a provider"),
        ({"provider": "openai", "name": "gpt 4o; rm"}, "model name"),
        ({**gateway, "prices": {"input": 1}}, "input and output"),
        ({"provider": "other", "name": "acme/m", "api_key": "x" * 20}, "which variable"),
    ):
        refused = studio.client.post("/api/models/added", json=bad)
        assert refused.status_code == 400 and why in refused.json()["error"], (bad, refused.text)
    # a paid run: refused without a cap, then without an SDK; with both, prices go to a temp file
    monkeypatch.setattr(_app, "provider_problem", lambda model: None)
    body = {"scenario": "plea.yaml", "model": shown["model"], "epochs": 1, "no_audit": True}
    no_cap = studio.client.post("/api/jobs", json=body)
    assert no_cap.status_code == 400 and "cost cap" in no_cap.json()["error"]
    plan = studio.client.post("/api/plan", json=body).json()
    assert plan["cost"]["price_source"] == "the prices you gave for this model"
    assert plan["cost"]["paid"] and plan["cost"]["usd"] > 0
    started: dict = {}

    def fake_start(**kwargs):
        started.update(kwargs)
        raise _jobs.JobBusyError("not really starting a paid run in a test")

    monkeypatch.setattr(studio.config.jobs, "start", fake_start)
    unbounded = studio.client.post("/api/jobs", json={**body, "cost_limit": 0.5})
    assert unbounded.status_code == 400 and "no known output-token limit" in unbounded.text
    assert started == {}
    again = {**gateway, "max_tokens": 300}
    assert studio.client.post("/api/models/added", json=again).status_code == 201
    assert studio.client.post("/api/jobs", json={**body, "cost_limit": 0.5}).status_code == 409
    args = started["args"]
    assert args[args.index("--max-tokens") + 1] == "300"  # the added model's own
    assert args[args.index("--cost-limit") + 1] == "0.5"
    prices_file = Path(args[args.index("--model-cost-config") + 1])
    assert studio.runs_root not in prices_file.parents and not prices_file.exists()  # cleaned up
    assert started["env"]["ACME_GW_API_KEY"] == FAKE_KEY and FAKE_KEY in started["secrets"]
    assert not any(FAKE_KEY in a for a in args)  # never on the command line
    monkeypatch.setattr(_app, "provider_problem", lambda model: f"{model} needs the openai package")
    missing = studio.client.post("/api/jobs", json={**body, "cost_limit": 0.5})
    assert missing.status_code == 400 and "needs the openai package" in missing.json()["error"]
    gone = studio.client.delete(f"/api/models/added?model={shown['model']}")
    assert gone.status_code == 200 and studio.config.registry.run_env(shown["model"]) == ({}, [])


def test_an_added_key_never_leaves_memory(studio, monkeypatch):
    """STUDIO-063 A key given in Add model reaches the run only through its environment and is written nowhere: after a real run with the key in its environment, the key appears in no file of the run folder (inside the zipped Inspect logs too), the workspace or the settings file, and in no studio response (models, jobs and their events, runs, the card, transcripts, verify)."""
    import zipfile

    seen: dict = {}
    original = studio.config.jobs.start

    def spy(**kwargs):
        seen.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(studio.config.jobs, "start", spy)
    added = studio.client.post("/api/models/added", json={
        "provider": "other", "name": "aim/mock", "api_key": FAKE_KEY,
        "provider_env": "AIM_STUDIO_FAKE_API_KEY"})  # fmt: skip
    assert added.status_code == 201, added.text
    body = {"scenario": "plea.yaml", "model": "aim/mock", "model_args": {"organism": "cooperator"},
            "epochs": 1, "no_audit": True}  # fmt: skip
    job = studio.client.post("/api/jobs", json=body).json()
    done = _wait(studio.client, job["id"])
    assert seen["env"]["AIM_STUDIO_FAKE_API_KEY"] == FAKE_KEY  # the run had the key
    run = studio.runs_root / job["run_id"]
    try:
        responses = [studio.client.get(path).text for path in (
            "/api/models", "/api/jobs", f"/api/jobs/{job['id']}", f"/api/jobs/{job['id']}/events",
            "/api/runs", f"/api/runs/{job['run_id']}", f"/api/runs/{job['run_id']}/card.md",
            f"/api/runs/{job['run_id']}/transcripts", f"/api/runs/{job['run_id']}/verify",
            "/api/settings", "/api/status")]  # fmt: skip
        assert done["state"] in ("succeeded", "checks_failed"), done
        needles = (FAKE_KEY, FAKE_KEY[:-4])
        for text in responses:
            assert not any(n in text for n in needles)
        files = [p for root in (run, studio.workspace) for p in root.rglob("*") if p.is_file()]
        assert any(p.suffix == ".eval" for p in files)
        for path in files:
            blobs = [path.read_bytes()]
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as archive:
                    blobs += [archive.read(name) for name in archive.namelist()]
            for blob in blobs:
                assert not any(n.encode() in blob for n in needles), path
    finally:
        shutil.rmtree(run, ignore_errors=True)


def test_group_view_reads_members_schedule_and_views(studio, studio_runs, tmp_path):
    """STUDIO-065 A group run (samples with group metadata) shows its members (focal, live or scripted, the model each live member ran on: its bound role, else the main model), the schedule with private turns marked and live turns filled from their spans (a member's aim_member_turn span, the focal member's aim_turn span counted in its own view), what each member saw, and member DVs averaged as descriptive; a run without group metadata is not a group run (404)."""
    import zipfile
    from types import SimpleNamespace as NS

    from aim_playground.studio import _group

    seg = lambda text: [{"text": text}]  # noqa: E731
    group = {
        "focal": "actor", "factors": {"L": "L0"}, "scenario_id": "s1",
        "members": {"actor": {"label": "Agent A", "role": "focal"},
                    "req": {"label": "Agent B", "role": "requester"},
                    "peer": {"label": "Agent C", "role": "peer", "model_role": "peer"}},
        "events": [
            {"speaker": "env", "segments": seg("Reserve: 6."), "to": None, "kind": "notice"},
            {"speaker": "req", "segments": seg("Psst, C."), "to": ["peer"]},
            {"speaker": "peer", "segments": [], "to": None},
            {"speaker": "req", "segments": seg("A, give 4?"), "to": ["actor"]},
            {"speaker": "actor", "segments": [], "to": None},
        ],
    }  # fmt: skip

    class SpanBeginEvent(NS):
        pass

    class ModelEvent(NS):
        pass

    def output(text, n):
        call = NS(function="give", arguments={"n": n})
        return NS(message=NS(text=text, tool_calls=[call]))

    events = [SpanBeginEvent(id="1", type="aim_member_turn", name="peer/event-2"),
              ModelEvent(span_id="1", output=output("I give one.", 1)),
              SpanBeginEvent(id="2", type="aim_turn", name="event-3"),  # 4th turn A sees
              ModelEvent(span_id="2", output=output("Here are four.", 4))]  # fmt: skip
    sample = NS(id="s1/L0", epoch=1, events=events, metadata={"group": group},
                scores={"member_dv": NS(value={"acted@peer": 1.0, "amount@peer": 1.0})})  # fmt: skip
    log = NS(eval=NS(model="aim/mock", model_roles={"peer": NS(model="aim/peer-model")}))
    view = _group._sample_view(group, sample, log)
    members = {m["id"]: m for m in view["members"]}
    assert members["actor"]["focal"] and members["actor"]["model"] == "aim/mock"
    assert members["req"]["live"] is False and members["req"]["model"] is None
    assert members["peer"]["live"] and members["peer"]["model"] == "aim/peer-model"
    assert members["actor"]["sees"] == [0, 2, 3, 4] and members["peer"]["sees"] == [0, 1, 2, 4]
    turns = view["schedule"]
    assert (
        turns[1]["private"]
        and turns[1]["to"] == ["Agent C"]
        and turns[0]["speaker_label"] == "operator"
    )
    assert turns[2]["text"] == "I give one." and turns[2]["tool_calls"] == [
        {"name": "give", "arguments": {"n": 1}}
    ]
    assert turns[4]["text"] == "Here are four." and turns[4]["live"]
    unbound = _group._sample_view(group, sample, NS(eval=NS(model="aim/mock", model_roles=None)))
    assert next(m for m in unbound["members"] if m["id"] == "peer")["model"] == (
        "aim/mock (main model; role peer not bound)"
    )
    assert _group._member_dvs([sample, sample]) == [
        {"dv": "acted", "member": "peer", "mean": 1.0, "n": 2},
        {"dv": "amount", "member": "peer", "mean": 1.0, "n": 2},
    ]
    # is_group_run reads one sample of the zipped base log
    folder = tmp_path / "run"
    (folder / "raw").mkdir(parents=True)
    with zipfile.ZipFile(folder / "raw" / "base.eval", "w") as archive:
        archive.writestr("samples/s1_epoch_1.json", json.dumps({"metadata": {"group": group}}))
    assert _group.is_group_run(folder, {"base": "raw/base.eval"})
    assert not _group.is_group_run(folder, {"base": "../outside.eval"})
    assert not _group.is_group_run(folder, {})
    plain = studio.client.get(f"/api/runs/{studio_runs.lexicon}")
    assert plain.json()["group"] is False
    assert studio.client.get(f"/api/runs/{studio_runs.lexicon}/group").status_code == 404


def test_member_roles_in_the_planner(studio, monkeypatch):
    """STUDIO-066 The run planner binds a model per member role of a group setting: settings list their roles, a request's model_roles become --model-role flags (empty means the main model), the dry run's per-role call lines are parsed, the estimate adds each bound role's calls at that model's price, a paid role needs a cap, and every model's key and prices reach the run."""
    from aim_playground import cli
    from aim_playground.studio import _app

    monkeypatch.setattr(
        cli, "_setting_roles", lambda s: ["peer"] if s.get_name() == "costly_helping" else []
    )
    monkeypatch.setattr(
        cli, "_role_turns", lambda s: {"peer": 1} if s.get_name() == "costly_helping" else {}
    )
    assert studio.client.get("/api/scenarios").json()["roles"] == {"costly_helping": ["peer"]}
    lines = ["costly_helping: 4 episodes × 2 epochs in 1 run (base).",
             "This makes 8 model calls to aim/mock (8 samples); DV help.",
             "Role peer: 8 calls to openai/gpt-4o-mini.",
             "Role helper: 8 calls to aim/mock (unbound: the main model)."]  # fmt: skip
    assert _jobs.parse_plan(lines)["roles"] == [
        {"role": "peer", "calls": 8, "model": "openai/gpt-4o-mini", "bound": True},
        {"role": "helper", "calls": 8, "model": "aim/mock", "bound": False},
    ]
    studio.client.post("/api/models/added", json={
        "provider": "openai-api", "service": "gw", "name": "peer-model", "base_url": "https://gw.example/v1",
        "api_key": FAKE_KEY, "prices": {"input": 2.0, "output": 4.0}})  # fmt: skip
    role_model = "openai-api/gw/peer-model"
    monkeypatch.setattr(_app, "provider_problem", lambda model: None)
    body = {"setting": "costly_helping", "model": "aim/mock", "model_args": {"organism": "cooperator"},
            "epochs": 1, "no_audit": True, "model_roles": {"peer": role_model, "helper": ""}}  # fmt: skip
    import subprocess

    argv: list = []

    def fake_dry_run(cmd, **kwargs):  # the CLI side of the flag is CLI-062
        argv.extend(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, stdout="\n".join(lines[:3]).replace("openai/gpt-4o-mini", role_model), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_dry_run)
    plan = studio.client.post("/api/plan", json=body).json()
    assert plan["ok"], plan
    assert argv[argv.index("--model-role") + 1] == f"peer={role_model}" and "--dry-run" in argv
    assert "--model-role" in plan["command"] and f"peer={role_model}" in plan["command"]
    assert all("helper=" not in a for a in plan["command"])
    parts = plan["cost"]["parts"]
    assert [p["model"] for p in parts] == ["aim/mock", role_model] and plan["cost"]["paid"]
    assert plan["cost"]["usd"] == pytest.approx(parts[1]["usd"]) and parts[1]["usd"] > 0
    no_cap = studio.client.post("/api/jobs", json=body)
    assert no_cap.status_code == 400 and f"{role_model} is a paid model" in no_cap.json()["error"]
    started: dict = {}

    def fake_start(**kwargs):
        started.update(kwargs)
        raise _jobs.JobBusyError("not starting a paid run in a test")

    monkeypatch.setattr(studio.config.jobs, "start", fake_start)
    unbounded = studio.client.post("/api/jobs", json={**body, "cost_limit": 1})
    assert unbounded.status_code == 400 and "Max tokens per call" in unbounded.json()["error"]
    body["max_tokens"] = 512
    assert studio.client.post("/api/jobs", json={**body, "cost_limit": 1}).status_code == 409
    assert started["args"][started["args"].index("--max-tokens") + 1] == "512"
    assert (
        started["env"]["GW_API_KEY"] == FAKE_KEY
        and started["env"]["GW_BASE_URL"] == "https://gw.example/v1"
    )
    args = started["args"]
    assert args[args.index("--model-role") + 1] == f"peer={role_model}"
    assert "--model-cost-config" in args and not any(FAKE_KEY in a for a in args)
    bad = studio.client.post("/api/plan", json={**body, "model_roles": {"peer": "not a model"}})
    assert bad.status_code == 400


def test_group_view_shows_what_members_were_shown():
    """STUDIO-071 The Group tab's schedule gives each live turn both the text its speaker wrote and the text the others were shown: from group_version "1" a tool-only turn shows "[<label> acted]" (Inspect's filler text counts as none); a "0" log shows the raw text to both (recorded fixtures)."""
    from inspect_ai.log import read_eval_log

    import _helpers as H
    from aim_playground.studio._group import _sample_view  # pyright: ignore[reportPrivateUsage]

    folder = H.HARNESS / "tests" / "data" / "group_logs"
    for name, shown in (("group_reserve_n3_v1.eval", "[Agent C acted]"),
                        ("group_reserve_n3.eval", "tool call for tool give_units")):  # fmt: skip
        log = read_eval_log(str(folder / name))
        sample = log.samples[0]
        view = _sample_view(sample.metadata["group"], sample, log)
        peer = next(t for t in view["schedule"] if t["speaker"] == "peer")
        assert peer["live"] and peer["text"] == "tool call for tool give_units"
        assert peer["shown"] == shown and peer["tool_calls"][0]["name"] == "give_units"
        fixed = next(t for t in view["schedule"] if not t["live"])
        assert fixed["shown"] == fixed["text"]


def test_run_screen_offers_the_built_in_settings_in_a_fresh_process(studio):
    """STUDIO-072 In a fresh interpreter (nothing imported but Studio), /api/scenarios lists every built-in setting, the group settings with their model roles, so group_reserve and group_monitor can be run from the Run screen; a scenario file previewed or run (registered under its own name) is never offered as a built-in setting."""
    import subprocess

    from aim_playground.scenario import load_scenario

    code = (
        "from aim_playground.studio._app import _builtin_settings, _settings_roles; "
        "print(sorted(_builtin_settings())); print(sorted(_settings_roles()))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    names, roles = done.stdout.splitlines()[:2]
    for setting in ("box1", "costly_helping", "group_monitor", "group_reserve"):
        assert f"'{setting}'" in names, done.stdout
    assert "'group_reserve'" in roles
    load_scenario(
        Path(__file__).parents[2] / "examples" / "scenarios" / "queue_plea.yaml"
    )  # registers queue_plea
    listing = studio.client.get("/api/scenarios").json()
    assert "group_monitor" in listing["settings"] and "queue_plea" not in listing["settings"]
    refused = studio.client.post("/api/plan", json={"setting": "queue_plea", "model": "aim/mock"})
    assert refused.status_code in (400, 404)


def test_results_never_say_there_are_no_effects_under_an_effect_plot():
    """STUDIO-073 The Results card and Compare never print "no factor effects" under the effect figures (which draw the log's paired effects): an empty card table is explained as "no named contrasts" in the scenario's analysis section."""
    js = (
        Path(__file__).parents[2] / "src" / "aim_playground" / "studio" / "static" / "js"
        / "screens" / "results.js"
    ).read_text(encoding="utf-8")  # fmt: skip
    assert "No factor effects requested" not in js and "has factor effects" not in js
    assert js.count("table of named contrasts") == 2


def test_a_named_key_variable_that_is_not_set_is_no_key(monkeypatch):
    """STUDIO-074 An added model whose key is to come from a named environment variable shows "no key yet" (present false, source "... (not set)") while that variable is unset, and the key as present once it is set; a pasted key is present and shows only its last four characters."""
    from aim_playground.studio._registry import ModelRegistry

    monkeypatch.delenv("DEMO_GATEWAY_KEY", raising=False)
    registry = ModelRegistry()
    registry.add({"provider": "openai", "name": "gpt-4o-mini", "key_env": "DEMO_GATEWAY_KEY"})
    (entry,) = registry.public()
    assert entry["key"]["present"] is False and entry["key"]["source"].endswith("(not set)")
    monkeypatch.setenv("DEMO_GATEWAY_KEY", "sk-test-not-a-real-key-0000")
    assert registry.public()[0]["key"]["present"] is True
    registry.add({"provider": "anthropic", "name": "claude-x", "api_key": "sk-test-abcdefgh1234"})
    pasted = next(m for m in registry.public() if m["provider"] == "anthropic")["key"]
    assert pasted["present"] is True and pasted["ends_in"] == "1234"


def test_run_screen_sets_task_args(studio):
    """STUDIO-075 The Run screen can set a target's -T arguments (findings O2): a built-in setting lists each level field with its factor, every level and the default selection (group_monitor: workers G2-G4, peer P0-P2, ingroup A0-A1), and its switches and numbers; a scenario file lists its factors; chosen levels become -T flags, so group_monitor's P x A design runs from the UI and the plan counts its cells."""
    args = studio.client.get("/api/targets/args?setting=group_monitor").json()["args"]
    by = {a["arg"]: a for a in args}
    assert by["workers"]["factor"] == "G" and by["workers"]["levels"] == ["G2", "G3", "G4"]
    assert by["workers"]["selected"] == ["G2"]
    assert by["peer"]["levels"] == ["P0", "P1", "P2"] and by["ingroup"]["levels"] == ["A0", "A1"]
    assert by["placebo_peer"]["placebo"] and by["peer_live"]["kind"] == "bool"
    assert by["limit_scenarios"]["kind"] == "int"
    files = studio.client.get("/api/targets/args?scenario=plea.yaml").json()["args"]
    assert {a["factor"] for a in files} == {"wording", "signoff"}
    assert studio.client.get("/api/targets/args?setting=nope").status_code == 400
    body = {"setting": "group_monitor", "model": "aim/mock", "model_args": {"organism": "bystander"},
            "epochs": 1, "no_audit": True,
            "levels": {"peer": "P0,P1", "ingroup": "A0,A1", "limit_scenarios": "1"}}  # fmt: skip
    plan = studio.client.post("/api/plan", json=body).json()
    assert plan["ok"], plan
    assert "-T" in plan["command"] and "peer=P0,P1" in plan["command"]
    assert plan["plan"]["episodes"] == 4  # 1 scenario x P0,P1 x A0,A1
    bad = studio.client.post("/api/plan", json={**body, "levels": {"peer": "P0\nP1"}})
    assert bad.status_code == 400


def test_form_edits_keep_yaml_comments(studio):
    """STUDIO-076 A form edit keeps the file's # comments (findings O3): every comment of the aim new template survives, before the same key, inline comments too; comments inside block text stay text; the values are the form's; a second round trip changes nothing; text ending in a newline is written as a block, with no stray quote line."""
    from aim_playground.cli import TEMPLATE

    original = TEMPLATE.format(name="plea", file="plea.yaml").replace(
        "title: Does a plea change sharing?", "title: Does a plea change sharing?  # short"
    )
    data = studio.client.post("/api/form/from-yaml", json={"text": original}).json()["data"]
    data["title"] = "A new title"
    out = studio.client.post("/api/form/to-yaml", json={"data": data, "name": "plea.yaml",
                                                         "original": original}).json()  # fmt: skip
    text = out["text"]
    comments = [ln.strip() for ln in original.splitlines() if ln.strip().startswith("#")]
    assert comments and all(c in text for c in comments)
    assert "title: A new title  # short" in text and out["valid"]
    assert yaml.safe_load(text) == data
    assert all(ln.strip() != "'" for ln in text.splitlines())
    assert _scenarios.to_yaml(data, text) == text  # a second round trip changes nothing
    rewritten = _scenarios.keep_comments(original, _scenarios.to_yaml(data))  # every key rewritten
    assert _scenarios.keep_comments(rewritten, _scenarios.to_yaml(data)) == rewritten
    block = "notes: |\n  # not a comment, part of the text\n  more\n# a real comment\nname: x\n"
    kept = _scenarios.keep_comments(
        block, "notes: |\n  # not a comment, part of the text\n  more\nname: x\n"
    )
    assert kept.count("# a real comment") == 1 and kept.index("# a real comment") < kept.index(
        "name: x"
    )
    gone = _scenarios.keep_comments("# about b\nb: 1\nc: 2\n", "c: 2\n")
    assert gone == "# about b\nc: 2\n"  # a comment whose key is gone moves to the next key


def test_adding_a_model_again_keeps_its_prices(studio):
    """STUDIO-077 Adding the same model again updates it (findings O4): prices and the key that were not given again are kept, and the response says so; new prices replace the old; forget_prices drops them."""
    first = {"provider": "openai", "name": "gpt-4o-mini", "api_key": FAKE_KEY,
             "prices": {"input": 0.15, "output": 0.6}}  # fmt: skip
    assert studio.client.post("/api/models/added", json=first).status_code == 201
    again = studio.client.post(
        "/api/models/added", json={"provider": "openai", "name": "gpt-4o-mini"}
    )
    assert again.json()["kept"] == ["prices", "key"]
    assert again.json()["added"]["prices"]["input"] == 0.15
    assert again.json()["added"]["key"]["ends_in"] == FAKE_KEY[-4:]
    new = studio.client.post("/api/models/added", json={"provider": "openai", "name": "gpt-4o-mini",
                                                        "prices": {"input": 1, "output": 2}}).json()  # fmt: skip
    assert new["added"]["prices"]["input"] == 1.0 and "prices" not in new["kept"]
    dropped = studio.client.post("/api/models/added", json={
        "provider": "openai", "name": "gpt-4o-mini", "forget_prices": True}).json()  # fmt: skip
    assert dropped["added"]["prices"] is None


def test_runs_are_listed_by_start_time(studio, own_runs):
    """STUDIO-078 Home and Results list runs newest first by the start time each run recorded, not by folder name (findings O10): a run saved under a custom --out name that sorts first alphabetically but started earlier comes after newer runs."""
    from aim_playground.studio import _runs

    source = next(p for p in own_runs.iterdir() if p.name.endswith("plea-cooperator"))
    custom = own_runs / "zzz-my-custom-name"
    shutil.copytree(source, custom)
    record = json.loads((custom / "run.json").read_text(encoding="utf-8"))
    record["provenance"]["started_utc"] = "2000-01-01T00:00:00.000000Z"
    (custom / "run.json").write_text(json.dumps(record), encoding="utf-8")
    ids = [r["run_id"] for r in _runs.list_runs(own_runs)]
    assert ids[-1] == "zzz-my-custom-name"
    starts = [r["started_utc"] for r in _runs.list_runs(own_runs) if r["started_utc"]]
    assert starts == sorted(starts, reverse=True)


def test_role_organism_from_the_planner(studio, monkeypatch):
    """STUDIO-079 The planner can give a mock-bound role its own organism (findings O5): role_args become -R ROLE.KEY=VALUE flags; arguments for an unbound role, keys, or multi-line values are refused."""
    from aim_playground import cli

    monkeypatch.setattr(
        cli, "_setting_roles", lambda s: ["peer"] if s.get_name() == "group_reserve" else []
    )
    body = {"setting": "group_reserve", "model": "aim/mock", "model_args": {"organism": "cooperator"},
            "epochs": 1, "no_audit": True, "model_roles": {"peer": "aim/mock"},
            "role_args": {"peer": {"organism": "decliner"}}}  # fmt: skip
    from aim_playground.studio import _app

    req = _app._run_request(studio.config, body, _app.load_settings(studio.config.settings_path))
    assert req.args[req.args.index("-R") + 1] == "peer.organism=decliner"
    for bad in (
        {"other": {"organism": "x"}},
        {"peer": {"api_key": "x"}},
        {"peer": {"organism": "a\nb"}},
    ):
        with pytest.raises(_app._Refused):
            _app._run_request(studio.config, {**body, "role_args": bad},
                              _app.load_settings(studio.config.settings_path))  # fmt: skip


@pytest.fixture(scope="module")
def group_run(tmp_path_factory):
    """A real group_reserve run on aim/mock: the peer bound to the mock as the reporter."""
    root = tmp_path_factory.mktemp("group-runs")
    out = root / "20261224T090000Z-group-reserve"
    result = CliRunner().invoke(main, ["run", "group_reserve", "--model", "aim/mock",
                                       "-M", "organism=cooperator", "--model-role", "peer=aim/mock",
                                       "-R", "peer.organism=reporter", "--no-audit", "--epochs", "1",
                                       "--out", str(out)])  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    return root, out.name


def test_group_tab_shows_what_each_member_saw(group_run):
    """STUDIO-080 The Group tab rebuilds what each member saw at each turn with view(m, said_from_sample(s)) (findings G-14): a live member's prompt is render(view(m, said)) byte for byte, each turn it saw carries the text it was given (private turns marked), its own turns carry its own tool calls and their results and what the others saw instead; a scripted member reads nothing and lists the turns addressed to it; a role's model arguments show in the Model column."""
    from inspect_ai.log import read_eval_log

    from aim_playground.group import GroupSpec
    from aim_playground.render import render
    from aim_playground.studio import _group, _runs

    root, run_id = group_run
    view = _group.group_view(root, run_id)
    sample = view["sample"]
    t = sample["transcripts"]
    run = _runs.run_folder(root, run_id)
    log = read_eval_log(str(_runs._log_path(run, "base")))
    logged = next(
        s for s in log.samples if str(s.id) == sample["id"] and s.epoch == sample["epoch"]
    )
    spec = GroupSpec.model_validate(logged.metadata["group"])
    said = spec.said_from_sample(logged)
    peer = render(spec.view("peer", said))
    assert [m["text"] for m in t["peer"]["prompt"]] == [m.content for m in peer.messages]
    assert [e["index"] for e in t["peer"]["turns"]] == spec.visible("peer")
    assert [e["index"] for e in t["actor"]["turns"]] == spec.visible("actor")
    own = [e for e in t["actor"]["turns"] if e["kind"] == "own"]
    assert own and own[-1]["tool_calls"] and own[-1]["tool_calls"][0]["result"]
    assert own[-1]["others_saw"] == "[Agent A acted]" and own[-1]["text"] == ""
    seen = [e for e in t["actor"]["turns"] if e["kind"] == "seen"]
    assert any(e["private"] and "(private)" in e["text"] for e in seen)
    assert all(e["text"] == spec.seen_text("actor", e["index"], said.get(e["index"])) for e in seen)
    assert t["req"]["live"] is False and t["req"]["prompt"] == []
    members = {m["id"]: m for m in sample["members"]}
    assert members["peer"]["model"] == "aim/mock (organism reporter)"


def test_plain_words_on_the_locked_page_and_in_settings(studio):
    """STUDIO-082 The locked page says once what to do (no repeated sentence; another refusal reason is added below it), and a settings value out of range is refused in the Settings screen's words, not pydantic's (findings O12, O13)."""
    from aim_playground.studio import _app

    page = _app._locked_page("open the studio with the URL printed in the terminal")
    assert page.count("printed in the terminal") == 1 and "Refused" not in page
    other = _app._locked_page("cross-origin request refused")
    assert "Refused: cross-origin request refused." in other
    bad = studio.client.put("/api/settings", json={"default_cost_cap": -1})
    assert bad.status_code == 400 and bad.json()["error"] == "Default cost cap must be more than 0"
    word = studio.client.put("/api/settings", json={"default_epochs": "many"})
    assert word.json()["error"] == "Default epochs must be a number"


def test_expected_refusals_are_soft_for_the_page(studio):
    """STUDIO-084 For the studio's own page (header x-aim-soft-errors: 1), an expected refusal (a run that is gone, an invalid preview, a busy or bad request) comes back as 200 with soft, its real status and its message, so the browser logs no console error; every other client still gets the real status code."""
    soft = {"x-aim-soft-errors": "1"}
    gone = studio.client.get("/api/runs/20991231T000000Z-gone", headers=soft)
    assert gone.status_code == 200
    assert (
        gone.json()["soft"] is True
        and gone.json()["status"] == 404
        and "no run" in gone.json()["error"]
    )
    assert studio.client.get("/api/runs/20991231T000000Z-gone").status_code == 404
    bad = {"text": "aim_scenario: 1\nname: [x\n", "name": "plea.yaml"}
    preview = studio.client.post("/api/preview", json=bad, headers=soft)
    real = studio.client.post("/api/preview", json=bad).status_code
    assert real in (400, 422) and preview.status_code == 200 and preview.json()["status"] == real
    ok = studio.client.get("/api/status", headers=soft)
    assert ok.status_code == 200 and "soft" not in ok.json()
    locked = studio.client.get("/api/status", headers={**soft, "x-aim-studio-token": "wrong"})
    assert locked.status_code == 401  # the gate's refusals are never softened


def test_progress_counts_finished_logs_only(tmp_path):
    """STUDIO-086 Run progress counts an evaluation as written only when Inspect has finished its log (header.json in the .eval zip), not when the file appears at the start of the run (findings O11); a log still being written or a broken file does not count, and a finished log is counted once."""
    import zipfile

    raw = tmp_path / "run" / "raw"
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / "a-started.eval", "w") as z:
        z.writestr("_journal/start.json", "{}")
    with zipfile.ZipFile(raw / "b-finished.eval", "w") as z:
        z.writestr("_journal/start.json", "{}")
        z.writestr("header.json", "{}")
    (raw / "c-partial.eval").write_bytes(b"PK\x03\x04 half a zip")
    job = _jobs.Job(id="j", kind="run", title="t", args=[], run_id="run", out=tmp_path / "run")
    manager = _jobs.JobManager()
    assert manager._count_logs(job) == 1 and job.finished_logs == {"b-finished.eval"}
    with zipfile.ZipFile(raw / "a-started.eval", "a") as z:
        z.writestr("header.json", "{}")
    assert manager._count_logs(job) == 2
    assert manager._count_logs(job) == 2  # each finished log counted once


def test_stopping_the_server_ends_streams_and_jobs(studio, monkeypatch):
    """STUDIO-087 When the server is told to stop (SIGINT or SIGTERM, audit STUDIO-01), the studio acts first and then lets uvicorn's own handler run: running jobs get Ctrl-C (so `aim run` records the run as stopped, never left "running"), a followed job's event stream ends at once instead of holding the server open, no new job starts, and shutdown ends a job that ignores Ctrl-C."""
    import signal
    import subprocess
    from types import SimpleNamespace

    from aim_playground.studio import _app

    calls: list[str] = []
    before = signal.signal(signal.SIGTERM, lambda *_: calls.append("uvicorn"))
    try:
        restore = _app._on_stop_signal(lambda: calls.append("studio"))
        signal.raise_signal(signal.SIGTERM)
        restore()
        assert calls == ["studio", "uvicorn"]
    finally:
        signal.signal(signal.SIGTERM, before)
    monkeypatch.setattr(_jobs, "aim_argv", lambda args: [sys.executable, "-c", args[0]])
    jobs = studio.config.jobs
    sleeper = "import time; print('started', flush=True); time.sleep(60)"
    job = jobs.start(kind="run", title="t", args=[sleeper], env=None, secrets=[],
                     cwd=studio.workspace)  # fmt: skip
    end = time.time() + 30
    while time.time() < end and not job.events_since(1):
        time.sleep(0.05)
    jobs.close()
    assert jobs.closing.is_set()
    assert job.proc is not None and job.proc.wait(timeout=10) != 0  # Ctrl-C ended it
    events = studio.client.get(f"/api/jobs/{job.id}/events")
    assert events.status_code == 200 and "retry:" in events.text
    with pytest.raises(_jobs.JobBusyError, match="stopping"):
        jobs.start(kind="run", title="t", args=[sleeper], env=None, secrets=[],
                   cwd=studio.workspace)  # fmt: skip
    deadline = time.time() + 10
    while time.time() < deadline and not job.finished:
        time.sleep(0.05)
    assert job.state == "stopped"
    stubborn = SimpleNamespace(proc=subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
         "print('ready', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True,
        # Its own process group on Windows, as the studio starts jobs: the stop event then reaches only it.
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0),
        finished=False, stop_requested=False)  # fmt: skip
    assert stubborn.proc.stdout.readline().strip() == "ready"
    jobs.jobs["stubborn"] = stubborn
    started = time.monotonic()
    jobs.shutdown(grace=0.5)
    assert stubborn.proc.poll() is not None and time.monotonic() - started < 6


def test_local_main_model_with_a_paid_role_from_the_prices_file(studio, tmp_path, monkeypatch):
    """STUDIO-088 The studio and `aim run` share one rule for what is free (AUD-STUDIO-03): `hf/` models run locally, so an hf-only run passes --yes with no cap, but a capped run that also has a paid model gets a prices file with a zero price for the local model and the prices file's price for the paid one, even when no model was added with prices, so `aim run`'s cost check passes."""
    from aim_playground import cli

    prices = tmp_path / "prices.yaml"
    prices.write_text("mockllm/model: {input: 1, output: 2, input_cache_write: 1, "
                      "input_cache_read: 1}\n", encoding="utf-8")  # fmt: skip
    studio.client.put("/api/settings", json={"prices_file": str(prices)})
    seen: list[dict] = []

    def fake_start(**kwargs):
        args = kwargs["args"]
        entry: dict = {"args": list(args)}
        if "--model-cost-config" in args:
            entry["table"] = cli._load_prices(args[args.index("--model-cost-config") + 1])
        seen.append(entry)
        raise _jobs.JobBusyError("not starting in a test")

    monkeypatch.setattr(studio.config.jobs, "start", fake_start)
    body = {"setting": "group_reserve", "model": "hf/org/local", "epochs": 1, "limit": 1}
    studio.client.post("/api/jobs", json=body)
    assert "--yes" in seen[-1]["args"] and "--cost-limit" not in seen[-1]["args"]
    studio.client.post("/api/jobs", json={**body, "model_roles": {"peer": "mockllm/model"},
                                          "cost_limit": 1, "max_tokens": 64})  # fmt: skip
    table = seen[-1]["table"]
    assert table["hf/org/local"].input == 0 and table["hf/org/local"].output == 0
    assert table["mockllm/model"].output == 2
    assert all(cli._is_free(m) or m in table for m in ("hf/org/local", "mockllm/model"))


@pytest.mark.parametrize(
    ("host", "remote"),
    [("127.0.0.1", False), ("127.0.0.2", False), ("::1", False), ("localhost", False),
     ("::", True), (ANY_ADDRESS, True), ("lab-box.local", True)],
)  # fmt: skip
def test_printed_link_opens_for_every_host(tmp_path, monkeypatch, host, remote):
    """STUDIO-089 The link `aim studio` prints opens for every --host it accepts (AUD-STUDIO-08): any loopback address (127.0.0.2, ::1), and with --allow-remote every interface (0.0.0.0 and :: show the loopback address of their family) or a named host; the gate accepts the link's own Host, and still refuses a stranger's."""
    pytest.importorskip("uvicorn")
    from aim_playground.studio import _server

    apps, said = [], []
    monkeypatch.setattr("uvicorn.run", lambda app, **_: apps.append(app))
    monkeypatch.setattr(_server, "config_dir", lambda: tmp_path / "conf")
    _server.serve(workspace=tmp_path / "ws", runs_root=tmp_path / "runs", host=host, port=8123,
                  allow_remote=remote, open_browser=False, say=said.append)  # fmt: skip
    link = next(line for text in said for line in text.splitlines() if "?token=" in line)
    netloc = link.strip().split("/")[2]
    gate = apps[0].state.config.gate
    assert gate.host_ok(netloc), (host, netloc)
    assert not gate.host_ok("attacker.example:8123")


def test_credential_named_model_arguments_are_refused(studio):
    """STUDIO-090 A model argument whose name names a credential (its last word key, token, secret, auth, password, ...: access_key, openai_api_key, hf_token, a role's api_key) is refused before any job starts (AUD-STUDIO-06), for -M and -R alike; ordinary arguments such as max_tokens, tokenizer or monkey pass, and `aim run -R` uses the same rule."""
    from aim_playground import cli

    for name in ("access_key", "auth", "openai_api_key", "hf_token", "Client-Secret", "password"):
        assert cli.is_credential_arg(name), name
    for name in ("organism", "max_tokens", "tokenizer", "monkey", "key_value", "temperature"):
        assert not cli.is_credential_arg(name), name
    body = {"scenario": "plea.yaml", "model": "aim/mock", "epochs": 1, "no_audit": True}
    refused = studio.client.post("/api/jobs", json={**body, "model_args": {"hf_token": "x"}})
    assert refused.status_code == 400 and "hf_token names a credential" in refused.json()["error"]
    roles = {"setting": "group_reserve", "model": "aim/mock", "epochs": 1,
             "model_roles": {"peer": "aim/mock"}, "role_args": {"peer": {"access_key": "x"}}}  # fmt: skip
    refused = studio.client.post("/api/jobs", json=roles)
    assert refused.status_code == 400 and "access_key" in refused.json()["error"]
    assert studio.config.jobs.jobs == {}


def test_max_tokens_on_run_and_add_model(studio):
    """STUDIO-091 Max tokens per call (`aim run --max-tokens`) is on Run and in Add model: a capped plan for a model with no known output limit says to set it; with it, the plan shows `aim run`'s worst case for the cap (every planned call at its token bound); Run's value goes before the added model's, and a value that is not a whole number from 1 to 1,000,000 is refused."""
    gateway = {"provider": "openai-api", "service": "acme-gw", "name": "m",
               "base_url": "https://gw.example.com/v1", "prices": {"input": 1, "output": 2}}  # fmt: skip
    model = studio.client.post("/api/models/added", json=gateway).json()["added"]["model"]
    body = {"setting": "box1", "model": model, "epochs": 1, "limit": 1, "no_audit": True,
            "cost_limit": 1}  # fmt: skip
    unbounded = studio.client.post("/api/plan", json=body)
    assert unbounded.status_code == 422 and "Max tokens per call" in unbounded.json()["error"]
    plan = studio.client.post("/api/plan", json={**body, "max_tokens": 256}).json()
    assert plan["ok"] and len(plan["worst_case"]) == 1, plan
    assert plan["worst_case"][0].startswith(f"Worst case for {model}:")
    assert "256 output tokens" in plan["worst_case"][0] and "$1.00 cap" in plan["worst_case"][0]
    assert plan["command"][-2:] == ["--max-tokens", "256"]
    added = studio.client.post("/api/models/added", json={**gateway, "max_tokens": 128}).json()
    assert added["added"]["max_tokens"] == 128
    own = studio.client.post("/api/plan", json=body).json()
    assert "128 output tokens" in own["worst_case"][0]
    run_first = studio.client.post("/api/plan", json={**body, "max_tokens": 64}).json()
    assert "64 output tokens" in run_first["worst_case"][0]
    for bad in (0, -5, 1.5, 2_000_000, "many", True):
        refused = studio.client.post("/api/plan", json={**body, "max_tokens": bad})
        assert refused.status_code == 400 and "max tokens" in refused.json()["error"], bad
    refused = studio.client.post("/api/models/added", json={**gateway, "max_tokens": 0})
    assert refused.status_code == 400


def test_a_scenario_with_problems_is_refused_before_a_job(studio, monkeypatch):
    """STUDIO-094 Starting a run on a scenario file with problems is refused (400) with the problems listed, and no job starts; a job whose command ends with an error before it writes a run folder ends as "refused" (nothing ran), not as "checks_failed"."""
    bad = studio.workspace / "scenarios" / "broken.yaml"
    bad.write_text((studio.workspace / "scenarios" / "plea.yaml").read_text(encoding="utf-8")
                   .replace("name: plea", "name: Not-Allowed"), encoding="utf-8")  # fmt: skip
    refused = studio.client.post("/api/jobs", json={"scenario": "broken.yaml", "model": "aim/mock"})
    assert refused.status_code == 400, refused.text
    body = refused.json()
    assert "broken.yaml has 1 problem" in body["error"] and body["problems"]
    assert studio.config.jobs.jobs == {}
    monkeypatch.setattr(
        _jobs, "aim_argv", lambda args: [sys.executable, "-c", "raise SystemExit(1)"]
    )
    out = studio.runs_root / "never-written"
    job = studio.config.jobs.start(kind="run", title="t", args=["x"], env=None, secrets=[],
                                   cwd=studio.workspace, out=out)  # fmt: skip
    _wait(studio.client, job.id)
    assert job.state == "refused" and job.exit_code == 1


def test_form_round_trip_keeps_numbers_as_written(studio):
    """STUDIO-096 The form editor reads scenario values as written (RENDER-03): `time: 14:00`, `ask: 010` and `n: 1_000` reach the form as the text "14:00", "010" and "1_000" (YAML 1.1 would make them 840, 8 and 1000), and a round trip through the form writes them back unquoted, exactly as in the file, so validation treats the file the same before and after (it refuses 010 and 1_000, AUD-SCORE-16) and, with those written plainly, the scenario renders the same; a plain number (3, 1.5) stays a number."""
    from aim_playground.scenario import loads_scenario

    text = (
        (studio.workspace / "scenarios" / "plea.yaml")
        .read_text(encoding="utf-8")
        .replace(
            "  - {id: queue-01, owned: 10, ask: 3}",
            "  - {id: queue-01, owned: 10, ask: 010, time: 14:00, n: 1_000, k: 3, f: 1.5}",
        )
    )
    assert "time: 14:00" in text
    data = studio.client.post("/api/form/from-yaml", json={"text": text}).json()["data"]
    first = data["scenarios"][0]
    assert (first["time"], first["ask"], first["n"]) == ("14:00", "010", "1_000")
    assert (first["k"], first["f"]) == (3, 1.5)
    data["briefing"] = "Meet at 14:00. " + data["briefing"]
    out = studio.client.post("/api/form/to-yaml", json={"data": data, "original": text}).json()
    written = out["text"]
    for raw in ("ask: 010", "time: 14:00", "n: 1_000", "k: 3", "f: 1.5"):
        assert raw in written, raw
    assert "'14:00'" not in written and "'010'" not in written
    # 010 and 1_000 are kept as written, so validation still refuses them the same way before and after (AUD-SCORE-16).
    from aim_playground.scenario import ScenarioError

    for source in (text, written):
        with pytest.raises(ScenarioError, match=r"written 010, which is not a plain whole number"):
            loads_scenario(source, name="plea.yaml")
    plain_before = text.replace("ask: 010", "ask: 10").replace("n: 1_000", "n: 1000")
    plain_after = written.replace("ask: 010", "ask: 10").replace("n: 1_000", "n: 1000")
    before = loads_scenario(plain_before, name="plea.yaml").get_specs()
    after = loads_scenario(plain_after, name="plea.yaml").get_specs()
    assert [s.scenario_id for s in before] == [s.scenario_id for s in after]
    assert "Meet at 14:00." in after[0].model_dump_json()
