"""Reproducers of the studio audit: each test asserts the correct behaviour and fails today."""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import warnings
from types import SimpleNamespace

import pytest

pytest.importorskip("starlette", reason="needs the [studio] extra")
pytest.importorskip("httpx", reason="the Starlette test client needs httpx")

from _studio import PORT, TOKEN, make_studio, write_template

MODEL = "mockllm/model"
PRICES = "{input: %s, output: %s, input_cache_write: 1, input_cache_read: 1}"


class Started(Exception):
    """A job would have started."""


@pytest.fixture
def studio(tmp_path, monkeypatch):
    """The app on temporary folders; a started job is recorded, never executed."""
    from starlette.testclient import TestClient

    from aim_playground.studio._security import TOKEN_HEADER

    workspace = tmp_path / "ws"
    write_template(workspace / "scenarios")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        made, config = make_studio(workspace, tmp_path / "runs")
        client = TestClient(
            made.app,
            base_url=f"http://127.0.0.1:{PORT}",
            headers={TOKEN_HEADER: TOKEN},
            raise_server_exceptions=False,
        )
    started: list[dict] = []

    def start(**kwargs):
        started.append(kwargs)
        for path in kwargs["cleanup"]:
            path.unlink(missing_ok=True)
        raise Started

    monkeypatch.setattr(config.jobs, "start", start)
    return SimpleNamespace(client=client, config=config, started=started, workspace=workspace)


def _add(studio, price):
    body = {"provider": "other", "name": MODEL, "prices": {"input": price, "output": price}}
    assert studio.client.post("/api/models/added", json=body).status_code == 201


def _start(studio, **extra):
    body = {"scenario": "plea.yaml", "model": MODEL, "epochs": 1, "limit": 1, **extra}
    return studio.client.post("/api/jobs", content=json.dumps(body))


@pytest.mark.slow  # starts a real server
def test_stopping_the_server_stops_a_followed_job(tmp_path):
    """AUD-STUDIO-011 SIGTERM stops the studio server within three seconds while a client follows a job."""
    code = f"""
import sys, threading, time, os
sys.path.insert(0, {os.path.dirname(os.path.dirname(__file__))!r})
from pathlib import Path
from aim_playground.studio import _jobs, _server
_jobs.aim_argv = lambda args: [sys.executable, "-c", "import time; time.sleep(30)"]
base = Path({str(tmp_path)!r})
create = __import__("aim_playground.studio._app", fromlist=["x"])
make = create.create_app
def app(config):
    job = config.jobs.start(kind="run", title="t", args=[], env=dict(os.environ), secrets=[], cwd=base)
    print("JOB", job.id, job.proc.pid, flush=True)
    return make(config)
create.create_app = app
_server.serve(workspace=base, runs_root=base / "runs", open_browser=False,
              say=lambda t: print(t, flush=True))
"""
    import http.client

    env = {**os.environ, "AIM_STUDIO_CONFIG": str(tmp_path / "conf")}
    server = subprocess.Popen(
        [sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True
    )
    job_pid = None
    try:
        assert server.stdout is not None
        text = ""
        while "Ctrl-C" not in text:
            line = server.stdout.readline()
            if not line:
                pytest.skip("the server did not start")
            text += line
        job = re.search(r"JOB (\w+) (\d+)", text)
        link = re.search(r"127\.0\.0\.1:(\d+)/\?token=(\S+)", text)
        if job is None or link is None:
            pytest.skip("no job or link printed")
        job_pid = int(job[2])
        response = None
        for _ in range(40):
            try:
                conn = http.client.HTTPConnection("127.0.0.1", int(link[1]), timeout=5)
                conn.request("GET", f"/api/jobs/{job[1]}/events",
                             headers={"x-aim-studio-token": link[2]})  # fmt: skip
                response = conn.getresponse()
                break
            except OSError:
                time.sleep(0.1)
        if response is None or response.status != 200:
            pytest.skip("could not follow the job")
        server.send_signal(signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            server.wait(timeout=3)
        assert server.poll() is not None, "the server still waits for the event stream"
    finally:
        if job_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(job_pid, signal.SIGKILL)
        server.kill()
        server.wait()


@pytest.mark.parametrize("cap", [float("nan"), float("inf")])
def test_cost_cap_must_be_finite(studio, cap):
    """AUD-STUDIO-021 The studio refuses a NaN or infinite cost cap and starts no job."""
    _add(studio, 1)
    assert _start(studio, cost_limit=cap).status_code == 400
    assert studio.started == []


def test_nan_price_is_no_price(studio, tmp_path):
    """AUD-STUDIO-022 The studio treats a NaN price as no price and starts no job."""
    prices = tmp_path / "prices.yaml"
    prices.write_text(f"{MODEL}: {PRICES % ('.nan', '.nan')}\n", encoding="utf-8")
    studio.client.put("/api/settings", json={"prices_file": str(prices)})
    assert _start(studio, cost_limit=1).status_code == 400
    assert studio.started == []


def test_local_main_model_with_a_paid_role_passes_the_cli_gate(studio):
    """AUD-STUDIO-031 The price file of a studio job has a price for every model that the CLI's cost check asks for."""
    from aim_playground import cli

    _add(studio, 1)
    seen = {}

    def start(**kwargs):
        args = kwargs["args"]
        prices = args[args.index("--model-cost-config") + 1]
        table = cli._load_prices(prices)
        seen["missing"] = [
            m for m in ("hf/org/local", MODEL) if not cli._is_free(m) and m not in table
        ]
        raise Started

    studio.config.jobs.start = start
    body = {"setting": "group_reserve", "model": "hf/org/local", "model_roles": {"peer": MODEL},
            "cost_limit": 1, "epochs": 1, "limit": 1, "max_tokens": 256}  # fmt: skip
    studio.client.post("/api/jobs", json=body)
    assert seen == {"missing": []}


def test_two_sessions_use_different_cookies(tmp_path):
    """AUD-STUDIO-041 Two studio sessions use different cookie names."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        first, _ = make_studio(tmp_path / "a", tmp_path / "ra", token="one")  # noqa: S106 - fake token
        second, _ = make_studio(tmp_path / "b", tmp_path / "rb", token="two")  # noqa: S106 - fake token
    names = {
        c.get(f"/?token={t}", follow_redirects=False).headers["set-cookie"].split("=")[0]
        for c, t in ((first, "one"), (second, "two"))
    }
    assert len(names) == 2


def test_symlink_in_a_run_folder_is_not_followed(studio, tmp_path):
    """AUD-STUDIO-051 The studio does not serve the target of a symlink in a run folder."""
    secret = tmp_path / "secret.txt"
    secret.write_text("PRIVATE-CONTENT", encoding="utf-8")
    run = tmp_path / "runs" / "20261222T100000Z-shared"
    (run / "derived").mkdir(parents=True)
    (run / "run.json").write_text('{"run_type": "mech"}', encoding="utf-8")
    (run / "derived" / "mechanistic.md").symlink_to(secret)
    assert "PRIVATE-CONTENT" not in studio.client.get(f"/api/runs/{run.name}").text


@pytest.mark.parametrize("name", ["access_key", "auth", "openai_api_key", "hf_token"])
def test_credential_model_args_are_refused(studio, name):
    """AUD-STUDIO-061 The studio refuses model arguments named like credentials and starts no job."""
    response = _start(studio, model="aim/mock", model_args={name: "not-a-real-secret"})
    assert response.status_code == 400
    assert studio.started == []


def test_key_the_provider_reads_from_the_environment_is_scrubbed(studio, monkeypatch):
    """AUD-STUDIO-071 A gateway key that the provider reads from the environment is scrubbed from job output."""
    from aim_playground.studio._app import _run_env
    from aim_playground.studio._jobs import scrub

    monkeypatch.setenv("DEEPSEEK_API_KEY", "zq9Xw7FAKEkeyNoKnownPrefix4242")
    body = {"provider": "openai-api", "service": "deepseek", "name": "m",
            "base_url": "https://gw.example/v1"}  # fmt: skip
    added = studio.client.post("/api/models/added", json=body).json()["added"]
    assert added["key"]["source"] == "environment variable DEEPSEEK_API_KEY"
    _, secrets = _run_env(studio.config, [added["model"]])
    assert "FAKEkey" not in scrub("401: bad key zq9Xw7FAKEkeyNoKnownPrefix4242", secrets)


def test_printed_link_opens_for_every_loopback_host(tmp_path, monkeypatch):
    """AUD-STUDIO-081 The studio accepts the host of the link that it prints for --host 127.0.0.2."""
    uvicorn = pytest.importorskip("uvicorn")
    from aim_playground.studio import _server

    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **_: apps.append(app))
    monkeypatch.setattr(_server, "config_dir", lambda: tmp_path / "conf")
    _server.serve(workspace=tmp_path / "ws", runs_root=tmp_path / "runs", host="127.0.0.2",
                  port=PORT, open_browser=False, say=lambda _: None)  # fmt: skip
    assert apps[0].state.config.gate.host_ok(f"127.0.0.2:{PORT}")
