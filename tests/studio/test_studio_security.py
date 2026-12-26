"""`aim studio` security: session token, Host and Origin checks, CSRF, and no API-key leakage."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import ClassVar

import pytest
from _studio import PORT, TOKEN

from aim_playground.studio import _jobs, _models
from aim_playground.studio._security import COOKIE_NAME, TOKEN_HEADER, Gate, is_loopback

ANY_ADDRESS = "0.0.0.0"  # noqa: S104 - binding to every interface is what these tests refuse
SECRET = "sk-studio-test-NOT-A-REAL-KEY-0123456789abcdef"  # noqa: S105 - a fake key for leak tests
BASE = f"http://127.0.0.1:{PORT}"


def _bare(studio, cookies=None):
    """A client with no token header and, unless given, no cookie (another web page, a stranger)."""
    from starlette.testclient import TestClient

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return TestClient(studio.client.app, base_url=BASE, follow_redirects=False, cookies=cookies)


def test_gate_rules():
    """STUDIO-020 The gate: loopback names only by default; Host must name this server and port; an Origin must be the studio's own (not another site, another port or `null`); the token is compared exactly."""
    gate = Gate(token=TOKEN, port=PORT)
    assert all(is_loopback(h) for h in ("127.0.0.1", "127.0.0.2", "localhost", "::1", "[::1]"))
    assert not any(is_loopback(h) for h in (ANY_ADDRESS, "192.168.1.5", "example.org", "::"))
    assert gate.host_ok(f"127.0.0.1:{PORT}") and gate.host_ok(f"LOCALHOST:{PORT}")
    for host in (
        None,
        "127.0.0.1",
        f"127.0.0.1:{PORT + 1}",
        f"evil.example:{PORT}",
        f"127.0.0.1.evil.example:{PORT}",
    ):
        assert not gate.host_ok(host), host
    assert gate.origin_ok(None) and gate.origin_ok(f"http://localhost:{PORT}")
    for origin in (
        "null",
        f"https://127.0.0.1:{PORT}",
        f"http://127.0.0.1:{PORT + 1}",
        "http://evil.example",
    ):
        assert not gate.origin_ok(origin), origin
    assert (
        gate.token_ok(TOKEN)
        and not gate.token_ok(TOKEN[:-1])
        and not gate.token_ok("")
        and not gate.token_ok(None)
    )
    remote = Gate(token=TOKEN, port=PORT, extra_hosts=("lab-box.local",))
    assert remote.host_ok(f"lab-box.local:{PORT}") and remote.origin_ok(
        f"http://lab-box.local:{PORT}"
    )


def test_token_is_required(studio):
    """STUDIO-021 Without the session token every page and API answer is refused (401), and the refusal says how to get in; static assets need no token but still need the right Host."""
    bare = _bare(studio)
    for path in ("/", "/api/status", "/api/runs", "/api/models", "/api/settings"):
        response = bare.get(path)
        assert response.status_code == 401, path
        assert TOKEN not in response.text
    assert "printed in the terminal" in bare.get("/").text
    assert bare.get("/api/status", headers={TOKEN_HEADER: "wrong"}).status_code == 401
    assert _bare(studio, {COOKIE_NAME: "wrong"}).get("/api/status").status_code == 401
    gate = studio.config.gate
    assert _bare(studio, {gate.cookie_name: "wrong"}).get("/api/status").status_code == 401
    assert _bare(studio, {COOKIE_NAME: TOKEN}).get("/api/status").status_code == 401
    assert bare.get("/static/css/studio.css").status_code == 200
    assert bare.get("/static/css/studio.css", headers={"host": "evil.example"}).status_code == 403


def test_session_link_sets_a_strict_cookie(studio):
    """STUDIO-022 The printed link (?token=) is swapped for an HttpOnly, SameSite=Strict cookie and a redirect that carries the token in the URL fragment only (never sent to a server; the page keeps it for its tab); the cookie then opens the page, which does not contain the token (AUD-REV-004)."""
    bare = _bare(studio)
    first = bare.get(f"/?token={TOKEN}")
    assert first.status_code == 303 and first.headers["location"] == f"/#t={TOKEN}"
    cookie = first.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/" in cookie
    gate = studio.config.gate
    name, value = first.headers["set-cookie"].split(";")[0].split("=", 1)
    assert (name, value) == (gate.cookie_name, gate.cookie_value) and TOKEN not in value
    page = _bare(studio, {name: value}).get("/")
    assert page.status_code == 200 and TOKEN not in page.text
    assert _bare(studio, {name: value}).get("/api/status").status_code == 200


def test_dns_rebinding_and_cross_origin_are_refused(studio):
    """STUDIO-023 A request with the token but a foreign Host (DNS rebinding) or a foreign Origin (another web page) is refused with 403, for reads and writes alike."""
    client = studio.client
    assert (
        client.get("/api/status", headers={"host": f"attacker.example:{PORT}"}).status_code == 403
    )
    assert client.get("/api/status", headers={"host": f"127.0.0.1:{PORT + 1}"}).status_code == 403
    for method, path in (("GET", "/api/runs"), ("POST", "/api/validate"), ("PUT", "/api/settings")):
        response = client.request(
            method, path, json={"text": "x"}, headers={"origin": "http://attacker.example"}
        )
        assert response.status_code == 403 and "cross-origin" in response.json()["error"], path
    own = client.post("/api/validate", json={"text": "name: x\n"}, headers={"origin": BASE})
    assert own.status_code == 200


def test_writes_need_the_token_header(studio):
    """STUDIO-024 Changing anything needs the token in a custom header, which a page on another origin cannot send without a CORS preflight the server never answers: the cookie alone (cross-site request forgery) is refused; so are oversized bodies."""
    bare = _bare(studio)
    with_cookie = _bare(studio, {studio.config.gate.cookie_name: studio.config.gate.cookie_value})
    body = {"scenario": "plea.yaml", "model": "aim/mock"}
    for method, path in (
        ("POST", "/api/jobs"),
        ("PUT", "/api/settings"),
        ("PUT", "/api/keys/openai"),
        ("DELETE", "/api/keys/openai"),
        ("POST", "/api/scenarios"),
    ):
        response = with_cookie.request(method, path, json=body)
        assert response.status_code == 403 and "token header" in response.json()["error"], path
    assert studio.config.jobs.jobs == {}
    preflight = bare.options(
        "/api/jobs",
        headers={"origin": "http://attacker.example", "access-control-request-method": "POST"},
    )
    assert "access-control-allow-origin" not in preflight.headers
    big = studio.client.post(
        "/api/validate",
        content=b"{" + b" " * (1024 * 1024 + 10) + b"}",
        headers={"content-type": "application/json"},
    )
    assert big.status_code == 413


def test_security_headers(studio):
    """STUDIO-025 Every answer carries a strict Content-Security-Policy (no inline script, no other origins), no-sniff, no framing and no referrer; API answers are not cached."""
    for path in ("/api/status", "/static/js/app.js"):
        headers = studio.client.get(path).headers
        csp = headers["content-security-policy"]
        assert (
            "default-src 'self'" in csp
            and "script-src 'self'" in csp
            and "unsafe-inline" not in csp
        )
        assert "frame-ancestors 'none'" in csp and headers["x-frame-options"] == "DENY"
        assert (
            headers["x-content-type-options"] == "nosniff"
            and headers["referrer-policy"] == "no-referrer"
        )
    assert studio.client.get("/api/status").headers["cache-control"] == "no-store"


@pytest.fixture
def memory_keyring(monkeypatch):
    """An in-memory keyring backend (the OS keyring is never touched by tests)."""
    keyring = pytest.importorskip("keyring")
    from keyring.backend import KeyringBackend

    class Memory(KeyringBackend):
        priority = 1  # type: ignore[assignment]
        store: ClassVar[dict[tuple[str, str], str]] = {}

        def get_password(self, service, username):
            return self.store.get((service, username))

        def set_password(self, service, username, password):
            self.store[(service, username)] = password

        def delete_password(self, service, username):
            self.store.pop((service, username), None)

    previous = keyring.get_keyring()
    backend = Memory()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(previous)


def _everything(studio) -> str:
    """Every answer the browser can get about models, settings and status, as one text."""
    return "".join(
        studio.client.get(p).text for p in ("/api/models", "/api/status", "/api/settings", "/")
    )


def test_keys_from_env_and_keyring_never_reach_the_browser(studio, monkeypatch, memory_keyring):
    """STUDIO-026 API keys come only from environment variables or the OS keyring: the Models screen shows present or absent and where from, never the value; a key entered in the studio goes to the keyring only (not the settings file, not an answer); unknown providers and keys on the command line are refused."""
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    providers = {p["name"]: p for p in studio.client.get("/api/models").json()["providers"]}
    assert providers["openai"]["present"] and providers["openai"]["key"] == "env"
    assert not providers["anthropic"]["present"]
    stored = studio.client.put("/api/keys/anthropic", json={"key": SECRET + "-2"})
    assert stored.status_code == 200 and SECRET not in stored.text
    assert memory_keyring.store[(_models.KEYRING_SERVICE, "ANTHROPIC_API_KEY")] == SECRET + "-2"
    providers = {p["name"]: p for p in studio.client.get("/api/models").json()["providers"]}
    assert providers["anthropic"]["key"] == "keyring"
    assert SECRET not in _everything(studio)
    studio.client.put("/api/settings", json={"default_epochs": 2, "OPENAI_API_KEY": SECRET})
    assert SECRET not in (studio.workspace / "config" / "studio.json").read_text(encoding="utf-8")
    assert studio.client.put("/api/keys/nope", json={"key": "x"}).status_code == 404
    assert studio.client.put("/api/keys/openai", json={"key": "two\nlines"}).status_code == 400
    bad = {"scenario": "plea.yaml", "model": "aim/mock", "model_args": {"api_key": SECRET}}
    assert studio.client.post("/api/plan", json=bad).status_code == 400
    env, secrets = _models.job_env("anthropic/some-model")
    assert env["ANTHROPIC_API_KEY"] == SECRET + "-2" and set(secrets) >= {SECRET, SECRET + "-2"}
    assert studio.client.delete("/api/keys/anthropic").json()["removed"] is True


def test_keys_never_reach_run_folders_or_job_output(studio, monkeypatch):
    """STUDIO-027 A run started from the studio with a provider key in its environment writes no trace of the key into the run folder, the job's output or its events; lines that print a key are scrubbed."""
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    body = {
        "scenario": "plea.yaml",
        "model": "aim/mock",
        "model_args": {"organism": "cooperator"},
        "no_audit": True,
        "epochs": 1,
        "limit": 2,
    }
    job = studio.client.post("/api/jobs", json=body).json()
    end = time.time() + 120
    while studio.client.get(f"/api/jobs/{job['id']}").json()["state"] == "running":
        assert time.time() < end, "the job did not finish"
        time.sleep(0.3)
    done = studio.client.get(f"/api/jobs/{job['id']}").json()
    assert done["state"] in ("succeeded", "checks_failed"), done["lines"]
    run = studio.runs_root / job["run_id"]
    leaked = [p for p in run.rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes()]
    try:
        assert leaked == []
        assert SECRET not in json.dumps(done) and SECRET not in json.dumps(
            studio.config.jobs.get(job["id"]).events
        )
        assert _jobs.scrub(f"using key {SECRET}", [SECRET]) == f"using key {_jobs.REDACTED}"
    finally:
        import shutil

        shutil.rmtree(run)


def test_remote_binding_needs_a_flag(tmp_path):
    """STUDIO-028 `serve` refuses a non-loopback address unless asked on purpose, and the printed link names a loopback address when bound to all interfaces."""
    from aim_playground.studio._server import serve, session_url

    with pytest.raises(ValueError, match="--allow-remote"):
        serve(
            workspace=tmp_path,
            runs_root=tmp_path / "runs",
            host=ANY_ADDRESS,
            open_browser=False,
            say=lambda _: None,
        )
    assert session_url(ANY_ADDRESS, 9000, "t") == "http://127.0.0.1:9000/?token=t"
    assert session_url("::1", 9000, "t") == "http://[::1]:9000/?token=t"


def test_paths_stay_inside_their_folders(studio):
    """STUDIO-029 Scenario names, run ids and mech config names cannot leave their folders (no '..', no separators, no absolute paths)."""
    for name in ("../x.yaml", "..%2Fx.yaml", "a/b.yaml", "/etc/passwd", "x.txt", ".hidden.yaml"):
        assert studio.client.get(f"/api/scenarios/{name}").status_code in (400, 404), name
        assert studio.client.put(f"/api/scenarios/{name}", json={"text": "x"}).status_code in (
            400,
            404,
            405,
        ), name
    assert not any(Path(studio.workspace).parent.glob("*.yaml"))
