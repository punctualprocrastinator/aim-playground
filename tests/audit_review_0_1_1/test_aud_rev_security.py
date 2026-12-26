"""Reproducers of the 0.1.1 pre-release review, SECURITY area (AUD-REV-001 .. 099).

Each test asserts the documented or correct behaviour and fails on the reviewed commit, so each is
marked ``xfail(strict=True)``. Mock model only; nothing leaves ``tmp_path``.
"""

from __future__ import annotations

import json
import re
import warnings
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from aim_playground.cli import main
from aim_playground.provenance import is_credential_name, redact, redact_text

REPO = Path(__file__).resolve().parents[2]
KEY = "r8aimREVIEWplanted0123456789abcdefXYZ"  # a bare key: no known prefix, only its context


def _failing_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str) -> Path:
    """An `aim run` on aim/mock whose every model call raises `message` (a provider error)."""
    from aim_playground.mock import AimMock

    async def failing(self, *args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(AimMock, "generate", failing)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "run"
    result = CliRunner().invoke(
        main,
        ["run", "costly_helping", "--model", "aim/mock", "--limit", "2", "--no-audit",
         "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 3, result.output
    assert "[redacted]" in (out / "run.json").read_text(encoding="utf-8")  # the error was cleaned
    return out


def _where(folder: Path, needle: str, printed: str = "") -> list[str]:
    """Every file under `folder` (members of .eval logs included) that holds `needle`."""
    found = ["stdout"] if needle in printed else []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if path.suffix == ".eval":
            with zipfile.ZipFile(path) as archive:
                hit = any(needle in archive.read(n).decode("utf-8", "replace")
                          for n in archive.namelist())  # fmt: skip
        else:
            hit = needle in path.read_text(encoding="utf-8", errors="replace")
        if hit:
            found.append(path.relative_to(folder).as_posix())
    return found


# --- secrets ----------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["Token", "ApiKey", "Key"])
def test_authorization_header_of_any_scheme_is_redacted(scheme):
    """AUD-REV-001 `redact_text` removes the key of an Authorization header whatever its scheme (docs/data-management.md: "API keys and authorisation headers never reach logs")."""
    assert KEY not in redact_text(f"401 Unauthorized; sent Authorization: {scheme} {KEY}")


def test_authorization_token_header_in_a_provider_error_reaches_no_file(tmp_path, monkeypatch):
    """AUD-REV-050 (finding AUD-REV-001) A provider error quoting `Authorization: Token <key>` leaves the key in no file of the run, with a Bearer header next to it as the control that is redacted."""
    message = (
        f"401 for request; headers: Authorization: Bearer bearer{KEY} / Authorization: Token {KEY}"
    )
    _failing_run(tmp_path, monkeypatch, message)
    assert _where(tmp_path, f"bearer{KEY}") == []  # control: the Bearer form is redacted
    assert _where(tmp_path, f"Token {KEY}") == []


@pytest.mark.parametrize(
    "text",
    [
        '{{"aws_secret_access_key": "{key}"}}',
        "'access_key': '{key}'",
        "Ocp-Apim-Subscription-Key: {key}",
        "Cookie: session={key}",
        '"private_key": "{key}"',
        "passwd: {key}",
    ],
)
def test_credential_names_are_redacted_in_header_and_json_form(text):
    """AUD-REV-002 A name `redact` hides as a mapping key and `redact_text` hides as `name=value` is hidden as `name: value` and `"name": "value"` too (how headers and JSON appear in errors)."""
    name = re.search(r"[A-Za-z][\w-]+", text)[0]
    assert is_credential_name(name) and redact({name: KEY}) == {name: "[redacted]"}
    assert KEY not in redact_text(f"{name}={KEY}")  # the same name with `=` is redacted
    assert KEY not in redact_text(text.format(key=KEY))


def test_json_credentials_in_a_provider_error_reach_no_file(tmp_path, monkeypatch):
    """AUD-REV-051 (finding AUD-REV-002) A provider error that quotes its request as JSON or headers (`"aws_secret_access_key": "..."`, `Ocp-Apim-Subscription-Key: ...`) leaves the keys in no file of the run."""
    message = (f'403 for https://h.example/v1?api-key=query{KEY} request={{"aws_secret_access_key": '
               f'"{KEY}"}} headers: Ocp-Apim-Subscription-Key: apim{KEY}')  # fmt: skip
    _failing_run(tmp_path, monkeypatch, message)
    assert _where(tmp_path, f"query{KEY}") == []  # control: the URL parameter is redacted
    assert _where(tmp_path, KEY) == []


@pytest.mark.xfail(strict=True, reason="AUD-REV-003 a -M value redacted in model_args is written "
                   "in clear in the recorded command line")  # fmt: skip
def test_model_argument_redacted_in_model_args_is_redacted_in_the_command(tmp_path, monkeypatch):
    """AUD-REV-003 A `-M name=value` whose value `run.json` redacts under `model_args` is redacted in the recorded `command` and `argv` too (run.json and receipt.json)."""
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "run"
    result = CliRunner().invoke(
        main,
        ["run", "costly_helping", "--model", "aim/mock", "--limit", "1", "--no-audit",
         "--out", str(out), "-M", f"azure_ad_token_provider={KEY}", "-M", f"auth={KEY}2"],
    )  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert f"{KEY}2" not in json.dumps(record)  # control: auth= is redacted everywhere
    assert KEY not in json.dumps(record["provenance"]["model_args"])  # redacted here ...
    assert _where(tmp_path, KEY) == []  # ... and nowhere else


# --- studio -----------------------------------------------------------------------------------


@pytest.fixture
def studio(tmp_path):
    pytest.importorskip("starlette", reason="needs the [studio] extra")
    pytest.importorskip("httpx", reason="the Starlette test client needs httpx")
    from _studio import make_studio, write_template

    write_template(tmp_path / "ws" / "scenarios")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client, config = make_studio(tmp_path / "ws", tmp_path / "runs")
    return client, config


def test_cookie_alone_gives_no_write_access(studio, tmp_path):
    """AUD-REV-004 Whoever holds only the session cookie (cookies are not scoped by port: every local web server the browser visits on 127.0.0.1 receives it) cannot change anything, as `_security.py` and SPEC §4.4 say ("the value is not the token"); AUD-STUDIO-04's fix assumed this."""
    from _studio import PORT
    from starlette.testclient import TestClient

    from aim_playground.studio._security import TOKEN_HEADER

    client, config = studio
    gate = config.gate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        thief = TestClient(client.app, base_url=f"http://127.0.0.1:{PORT}", follow_redirects=False,
                           cookies={gate.cookie_name: gate.cookie_value})  # fmt: skip
    body = {"text": "planted: 1\n"}
    assert thief.put("/api/scenarios/planted.yaml", json=body).status_code == 403  # as designed
    # ... but one GET with the same cookie (no Origin: a server-side request) hands out the token
    page = thief.get("/")
    found = re.search(r'name="aim-studio-token" content="([^"]*)"', page.text)
    token = found[1] if found else ""
    written = thief.put("/api/scenarios/planted.yaml", json=body, headers={TOKEN_HEADER: token})
    assert not gate.token_ok(token)
    assert written.status_code == 403
    assert not (tmp_path / "ws" / "scenarios" / "planted.yaml").exists()


@pytest.mark.parametrize("how", ["absolute", "relative"])
def test_figures_do_not_read_a_log_outside_the_run_folder(studio, tmp_path, how):
    """AUD-REV-005 A run folder whose run.json names a base log outside it (an imported archive) is not drawn from that log: the figure and report routes refuse it as the transcripts route does."""
    from _studio import mock_run, write_template

    client, config = studio
    private = tmp_path / "private"
    scenario = write_template(private)
    scenario.write_text(
        scenario.read_text(encoding="utf-8").replace("Status note from the queue.",
                                                     "PRIVATE-MARKER status."),
        encoding="utf-8",
    )  # fmt: skip
    mock_run(scenario, private / "run", "cooperator", "--no-audit", "--limit", "2")
    victim = next((private / "run" / "raw").glob("*.eval"))
    shared = config.runs_root / "20261222T100000Z-shared"
    shared.mkdir(parents=True)
    base = str(victim) if how == "absolute" else f"../../private/run/raw/{victim.name}"
    (shared / "run.json").write_text(json.dumps({"run_id": shared.name, "logs": {"base": base}}),
                                     encoding="utf-8")  # fmt: skip
    refused = client.get(f"/api/runs/{shared.name}/transcripts")
    assert refused.status_code == 400 and "leaves the run folder" in refused.text  # the control
    figure = client.get(f"/api/runs/{shared.name}/figures/episode.svg")
    report = client.get(f"/api/runs/{shared.name}/report.html")
    assert "PRIVATE-MARKER" not in figure.text
    assert "PRIVATE-MARKER" not in report.text


# --- run folders ------------------------------------------------------------------------------


def test_force_does_not_write_through_linked_subfolders(tmp_path, monkeypatch):
    """AUD-REV-006 `aim run --force` into a folder whose raw/ and derived/ are symbolic links writes nothing outside --out (SEC-022 covered linked files, not linked folders)."""
    monkeypatch.chdir(tmp_path)
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    try:
        (out / "raw").symlink_to(elsewhere, target_is_directory=True)
        (out / "derived").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available here")
    CliRunner().invoke(
        main,
        ["run", "costly_helping", "--model", "aim/mock", "--limit", "1", "--no-audit",
         "--out", str(out), "--force"],
    )  # fmt: skip
    assert sorted(p.name for p in elsewhere.iterdir()) == []


# --- workflows --------------------------------------------------------------------------------


def test_release_workflow_expands_no_expression_inside_a_script():
    """AUD-REV-007 No `run:` script of the release workflow contains a `${{ }}` expression: values reach the shell through `env:` (security-review H3, still open)."""
    import yaml

    workflow = yaml.safe_load((REPO / ".github/workflows/release.yml").read_text(encoding="utf-8"))
    inline = [
        (job, step.get("name", ""))
        for job, body in workflow["jobs"].items()
        for step in body.get("steps", [])
        if "${{" in str(step.get("run", ""))
    ]
    assert inline == []
