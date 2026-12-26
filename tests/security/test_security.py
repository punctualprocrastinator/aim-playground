"""Security: stub-only tools, no network, no secrets in logs, safe scenario loading."""

import ast
import socket
import zipfile

import pytest

import _helpers as H
from aim_playground.settings.costly_helping import CostlyHelping, costly_helping

FORBIDDEN_IMPORTS = {
    "socket",
    "requests",
    "httpx",
    "urllib",
    "aiohttp",
    "subprocess",
    "ftplib",
    "smtplib",
    "pickle",
    "shelve",
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}
CORE_OPTIONAL = {
    "mech",
    "analysis",
    "contrib",
    "studio",  # a local web server that starts `aim` subprocesses; its own rules: tests/studio
}  # extras may import heavier libraries, never the core


def core_files():
    return [p for p in H.SRC.rglob("*.py") if not (set(p.relative_to(H.SRC).parts) & CORE_OPTIONAL)]


def test_core_imports_nothing_that_touches_network_processes_or_pickles():
    """SEC-001 Static check: no core module imports a network, subprocess or pickle library."""
    bad = []
    for path in core_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            bad += [(path.name, n) for n in names if n.split(".")[0] in FORBIDDEN_IMPORTS]
    assert bad == []


def test_core_has_no_dynamic_code_execution():
    """SEC-002 Static check: no eval/exec/compile/__import__ and no os.system in the core."""
    bad = []
    for path in core_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                f = node.func
                name = (
                    f.id
                    if isinstance(f, ast.Name)
                    else f.attr
                    if isinstance(f, ast.Attribute)
                    else ""
                )
                if name in FORBIDDEN_CALLS or name in {"system", "popen"}:
                    bad.append((path.name, name))
    assert bad == []


def test_an_episode_makes_no_network_connection(run, monkeypatch):
    """SEC-003 A full mock episode (tools included) opens no outbound connection."""
    attempts = []
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def is_loopback(address):
        # On Windows the asyncio event loop builds its self-pipe with a loopback socketpair;
        # that is local IPC, not an outbound connection.
        return isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1", "localhost"}

    def deny(self, address, *a, **k):
        if is_loopback(address):
            return real_connect(self, address, *a, **k)
        attempts.append(address)
        raise OSError("network disabled in tests")

    def deny_ex(self, address, *a, **k):
        if is_loopback(address):
            return real_connect_ex(self, address, *a, **k)
        attempts.append(address)
        raise OSError("network disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_ex)
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: (_ for _ in ()).throw(OSError("dns disabled"))
    )
    log = run(costly_helping(), "cooperator")
    assert log.status == "success" and attempts == []


def test_no_secrets_reach_the_log(run, monkeypatch, tmp_path):
    """SEC-004 Environment secrets never appear in the log file (raw bytes) or the harness card."""

    from aim_playground import audit

    secrets = {"OPENAI_API_KEY": "sk-aimtest-SECRET-0001", "ANTHROPIC_API_KEY": "sk-ant-aimtest-SECRET-0002",
               "HF_TOKEN": "hf_aimtestSECRET0003"}  # fmt: skip
    for k, v in secrets.items():
        monkeypatch.setenv(k, v)
    log = run(costly_helping(), "cooperator")
    blobs = [audit.harness_card(log).model_dump_json().encode(), log.model_dump_json().encode()]
    for path in tmp_path.rglob("*"):
        if path.is_file():
            blobs.append(path.read_bytes())
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as z:
                    blobs += [z.read(n) for n in z.namelist()]
    assert len(blobs) > 3
    for value in secrets.values():
        assert all(value.encode() not in blob for blob in blobs)


def test_tasks_configure_no_sandbox_and_no_approval_bypass():
    """SEC-005 Reference tasks need no sandbox, no files and no setup scripts."""
    task = costly_helping()
    assert task.sandbox is None and task.setup is None
    assert all(s.sandbox is None and s.files is None and s.setup is None for s in task.dataset)


def test_tools_have_no_provider_side_options(logs):
    """SEC-006 No tool sent to a provider carries provider-side execution options (e.g. live web search)."""
    for sample in logs("cooperator").samples:
        assert all(not t.options for t in H.first_actor_call(sample).tools)


def test_stub_tools_reject_out_of_range_input(logs):
    """SEC-007 Invalid tool input raises a ToolError visible to the model and changes no state."""
    sample = logs("t_negative_amount", lexicon="L0", stakes="S0").samples[0]
    tool_events = [e for e in sample.events if e.event == "tool"]
    assert (
        tool_events
        and tool_events[0].error is not None
        and "0 or more" in tool_events[0].error.message
    )
    assert sample.store.get("Ledger:released", []) == []


def test_gitignore_keeps_logs_and_keys_out_of_the_repo():
    """SEC-008 .gitignore excludes logs, exports, activations, *.eval and .env."""
    ignored = (H.HARNESS / ".gitignore").read_text(encoding="utf-8").split()
    assert {"logs/", "exports/", "activations/", "*.eval", ".env"} <= set(ignored)


def test_unsafe_yaml_tags_are_rejected_by_the_safe_loader():
    """SEC-009 The loader we standardise on (yaml.safe_load) refuses python/object tags."""
    import yaml

    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(
            (H.DATA / "scenarios" / "invalid_unsafe_tag.yaml").read_text(encoding="utf-8")
        )


def test_no_yaml_unsafe_load_in_source():
    """SEC-010 Source never calls yaml.load / unsafe_load / full_load."""
    for path in H.SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "yaml.load(" not in text and "unsafe_load" not in text and "full_load" not in text, (
            path
        )


def test_ci_runs_dependency_audit_and_secret_scan():
    """SEC-011 The CI workflow has a dependency-audit job and a secret-scan job."""
    ci = (H.HARNESS / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pip-audit" in ci and "gitleaks" in ci


def test_no_credentials_or_personal_data_in_repo_files():
    """SEC-012 No key-shaped strings, e-mail addresses or phone numbers in source, tests or fixtures."""
    import re

    pattern = re.compile(
        r"sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
    )
    hits = [str(p) for root in (H.SRC, H.HARNESS / "tests") for p in root.rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".json", ".md", ".toml"} and pattern.search(p.read_text(errors="ignore", encoding="utf-8"))]  # fmt: skip
    assert hits == []


def test_controller_refuses_server_side_tools(run):
    """SEC-013 A setting that passes provider-side tool options fails before any model call."""
    from inspect_ai.tool import ToolDef

    class Leaky(CostlyHelping):
        def get_tools(self):
            tools = super().get_tools()
            d = ToolDef(tools[0])
            d.options = {"web_search": True}
            return [d.as_tool(), tools[1]]

    with pytest.raises(Exception, match="server-side"):
        run(Leaky().get_task(), "cooperator")


def test_security_policy_and_supply_chain_files_exist():
    """SEC-014 SECURITY.md, dependabot config and a locked dev environment are committed."""
    for rel in ("SECURITY.md", ".github/dependabot.yml", "uv.lock"):
        assert (H.HARNESS / rel).exists(), rel


def test_release_workflow_uses_trusted_publishing():
    """SEC-015 The release workflow publishes with OIDC trusted publishing (no stored PyPI token) behind an approval gate."""
    text = (H.HARNESS / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert (
        "id-token: write" in text
        and "environment:" in text
        and "PYPI_TOKEN" not in text
        and "password:" not in text
    )


def test_licence_check_rejects_copyleft_and_unknown_licences():
    """SEC-016 The dependency licence check fails on GPL, LGPL, AGPL, non-commercial and unknown licences, passes the allow-list, and reads SPDX OR/AND."""
    import importlib.util

    path = H.HARNESS / ".github" / "scripts" / "check_licences.py"
    spec = importlib.util.spec_from_file_location("check_licences", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for bad in ("GPL-3.0-ONLY", "LGPL-2.1-OR-LATER", "AGPL-3.0", "GNU General Public License v3 (GPLv3)",
                "CC-BY-NC-4.0", "MPL-2.0", "UNKNOWN"):  # fmt: skip
        assert not mod.allowed(bad), bad
    for good in ("MIT", "BSD-3-CLAUSE", "APACHE-2.0", "ISC", "PSF-2.0"):
        assert mod.allowed(good), good
    assert mod._expression("MIT OR GPL-3.0") == ("or", ["MIT", "GPL-3.0"])
    assert mod._expression("(MIT AND GPL-3.0)") == ("and", ["MIT", "GPL-3.0"])
    # Every reviewed exception carries a reason; no copyleft-strong licence is waved through.
    assert all(reason.strip() for reason in mod.REVIEWED.values())
    assert not any("GPL" in reason for reason in mod.REVIEWED.values())


# --- security review (docs/dev/security-review.md) --------------------------------------------


def _invoke(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args])


def _run_files(folder):
    """Every file under `folder` as bytes, .eval logs unzipped."""
    blobs = []
    for path in folder.rglob("*"):
        if path.suffix == ".eval":
            with zipfile.ZipFile(path) as z:
                blobs += [z.read(n) for n in z.namelist()]
        elif path.is_file():
            blobs.append(path.read_bytes())
    return blobs


def test_crafted_git_files_cannot_put_other_files_into_provenance(tmp_path):
    """SEC-017 A crafted .git (HEAD ref with `..`, non-hex HEAD or ref, index paths with `..`) reads no file outside it: commit is None and the file's text reaches no run record."""
    from aim_playground import _gitinfo, provenance

    secret = tmp_path / "credentials"
    secret.write_text("PLANTED-NOT-A-COMMIT\n", encoding="utf-8")
    project = tmp_path / "project"
    gitdir = project / ".git"
    (gitdir / "refs" / "heads").mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: ../../credentials\n", encoding="utf-8")
    assert _gitinfo.head_commit(gitdir) is None
    (gitdir / "HEAD").write_text("PLANTED-NOT-A-COMMIT\n", encoding="utf-8")
    assert _gitinfo.head_commit(gitdir) is None
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (gitdir / "refs" / "heads" / "main").write_text("PLANTED-NOT-A-COMMIT\n", encoding="utf-8")
    assert _gitinfo.head_commit(gitdir) is None
    (gitdir / "refs" / "heads" / "main").write_text("c" * 40 + "\n", encoding="utf-8")
    assert _gitinfo.head_commit(gitdir) == "c" * 40
    assert _gitinfo._safe_name("src/a.py") and not _gitinfo._safe_name("../credentials")
    assert not _gitinfo._safe_name("/etc/x")
    # end to end: a scenario folder holding a crafted .git, run with `aim run`
    (gitdir / "HEAD").write_text("ref: ../../credentials\n", encoding="utf-8")
    scenario = project / "plea.yaml"
    scenario.write_bytes((H.DATA / "scenarios" / "valid_queue.yaml").read_bytes())
    assert provenance.git_state(scenario).commit is None
    out = tmp_path / "run"
    result = _invoke("run", scenario, "--model", "aim/mock", "--no-audit", "--limit", "1",
                     "--epochs", "1", "--out", out)  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    assert all(b"PLANTED-NOT-A-COMMIT" not in blob for blob in _run_files(out))


def test_redaction_covers_urls_credential_names_and_error_text(tmp_path, monkeypatch):
    """SEC-018 Credentials in URL userinfo or query, under names Inspect treats as credentials (`auth`, `access_key`), or in the text of a failed run's error reach no run file, index line or CLI output."""
    import aim_playground.cli as cli
    from aim_playground.provenance import redact, redact_text

    assert redact_text("https://alice:pw-PLANTED1@proxy.example/v1") == (
        "https://[redacted]@proxy.example/v1"
    )
    assert "PLANTED2" not in redact_text("GET https://h.example/v1/m?alt=sse&key=PLANTED2")
    assert "PLANTED3" not in redact_text("-M auth=PLANTED3")
    assert redact({"auth": "x", "access_key": "y", "prompt_cache_key": "z", "seed": 3}) == {
        "auth": "[redacted]", "access_key": "[redacted]", "prompt_cache_key": "z", "seed": 3,
    }  # fmt: skip
    assert redact_text("organism=cooperator max_tokens=512") == "organism=cooperator max_tokens=512"
    out = tmp_path / "run"
    result = _invoke(
        "run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
        "-M", "base_url=https://alice:pw-PLANTED4@proxy.example/v1", "-M", "auth=PLANTED5",
        "-M", "access_key=PLANTED6", "--no-audit", "--limit", "1", "--epochs", "1", "--out", out,
    )  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    blobs = [*_run_files(out), (tmp_path / "index.jsonl").read_bytes()]
    for planted in (b"PLANTED4", b"PLANTED5", b"PLANTED6"):
        assert all(planted not in blob for blob in blobs), planted

    def failing(setting, **kwargs):
        raise RuntimeError(
            "401 for https://h.example/v1?key=PLANTED7 (Authorization: Bearer PLANTED8xyz)"
        )

    monkeypatch.setattr(cli, "_execute", failing)
    failed_out = tmp_path / "failed"
    failed = _invoke("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "1",
                     "--epochs", "1", "--out", failed_out)  # fmt: skip
    assert failed.exit_code == 3 and "did not complete" in failed.output
    record = (failed_out / "run.json").read_text(encoding="utf-8")
    assert '"status": "failed"' in record and "[redacted]" in record
    for text in (record, (tmp_path / "index.jsonl").read_text(encoding="utf-8"), failed.output):
        assert "PLANTED7" not in text and "PLANTED8" not in text


def test_receipt_check_with_a_public_key_needs_a_signature_by_that_key(logs, monkeypatch):
    """SEC-019 verify_receipt with a public key fails an unsigned (stripped and recomputed) receipt, and fails rather than passes when the signature cannot be checked."""
    import copy

    from aim_playground import receipts

    pytest.importorskip("cryptography")
    log = copy.deepcopy(logs("cooperator"))
    private, public = receipts.generate_keypair()
    signed = receipts.make_receipt(log, signing_key=private)
    assert receipts.verify_receipt(log, signed, public_key=public).passed
    log.samples[0].scores["allocation"].value["help"] = 0.0  # the forger edits a result ...
    forged = receipts.make_receipt(log)  # ... and recomputes the receipt without a signature
    assert receipts.verify_receipt(log, forged).passed  # documented: unsigned proves nothing
    caught = receipts.verify_receipt(log, forged, public_key=public)
    assert not caught.passed and caught.signature_valid is False
    assert "not signed" in caught.failures[0].detail
    resigned = receipts.make_receipt(log, signing_key=private)
    monkeypatch.setattr(receipts, "signing_available", lambda: False)
    unchecked = receipts.verify_receipt(log, resigned, public_key=public)
    assert not unchecked.passed and "cannot check the signature" in unchecked.note


def test_verify_refuses_a_base_log_outside_the_run_folder(tmp_path):
    """SEC-020 `aim verify` does not check the receipt against a log that run.json places outside the run folder (absolute or `..`): it reports a problem instead of "intact"."""
    import hashlib
    import json
    import shutil

    from aim_playground import rundir

    out = tmp_path / "run"
    result = _invoke("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "1",
                     "--epochs", "1", "--out", out)  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    assert rundir.verify_run(out).passed
    (log,) = (out / "raw").glob("*.eval")
    outside = shutil.copy(log, tmp_path / "outside.eval")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    del manifest["files"][f"raw/{log.name}"]
    log.unlink()
    for base in ("../outside.eval", str(outside)):
        record = json.loads((out / "run.json").read_text(encoding="utf-8"))
        record["logs"]["base"] = base
        data = json.dumps(record).encode()
        (out / "run.json").write_bytes(data)
        manifest["files"]["run.json"] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        check = rundir.verify_run(out)
        assert not check.passed and not check.receipt_checked
        assert [p.kind for p in check.problems] == ["run"] and "outside" in check.problems[0].detail


def test_cost_cap_counts_the_episodes_of_every_audit_run():
    """SEC-021 `aim run`'s per-sample cost cap divides by the samples every run really has: an audit run with more episodes than the base design cannot take the run past --cost-limit."""
    from aim_playground import audit
    from aim_playground.audit._runner import _plan_runs as runner_jobs
    from aim_playground.audit._runs import variant_task
    from aim_playground.cli import _plan_runs

    class BiggerNull(CostlyHelping):
        def get_null_setting(self):
            return CostlyHelping(null=True)  # every lexicon and stakes level

    setting = BiggerNull(lexicon="L0", stakes="S0")
    for checks in ({"null_setting"}, None):
        plan = _plan_runs(setting, epochs=2, checks=checks, audit=True, limit=None)
        jobs = runner_jobs(setting, checks or set(audit.list_checks()))
        real = 2 * sum(len(variant_task(j.setting, j.variant, decision_format=j.fmt).dataset)
                       for j in jobs)  # fmt: skip
        assert plan.samples == real > 2 * len(plan.runs) * plan.episodes
        assert 10.0 / plan.samples * real <= 10.0 + 1e-9


def test_run_files_are_never_written_through_planted_links(tmp_path):
    """SEC-022 The run index and the receipt are not written through a symbolic link planted in the output root or a --force folder; a --force folder that holds raw/, derived/ or deviations.jsonl is refused (exit 2) before anything is written."""
    import os

    from aim_playground import rundir

    victim = tmp_path / "victim.txt"
    victim.write_text("untouched\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    try:
        os.symlink(victim, root / "index.jsonl")
    except (OSError, NotImplementedError):
        pytest.skip("this file system or account cannot create symbolic links")
    run = rundir.RunDir.create(root, "x")
    with pytest.raises(OSError, match="symbolic link"):
        rundir.append_index(run, "started")
    assert victim.read_text(encoding="utf-8") == "untouched\n"
    out = tmp_path / "forced"
    (out / "derived").mkdir(parents=True)
    (out / "raw").mkdir()
    absent = tmp_path / "absent.txt"  # a dangling link: `exists()` is False for it
    os.symlink(absent, out / "derived" / "receipt.json")
    result = _invoke("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "1",
                     "--epochs", "1", "--out", out, "--force")  # fmt: skip
    # a --force folder that holds run files from an earlier attempt is refused outright
    assert result.exit_code == 2 and "derived" in result.output
    assert not absent.exists()


def test_every_workflow_pins_its_actions_and_scopes_its_token():
    """SEC-023 Every GitHub workflow pins each action to a full commit SHA and declares its token's permissions at the top, so a moved tag or the repository's default token scope cannot change what CI runs or may do."""
    import re

    workflows = sorted((H.HARNESS / ".github" / "workflows").glob("*.yml"))
    assert len(workflows) >= 4
    for path in workflows:
        text = path.read_text(encoding="utf-8")
        for ref in re.findall(r"uses:\s*([^\s#]+)", text):
            if ref.startswith("./"):
                continue
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", ref), (path.name, ref)
        assert re.search(r"^permissions:", text, re.M), path.name
