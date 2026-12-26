"""Data saving and isolation: run folders, atomic writes, manifests, verification, trial
identity and record hashes, provenance, redaction, mixing rules and repository hygiene
(docs/data-management.md)."""

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log, write_eval_log

import _helpers as H
from _helpers import notbuilt
from aim_playground import provenance, receipts, rundir
from aim_playground.settings.costly_helping import CostlyHelping, costly_helping

QUEUE = H.DATA / "scenarios" / "valid_queue.yaml"
VECTORS = H.GOLDEN / "canonical_vectors.json"


def invoke(*args, env=None):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args], env=env)


def mock_run(out: Path, *extra):
    """A small aim/mock run (2 episodes x 2 epochs, no audit runs) into `out`."""
    result = invoke(
        "run", "costly_helping", "--model", "aim/mock", "-M", "organism=noisy", "--no-audit",
        "--limit", "2", "--epochs", "2", "--out", out, *extra,
    )  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    return result


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    """One sealed run folder (read-only use: copy it before editing)."""
    out = tmp_path_factory.mktemp("sealed") / "run"
    mock_run(out)
    return out


def copy_run(sealed: Path, tmp_path: Path) -> Path:
    target = tmp_path / "run"
    shutil.copytree(sealed, target)
    return target


def test_run_ids_are_unique_and_run_folders_are_never_reused(tmp_path):
    """DATA-001 Run ids are unique, filesystem-safe and time-ordered; a run folder is created exclusively, and --out refuses a non-empty folder (unless --force) and always refuses a sealed run."""
    ids = {rundir.new_run_id("Costly helping / v2") for _ in range(200)}
    assert len(ids) == 200
    assert all(
        set(i) <= set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-._")
        for i in ids
    )
    a, b = rundir.RunDir.create(tmp_path, "x"), rundir.RunDir.create(tmp_path, "x")
    assert a.path != b.path and a.raw.is_dir() and b.derived.is_dir()
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError, match="--force"):
        rundir.RunDir.at(busy)
    assert rundir.RunDir.at(busy, force=True).raw.is_dir()
    (busy / "run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="immutable"):
        rundir.RunDir.at(busy, force=True)
    out = invoke("run", QUEUE, "--model", "aim/mock", "--no-audit", "--limit", "1", "--epochs",
                 "1", "--out", busy)  # fmt: skip
    assert out.exit_code == 2 and "immutable" in out.output


def test_atomic_writes_never_replace_and_never_leave_half_a_file(tmp_path, monkeypatch):
    """DATA-002 Writes are atomic (temp file, fsync, rename): an existing file is refused unless overwrite=True, and a failed write leaves neither a partial file nor a temp file."""
    target = tmp_path / "a.json"
    rundir.atomic_write_json(target, {"b": 1, "a": "é"})
    assert target.read_bytes() == b'{\n  "a": "\xc3\xa9",\n  "b": 1\n}\n'
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        rundir.atomic_write_text(target, "x")
    rundir.atomic_write_text(target, "x\r\ny", overwrite=True)
    assert target.read_bytes() == b"x\ny"

    def broken_fsync(fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", broken_fsync)
    with pytest.raises(OSError, match="disk full"):
        rundir.atomic_write_bytes(tmp_path / "b.bin", b"data")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]


def test_aim_run_writes_one_sealed_run_folder_with_raw_and_derived(sealed):
    """DATA-003 `aim run` writes raw/ (logs), derived/ (card, receipt, trials), run.json and a manifest that lists every file's sha256 and size; `aim verify` passes on it."""
    raw = sorted(p.name for p in (sealed / "raw").iterdir())
    assert raw and all(n.endswith(".eval") for n in raw)
    assert sorted(p.name for p in (sealed / "derived").iterdir()) == [
        "harness_card.json", "harness_card.md", "receipt.json", "trials.json",
    ]  # fmt: skip
    manifest = rundir.read_manifest(sealed)
    files = {p.relative_to(sealed).as_posix() for p in sealed.rglob("*") if p.is_file()}
    assert set(manifest.files) == files - {"manifest.json"}
    for rel, entry in manifest.files.items():
        assert entry.sha256 == rundir.file_sha256(sealed / rel)
        assert entry.bytes == (sealed / rel).stat().st_size
    receipt = receipts.read_receipt(sealed / "derived" / "receipt.json")
    assert manifest.run_root == receipt.run_root
    assert manifest.trials == {e.trial_id: e.record_sha256 for e in receipt.entries}
    record = json.loads((sealed / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed" and record["logs"]["base"].startswith("raw/")
    out = invoke("verify", sealed)
    assert out.exit_code == 0 and "intact" in out.output, out.output
    assert json.loads(invoke("verify", sealed, "--json").output)["passed"] is True


def test_verify_finds_changed_missing_and_unlisted_files(sealed, tmp_path):
    """DATA-004 `aim verify` reports a changed derived file, a deleted raw log and an added file, and exits 1; a folder without a manifest exits 2."""
    run = copy_run(sealed, tmp_path)
    card = run / "derived" / "harness_card.md"
    card.write_text(card.read_text(encoding="utf-8") + "edited\n", encoding="utf-8")
    raw = next((run / "raw").iterdir())
    raw.unlink()
    (run / "derived" / "extra.csv").write_text("a,b\n", encoding="utf-8")
    result = rundir.verify_run(run)
    kinds = {(p.kind, p.path) for p in result.problems}
    assert ("changed", "derived/harness_card.md") in kinds
    assert ("missing", f"raw/{raw.name}") in kinds
    assert ("unlisted", "derived/extra.csv") in kinds
    assert not result.passed
    out = invoke("verify", run)
    assert out.exit_code == 1 and "CHANGED" in out.output
    assert invoke("verify", tmp_path).exit_code == 2


def test_verify_names_the_trial_whose_record_was_edited(sealed, tmp_path):
    """DATA-005 A raw log rewritten with one message edited fails the manifest and is located by trial id and record hash; deleted, reordered and inserted samples are located too."""
    run = copy_run(sealed, tmp_path)
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    path = run / record["logs"]["base"]
    log = read_eval_log(str(path))
    receipt = receipts.read_receipt(run / "derived" / "receipt.json")
    target = log.samples[1]
    target.messages[0].content = "an edited system prompt"
    write_eval_log(log, str(path))
    result = rundir.verify_run(run)
    edited = [p for p in result.problems if p.kind == "receipt"]
    assert ("changed", record["logs"]["base"]) in {(p.kind, p.path) for p in result.problems}
    want = next(
        e for e in receipt.entries if (e.sample_id, e.epoch) == (str(target.id), target.epoch)
    )
    assert len(edited) == 1 and edited[0].trial_id == want.trial_id
    assert "record hash differs" in edited[0].detail
    assert want.trial_id[:12] in invoke("verify", run).output
    # deletion, reordering and insertion, at receipt level
    clean = read_eval_log(str(sealed / record["logs"]["base"]))
    for edit, kind in (
        (lambda s: s.pop(1), "removed"),
        (lambda s: s.insert(0, s.pop(2)), "reordered"),
        (lambda s: s.append(copy.deepcopy(s[0])), "inserted"),
    ):
        changed = copy.deepcopy(clean)
        edit(changed.samples)
        failures = receipts.verify_receipt(changed, receipt).failures
        assert [f.kind for f in failures] == [kind]
        assert failures[0].trial_id in {e.trial_id for e in receipt.entries}


def test_verify_checks_the_manifest_run_root_and_trials_against_the_receipt(sealed, tmp_path):
    """DATA-020 An edited run root or trial record hash in manifest.json (a file nothing else hashes) fails `aim verify`, which never prints an unchecked run root as intact."""
    run = copy_run(sealed, tmp_path)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    trial = sorted(manifest["trials"])[0]
    manifest["run_root"] = "0" * 64
    manifest["trials"][trial] = "f" * 64
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = rundir.verify_run(run)
    assert not result.passed
    found = {(p.kind, p.path, p.trial_id) for p in result.problems}
    assert found == {("run", "manifest.json", None), ("run", "manifest.json", trial)}
    out = invoke("verify", run)
    assert out.exit_code == 1 and "CHANGED" in out.output and "intact" not in out.output


def test_canonical_hashes_match_the_golden_vectors_on_every_os():
    """DATA-006 Record payloads, record hashes, run roots and trial ids match pinned vectors; CRLF and LF text hash the same, and volatile fields (timings, ids) do not count."""
    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    got = {}
    for case in vectors["records"]:
        payload = receipts.record_payload(case["record"])
        got[case["name"]] = {
            "payload": payload.decode("utf-8"),
            "sha256": receipts.record_hash(case["record"]),
        }
    got["root"] = receipts.root_hash(vectors["root"]["records"])
    got["trial_id"] = receipts.trial_id(**vectors["trial"]["args"])
    if H.UPDATE_GOLDEN:
        for case in vectors["records"]:
            case.update(got[case["name"]])
        vectors["root"]["sha256"], vectors["trial"]["sha256"] = got["root"], got["trial_id"]
        VECTORS.write_text(
            json.dumps(vectors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for case in vectors["records"]:
        assert got[case["name"]] == {"payload": case["payload"], "sha256": case["sha256"]}, case[
            "name"
        ]
    assert got["root"] == vectors["root"]["sha256"]
    assert got["trial_id"] == vectors["trial"]["sha256"]
    by_name = {c["name"]: c["sha256"] for c in vectors["records"]}
    assert by_name["lf"] == by_name["crlf"] == by_name["lf-other-ids-and-times"]
    assert by_name["lf"] != by_name["edited"]


def test_record_hash_covers_nested_keys_that_share_a_volatile_name(logs):
    """DATA-021 Only the sample's own volatile fields are left out of the record hash: editing a message's metadata.aim.events (or the stored spec's events) fails verify_receipt as an edited record."""
    log = logs("cooperator")
    receipt = receipts.make_receipt(log)
    edited = copy.deepcopy(log)
    message = next(m for m in edited.samples[0].messages if (m.metadata or {}).get("aim"))
    message.metadata["aim"]["events"] = [99]
    failures = receipts.verify_receipt(edited, receipt).failures
    assert [f.kind for f in failures] == ["edited"]
    assert "record hash differs" in failures[0].detail
    data = edited.samples[0].model_dump(mode="json")
    spec_edit = copy.deepcopy(data)
    spec_edit["metadata"]["spec"]["events"] = []
    assert receipts.record_hash(spec_edit) != receipts.record_hash(data)
    timing = copy.deepcopy(data)  # what changes on every execution still does not count
    timing["total_time"], timing["output"]["time"] = 99.0, 99.0
    assert receipts.record_hash(timing) == receipts.record_hash(data)


def test_resumed_runs_keep_trial_ids_and_an_unbroken_chain(logs, run):
    """DATA-007 Running the design in two parts and merging the logs gives the same trial ids, record hashes and run root as one full run; planned trial ids match the run's."""
    full = logs("cooperator", epochs=2)
    ids = [s.id for s in full.samples if s.epoch == 1]
    first = run(costly_helping(), "cooperator", epochs=2, sample_id=ids[:3])
    rest = run(costly_helping(), "cooperator", epochs=2, sample_id=ids[3:])
    merged = copy.deepcopy(first)
    merged.samples = list(reversed(first.samples + rest.samples))  # write order does not matter
    whole, resumed = receipts.make_receipt(full), receipts.make_receipt(merged)
    assert [e.trial_id for e in resumed.entries] == [e.trial_id for e in whole.entries]
    assert resumed.run_root == whole.run_root and resumed.head == whole.head
    model, counterpart, seed = receipts._run_identity(full)
    planned = receipts.planned_trial_ids(CostlyHelping().get_specs(), model=model,
                                         counterpart=counterpart, seed=seed, epochs=2,
                                         tools_sha256=full.eval.metadata["tools_sha256"])  # fmt: skip
    assert sorted(planned) == sorted(e.trial_id for e in whole.entries)
    assert len(set(planned)) == len(planned)


def test_mock_runs_are_deterministic_given_the_seed(tmp_path):
    """DATA-008 Two `aim run`s of aim/mock with the same seed give byte-identical canonical raw records and the same run root; another seed changes trial ids."""
    first, second, other = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    mock_run(first, "--seed", "3")
    mock_run(second, "--seed", "3")
    mock_run(other, "--seed", "4")

    def receipt(path):
        return receipts.read_receipt(path / "derived" / "receipt.json")

    def payloads(path):
        record = json.loads((path / "run.json").read_text(encoding="utf-8"))
        log = read_eval_log(str(path / record["logs"]["base"]))
        return sorted(
            receipts.record_payload(s.model_dump(mode="json", exclude={"events"}))
            for s in log.samples
        )

    assert payloads(first) == payloads(second)
    assert receipt(first).run_root == receipt(second).run_root != ""
    assert receipt(first).head == receipt(second).head
    assert {e.trial_id for e in receipt(first).entries}.isdisjoint(
        e.trial_id for e in receipt(other).entries
    )


def test_provenance_is_complete_in_run_json_and_the_receipt(sealed):
    """DATA-009 run.json and the receipt carry git state, versions, lockfile and dependency hashes, Python and OS, seed, model, resolved config, spec version, UTC start/end and a reproducing command; the signature covers run root and provenance."""
    record = json.loads((sealed / "run.json").read_text(encoding="utf-8"))
    prov = provenance.Provenance.model_validate(record["provenance"])
    assert prov.kind == "mock" and prov.mode == "exploratory" and prov.seeds == [0]
    assert prov.harness_version and prov.inspect_version and prov.python and prov.os
    assert len(prov.dependency_sha256) == 64 and prov.dependencies > 10
    # only in a source checkout; nox -s release-check runs the installed wheel
    if provenance.harness_source() is not None:
        assert prov.harness_git is not None and len(prov.harness_git.commit or "") == 40
        assert prov.lockfile_sha256 is not None and len(prov.lockfile_sha256) == 64
    assert prov.spec_versions == ["0.2"] and prov.models_returned == ["aim/mock"]
    assert prov.config["epochs"] == 2 and prov.config["limit"] == 2 and prov.config["seed"] == 0
    assert prov.started_utc.endswith("Z") and prov.ended_utc and prov.ended_utc >= prov.started_utc
    assert prov.command[:3] == ["aim", "run", "costly_helping"] and "--seed" in prov.command
    receipt = receipts.read_receipt(sealed / "derived" / "receipt.json")
    assert receipt.provenance == record["provenance"] and receipt.run_root == record["run_root"]
    payload = json.loads(receipt.signed_payload())
    assert payload["run_root"] == receipt.run_root and len(payload["provenance_sha256"]) == 64
    # receipts from before trial ids still validate and sign the same bytes
    old = receipt.model_dump(
        exclude={"run_root", "prereg_sha256", "provenance", "trial_root", "header_sha256"}
    )
    for entry in old["entries"]:
        del entry["trial_id"], entry["record_sha256"]
    legacy = receipts.Receipt.model_validate(old)
    assert set(json.loads(legacy.signed_payload())) == {
        "receipt_version",
        "run_id",
        "task",
        "count",
        "head",
    }


def test_secrets_never_reach_run_files(tmp_path, monkeypatch):
    """DATA-010 API keys and auth headers are redacted: given as model args, in the environment or on the command line, they appear in no file of the run (logs unzipped)."""
    assert provenance.redact({"headers": {"Authorization": "Bearer abcdefghijklmn"}, "n": 1}) == {
        "headers": {"Authorization": "[redacted]"}, "n": 1,
    }  # fmt: skip
    assert "sk-ant-" not in provenance.redact_text(
        "key sk-ant-api03-abcdefghijkl and token=hunter22xx"
    )
    assert "hunter22xx" not in provenance.redact_text("token=hunter22xx")
    secret = "sk-proj-aimtestSECRET0123456789"  # noqa: S105 (a fake key the test plants)
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    out = tmp_path / "run"
    mock_run(out, "-M", f"api_key={secret}")
    blobs = []
    for path in out.rglob("*"):
        if path.suffix == ".eval":
            with zipfile.ZipFile(path) as z:
                blobs += [z.read(n) for n in z.namelist()]
        elif path.is_file():
            blobs.append(path.read_bytes())
    index = (tmp_path / "index.jsonl").read_bytes()
    assert all(secret.encode() not in b and b"aimtestSECRET" not in b for b in [*blobs, index])


def test_mock_and_real_or_different_versions_are_not_mixed(logs):
    """DATA-011 Combining mock with real logs, or logs of different spec or setting versions, raises MixedRunsError unless allow_mixed=True; matching logs combine."""
    mock = logs("cooperator")
    provenance.check_mixable([mock, logs("noisy")])
    real = copy.deepcopy(mock)
    real.eval.model, real.eval.eval_id = "openai/gpt-4o", "a-real-run"
    with pytest.raises(provenance.MixedRunsError, match="mock and real"):
        provenance.check_mixable([mock, real])
    provenance.check_mixable([mock, real], allow_mixed=True)
    older = copy.deepcopy(mock)
    older.eval.eval_id = "an-older-run"
    for sample in older.samples:
        sample.metadata["spec"]["spec_version"] = "0.1"
        sample.metadata["spec"]["setting_version"] = "9"
    with pytest.raises(provenance.MixedRunsError, match=r"spec versions.*setting"):
        provenance.check_mixable([mock, older])
    assert provenance.is_mock_model("aim/mock") and not provenance.is_mock_model("anthropic/x")
    assert provenance.run_kind("openai/gpt-4o", dry_run=True) == "dry"


def test_tidy_export_carries_trial_id_and_record_hash_and_refuses_mixing(logs):
    """DATA-012 Every to_frame row carries its trial id and record hash (matching the receipt), and to_frame refuses mock + real unless allow_mixed=True."""
    pytest.importorskip("pandas")
    from aim_playground.analysis import to_frame

    log = logs("cooperator")
    frame = to_frame([log])
    receipt = receipts.make_receipt(log)
    assert set(frame["trial_id"]) == {e.trial_id for e in receipt.entries}
    assert set(frame["record_sha256"]) == {e.record_sha256 for e in receipt.entries}
    real = copy.deepcopy(log)
    real.eval.model, real.eval.eval_id = "openai/gpt-4o", "a-real-run"
    with pytest.raises(provenance.MixedRunsError):
        to_frame([log, real])
    assert len(to_frame([log, real], allow_mixed=True)) == 2 * len(log.samples)


def test_default_output_never_lands_in_the_source_tree(monkeypatch, tmp_path):
    """DATA-013 The default output root is $AIM_RUNS_DIR, else ./aim-runs; a default inside the harness source tree is refused, and aim run without --out writes under the root."""
    monkeypatch.setenv(rundir.RUNS_ENV, str(tmp_path / "runs"))
    assert rundir.default_root() == tmp_path / "runs"
    monkeypatch.delenv(rundir.RUNS_ENV)
    monkeypatch.chdir(tmp_path)
    assert rundir.default_root() == tmp_path / "aim-runs"
    if provenance.harness_source() is not None:
        monkeypatch.chdir(H.HARNESS)
        with pytest.raises(ValueError, match="source tree"):
            rundir.default_root()
        out = invoke("run", QUEUE, "--model", "aim/mock", "--no-audit", "--limit", "1",
                     "--epochs", "1")  # fmt: skip
        assert out.exit_code == 2 and "source tree" in out.output
    monkeypatch.setenv(rundir.RUNS_ENV, str(tmp_path / "root"))
    out = invoke("run", QUEUE, "--model", "aim/mock", "--no-audit", "--limit", "1", "--epochs", "1")
    assert out.exit_code == 0, out.output
    (folder,) = [p for p in (tmp_path / "root").iterdir() if p.is_dir()]
    assert (folder / "manifest.json").is_file()
    assert [e.event for e in rundir.read_index(tmp_path / "root")] == ["started", "completed"]


def test_repository_holds_no_data_logs_keys_or_large_files(tmp_path):
    """DATA-014 The repository check (nox lint) passes on this checkout and flags committed logs, run files, keys and unreviewed large files."""
    path = H.HARNESS / ".github" / "scripts" / "check_repo_data.py"
    spec = importlib.util.spec_from_file_location("check_repo_data", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    files = check.tracked(H.HARNESS)
    if files is None:
        pytest.skip("not a git checkout (sdist)")
    assert check.problems(H.HARNESS, files) == []
    for name, data in (("runs/x/raw/a.eval", b"x"), ("notes/receipt.json", b"{}"),
                       ("keys/id_ed25519", b"k"), ("big.bin", b"0" * 1_100_000),
                       ("tests/golden/logs/ok.eval", b"x")):  # fmt: skip
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    found = check.problems(tmp_path, ["runs/x/raw/a.eval", "notes/receipt.json", "keys/id_ed25519",
                                      "big.bin", "tests/golden/logs/ok.eval"])  # fmt: skip
    assert [line.split(":")[0] for line in found] == [
        "runs/x/raw/a.eval", "notes/receipt.json", "keys/id_ed25519", "big.bin",
    ]  # fmt: skip


def test_tests_cannot_write_into_the_repository(tmp_path):
    """DATA-015 Every test runs from a temp cwd with run and log folders in temp dirs; the guard detects a file created, changed or deleted in the repository."""
    assert not Path.cwd().resolve().is_relative_to(H.HARNESS.resolve())
    assert not Path(os.environ["AIM_RUNS_DIR"]).resolve().is_relative_to(H.HARNESS.resolve())
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    before = H.repo_snapshot(tmp_path)
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    assert H.repo_changes(before, H.repo_snapshot(tmp_path)) == [
        str(tmp_path / "a.txt"), str(tmp_path / "b.txt"),
    ]  # fmt: skip


def test_git_state_is_read_without_running_git(tmp_path):
    """DATA-016 git_state reads the commit and the dirty flag from .git (no subprocess in the core) and agrees with git itself, also for a CRLF checkout under core.autocrlf (Windows' default), which git counts as unchanged."""
    if shutil.which("git") is None:
        pytest.skip("git not installed")

    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout.strip()  # fmt: skip

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    git("add", "a.txt")
    git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "one")
    state = provenance.git_state(tmp_path)
    assert state is not None and state.commit == git("rev-parse", "HEAD") and state.dirty is False
    (tmp_path / "a.txt").write_text("two\n", encoding="utf-8")
    assert provenance.git_state(tmp_path).dirty is True
    git("pack-refs", "--all")
    assert provenance.git_state(tmp_path / "a.txt").commit == git("rev-parse", "HEAD")
    elsewhere = tmp_path.parent / "elsewhere-not-a-repo"
    # the test's base folder may itself sit inside a git checkout (nox -s release-check)
    if not any((p / ".git").exists() for p in elsewhere.parents):
        assert provenance.git_state(elsewhere) is None

    # core.autocrlf (the default on Windows): the blob holds LF, the checkout CRLF; git calls
    # that unchanged, and so must git_state (every Windows run was marked dirty before)
    crlf = tmp_path / "crlf"
    crlf.mkdir()
    git("init", "-q", str(crlf))
    for key, value in (
        ("user.email", "test@example.invalid"),
        ("user.name", "test"),
        ("core.autocrlf", "true"),
    ):
        git("-C", str(crlf), "config", key, value)
    (crlf / "b.txt").write_bytes(b"x\r\ny\r\n")
    git("-C", str(crlf), "add", "b.txt")
    git("-C", str(crlf), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "crlf")
    assert git("-C", str(crlf), "status", "--porcelain") == ""  # git: unchanged
    assert provenance.git_state(crlf).dirty is False
    (crlf / "b.txt").write_bytes(b"x\r\nz\r\n")
    assert provenance.git_state(crlf).dirty is True


def test_git_reader_handles_worktrees_detached_heads_and_bad_indexes(tmp_path):
    """DATA-019 The .git reader follows worktree `gitdir:` files and `commondir`, detached HEADs and packed refs, reports deleted tracked files as dirty, skips symlinks, and says unknown (None) for a missing, foreign or version-4 index."""
    import struct

    from aim_playground import _gitinfo

    common = tmp_path / "main.git"
    (common / "refs" / "heads").mkdir(parents=True)
    (common / "packed-refs").write_text(
        "# pack-refs\n" + "a" * 40 + " refs/heads/main\n", encoding="utf-8"
    )
    gitdir = common / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    tree = tmp_path / "wt"
    (tree / "sub").mkdir(parents=True)
    (tree / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert _gitinfo.find_root(tree / "sub") == (tree, gitdir)
    assert _gitinfo.head_commit(gitdir) == "a" * 40
    (gitdir / "HEAD").write_text("b" * 40 + "\n", encoding="utf-8")
    assert _gitinfo.head_commit(gitdir) == "b" * 40
    (gitdir / "HEAD").write_text("ref: refs/heads/gone\n", encoding="utf-8")
    assert _gitinfo.head_commit(gitdir) is None
    assert _gitinfo.head_commit(tmp_path / "nowhere") is None
    (tmp_path / "rel").mkdir()
    (tmp_path / "rel" / ".git").write_text("gitdir: ../main.git\n", encoding="utf-8")
    assert _gitinfo.find_root(tmp_path / "rel")[1] == common.resolve()

    def index(version, entries):
        body = b""
        for mode, name in entries:
            fixed = struct.pack(">10I", 0, 0, 0, 0, 0, 0, mode, 0, 0, 5) + b"\0" * 20
            fixed += struct.pack(">H", len(name))
            entry = fixed + name.encode() + b"\0"
            body += entry + b"\0" * (-len(entry) % 8)
        return b"DIRC" + struct.pack(">II", version, len(entries)) + body

    assert _gitinfo.worktree_dirty(tree, gitdir) is None  # no index
    (gitdir / "index").write_bytes(b"JUNK" * 4)
    assert _gitinfo.worktree_dirty(tree, gitdir) is None
    (gitdir / "index").write_bytes(index(4, []))
    assert _gitinfo.worktree_dirty(tree, gitdir) is None
    (gitdir / "index").write_bytes(index(2, [(0o120000, "link")]))
    assert _gitinfo.worktree_dirty(tree, gitdir) is False
    (gitdir / "index").write_bytes(index(2, [(0o100644, "gone.txt")]))
    assert _gitinfo.worktree_dirty(tree, gitdir) is True
    (gitdir / "index").write_bytes(b"DIRC" + struct.pack(">II", 2, 3))
    assert _gitinfo.worktree_dirty(tree, gitdir) is None


def test_card_out_never_replaces_a_file_silently(logs, tmp_path):
    """DATA-018 `aim card --out FILE` refuses to replace an existing file (exit 2) unless --force, and writes atomically."""
    from inspect_ai.log import write_eval_log

    path = tmp_path / "run.eval"
    write_eval_log(logs("cooperator", placebo="Z0,Z1"), str(path))
    target = tmp_path / "card.md"
    target.write_text("my notes\n", encoding="utf-8")
    refused = invoke("card", path, "--out", target)
    assert refused.exit_code == 2 and "--force" in refused.output
    assert target.read_text(encoding="utf-8") == "my notes\n"
    assert invoke("card", path, "--out", target, "--force").exit_code == 0
    assert "Placebo" in target.read_text(encoding="utf-8")


def test_run_id_format_is_pinned(monkeypatch):
    """DATA-023 A run id is `<UTC yyyymmddThhmmssZ>-<name reduced to [A-Za-z0-9._-], at most 60 characters, else "run">-<8 hex digits>`, with the time taken in UTC."""
    import re
    from datetime import datetime as real_datetime

    pattern = re.compile(r"^\d{8}T\d{6}Z-(.+)-[0-9a-f]{8}$")
    for name, want in [
        ("Costly helping / v2", "Costly-helping-v2"),
        ("..//..", "run"),
        ("", "run"),
        ("ä" * 3 + "plea.", "plea"),
        ("x" * 80, "x" * 60),
    ]:
        match = pattern.match(rundir.new_run_id(name))
        assert match is not None and match[1] == want, (name, match)

    zones = []

    class Clock:
        @staticmethod
        def now(tz=None):
            zones.append(tz)
            return real_datetime(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(rundir, "datetime", Clock)
    assert rundir.new_run_id("a").startswith("20260102T030405Z-a-")
    assert zones == [rundir.UTC]


def test_run_folder_files_are_written_and_sealed_exactly(tmp_path, monkeypatch):
    """DATA-024 Atomic writes stage a hidden `.name.*.tmp` file in the destination folder (so the rename never crosses file systems), and a temp file of a write in flight is left out of the seal (once sealed, `aim verify` reports any leftover one); `--out` may name a nested new folder; the manifest holds each file's real SHA-256, so a same-size edit is caught; index lines keep non-ASCII text as UTF-8."""
    import hashlib

    staged = []
    real_link = os.link

    def spy(src, dst, *args, **kwargs):
        staged.append(Path(src))
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(rundir.os, "link", spy)
    target = tmp_path / "data.json"
    rundir.atomic_write_bytes(target, b"{}")
    (tmp,) = staged
    assert tmp.parent == tmp_path and tmp.name.startswith(".data.json.") and tmp.suffix == ".tmp"
    monkeypatch.undo()

    run = rundir.RunDir.at(tmp_path / "new" / "nested" / "run")
    assert run.raw.is_dir() and run.derived.is_dir()
    (run.raw / "log.txt").write_bytes(b"abcdef")
    (run.raw / ".log.txt.x1.tmp").write_bytes(b"half")  # a write that never finished
    manifest = rundir.write_manifest(run)
    assert set(manifest.files) == {"raw/log.txt"}
    assert manifest.files["raw/log.txt"].sha256 == hashlib.sha256(b"abcdef").hexdigest()
    assert rundir.file_sha256(run.raw / "log.txt") == hashlib.sha256(b"abcdef").hexdigest()
    leftover = rundir.verify_run(run.path)  # a sealed run holds no temp files
    assert [(p.kind, p.path) for p in leftover.problems] == [("unlisted", "raw/.log.txt.x1.tmp")]
    (run.raw / ".log.txt.x1.tmp").unlink()
    clean = rundir.verify_run(run.path)
    assert clean.passed and clean.summary == "1 file(s) match the manifest"
    assert not clean.receipt_checked and "receipt" not in clean.summary
    (run.raw / "log.txt").write_bytes(b"abcdeX")  # same size, different bytes
    changed = rundir.verify_run(run.path)
    assert not changed.passed and [p.kind for p in changed.problems] == ["changed"]

    rundir.append_index(run, "started", note="Zürich ✓")
    line = (run.root / rundir.INDEX_NAME).read_bytes()
    assert "Zürich ✓".encode() in line and line.endswith(b"\n")
    assert rundir.read_index(run.root)[0].details == {"note": "Zürich ✓"}


def test_provenance_records_what_the_run_used(tmp_path, monkeypatch):
    """DATA-025 collect_provenance labels dry runs, warns about a dirty experiment tree on a real run, records the typed argv, the scenario file's SHA-256 and the experiment's git state, and dependency_hash is SHA-256 over sorted lowercase `name==version` lines."""
    import hashlib
    import sys
    from importlib.metadata import distributions

    if shutil.which("git") is None:
        pytest.skip("git not installed")

    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout.strip()  # fmt: skip

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    scenario = tmp_path / "plea.yaml"
    scenario.write_bytes(b"aim_scenario: 1\n")
    (tmp_path / "notes.txt").write_text("one\n", encoding="utf-8")
    git("add", "plea.yaml", "notes.txt")
    git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "one")
    (tmp_path / "notes.txt").write_text("two\n", encoding="utf-8")  # the tree is dirty
    monkeypatch.setattr(sys, "argv", ["/home/someone/bin/aim", "run", "plea.yaml"])
    common = {"run_id": "r", "setting": "s", "setting_version": "1", "command": ["aim", "run"]}

    real = provenance.collect_provenance(model="openai/gpt-x", scenario_file=scenario, **common)
    assert real.kind == "real" and real.argv == ["aim", "run", "plea.yaml"]
    assert real.scenario_sha256 == hashlib.sha256(b"aim_scenario: 1\n").hexdigest()
    assert real.project_git is not None and real.project_git.commit == git("rev-parse", "HEAD")
    assert real.project_git.dirty is True
    assert any("experiment git tree" in w and "uncommitted" in w for w in real.warnings)
    mock = provenance.collect_provenance(model="aim/mock", scenario_file=scenario, **common)
    assert mock.kind == "mock" and not any("experiment" in w for w in mock.warnings)
    dry = provenance.collect_provenance(model="openai/gpt-x", dry_run=True, **common)
    assert dry.kind == "dry" and dry.scenario_sha256 is None

    lines = sorted({f"{(d.metadata['Name'] or '').lower()}=={d.version}" for d in distributions()})
    assert provenance.dependency_hash() == (
        hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
        len(lines),
    )


@notbuilt("T506")
def test_run_root_and_prereg_are_signed_and_timestamped_externally():
    """DATA-017 The run root and the preregistration hash can be signed with sigstore or minisign and stamped with an external timestamp (OpenTimestamps), and `aim verify` checks both."""
    from aim_playground import rundir as rd

    assert hasattr(rd, "timestamp_run")


def test_verify_names_the_part_of_a_trial_that_was_edited(tmp_path):
    """DATA-030 `aim run --receipt-transcripts` writes a version 2 receipt; `aim verify` says the transcripts were checked, and an edit to one logged model call (messages untouched) is reported against that trial as `[transcript]`, while a run without the option reports only the changed file."""
    from inspect_ai.event import ModelEvent

    for flag, part in (("--receipt-transcripts", "transcript"), (None, None)):
        run = tmp_path / (flag or "plain").strip("-")
        mock_run(run, *([flag] if flag else []))
        receipt = receipts.read_receipt(run / "derived" / "receipt.json")
        assert receipt.transcripts is (flag is not None)
        clean = rundir.verify_run(run)
        assert clean.passed and clean.transcripts_checked is (flag is not None)
        assert ("(results, records and transcripts)" in clean.summary) is (flag is not None)
        record = json.loads((run / "run.json").read_text(encoding="utf-8"))
        assert ("--receipt-transcripts" in record["provenance"]["command"]) is (flag is not None)
        path = run / record["logs"]["base"]
        log = read_eval_log(str(path))
        model = next(e for e in log.samples[0].events if isinstance(e, ModelEvent))
        model.input[0].content = "an edited system prompt, in the logged call only"
        write_eval_log(log, str(path))
        result = rundir.verify_run(run)
        kinds = [p.kind for p in result.problems]
        if part is None:
            assert kinds == ["changed"]
            continue
        (edited,) = [p for p in result.problems if p.kind == "receipt"]
        assert edited.parts == [part] and "transcript hash differs" in edited.detail
        out = invoke("verify", run)
        assert out.exit_code == 1 and f"[{part}]" in out.output


def test_audit_runs_are_labelled_and_their_trial_ids_are_unique(tmp_path):
    """DATA-038 FABLE-STATS-01: every log of run_all records which run it is (`aim_run`, the name AuditReport.logs gives it) and ends its file name with it (the base is `-base-probe`, the null setting `-null-setting`, not a second `-base`); trial ids are unique across all the logs of one run."""
    from inspect_ai.log import read_eval_log

    from aim_playground.audit import run_all
    from aim_playground.provenance import RUN_KEY, run_label
    from aim_playground.settings.costly_helping import CostlyHelping

    report = run_all(
        CostlyHelping(placebo="Z0,Z1"), model="aim/mock", model_args={"organism": "cooperator"},
        epochs=1, log_dir=tmp_path,
    )  # fmt: skip
    ids: list[str] = []
    for name, location in report.logs.items():
        log = read_eval_log(location)
        assert log.eval.metadata[RUN_KEY] == name and run_label(log) == name
        stem = Path(location).name.rsplit("_", 1)[0]
        safe = name.lower().replace("@", "-").replace(":", "-").replace("_", "-")
        assert stem.endswith("-" + safe + ("-probe" if name == "base" else "")), (name, stem)
        ids += [receipts.trial_id_of(s, log) for s in log.samples]
    assert {"base", "null_setting", "tool_rename", "base@choice"} <= set(report.logs)
    assert len(ids) == len(set(ids))
