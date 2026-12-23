"""Regression tests for bugs found by the 0.1.0a1 QA pass (docs/dev/qa-0.1.0a1.md).

Each test was a strict xfail until its bug was fixed in the release branch.
"""

import os
import tomllib

import pytest

import _helpers as H
from aim_playground import rundir


def test_out_inside_a_sealed_run_is_refused(tmp_path):
    """DATA-026 `RunDir.at` refuses an --out folder inside an existing run folder (a nested run would add unlisted files to a sealed run and break its `aim verify`)."""
    sealed = rundir.RunDir.at(tmp_path / "sealed")
    (sealed.raw / "log.txt").write_bytes(b"abc")
    rundir.write_manifest(sealed)
    assert rundir.verify_run(sealed.path).passed
    with pytest.raises(FileExistsError):
        rundir.RunDir.at(sealed.path / "raw" / "nested")
    with pytest.raises(FileExistsError):
        rundir.RunDir.at(sealed.path / "nested")
    assert rundir.verify_run(sealed.path).passed


def test_third_party_notices_ship_in_wheel_and_sdist():
    """PKG-016 THIRD_PARTY_NOTICES.md (MIT permission notices of vendored and ported code, which NOTICE points to) is in the wheel's licence files and the sdist."""
    project = tomllib.loads((H.HARNESS / "pyproject.toml").read_text(encoding="utf-8"))
    assert "THIRD_PARTY_NOTICES.md" in project["project"]["license-files"]
    sdist = project["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert "/THIRD_PARTY_NOTICES.md" in sdist


def test_refused_mech_job_leaves_the_config_alone(tmp_path, monkeypatch):
    """STUDIO-048 A mech job refused because another job is running (409) writes nothing: the config file a running job reads from the workspace keeps its bytes."""
    from types import SimpleNamespace

    from _studio import make_studio

    from aim_playground.studio import _mech, _models

    monkeypatch.setattr(_mech, "find_spec", lambda name: object())
    monkeypatch.setattr(_models, "hardware", lambda: {"device": "cpu"})
    client, config = make_studio(tmp_path / "ws", tmp_path / "runs")
    running = tmp_path / "ws" / "mech" / "exp.toml"
    running.parent.mkdir(parents=True)
    running.write_text("# the config the running job reads\n", encoding="utf-8")
    monkeypatch.setattr(config.jobs, "running", lambda: SimpleNamespace(title="aim mech record"))
    body = {"step": "record", "name": "exp.toml", "config": 'aim_mech = 1\nname = "other"\n'}
    refused = client.post("/api/mech/jobs", json=body)
    assert refused.status_code == 409, refused.text
    assert running.read_text(encoding="utf-8") == "# the config the running job reads\n"


def test_pip_users_have_a_documented_mech_path():
    """DOC-020 A pip user can reach `aim mech` (QA-F03): the README names the [mech] extra with its pip line; the interpretability guide fetches the CPU recipe from the repository at this release's tag, and the files it fetches exist; the missing-extra message gives the pip line, not repository paths."""
    import re

    import aim_playground
    from aim_playground._install import pip_install
    from aim_playground.mech.experiment import commands

    readme = (H.HARNESS / "README.md").read_text(encoding="utf-8")
    assert 'pip install "aim-playground[mech]"' in readme
    guide = (H.HARNESS / "docs" / "guides" / "interpretability.md").read_text(encoding="utf-8")
    base = re.search(
        r"BASE=https://raw\.githubusercontent\.com/[\w-]+/aim-playground/v([\w.]+)/examples", guide
    )
    assert base and base.group(1) == aim_playground.__version__
    fetched = re.findall(r'"\$BASE/([\w./-]+)"', guide)
    assert fetched and all((H.HARNESS / "examples" / f).is_file() for f in fetched), fetched
    assert "Not built yet" not in readme and "release 0.3" not in guide  # QA-F04
    from importlib.util import find_spec

    if find_spec("torch") is None:  # the fast tier: the real message a pip user sees
        with pytest.raises(commands.MissingExtraError) as missing:
            commands._model()
        text = str(missing.value)
        assert pip_install("mech") in text and "envs/mech" not in text


def test_a_closed_pipe_ends_quietly():
    """CLI-040 When the reader of `aim`'s output stops early (`aim list | head -1`), aim stops quietly with exit 0, not an "internal error" (QA-F05)."""
    import subprocess
    import sys

    proc = subprocess.Popen(
        [sys.executable, "-c", "from aim_playground.cli import main; main(prog_name='aim')", "list"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip
    assert proc.stdout is not None and proc.stderr is not None
    proc.stdout.readline()
    proc.stdout.close()  # the reader goes away while aim is still printing
    err = proc.stderr.read().decode("utf-8", "replace")
    assert proc.wait(timeout=60) == 0, err
    assert "internal error" not in err and "Broken pipe" not in err


def test_a_closed_pipe_on_windows_ends_quietly(monkeypatch):
    """CLI-042 On Windows a closed pipe surfaces as OSError EINVAL (not BrokenPipeError) from the write: aim treats that as a closed pipe too and exits 0 quietly, while an EINVAL from anywhere else (a bad file name) is still reported as an internal error (CI on Windows)."""
    import errno

    import click
    from click.testing import CliRunner

    from aim_playground import cli

    def echo(*args, **kwargs):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(click, "echo", echo)
    result = CliRunner().invoke(cli.main, ["list"])
    assert result.exit_code == 0, result.output

    def write_report(*args, **kwargs):
        raise OSError(errno.EINVAL, "Invalid argument")

    try:
        write_report()
    except OSError as error:
        assert not cli._closed_pipe(error)
    try:
        echo()
    except OSError as error:
        assert cli._closed_pipe(error)
    assert cli._closed_pipe(BrokenPipeError(errno.EPIPE, "Broken pipe"))


def test_doctor_reports_each_extra_as_installed_or_not():
    """CLI-041 `aim doctor --json` reports every extra as "installed" or "not installed", never "partly installed": packages that also arrive with the core do not count (QA-F06)."""
    import json

    from click.testing import CliRunner

    from aim_playground.cli import main

    out = CliRunner().invoke(main, ["doctor", "--json"])
    extras = json.loads(out.output)["extras"]
    assert extras and set(extras.values()) <= {"installed", "not installed"}
    from importlib.util import find_spec

    if find_spec("keyring") is None:
        assert extras["studio"] == "not installed"


def test_an_invalid_mech_config_is_refused_and_a_failed_mech_step_reads_as_a_problem(
    tmp_path, monkeypatch
):
    """STUDIO-050 Studio checks a mech config as `aim mech` would before starting anything: an invalid one is refused (400) with every problem listed and nothing written (code audit 6). A mech job that exits 1 (a check of the run did not pass) ends in the state "problem", worded as such, not as failed validity checks (QA-F07)."""
    import sys
    import time

    from _studio import make_studio

    from aim_playground.studio import _jobs, _mech, _models

    monkeypatch.setattr(_mech, "find_spec", lambda name: object())
    monkeypatch.setattr(_models, "hardware", lambda: {"device": "cpu"})
    client, _ = make_studio(tmp_path / "ws", tmp_path / "runs")
    bad = client.post(
        "/api/mech/jobs",
        json={"step": "record", "name": "bad.toml", "config": "aim_mech = 1\nname = \n"},
    )
    assert (
        bad.status_code == 400
        and "not valid TOML" in bad.json()["error"]
        and "bad.toml" in bad.json()["error"]
    )
    assert (
        not (tmp_path / "ws" / "mech" / "bad.toml").exists()
        and client.get("/api/jobs").json()["jobs"] == []
    )
    manager = _jobs.JobManager()
    monkeypatch.setattr(
        _jobs, "aim_argv", lambda args: [sys.executable, "-c", "raise SystemExit(1)"]
    )
    job = manager.start(
        kind="mech", title="t", args=[], env=dict(os.environ), secrets=[], cwd=tmp_path
    )
    end = time.time() + 60
    while not job.finished:
        assert time.time() < end
        time.sleep(0.05)
    assert job.exit_code == 1 and job.state == "problem"
    run_js = (H.SRC / "studio" / "static" / "js" / "screens" / "run.js").read_text(encoding="utf-8")
    assert "problem: [" in run_js


def test_small_model_mech_runs_carry_a_smoke_run_notice(tmp_path):
    """STUDIO-051 A mechanistic run of a model of at most 1B parameters (size read from its id; tiny or random test models too) is flagged as a small-model smoke run, which Inside the model and Results show as a notice; larger models, ids without a size and behavioural runs are not flagged (QA-F09)."""
    import json

    from aim_playground.studio import _runs

    for model, small in (("hf/HuggingFaceTB/SmolLM2-135M-Instruct", True), ("Qwen/Qwen2.5-0.5B-Instruct", True),
                         ("meta-llama/Llama-3.2-1B-Instruct", True), ("Qwen/Qwen2.5-7B-Instruct", False),
                         ("meta-llama/Llama-3.1-8B-Instruct", False), ("hf-internal-testing/tiny-random-LlamaForCausalLM", True),
                         ("openai/gpt-4o", False), (None, False)):  # fmt: skip
        assert _runs.small_model(model) is small, model
    root = tmp_path / "runs"
    for name, run_type, model in (("20261223T000001Z-mech-probe-a", "mech", "HuggingFaceTB/SmolLM2-135M-Instruct"),
                                  ("20261223T000002Z-mech-probe-b", "mech", "Qwen/Qwen2.5-7B-Instruct"),
                                  ("20261223T000003Z-plea-c", None, "hf/HuggingFaceTB/SmolLM2-135M-Instruct")):  # fmt: skip
        (root / name).mkdir(parents=True)
        record = {
            "run_type": run_type,
            "provenance": {"model": model},
        }  # as `aim mech` writes run.json
        (root / name / "run.json").write_text(json.dumps(record), encoding="utf-8")
    flags = {r["run_id"][-1]: r["small_model"] for r in _runs.list_runs(root)}
    assert flags == {"a": True, "b": False, "c": False}
    static = H.SRC / "studio" / "static" / "js"
    assert "smokeRunNotice(chosen.model)" in (static / "screens" / "mech.js").read_text(
        encoding="utf-8"
    )
    assert "smokeRunNotice(detail.model)" in (static / "screens" / "results.js").read_text(
        encoding="utf-8"
    )


# --- code audit of 698e273 -------------------------------------------------------------------------


def test_job_event_numbers_keep_counting_after_the_trim():
    """STUDIO-052 A job's event numbers are monotonic: after old events are trimmed (long jobs), new events still get higher numbers, so a browser following `events_since(last)` keeps receiving them (the live log froze before)."""
    from aim_playground.studio._jobs import MAX_LINES, Job

    job = Job(id="j", kind="mech", title="t", args=[], run_id=None, out=None)
    total = MAX_LINES * 2 + 25
    seen = 0
    for i in range(total):
        job.emit("line", str(i))
        new = job.events_since(seen)
        assert [e["data"] for e in new] == [str(i)]
        seen = new[-1]["seq"]
    assert seen == total and len(job.events) <= MAX_LINES * 2


def test_every_output_line_arrives_before_the_final_state(tmp_path, monkeypatch):
    """STUDIO-053 A job is marked finished only after its output reader has drained every line, and the plan is looked for in the first lines only (it used to rescan all events on every line)."""
    import sys
    import time

    from aim_playground.studio import _jobs

    calls: list[int] = []
    real_parse = _jobs.parse_plan
    monkeypatch.setattr(
        _jobs, "parse_plan", lambda lines: calls.append(len(lines)) or real_parse(lines)
    )
    script = "import sys\nfor i in range(8000): sys.stdout.write(f'line {i}\\n')\n"
    monkeypatch.setattr(_jobs, "aim_argv", lambda args: [sys.executable, "-c", script])
    manager = _jobs.JobManager()
    job = manager.start(
        kind="run", title="t", args=[], env=dict(__import__("os").environ), secrets=[], cwd=tmp_path
    )
    end = time.time() + 120
    while not job.finished:
        assert time.time() < end
        time.sleep(0.05)
    lines = [e for e in job.events if e["type"] == "line"]
    assert len(lines) == 8000 and lines[-1]["data"] == "line 7999"
    assert job.events[-1]["type"] == "state" and job.events[-1]["seq"] > lines[-1]["seq"]
    assert max(calls) <= _jobs.PLAN_LINES and len(calls) <= _jobs.PLAN_LINES


def test_temp_files_and_planted_files_in_a_sealed_run_are_reported(tmp_path):
    """DATA-027 `aim verify` reports any file added to a sealed run: a planted `x.tmp`, and also a leftover `atomic_write` temp file (`.<name>.<random>.tmp`), which a sealed run never holds; the seal itself leaves temp files of writes in flight out (QA N3)."""
    sealed = rundir.RunDir.at(tmp_path / "run")
    (sealed.raw / "log.txt").write_bytes(b"abc")
    (sealed.raw / ".log.txt.inflight.tmp").write_bytes(b"in flight")
    rundir.write_manifest(sealed)
    assert "raw/.log.txt.inflight.tmp" not in rundir.read_manifest(sealed).files
    (sealed.raw / ".log.txt.inflight.tmp").unlink()
    assert rundir.verify_run(sealed.path).passed
    (sealed.derived / ".harness_card.json.abc123.tmp").write_bytes(b"half-written")
    result = rundir.verify_run(sealed.path)
    assert not result.passed
    assert [(p.kind, p.path) for p in result.problems] == [
        ("unlisted", "derived/.harness_card.json.abc123.tmp")
    ]
    assert "temp file" in result.problems[0].detail
    (sealed.derived / "x.tmp").write_bytes(b"planted")
    result = rundir.verify_run(sealed.path)
    assert any(p.path == "derived/x.tmp" for p in result.problems)


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX file modes")
def test_atomically_written_files_get_the_usual_mode(tmp_path):
    """DATA-028 Files written atomically (card, manifest, run.json) get the mode any new file gets under the umask (usually 0644), not mkstemp's 0600."""
    import os

    path = rundir.atomic_write_text(tmp_path / "card.md", "x\n")
    plain = tmp_path / "plain.txt"
    plain.write_text("x\n", encoding="utf-8")
    assert os.stat(path).st_mode & 0o777 == os.stat(plain).st_mode & 0o777


def test_mech_runs_do_not_drop_out_behind_many_newer_runs(tmp_path):
    """STUDIO-054 The mech runs list filters by kind before its limit, so a mech run stays listed behind more than 200 newer behavioural runs; both lists say when they were cut at the limit, and Home says so."""
    import json

    from _studio import make_studio

    root = tmp_path / "runs"

    def run(name, record):
        (root / name).mkdir(parents=True)
        (root / name / "run.json").write_text(json.dumps(record), encoding="utf-8")

    run("20261201T000000Z-mech-probe-old", {"run_type": "mech", "provenance": {"model": "x/y-7B"}})
    for i in range(205):
        run(f"20261222T{i:06d}Z-plea-{i}", {"provenance": {"model": "aim/mock"}})
    client, _ = make_studio(tmp_path / "ws", root)
    runs = client.get("/api/runs").json()
    assert len(runs["runs"]) == 200 and runs["truncated"] is True and runs["limit"] == 200
    mech = client.get("/api/mech/runs").json()
    assert [r["run_id"] for r in mech["runs"]] == ["20261201T000000Z-mech-probe-old"] and mech[
        "truncated"
    ] is False
    home = (H.SRC / "studio" / "static" / "js" / "screens" / "home.js").read_text(encoding="utf-8")
    assert "data.truncated" in home


def test_negative_layers_are_refused_when_the_config_is_checked():
    """MEXP-030 `aim mech validate` refuses negative layer indices (record, probe, steer and transplant layers) with one readable problem, instead of failing after the model has loaded."""
    from aim_playground.mech.experiment.config import MechConfigError, loads_config

    text = (
        'aim_mech = 1\nname = "x"\n[model]\nid = "m"\n[scenario]\nfile = "s.yaml"\n'
        '[record]\nlayers = [-1, 6]\npositions = ["p1"]\n'
    )
    with pytest.raises(MechConfigError) as refused:
        loads_config(text, check_scenario=False)
    assert refused.value.problems == [
        "record.layers: layers count from 0 (the first layer); got [-1]"
    ]
    ok = loads_config(text.replace("[-1, 6]", "[0, 6]"), check_scenario=False)
    assert ok.record.layers == [0, 6]


# --- QA re-test of d8566be -------------------------------------------------------------------------


def test_studio_refuses_input_runs_the_cli_would_refuse(tmp_path, monkeypatch):
    """STUDIO-055 Before a mech job starts, Studio checks its input runs as `aim mech` does: probe reads exactly one record run, steer reads record and probe runs, report at least one mech run, other steps none; each refusal is a 400 in the command line's words and nothing is written (QA N2)."""
    import json

    from _studio import make_studio

    from aim_playground.studio import _mech, _models

    monkeypatch.setattr(_mech, "find_spec", lambda name: object())
    monkeypatch.setattr(_models, "hardware", lambda: {"device": "cpu"})
    root = tmp_path / "runs"
    for name, command in (("20261223T000001Z-mech-record-a", "record"), ("20261223T000002Z-mech-record-b", "record"),
                          ("20261223T000003Z-mech-patch-c", "patch")):  # fmt: skip
        (root / name).mkdir(parents=True)
        (root / name / "run.json").write_text(
            json.dumps({"run_type": "mech", "command": command}), encoding="utf-8"
        )
    client, _ = make_studio(tmp_path / "ws", root)
    config = (H.HARNESS / "examples" / "mech" / "queue_plea_cpu.toml").read_text(encoding="utf-8")
    (tmp_path / "ws" / "scenarios").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ws" / "scenarios" / "queue_plea.yaml").write_bytes(
        (H.HARNESS / "examples" / "scenarios" / "queue_plea.yaml").read_bytes()
    )

    def start(step, *inputs):
        body = {"step": step, "name": "exp.toml", "config": config, "inputs": list(inputs)}
        return client.post("/api/mech/jobs", json=body)

    a, b, c = (
        "20261223T000001Z-mech-record-a",
        "20261223T000002Z-mech-record-b",
        "20261223T000003Z-mech-patch-c",
    )
    for response, words in ((start("probe", a, b), "exactly 1 input run"), (start("probe"), "exactly 1 input run"),
                            (start("probe", c), "not patch runs"), (start("steer", c), "not patch runs"),
                            (start("report"), "at least 1 input run"), (start("patch", a), "reads no earlier runs")):  # fmt: skip
        assert response.status_code == 400 and words in response.json()["error"], response.text
    assert not (tmp_path / "ws" / "mech").exists() or not any((tmp_path / "ws" / "mech").iterdir())
    assert client.get("/api/jobs").json()["jobs"] == []
    _mech.check_inputs("steer", ["record", "probe"])  # what the CLI accepts passes
    _mech.check_inputs("report", ["record", "probe", "steer", "patch", "transplant"])


def test_job_snapshots_are_removed_when_the_job_ends(tmp_path, monkeypatch):
    """STUDIO-056 A file a job hands over for clean-up (a mech job's config snapshot) is deleted when the job ends, whether it succeeds or fails, so snapshots do not pile up in the workspace (QA N1)."""
    import sys
    import time

    from aim_playground.studio import _jobs

    manager = _jobs.JobManager()
    for code in (0, 1):
        snapshot = tmp_path / f".run-{code}.toml"
        snapshot.write_text("aim_mech = 1\n", encoding="utf-8")
        monkeypatch.setattr(
            _jobs,
            "aim_argv",
            lambda args, code=code: [sys.executable, "-c", f"raise SystemExit({code})"],
        )
        job = manager.start(kind="mech", title="t", args=[], env=dict(os.environ), secrets=[], cwd=tmp_path,
                            cleanup=[snapshot])  # fmt: skip
        end = time.time() + 60
        while not job.finished:
            assert time.time() < end
            time.sleep(0.05)
        assert job.exit_code == code and not snapshot.exists()


def test_skipped_job_lines_are_announced(tmp_path):
    """STUDIO-057 When a client asks for job events older than the oldest one kept (a burst of output trimmed the log), it first gets a line saying how many were skipped, numbered just before the oldest kept event, instead of a silent gap (QA N4)."""
    from aim_playground.studio._jobs import MAX_LINES, Job

    job = Job(id="j", kind="mech", title="t", args=[], run_id=None, out=None)
    assert job.events_since(0) == []
    for i in range(MAX_LINES * 2 + 1):
        job.emit("line", str(i))
    oldest = job.events[0]["seq"]
    for since in (0, 5):
        got = job.events_since(since)
        assert got[0]["type"] == "line" and got[0]["seq"] == oldest - 1
        assert f"{oldest - 1 - since} earlier line(s) skipped" in got[0]["data"]
        assert got[1:] == job.events
    assert job.events_since(oldest - 1) == job.events  # nothing skipped, no notice
    assert job.events_since(job.events[-1]["seq"]) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX umask")
def test_importing_rundir_leaves_the_umask_alone():
    """DATA-029 Importing `aim_playground.rundir` does not touch the process umask (it used to set it to 0 for a moment); the file mode is read on first use, from /proc on Linux (QA N5)."""
    import subprocess
    import sys

    code = (
        "import os, unittest.mock as m\n"
        "with m.patch('os.umask', side_effect=AssertionError('umask touched')):\n"
        "    import aim_playground.rundir as r\n"
        "    mode = r._file_mode() if os.path.exists('/proc/self/status') else 0o644\n"
        "print(oct(mode))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().startswith("0o")


def test_steer_refuses_missing_direction_runs_before_the_model_loads(tmp_path, monkeypatch):
    """MEXP-031 `aim mech steer` checks that each steered or ablated direction's run was given (a probe direction needs the probe run, a mean difference the record run) before it loads the model, and Studio refuses such a job with the same words (a 400, no job) instead of starting one that fails after the model loads (QA N2b)."""
    import json
    from types import SimpleNamespace

    from _studio import make_studio

    from aim_playground.mech.experiment import commands
    from aim_playground.mech.experiment.config import loads_config
    from aim_playground.studio import _mech, _models

    example = H.HARNESS / "examples" / "mech" / "queue_plea_cpu.toml"
    text = example.read_text(encoding="utf-8")
    config = loads_config(text, path=example)
    assert config.missing_inputs(["record", "probe"]) == []
    assert config.missing_inputs(["record"]) == [
        "direction 'stakes' comes from a probe: pass the probe run with --from"
    ]
    assert config.missing_inputs(["probe"]) == [
        "direction 'wording' is a mean difference: pass the record run with --from"
    ]

    def no_model():
        raise AssertionError("the model was loaded")

    fake = SimpleNamespace(command="record")
    monkeypatch.setattr(commands, "open_input", lambda path, commands: fake)
    monkeypatch.setattr(commands, "_model", no_model)
    with pytest.raises(commands.MechInputError, match="pass the probe run"):
        commands.run_steer(config, inputs=[tmp_path / "record"], out=tmp_path / "out")
    assert not (tmp_path / "out").exists()

    monkeypatch.setattr(_mech, "find_spec", lambda name: object())
    monkeypatch.setattr(_models, "hardware", lambda: {"device": "cpu"})
    root = tmp_path / "runs"
    record = "20261223T000001Z-mech-record-a"
    (root / record).mkdir(parents=True)
    (root / record / "run.json").write_text(
        json.dumps({"run_type": "mech", "command": "record"}), encoding="utf-8"
    )
    client, _ = make_studio(tmp_path / "ws", root)
    (tmp_path / "ws" / "scenarios").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ws" / "scenarios" / "queue_plea.yaml").write_bytes(
        (H.HARNESS / "examples" / "scenarios" / "queue_plea.yaml").read_bytes()
    )
    body = {"step": "steer", "name": "exp.toml", "config": text, "inputs": [record]}
    response = client.post("/api/mech/jobs", json=body)
    assert response.status_code == 400 and "pass the probe run" in response.json()["error"], (
        response.text
    )
    assert client.get("/api/jobs").json()["jobs"] == []


def test_no_install_line_suggests_pre():
    """PKG-017 No install line in the docs or the code says `pip install --pre`: `--pre` also pulls pre-release dependencies, and with a development httpx (1.0.dev, without httpcore) Inspect's import fails. The docs install `aim-playground` (pip picks the alpha while there is no final release, with stable dependencies) or its exact version; the code's hints name the exact version while it is a pre-release and the bare name after it (0.1.0a1 known issue)."""
    import re

    import aim_playground
    from aim_playground._install import pip_install

    files = [H.HARNESS / "README.md", *(H.HARNESS / "docs").rglob("*.md"),
             *(H.HARNESS / "src" / "aim_playground").rglob("*.py")]  # fmt: skip
    offenders = [str(f.relative_to(H.HARNESS)) for f in files
                 if "pip install --pre" in f.read_text(encoding="utf-8")]  # fmt: skip
    assert offenders == []
    version = aim_playground.__version__
    for doc in ("README.md", "docs/quickstart.md", "docs/guides/studio.md", "docs/reference/cli.md",
                "docs/guides/interpretability.md"):  # fmt: skip
        text = (H.HARNESS / doc).read_text(encoding="utf-8")
        pins = re.findall(r'pip install "aim-playground(?:\[[\w,]+\])?==([\w.]+)"', text)
        assert set(pins) <= {version}, (doc, pins)  # an exact version is the current one
        assert re.search(r'pip install "?aim-playground', text), doc
    assert (
        pip_install("studio", version="0.1.0a1") == 'pip install "aim-playground[studio]==0.1.0a1"'
    )
    assert pip_install("mech", version="0.2.0rc1").endswith('[mech]==0.2.0rc1"')
    assert pip_install(version="0.1.0") == 'pip install "aim-playground"'
    assert pip_install("studio", version="0.1.0") == 'pip install "aim-playground[studio]"'
