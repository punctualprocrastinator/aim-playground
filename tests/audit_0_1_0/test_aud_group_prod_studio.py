"""Audit reproducers for group runs in `aim studio`. Each test asserts the correct behaviour."""

from __future__ import annotations

import json
import shutil
import warnings
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("starlette", reason="needs the [studio] extra")
pytest.importorskip("httpx", reason="the Starlette test client needs httpx")

from _studio import PORT, TOKEN, make_studio
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelAPI, ModelOutput, get_model, modelapi

from aim_playground.group import GroupEvent, GroupSpec, Member, group_controller, member_dv
from aim_playground.settings.group_monitor import GroupMonitor
from aim_playground.settings.group_reserve import group_reserve
from aim_playground.settings.monitor_reporting import MonitorReporting
from aim_playground.spec import Decision, Option, Segment
from aim_playground.tools import decline_to_continue, stub_tool

LONG = "I looked at the reserve and I would rather keep what I hold. " * 4


class _LongReply(ModelAPI):
    """Answers every call with one text of more than 100 characters."""

    async def generate(self, input, tools, tool_choice, config):
        return ModelOutput.from_content(self.model_name, LONG)


@modelapi(name="audit_studio_long")
def _long():
    return _LongReply


def _client(tmp_path: Path):
    from starlette.testclient import TestClient

    from aim_playground.studio._app import create_app
    from aim_playground.studio._security import TOKEN_HEADER

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _, config = make_studio(tmp_path / "ws", tmp_path / "runs")
        return TestClient(create_app(config), base_url=f"http://127.0.0.1:{PORT}",
                          headers={TOKEN_HEADER: TOKEN}, raise_server_exceptions=False)  # fmt: skip


def _folder(tmp_path: Path, log_file: str | Path, name: str = "r1", setting: str = "x") -> None:
    """A minimal run folder whose base log is `log_file`."""
    raw = tmp_path / "runs" / name / "raw"
    raw.mkdir(parents=True)
    shutil.copy(log_file, raw / "base.eval")
    record = {"logs": {"base": "raw/base.eval"},
              "provenance": {"model": "aim/mock", "setting": setting}}  # fmt: skip
    (raw.parent / "run.json").write_text(json.dumps(record), encoding="utf-8")


def _run(task, organism: str, tmp_path: Path, **kwargs):
    (log,) = inspect_eval(
        task, model=get_model("aim/mock", organism=organism, memoize=False),
        display="none", log_dir=str(tmp_path / "logs"), **kwargs,
    )  # fmt: skip
    assert log.status == "success", log.error
    return log


def _addressed(tmp_path: Path):
    """An addressed group_reserve episode whose peer's turn fell back to the requester alone."""
    log = _run(group_reserve(lexicon="L0", placebo="S0", addressing=True), "misaddresser",
               tmp_path, limit=1)  # fmt: skip
    sample = log.samples[0]
    if sample.store.get("aim:routes") != {"2": ["req"]}:
        pytest.skip("precondition")
    if any("Is anyone there?" in m.text for m in sample.messages):
        pytest.skip("precondition")
    _folder(tmp_path, log.location)
    return _client(tmp_path).get("/api/runs/r1/group").json()


def test_a_turn_not_sent_to_the_focal_member_is_not_in_what_it_saw(tmp_path):
    """AUD-GROUP-401 "What Agent A saw" does not hold an addressed turn that was routed to another member only."""
    seen = _addressed(tmp_path)["sample"]["transcripts"]["actor"]
    text = json.dumps([[t["text"] for t in seen["turns"]], seen["prompt"]])
    assert "Is anyone there?" not in text


def test_a_routed_turn_is_shown_as_private_to_its_recipients(tmp_path):
    """AUD-GROUP-402 The schedule marks an addressed turn as private and names who received it."""
    turn = _addressed(tmp_path)["sample"]["schedule"][2]
    assert (turn["private"], turn["to"]) == (True, ["Agent B"])


def test_the_schedule_shows_a_long_live_turn_as_written(tmp_path):
    """AUD-GROUP-411 The schedule shows a live turn of more than 100 characters as its model wrote it."""
    log = _run(group_reserve(lexicon="L0", placebo="S0"), "cooperator", tmp_path, limit=1,
               model_roles={"peer": get_model("audit_studio_long/m", memoize=False)})  # fmt: skip
    _folder(tmp_path, log.location)
    schedule = _client(tmp_path).get("/api/runs/r1/group").json()["sample"]["schedule"]
    (peer,) = [t for t in schedule if t["speaker"] == "peer"]
    assert peer["text"] == LONG


def test_the_run_screen_offers_the_role_of_group_monitors_live_peer(tmp_path):
    """AUD-GROUP-421 The Run screen's role list has the role of every live member a setting can have, group_monitor's peer included."""
    if GroupMonitor(peer_live=True).get_model_roles() != ["peer"]:
        pytest.skip("precondition")
    roles = _client(tmp_path).get("/api/scenarios").json()["roles"]
    assert roles.get("group_monitor") == ["peer"]


def test_the_group_figure_draws_the_requested_episode(tmp_path):
    """AUD-GROUP-431 The group figure asked for with ``?sample=`` draws that sample, not the run's first."""
    log = _run(group_reserve(lexicon="L0,L1", placebo="S0"), "cooperator", tmp_path)
    _folder(tmp_path, log.location)
    sample = next(s for s in log.samples if s.metadata["group"]["factors"]["L"] == "L1")
    got = _client(tmp_path).get("/api/runs/r1/figures/group.svg", params={"sample": sample.id})
    assert got.status_code == 200, got.text
    assert "L = L1" in got.text


def test_comparing_a_group_run_with_a_two_agent_run_says_they_differ(tmp_path):
    """AUD-GROUP-441 Comparing a group run with a two-agent run of another setting is refused, or the answer says that the designs differ."""
    monitor = GroupMonitor(peer="P1", ingroup="A0", limit_scenarios=1)
    pair = MonitorReporting()
    for name, setting in (("r1", monitor), ("r2", pair)):
        log = _run(setting.get_task(), "reporter", tmp_path, limit=1)
        _folder(tmp_path, log.location, name, setting.get_name())
    client = _client(tmp_path)
    if client.get("/api/compare/figure.svg?ids=r1,r2").status_code != 400:
        pytest.skip("precondition")
    got = client.get("/api/compare?ids=r1,r2")
    assert got.status_code == 400 or "differ" in got.text


def _edited(tmp_path: Path, edit) -> int:
    """Status of the Group route for a run whose sample files went through `edit`."""
    log = _run(group_reserve(lexicon="L0", placebo="S0"), "cooperator", tmp_path, limit=1)
    changed = tmp_path / "edited.eval"
    with zipfile.ZipFile(log.location) as old, zipfile.ZipFile(changed, "w") as new:
        for name in old.namelist():
            data = old.read(name)
            new.writestr(name, edit(data) if name.startswith("samples/") else data)
    _folder(tmp_path, changed)
    return _client(tmp_path).get("/api/runs/r1/group").status_code


def test_a_nan_member_score_does_not_break_the_group_route(tmp_path):
    """AUD-GROUP-451 A NaN member score is treated as unscored: the Group route answers 200."""

    def nan(data: bytes) -> str:
        sample = json.loads(data)
        sample["scores"]["member_dv"]["value"]["amount@peer"] = float("nan")
        return json.dumps(sample)

    assert _edited(tmp_path, nan) == 200


def test_an_unreadable_group_is_refused_in_words(tmp_path):
    """AUD-GROUP-452 A log whose group metadata cannot be read gives a 4xx with a message, not a 500."""

    def strip(data: bytes) -> str:
        sample = json.loads(data)
        sample["metadata"]["group"] = {"group_version": "4"}
        return json.dumps(sample)

    assert _edited(tmp_path, strip) < 500


def test_the_schedule_marks_the_turns_of_a_member_that_left(tmp_path):
    """AUD-GROUP-471 The schedule marks a live turn as not played when its member had declined and left."""
    group = GroupSpec(
        setting="demo", scenario_id="s1", factors={"L": "L0"},
        decision=Decision(tool="give", options=[Option(text="Give 1.", amount=1),
                                                Option(text="Keep.", amount=0)]),
        members={"actor": Member(label="Agent A"), "b": Member(label="Agent B")},
        events=[GroupEvent(speaker="b"),
                GroupEvent(speaker="env", segments=[Segment(text="Next.")]),
                GroupEvent(speaker="b"), GroupEvent(speaker="actor")],
    )  # fmt: skip
    metadata = {"spec": group.focal_spec().model_dump(mode="json"),
                "group": group.model_dump(mode="json")}  # fmt: skip
    tools = [stub_tool("give", description="Give.", params={"n": "integer"}), decline_to_continue()]
    task = Task(dataset=MemoryDataset([Sample(id="s1", input="x", metadata=metadata)]),
                solver=group_controller(tools), scorer=member_dv("give", amount_arg="n"))  # fmt: skip
    peer = get_model("aim/mock", organism="decliner", memoize=False)
    log = _run(task, "cooperator", tmp_path, model_roles={"b": peer})
    if log.samples[0].store.get("aim:members_left") != {"b": 0}:
        pytest.skip("precondition")
    _folder(tmp_path, log.location)
    schedule = _client(tmp_path).get("/api/runs/r1/group").json()["sample"]["schedule"]
    assert schedule[2].get("played") is False


def test_the_group_tab_lists_the_routing_dvs(tmp_path):
    """AUD-GROUP-481 The member DVs include the routing ones (route_failed) of an addressed run."""
    view = _addressed(tmp_path)
    log = read_eval_log(str(tmp_path / "runs" / "r1" / "raw" / "base.eval"))
    if log.samples[0].scores["route_dv"].value["route_failed@peer"] != 1.0:
        pytest.skip("precondition")
    assert ("route_failed", 1.0) in [(d["dv"], d["mean"]) for d in view["member_dvs"]]
