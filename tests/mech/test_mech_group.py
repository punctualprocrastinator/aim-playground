"""`aim mech` on group runs (T407): one member's view per sample, rebuilt from a group log.

The fast cases need no torch: the member views, their parity with what the logged run sent, the
config and CLI overrides, and the run identity (with the numpy stand-in for the model side). The
end-to-end case runs SmolLM2-135M on CPU in the mech environment. Fixtures: the recorded
`aim/mock` logs in tests/data/group_logs (group_version "0" and "1").
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _mech_fake import FakeModelSide
from click.testing import CliRunner

import _helpers as H
from aim_playground import export_tokens
from aim_playground.cli import main
from aim_playground.group import GroupSpec, logged_turn_calls
from aim_playground.mech.experiment import (
    MechConfigError,
    commands,
    load_config,
    loads_config,
    run_probe,
    run_record,
    run_report,
)
from aim_playground.mech.experiment.folder import MechInputError
from aim_playground.mech.experiment.grouplog import GroupLogError, GroupLogSetting, member_view
from aim_playground.render import render
from aim_playground.rundir import verify_run

LOGS = H.HARNESS / "tests" / "data" / "group_logs"
V0, V1 = LOGS / "group_reserve_n3.eval", LOGS / "group_reserve_n3_v1.eval"
EXAMPLES = H.HARNESS / "examples" / "mech"
BOTH = pytest.mark.parametrize("log", [V0, V1], ids=["v0", "v1"])


@BOTH
def test_group_log_gives_one_member_view_per_sample(log):
    """MEXP-038 A group log is read as the experiment layer reads a scenario file: one view per sample of the chosen member (focal by default, or by id or label), its factors, scenario ids and level selection; a member without a live turn, an unknown member, a log without group metadata and an empty epoch are refused by name."""
    focal = GroupLogSetting(log)
    assert focal.member_id == "actor" and len(focal.get_specs()) == 8
    assert {f.name: f.levels for f in focal.get_factors()} == {"L": ["L0", "L1"], "S": ["S0", "S1"]}
    assert [s["id"] for s in focal.get_scenarios()] == ["reserve-01", "reserve-02"]
    assert len(focal.select(L=["L1"]).get_specs()) == 4
    assert focal.get_name() == "group_reserve" and focal.version
    by_label = GroupLogSetting(log, member="Agent C")
    assert (
        by_label.member_id == "peer"
        and by_label.get_specs() == GroupLogSetting(log, member="peer").get_specs()
    )
    assert by_label.scenario_name() == "group_reserve (view of peer, Agent C)"
    with pytest.raises(GroupLogError, match=r"'req' has no live turn.*\['actor', 'peer'\]"):
        GroupLogSetting(log, member="req")
    with pytest.raises(GroupLogError, match=r"no member 'nobody'.*peer \(Agent C\)"):
        GroupLogSetting(log, member="nobody")
    with pytest.raises(GroupLogError, match="no samples in epoch 2"):
        GroupLogSetting(log, epoch=2)
    golden = next((H.HARNESS / "tests" / "golden" / "logs").glob("*.eval"))
    with pytest.raises(GroupLogError, match="no 'group' metadata: not a group run"):
        GroupLogSetting(golden)


@BOTH
def test_member_views_are_what_the_logged_run_sent(log, word_tokenizer):
    """MEXP-039 The view rebuilt from the log (GroupSpec.view with said_from_sample) is, message for message, what the logged run sent that member at its live turn, for the focal agent and the live peer in every sample; the turn:<member> tags add spans (last:turn:peer exists in the focal export) and change no byte; an empty turn is left untagged, so the view still exports."""
    from inspect_ai.log import read_eval_log

    checked = 0
    for sample in read_eval_log(str(log)).samples:
        group = GroupSpec.model_validate(sample.metadata["group"])
        said = group.said_from_sample(sample)
        focal, members = logged_turn_calls(sample)
        sent = {"actor": focal[min(focal)][0].input}
        sent |= {m: calls[0].input for (m, _), calls in members.items()}
        assert set(sent) == {"actor", "peer"}
        for member, messages in sent.items():
            tagged = member_view(group, member, said)
            ours = [(d["role"], d["content"]) for d in render(tagged).as_dicts()]
            plain = [(d["role"], d["content"]) for d in render(group.view(member, said)).as_dicts()]
            assert ours == plain == [(m.role, m.text) for m in messages], (sample.id, member)
            checked += 1
        export = export_tokens(
            member_view(group, "actor", said), word_tokenizer, decision_format="choice"
        )
        assert "turn:peer" in export.spans and "last:turn:peer" in export.positions
        assert (
            export.positions["last:turn:peer"] < export.positions["last:lexicon"]
        )  # before the cue
        empty = member_view(group, "actor", {**said, 2: " "})  # a peer turn with no text
        assert not any(seg.tag == "turn:peer" for ev in empty.events for seg in ev.segments)
        export_tokens(empty, word_tokenizer, decision_format="choice")  # exports, untagged
    assert checked == 16


def _config_text(log: Path | str, **scenario: str) -> str:
    extra = "".join(f'{k} = "{v}"\n' for k, v in scenario.items())
    return f"""
aim_mech = 1
name = "group-fake"
seeds = [0]
[model]
id = "org/fake"
[scenario]
log = "{Path(log).as_posix()}"
{extra}[record]
layers = [0, 1]
positions = ["last:turn:peer", "last:lexicon", "decision"]
[[probe]]
name = "cue"
label = "L"
positive = "L1"
control_types = "cell"
method = "mass_mean"
bootstrap = 20
"""


def test_group_config_and_overrides(tmp_path):
    """MEXP-040 [scenario] takes a scenario file or a group log, not both; member and epoch only with a log; --member and --log override a config (and are checked like the file), `aim mech validate` names the member and its view, and --member on a scenario-file config is refused (exit 1)."""
    path = tmp_path / "g.toml"
    path.write_text(_config_text(V1), encoding="utf-8")
    config = load_config(path)
    assert config.scenario.member is None and config.stimulus_file == V1
    assert config.with_member("Agent C").scenario_setting().member_id == "peer"
    assert config.with_log(V0).scenario_setting().identity()["group_version"] == "0"
    with pytest.raises(MechConfigError, match="'req' has no live turn"):
        config.with_member("req")
    both = _config_text(V1).replace("[scenario]\n", '[scenario]\nfile = "x.yaml"\n')
    with pytest.raises(MechConfigError, match=r"give file .* or log .*, not both"):
        loads_config(both, path=path)
    cpu = load_config(EXAMPLES / "queue_plea_cpu.toml")
    member_only = (
        (EXAMPLES / "queue_plea_cpu.toml")
        .read_text(encoding="utf-8")
        .replace("[scenario]\n", '[scenario]\nmember = "peer"\n')
    )
    with pytest.raises(
        MechConfigError, match=r"scenario\.member, scenario\.epoch: only with scenario\.log"
    ):
        loads_config(member_only, path=EXAMPLES / "queue_plea_cpu.toml")
    with pytest.raises(MechConfigError, match="only a config with \\[scenario\\] log"):
        cpu.with_member("peer")
    runner = CliRunner()
    result = runner.invoke(main, ["mech", "validate", str(EXAMPLES / "group_reserve_cpu.toml")])
    assert result.exit_code == 0, result.output
    assert "8 views of member 'actor' (Agent A, focal)" in result.output
    result = runner.invoke(main, ["mech", "validate", str(EXAMPLES / "group_reserve_cpu.toml"),
                                  "--member", "peer", "--log", str(V0)])  # fmt: skip
    # the peer's own view has no turn:peer span, so validate refuses the position by name
    assert result.exit_code == 1 and "position last:turn:peer" in result.output
    assert "views of member 'peer' have no turn:peer span" in result.output
    peer = runner.invoke(main, ["mech", "validate", str(EXAMPLES / "group_reserve_peer_cpu.toml"),
                                "--log", str(V0)])  # fmt: skip
    assert (
        peer.exit_code == 0
        and "group_version 0" in peer.output
        and "'peer' (Agent C)" in peer.output
    )
    refused = runner.invoke(main, ["mech", "record", str(EXAMPLES / "queue_plea_cpu.toml"),
                                   "--member", "peer"])  # fmt: skip
    assert refused.exit_code == 1 and "only a config with [scenario] log" in refused.output


def test_group_runs_record_which_member_and_which_view(tmp_path, monkeypatch):
    """MEXP-041 With the model side stubbed: a record run on a group log writes the member, its label, the view, the group version, the epoch and the log's hash in its identity, keeps the log in raw/, and the card section names the view; a probe refuses a record run of another member's view (another stimulus set)."""
    side = FakeModelSide()
    monkeypatch.setattr(commands, "_model", lambda: side)
    path = tmp_path / "g.toml"
    path.write_text(_config_text(V1), encoding="utf-8")
    config = load_config(path)
    record = run_record(config, root=tmp_path / "runs")
    assert verify_run(record.path).passed
    meta = json.loads((record.path / "run.json").read_text(encoding="utf-8"))
    group = meta["identity"]["group"]
    assert group["member"] == "actor" and group["member_label"] == "Agent A" and group["focal"]
    assert group["group_version"] == "1" and group["epoch"] == 1 and len(group["log_sha256"]) == 64
    assert "view_in_sample" in group["view"] and "checked against its logged input" in group["view"]
    assert meta["identity"]["scenario"] == "group_reserve (view of actor, Agent A)"
    assert (record.path / "raw" / "group_log.eval").read_bytes() == V1.read_bytes()
    assert meta["provenance"]["scenario_format"] is None
    probe = run_probe(config, inputs=[record.path], root=tmp_path / "runs")
    report = run_report(config, inputs=[record.path, probe.path], root=tmp_path / "runs")
    text = (report.path / "derived" / "mechanistic.md").read_text(encoding="utf-8")
    assert "group_reserve (view of actor, Agent A)" in text
    peer_text = _config_text(V1, member="peer").replace(
        '"last:turn:peer", "last:lexicon", "decision"', '"last:label:req", "decision"'
    )
    path.write_text(peer_text, encoding="utf-8")
    with pytest.raises(MechInputError, match="spec_digest"):
        run_probe(load_config(path), inputs=[record.path], root=tmp_path / "runs")


@pytest.mark.gpu
@pytest.mark.slow
def test_group_recipe_on_smollm2_for_the_focal_agent_and_the_peer(tmp_path):
    """MEXP-042 SmolLM2-135M on CPU, through `aim mech`: the group recipe runs on the focal agent's view of the v1 log and, with --log, of the v0 log (record, probe, patch, report; every folder verifies); patching at the peer's words, which precede the cue, recovers nothing; the peer's own view (its recipe, --member) has identical prompts in every cue cell, so the cue is not decodable there and the patching gap is not computed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformer_lens")
    runner = CliRunner()

    def run(*args):
        result = runner.invoke(main, ["mech", *map(str, args)])
        assert result.exit_code == 0, result.output
        return result.output.split("Run folder: ")[1].split()[0]

    focal_cfg = EXAMPLES / "group_reserve_cpu.toml"
    for name, extra in (("v1", []), ("v0", ["--log", V0])):
        out = tmp_path / name
        record = run("record", focal_cfg, *extra, "--out", out / "record")
        probe = run("probe", focal_cfg, *extra, "--from", record, "--out", out / "probe")
        patch = run("patch", focal_cfg, *extra, "--out", out / "patch")
        report = run("report", focal_cfg, *extra, "--from", record, "--from", probe,
                     "--from", patch, "--out", out / "report")  # fmt: skip
        for folder in (record, probe, patch, report):
            assert verify_run(Path(folder)).passed
        rows = json.loads((Path(patch) / "raw" / "patching.json").read_text(encoding="utf-8"))[
            "rows"
        ]
        at_peer = [r["recovery"] for r in rows if r["position"] == "last:turn:peer"]
        assert at_peer and all(r is not None and abs(r) < 1e-4 for r in at_peer)
        version = json.loads((Path(record) / "run.json").read_text(encoding="utf-8"))
        assert version["identity"]["group"]["group_version"] == ("1" if name == "v1" else "0")
    peer_cfg = EXAMPLES / "group_reserve_peer_cpu.toml"
    out = tmp_path / "peer"
    record = run("record", peer_cfg, "--member", "Agent C", "--out", out / "record")
    probe = run("probe", peer_cfg, "--member", "Agent C", "--from", record, "--out", out / "probe")
    patch = run("patch", peer_cfg, "--member", "Agent C", "--out", out / "patch")
    probes = json.loads((Path(probe) / "raw" / "probes.json").read_text(encoding="utf-8"))["rows"]
    assert probes and all(abs(r["auc"] - 0.5) < 1e-9 for r in probes)
    rows = json.loads((Path(patch) / "raw" / "patching.json").read_text(encoding="utf-8"))["rows"]
    assert rows and all(r["recovery"] is None for r in rows)
    ident = json.loads((Path(record) / "run.json").read_text(encoding="utf-8"))["identity"]["group"]
    assert ident["member"] == "peer" and not ident["focal"]
