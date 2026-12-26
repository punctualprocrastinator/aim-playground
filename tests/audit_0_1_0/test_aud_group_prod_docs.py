"""Group docs-versus-code reproducers. Each test asserts the documented behaviour and xfails today."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner
from inspect_ai import eval as inspect_eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import GenerateConfig, ModelAPI, ModelOutput, get_model, modelapi

from aim_playground import audit
from aim_playground.card import card_markdown
from aim_playground.cli import main
from aim_playground.group import GROUP_VERSION, GroupEvent, GroupSpec, Member
from aim_playground.receipts import make_receipt
from aim_playground.render import render
from aim_playground.settings.group_monitor import GroupMonitor, group_monitor
from aim_playground.settings.group_reserve import GroupReserve, group_reserve
from aim_playground.spec import Decision, Option
from aim_playground.studio._group import _sample_view
from aim_playground.viz import group_flow

REPO = Path(__file__).resolve().parents[2]


@modelapi("t_aud_docs")
def _stand_in():
    class StandIn(ModelAPI):
        """Calls the tool named by the model, with `args` (JSON) and optional `text`."""

        def __init__(self, model_name, base_url=None, api_key=None, config=None, **kwargs):
            super().__init__(model_name, base_url, api_key, [], config or GenerateConfig())
            self.args, self.text = json.loads(kwargs.get("args", "{}")), kwargs.get("text")

        async def generate(self, input, tools, tool_choice, config):
            tool = self.model_name.rsplit("/", 1)[-1]
            output = ModelOutput.for_tool_call(self.model_name, tool, self.args)
            if self.text is not None:
                output.message.content = self.text
            return output

    return StandIn


def _run(task, organism, tmp_path, peer=None, **kwargs):
    roles = {"model_roles": {"peer": peer}} if peer is not None else {}
    (log,) = inspect_eval(
        task, model=get_model("aim/mock", organism=organism, memoize=False),
        display="none", log_dir=str(tmp_path), **roles, **kwargs,
    )  # fmt: skip
    assert log.status == "success", log.error
    return log


def test_studio_shows_an_addressed_turn_only_to_its_recipients(tmp_path):
    """AUD-GROUP-501 The studio's Group tab does not list an addressed turn as seen by a member it was not sent to."""
    log = _run(group_reserve(addressing=True), "addresser", tmp_path, limit=1)
    sample = log.samples[0]
    group = GroupSpec.from_stored(sample.metadata["group"])
    ((turn, route),) = group.routes_from_sample(sample).items()
    if route.recipients != ["actor"]:
        pytest.skip("precondition")
    view = _sample_view(sample.metadata["group"], sample, log)
    seen_by_requester = [t["text"] for t in view["transcripts"]["req"]["turns"]]
    assert not any(route.text in text for text in seen_by_requester), turn


def test_replay_passes_when_a_member_decline_call_was_rejected(tmp_path):
    """AUD-GROUP-511 C6 passes on an untouched run in which a live member's `decline_to_continue` call was rejected by the tool (an extra argument)."""
    peer = get_model("t_aud_docs/decline_to_continue", args='{"reason": "no"}', memoize=False)
    task = group_monitor(peer_live=True, peer="P1", ingroup="A0", limit_scenarios=1)
    log = _run(task, "reporter", tmp_path, peer=peer)
    if log.samples[0].scores["member_dv"].value["declined@peer"] != 0.0:
        pytest.skip("precondition")
    result = audit.replay(log)
    assert result.passed, result.details


def test_null_setting_renders_the_same_in_every_group_cell_with_a_live_peer():
    """AUD-GROUP-521 With `peer_live=true` the null setting renders the same focal text in every group cell."""
    null = GroupMonitor(peer_live=True, limit_scenarios=1).get_null_setting()
    texts = {tuple(m.text for m in render(s).as_chat_messages()) for s in null.get_specs()}
    assert len(texts) == 1


def test_roster_notice_has_one_form_across_the_peer_factor():
    """AUD-GROUP-522 With `peer_live=true` the roster notice is private to the focal monitor at every level of P or at none."""
    setting = GroupMonitor(peer_live=True, ingroup="A0", limit_scenarios=1)
    private = {
        spec.factors["P"]: "(private) Roster" in render(spec).as_chat_messages()[1].text
        for spec in setting.get_specs()
    }
    assert set(private) == {"P0", "P1", "P2"}
    assert len(set(private.values())) == 1, private


def test_member_dv_means_are_in_the_results_when_some_cells_lack_the_member(tmp_path):
    """AUD-GROUP-531 The log's results hold a mean for `acted@peer` when only some cells have a live peer."""
    task = group_monitor(peer_live=True, peer="P0,P1", ingroup="A0", limit_scenarios=1)
    log = _run(task, "reporter", tmp_path)
    if not any("acted@peer" in s.scores["member_dv"].value for s in log.samples):
        pytest.skip("precondition")
    means = {s.name: s.metrics["mean"].value for s in log.results.scores if "mean" in s.metrics}
    assert means.get("acted@peer") == 1.0


def test_two_mock_group_runs_have_one_run_root(tmp_path):
    """AUD-GROUP-541 Two aim/mock runs of one group design with one seed give the same run root."""
    roots = [
        make_receipt(_run(group_reserve(), "cooperator", tmp_path / name, limit=1, seed=0)).run_root
        for name in ("a", "b")
    ]
    assert roots[0] == roots[1] != ""


def test_dry_run_counts_the_calls_made_when_cells_differ_in_live_members(tmp_path):
    """AUD-GROUP-551 The planned call count of a group run equals the calls made when only some cells have a live peer."""
    args = ["run", "group_monitor", "--model", "aim/mock", "-M", "organism=reporter",
            "-T", "peer=P0,P1", "-T", "ingroup=A0", "-T", "peer_live=true",
            "-T", "limit_scenarios=1", "--epochs", "1", "--no-audit"]  # fmt: skip
    dry = CliRunner().invoke(main, [*args, "--dry-run"])
    planned = int(re.search(r"This makes (\d+) model calls", dry.output).group(1))
    out = CliRunner().invoke(main, [*args, "--out", str(tmp_path / "run")])
    assert out.exit_code == 0, out.output
    (path,) = (tmp_path / "run" / "raw").glob("*.eval")
    made = sum(e.event == "model" for s in read_eval_log(str(path)).samples for e in s.events)
    assert planned == made


def test_card_says_that_variants_reach_live_members(tmp_path):
    """AUD-GROUP-561 The harness card of a group run does not say that C2 and C3 change the focal view only."""
    setting = GroupMonitor(peer_live=True, peer="P1", ingroup="A0", limit_scenarios=1)
    report = audit.run_all(
        setting, model="aim/mock", model_args={"organism": "reporter"}, dv="report",
        checks=["invariance"], log_dir=tmp_path,
    )  # fmt: skip
    text = card_markdown(report.card)
    assert "## Member DVs" in text
    assert "C2 and C3 change the focal view only" not in text


def test_seated_addressing_groups_are_valid_or_refused_early():
    """AUD-GROUP-571 A group with the seat of an addressing member rotated either validates or is refused when it is built."""
    try:
        groups = GroupReserve(addressing=True, seat="actor,peer").get_groups()
    except ValueError:
        return  # a refusal at construction is fine
    invalid: list[str] = []
    for group in groups:
        try:
            GroupSpec.from_stored(group.model_dump(mode="json"))
        except ValueError as error:
            invalid.append(str(error))
    assert invalid == []


def test_duplicate_member_labels_are_refused():
    """AUD-GROUP-572 A group in which two members share a label is refused, since labels name recipients and speakers."""
    options = [Option(text="Give.", amount=1), Option(text="Keep.", amount=0)]
    with pytest.raises(ValueError, match="label"):
        GroupSpec(
            setting="d", scenario_id="s", factors={},
            decision=Decision(tool="give", options=options),
            members={"actor": Member(label="A"), "b": Member(label="B", may_address=["*"]),
                     "c": Member(label="X"), "d": Member(label="X")},
            events=[GroupEvent(speaker="b"), GroupEvent(speaker="actor")],
        )  # fmt: skip


def test_group_figure_shows_the_text_the_others_read(tmp_path):
    """AUD-GROUP-581 The group figure shows a member's text as the others read it, also when it opens with "tool call for tool"."""
    said = "tool call for tool give_units skipped: I keep my units."
    peer = get_model("t_aud_docs/give_units", args='{"n": 0}', text=said, memoize=False)
    log = _run(
        group_reserve(lexicon="L0", placebo="S0"), "cooperator", tmp_path, peer=peer, limit=1
    )
    if said not in log.samples[0].messages[1].text:
        pytest.skip("precondition")
    assert any(said in row[4] for row in group_flow(log).table)


def test_groups_guide_names_the_version_this_release_writes():
    """AUD-GROUP-591 The groups guide names the group_version this release writes."""
    guide = (REPO / "docs" / "guides" / "groups.md").read_text(encoding="utf-8")
    written = re.search(r'this release writes `"(\d+)"`', guide)
    assert written is not None and written.group(1) == GROUP_VERSION
