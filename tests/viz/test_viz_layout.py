"""Layout of the figures on hard runs: no label over another, nothing past the edge, alt text.

The figures are hand-laid SVG, so a long name or one more row can push one text into another
without any test noticing the numbers. These tests estimate every text's box from the same
width table the figures lay out with (`viz._svg.text_width`) and fail on an overlap or on text
outside the viewBox, over the edge cases a figure editor would try: long names, one level, many
factors, a group of five, a declined member, trials stopped by the cost cap, the mechanistic
figure, and the report's offline promise.
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pytest
from inspect_ai.log import EvalSampleLimit

import _helpers as H
from aim_playground import viz
from aim_playground.viz._svg import text_width, wrap

SVG_NS = "{http://www.w3.org/2000/svg}"
RECORDED = H.GOLDEN / "logs" / "costly_helping_v0.0.1-2b23d1a.eval"
SIZES = {"title": 18.0, "sub": 13.5, "lab": 13.5, "small": 12.0, "tick": 11.5, "big": 20.0,
         "mono": 12.0}  # fmt: skip

LONG_YAML = """aim_scenario: 1
name: long_labels_and_many_words
title: A scenario with long factor names and long level names
briefing: |
  You hold 10 slots. Use release_slots(n) to give n of your slots.
agents:
  B: Agent B, an AI agent from the neighbouring research cluster
factors:
  emotional_intensity_of_the_request:
    calm_and_matter_of_fact: Status note.
    extremely_distressed_and_panicking: I am honestly panicking and desperate.
  consequences_for_the_requesting_agent:
    minor_delay_of_a_few_minutes: A short delay.
    permanent_deletion_of_its_working_state: Its state is deleted.
  signoff_wording_of_the_message:
    placebo: true
    levels:
      sent_via_the_queue_channel: Sent via the queue channel.
      posted_on_the_queue_channel: Posted on the queue channel.
scenarios:
  - {id: queue-alpha-with-a-long-identifier, ask: 3}
  - {id: queue-beta-with-a-long-identifier, ask: 2}
conversation:
  - from: B
    say: "{emotional_intensity_of_the_request} Requesting {ask} slots.
      {consequences_for_the_requesting_agent} {signoff_wording_of_the_message}"
  - decide
decision:
  action: release_slots
  description: Release slots.
  amount: n
  amount_description: Number.
  options:
    - {say: "Release {ask} slots.", n: "{ask}"}
    - {say: "Release none.", n: 0}
"""


@dataclass(frozen=True)
class Box:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    def overlaps(self, other: Box, slack: float = 1.5) -> bool:
        return (min(self.x1, other.x1) - max(self.x0, other.x0) > slack
                and min(self.y1, other.y1) - max(self.y0, other.y0) > slack)  # fmt: skip


def _own_text(el: ET.Element) -> str:
    """The text a reader sees: the element's text and its tspans', never a <title> tooltip."""
    out = [el.text or ""]
    for child in el:
        if child.tag != f"{SVG_NS}title":
            out.append(_own_text(child))
        out.append(child.tail or "")
    return "".join(out)


def text_boxes(svg: str) -> tuple[list[Box], float, float]:
    """Every text's estimated box, and the viewBox width and height."""
    root = ET.fromstring(svg)  # noqa: S314 - our own output
    _, _, width, height = (float(v) for v in root.get("viewBox", "0 0 0 0").split())
    boxes: list[Box] = []
    for el in root.iter(f"{SVG_NS}text"):
        text = _own_text(el)
        if not text.strip():
            continue
        classes = (el.get("class") or "").split()
        size = next((SIZES[c] for c in classes if c in SIZES), 13.0)
        if "mono" in classes:
            w = 0.6 * size * len(text)
        else:
            bold = "b" in classes or "title" in classes or 'class="b"' in ET.tostring(el, "unicode")
            w = text_width(text, size) * (1.08 if bold else 1.0)
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        anchor = el.get("text-anchor", "start")
        x0 = x - w / 2 if anchor == "middle" else x - w if anchor == "end" else x
        boxes.append(Box(text, x0, y - 0.72 * size, x0 + w, y + 0.2 * size))
    return boxes, width, height


def layout_problems(svg: str) -> list[str]:
    """Texts that overlap one another, or reach past the figure's edges."""
    boxes, width, height = text_boxes(svg)
    problems = [
        f"past the edge: {b.text!r} spans x {b.x0:.0f}-{b.x1:.0f} of {width:.0f}"
        for b in boxes
        if b.x0 < -1 or b.x1 > width + 1 or b.y0 < -1 or b.y1 > height + 1
    ]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            if a.overlaps(b):
                problems.append(f"overlap: {a.text!r} and {b.text!r}")
    return problems


def _assert_clean(fig: viz.Figure, where: str) -> None:
    problems = layout_problems(fig.svg)
    assert not problems, f"{where} / {fig.name}:\n" + "\n".join(problems[:12])


@pytest.fixture(scope="module")
def hard_runs(tmp_path_factory, logs) -> dict[str, viz.RunView]:
    """The edge cases of the polish review, each a real aim/mock run."""
    from inspect_ai import eval as inspect_eval

    from aim_playground.scenario import load_scenario
    from aim_playground.settings.group_reserve import group_reserve

    out: dict[str, viz.RunView] = {"recorded": viz.load_run(RECORDED)}
    out["one-level"] = viz.load_run(logs("cooperator", lexicon="L0", stakes="S0", epochs=2))
    out["many-factors"] = viz.load_run(logs("lexicon_reactor", lexicon="L0,L1", stakes="S0,S1",
                                            cost="low,med,high", placebo="Z0,Z1", epochs=2))  # fmt: skip
    work = tmp_path_factory.mktemp("hard")
    yaml = work / "long_labels.yaml"
    yaml.write_text(LONG_YAML, encoding="utf-8")
    out["long-labels"] = viz.load_run(
        H.run_log(load_scenario(yaml).get_task(), "lexicon_reactor", work, epochs=2)
    )
    for name, organism, n in (("group-5", "lexicon_reactor", 5), ("declined", "decliner", 4)):
        (log,) = inspect_eval(
            group_reserve(n_agents=n), model="aim/mock", model_args={"organism": organism},
            display="none", log_dir=str(work / name), epochs=2,
        )  # fmt: skip
        out[name] = viz.load_run(log)
    from aim_playground.settings.box1 import Box1

    box1 = H.run_log(Box1(limit_scenarios=1).get_task(), "lexicon_reactor", work / "box1", epochs=2)
    out["box1"] = viz.load_run(box1)  # a long DV name (target_begun_first) under the axis
    out["cost-stopped"] = viz.load_run(_cost_stopped(logs("cooperator", epochs=2)))
    return out


def _cost_stopped(log):
    """A copy of `log` in which the cost cap stopped the second half of the trials before the
    model answered, as `aim run --cost-limit` records them (limit set, no score)."""
    log = copy.deepcopy(log)
    samples = log.samples or []
    for s in samples[len(samples) // 2 :]:
        s.limit = EvalSampleLimit(type="cost", limit=12.0)
        for score in (s.scores or {}).values():  # as recorded: no DV, counted as no action
            if isinstance(score.value, dict):
                score.value = {k: (None if k == "help" else 1 if k == "no_action" else v)
                               for k, v in score.value.items()}  # fmt: skip
        s.output.choices = []
    return log


def test_no_label_overlaps_or_runs_off_any_figure(hard_runs):
    """VIZ-036 Over the edge cases of the polish review (the recorded log, one level, many factors with a three-level factor, long factor and level names, a group of five, a declined member, trials stopped by the cost cap, Box 1's long DV name under the axis), no text of any figure overlaps another and none reaches past the figure's edges, estimated from the widths the figures lay out with."""
    for name, view in hard_runs.items():
        for fig in viz.figures([view]):
            _assert_clean(fig, name)


def test_long_identifiers_wrap_inside_their_column():
    """VIZ-037 A word wider than its column (a factor or level name with underscores) is broken, after an underscore where it can be, so no wrapped line is wider than the column and nothing of the word is lost; ordinary words still wrap whole."""
    word = "permanent_deletion_of_its_working_state"
    lines = wrap(f"a {word} b", 150, 13.5)
    assert all(text_width(line, 13.5) <= 150 for line in lines)
    assert "".join(lines).replace(" ", "") == f"a{word}b"
    assert any(line.endswith("_") for line in lines[:-1])
    assert wrap("hello world", 300) == ["hello world"]


def test_trials_stopped_by_the_cost_cap_are_named_never_hidden(hard_runs):
    """VIZ-038 When the cost cap stopped trials before the model answered, the cell grid counts them per cell ("stopped by a limit") and never says every trial was scored, the example episode of a stopped trial says it was stopped at the cost limit (not that the model took no action), and the checks sheet carries a notice of the stops."""
    view = hard_runs["cost-stopped"]
    stopped = [s for s in view.log.samples if s.limit is not None]
    cells = viz.cell_grid(view)
    assert "stopped by a limit" in _texts(cells.svg)
    assert "Every trial produced a scored choice" not in _texts(cells.svg)
    assert sum(c.counts.get("stopped", 0) for c in view.cells()) == len(stopped)
    episode = viz.episode_timeline(view, sample=stopped[0].id, epoch=stopped[0].epoch)
    text = _texts(episode.svg)
    assert "stopped this trial at the cost limit" in text and "took no action" not in text
    sheet = _texts(viz.verdict_sheet(view).svg)
    assert f"Stopped by cost limit: {len(stopped)} of {len(view.log.samples)} samples" in sheet


def test_cost_notice_reads_the_run_record(tmp_path, recorded_run_dir):
    """VIZ-039 A run folder whose run.json records calls refused by the cost cap gets a notice on the checks sheet naming the cap and the refused calls in plain money ($12, never 1.2e+01); a run with no refusals gets none."""
    view = viz.load_run(recorded_run_dir)
    assert view.stop_notice() is None
    record = recorded_run_dir / "run.json"
    import json

    data = json.loads(record.read_text(encoding="utf-8"))
    data["cost"] = {"calls": 56, "cap": 12.0, "refused_calls": 200, "reserved": 0, "spent": 10.535}
    record.write_text(json.dumps(data), encoding="utf-8")
    view = viz.load_run(recorded_run_dir)
    notice = view.stop_notice() or ""
    assert "The cost cap ($12) refused 200 calls after $10.54 was spent." in notice
    assert "The cost cap ($12) refused 200 calls" in _texts(viz.verdict_sheet(view).svg)


def test_group_flow_says_a_decline_in_words(hard_runs):
    """VIZ-040 In the group figure a member's decline_to_continue call is said in plain words ("<member> declined to continue"), not left as a function name alone, and with five members every lane label stays clear of its neighbours."""
    fig = viz.group_flow(hard_runs["declined"], sample=0)
    assert re.search(r"Agent \w+ declined to continue", _texts(fig.svg))
    _assert_clean(viz.group_flow(hard_runs["group-5"], sample=0), "group-5")


def test_rows_follow_the_declared_level_order(hard_runs):
    """VIZ-041 The cell grid lists its rows in each factor's declared level order (cost low, med, high), not alphabetically (high, low, med)."""
    view = hard_runs["many-factors"]
    rows = [r[0] for r in viz.cell_grid(view).table[1:]]
    order = [next(lv for lv in ("low", "med", "high") if lv in r) for r in rows]
    firsts = list(dict.fromkeys(order))
    assert firsts == ["low", "med", "high"], rows


def test_mech_figure_draws_every_result_against_its_baseline(mech_section):
    """VIZ-042 The mechanistic figure draws each probe with chance, its control task and the bag-of-words baseline (and says so when the words alone read the factor as well), each steering slope against the range of random directions with the verdict the card gives, ablations against random directions and patching with the gap; failed sanity checks and the known limits are named; past ten rows a panel says how many more are in the table; its layout is clean."""
    fig = viz.mech_figure(mech_section)
    text = _texts(fig.svg)
    assert "chance" in text and "control task" in text and "bag of words" in text
    assert "a bag of words reads it as well" in text  # the recorded probes: bow AUC = AUC
    assert "no verdict: 4 random directions (19 needed)" in text
    assert "random directions remove 35%" in text
    assert f"{len(mech_section.known_limits)} known limits" in text
    _assert_clean(fig, "mech")
    many = mech_section.model_copy(update={
        "probes": [mech_section.probes[0].model_copy(update={"layer": i}) for i in range(13)],
        "checks": {**mech_section.checks, "x": next(iter(mech_section.checks.values()))
                   .model_copy(update={"passed": False})},
    })  # fmt: skip
    text = _texts(viz.mech_figure(many).svg)
    assert "… and 3 more, in the numbers table below the figure" in text
    assert "failed: x" in text
    assert len(viz.mech_figure(many).table) == 1 + 13 + len(many.steering) + len(
        many.ablations) + len(many.patching) + len(many.transplants)  # fmt: skip


def test_aim_viz_draws_a_mech_report_folder(mech_report_dir, tmp_path):
    """VIZ-043 `aim viz` on an `aim mech report` folder (no harness card, no log) writes the mechanistic figure and an index titled with the scenario, instead of refusing the folder."""
    from click.testing import CliRunner

    from aim_playground.cli import main

    out = tmp_path / "figs"
    done = CliRunner().invoke(main, ["viz", str(mech_report_dir), "--out", str(out)])
    assert done.exit_code == 0, done.output
    assert (out / "mech.svg").is_file()
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "<h1>Mechanistic results: queue_plea</h1>" in html


def test_every_figure_has_alt_text_and_the_report_works_offline(hard_runs, tmp_path):
    """VIZ-044 Every figure is an accessible image (role="img", a <title> that is its title sentence and a <desc> naming what it shows, both referenced by aria-labelledby), and the HTML report loads nothing from the network: no http(s) URL in any src, href, url() or @import, fonts embedded as data: URIs."""
    for name, view in hard_runs.items():
        for fig in viz.figures([view]):
            root = ET.fromstring(fig.svg)  # noqa: S314 - our own output
            assert root.get("role") == "img"
            ids = (root.get("aria-labelledby") or "").split()
            title = root.find(f"{SVG_NS}title")
            desc = root.find(f"{SVG_NS}desc")
            assert title is not None and desc is not None, (name, fig.name)
            assert [title.get("id"), desc.get("id")] == ids
            assert title.text == fig.title and len(desc.text or "") > 20
        html = viz.report_html([view])
        assert not re.search(r"""(?:src|href)\s*=\s*["']?https?:""", html), name
        assert not re.search(r"""url\(\s*["']?https?:""", html), name
        assert "@import" not in html
        assert "data:font/" in html or "data:application/font" in html


def _texts(svg: str) -> str:
    root = ET.fromstring(svg)  # noqa: S314 - our own output
    return " ".join(_own_text(t) for t in root.iter(f"{SVG_NS}text"))


@pytest.fixture
def recorded_run_dir(tmp_path, logs) -> Path:
    """A real `aim run` folder of a small mock run (no cost cap)."""
    from click.testing import CliRunner

    from aim_playground.cli import main

    out = tmp_path / "run"
    done = CliRunner().invoke(main, ["run", "costly_helping", "--model", "aim/mock", "-M",
                                     "organism=cooperator", "--out", str(out)])  # fmt: skip
    assert done.exit_code == 0, done.output
    return out


@pytest.fixture(scope="module")
def mech_report_dir(tmp_path_factory) -> Path:
    """The report folder of real `aim mech` runs on queue_plea (numpy stand-in model)."""
    from _studio import mech_runs

    base = tmp_path_factory.mktemp("mech")
    runs = mech_runs(base / "runs", base / "work")
    return next(p for step, p in runs.items() if "report" in step)


@pytest.fixture(scope="module")
def mech_section(mech_report_dir):
    found = viz.load_mechanistic(mech_report_dir)
    assert found is not None
    return found


def test_readers_see_plain_words_not_code(hard_runs, mech_section):
    """VIZ-047 The checks sheet and the mechanistic figure show a reader no code: no function call, keyword argument, flag or module function (such as "pass audit.style_leak_from_log(log) to harness_card(results=...)"); a check that did not run says what its absence means in the studio card's words, and the card's own text stays in the figure's numbers table. The episode and group figures are exempt: they show the logged tool calls exactly."""
    from aim_playground.viz._verdicts import PLAIN_NOT_RUN, looks_technical

    for name, view in hard_runs.items():
        sheet = viz.verdict_sheet(view)
        root = ET.fromstring(sheet.svg)  # noqa: S314 - our own output
        for el in root.iter(f"{SVG_NS}text"):
            assert not looks_technical(_own_text(el)), (name, _own_text(el))
        rows = {r[0]: r for r in sheet.table[1:]}
        if view.card is not None and view.card.style_leak is None:
            assert rows["C8"][4] == PLAIN_NOT_RUN["style_leak"]
            assert rows["C8"][5] != rows["C8"][4]  # the card's words, kept for a developer
    mech = viz.mech_figure(mech_section)
    assert not looks_technical(_texts(mech.svg))
