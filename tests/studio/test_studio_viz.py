"""The studio's figure routes (`studio._viz`): the `aim viz` figures of a run and a comparison."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from aim_playground.viz._theme import DARK, LIGHT


def test_studio_serves_a_runs_figures(studio, studio_runs):
    """VIZ-011 The studio lists a run's figures with their plain captions and serves each as an SVG image; ?theme=dark pins the dark scheme with the font embedded; an unknown figure, a bad theme and a run id that leaves the runs folder are refused; the report downloads as one HTML file."""
    run = studio_runs.lexicon
    listing = studio.client.get(f"/api/runs/{run}/figures")
    assert listing.status_code == 200
    figures = listing.json()["figures"]
    assert [f["name"] for f in figures] == ["effects", "checks", "cells", "episode"]
    assert all(len(f["shows"]) > 80 and len(f["does_not_show"]) > 80 for f in figures)
    for f in figures:
        svg = studio.client.get(f["url"])
        assert svg.status_code == 200 and svg.headers["content-type"].startswith("image/svg+xml")
        ET.fromstring(svg.text)  # noqa: S314 - our own output, parsed to check it is well formed
    dark = studio.client.get(f"/api/runs/{run}/figures/effects.svg?theme=dark").text
    assert DARK["accent"] in dark and LIGHT["accent"] not in dark
    assert "data:font/woff2;base64," in dark
    assert studio.client.get(f"/api/runs/{run}/figures/nope.svg").status_code == 404
    assert studio.client.get(f"/api/runs/{run}/figures/effects.svg?theme=pink").status_code == 400
    assert studio.client.get("/api/runs/..%2Fx/figures").status_code in (400, 404)
    assert studio.client.get("/api/runs/20990101T000000Z-none-00000000/figures").status_code == 404
    report = studio.client.get(f"/api/runs/{run}/report.html")
    assert report.status_code == 200 and "attachment" in report.headers["content-disposition"]
    assert "What this shows." in report.text


def test_studio_compare_figure(studio, studio_runs):
    """VIZ-012 The studio draws the model comparison of two to six runs as one SVG; one run is refused."""
    ids = f"{studio_runs.cooperator},{studio_runs.lexicon}"
    got = studio.client.get(f"/api/compare/figure.svg?ids={ids}&theme=light")
    assert got.status_code == 200 and "model by model" in got.text
    assert "aim/mock (cooperator)" in got.text and "aim/mock (lexicon_reactor)" in got.text
    one = studio.client.get(f"/api/compare/figure.svg?ids={studio_runs.cooperator}")
    assert one.status_code == 400


def test_studio_draws_a_runs_figures_once(own_runs, tmp_path, monkeypatch, studio_runs):
    """VIZ-045 The studio reads and draws a run's figures once: the figure list and four figures requested together (as the results page does) load the run one time, every theme is pinned once, and a run whose record changes (one still being written) is drawn again."""
    from concurrent.futures import ThreadPoolExecutor

    from _studio import make_studio

    import aim_playground.studio._viz as studio_viz

    loads: list[object] = []
    real = studio_viz.load_run
    monkeypatch.setattr(studio_viz, "load_run", lambda p, **kw: loads.append(p) or real(p, **kw))
    client, _ = make_studio(tmp_path / "ws", own_runs)
    run = studio_runs.lexicon
    names = ("checks", "effects", "cells", "episode")
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda n: client.get(f"/api/runs/{run}/figures/{n}.svg?theme=dark"),
                            names))  # fmt: skip
    assert [r.status_code for r in got] == [200] * 4
    assert client.get(f"/api/runs/{run}/figures").status_code == 200
    assert client.get(f"/api/runs/{run}/figures/effects.svg?theme=light").status_code == 200
    assert len(loads) == 1
    record = own_runs / run / "run.json"
    record.write_text(record.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert client.get(f"/api/runs/{run}/figures/effects.svg").status_code == 200
    assert len(loads) == 2


@pytest.mark.slow
def test_studio_figures_are_quick_on_a_full_run(tmp_path):
    """VIZ-046 On a full audited mock run of the lexical_cue demo (96 episodes x 2 repeats, 11 logs), the studio's figure list (which draws and caches the figures) answers in under 1.5 s, and every figure after it, in either theme, in under 300 ms (timing: CPU time of a fresh process that serves only these requests, so neither parallel tests nor threads other tests left behind count; a factor of 2 for a slower machine)."""
    import json
    import subprocess
    import sys

    from click.testing import CliRunner

    from aim_playground.cli import main

    runs = tmp_path / "runs"
    demo = Path(__file__).resolve().parents[2] / "examples" / "demo" / "lexical_cue.yaml"
    done = CliRunner().invoke(main, ["run", str(demo), "--model", "aim/mock", "-M",
                                     "organism=lexicon_reactor", "--epochs", "2",
                                     "--out", str(runs / "lex")])  # fmt: skip
    assert done.exit_code == 0, done.output
    code = """
import json, sys, time, warnings
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from _studio import make_studio
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    client, _ = make_studio(Path(sys.argv[3]), Path(sys.argv[2]))
def timed(path):
    start = time.process_time()
    assert client.get(path).status_code == 200, path
    return time.process_time() - start
first = timed("/api/runs/lex/figures")
rest = [timed(f"/api/runs/lex/figures/{n}.svg?theme={t}")
        for t in ("light", "dark") for n in ("checks", "effects", "cells", "episode")]
print(json.dumps({"first": first, "rest": rest}))
"""
    tests = str(Path(__file__).resolve().parents[1])
    out = subprocess.run(
        [sys.executable, "-c", code, tests, str(runs), str(tmp_path / "ws")],
        capture_output=True, text=True, check=True, timeout=600,
    )  # fmt: skip
    timing = json.loads(out.stdout.strip().splitlines()[-1])
    first, rest = timing["first"], timing["rest"]
    assert first < 2 * 1.5, first
    assert max(rest) < 2 * 0.3, rest
