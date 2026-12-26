"""`aim studio` in a real browser: every screen in light and dark, and a mock run end to end.

Slow tier: needs Playwright's Python package ([dev]) and a Chromium build. Playwright's own
browser is used when installed; otherwise ``$AIM_STUDIO_CHROMIUM`` (a Chrome or Chromium binary).

Screenshots (one per screen per theme, 1280x800, reduced to 256 colours when Pillow is
installed) go to ``$AIM_STUDIO_SCREENSHOTS`` if set, else the test's temporary folder. To refresh
the docs' copies: ``AIM_STUDIO_SCREENSHOTS=/tmp/shots pytest -m slow tests/studio/test_studio_browser.py``
then copy ``/tmp/shots/*.png`` to ``docs/assets/studio/`` (tests never write into the repository:
pointing the variable there trips the DATA-015 guard).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest
from _studio import mech_runs, mock_run, write_template

playwright_api = pytest.importorskip("playwright.sync_api", reason="needs Playwright ([dev])")

pytestmark = pytest.mark.slow

REPORT = "20261222T120005Z-mech-report-fake-0000abcd"  # the newest of `mech_runs`
SCREENS = ("home", "scenarios", "models", "run", "results", "inside", "settings")
THEMES = ("light", "dark")
VIEWPORT = {"width": 1280, "height": 800}


def _browser(pw):
    candidates = [None, os.environ.get("AIM_STUDIO_CHROMIUM"), "/opt/pw-browsers/chromium"]
    last: Exception | None = None
    for path in candidates:
        if path is not None and not Path(path).exists():
            continue
        try:
            return pw.chromium.launch(**({"executable_path": path} if path else {}))
        except Exception as error:
            last = error
    pytest.skip(f"no Chromium for Playwright ({last})")


class _Server:
    def __init__(self, workspace: Path, runs_root: Path) -> None:
        import uvicorn

        from aim_playground.studio._app import StudioConfig, create_app
        from aim_playground.studio._security import Gate, new_token
        from aim_playground.studio._server import free_port

        self.port = free_port()
        self.token = new_token()
        self.config = StudioConfig(
            workspace=workspace, runs_root=runs_root,
            gate=Gate(token=self.token, port=self.port),
            settings_path=workspace / "config" / "studio.json",
        )  # fmt: skip
        server_config = uvicorn.Config(create_app(self.config), host="127.0.0.1", port=self.port,
                                       log_level="warning", lifespan="on")  # fmt: skip
        self.server = uvicorn.Server(server_config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> _Server:
        self.thread.start()
        end = time.time() + 20
        while not self.server.started:
            if time.time() > end:
                raise AssertionError("the studio server did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *_: object) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=20)


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Iterator[tuple[_Server, Path]]:
    base = tmp_path_factory.mktemp("studio-browser")
    workspace = base / "ws"
    scenario = write_template(workspace / "scenarios")
    runs = base / "runs"
    mock_run(scenario, runs / "20261222T100000Z-plea-cooperator", "cooperator")
    mock_run(scenario, runs / "20261222T110000Z-plea-lexicon", "lexicon_reactor")
    mech_runs(runs, base / "mech-work")  # real `aim mech` run folders (numpy model stand-in)
    shots = Path(os.environ.get("AIM_STUDIO_SCREENSHOTS") or base / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with _Server(workspace, runs) as server:
            yield server, shots


def _shrink(path: Path) -> None:
    """Keep screenshots small: a 256-colour palette (octree keeps the small state colours)."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow comes with the docs toolchain
        return
    with Image.open(path) as image:
        small = image.convert("RGB").quantize(colors=256, method=Image.Quantize.FASTOCTREE)
        small.save(path, optimize=True)


def _ready(page, screen: str) -> None:
    """Wait until the screen has drawn its content (not the loading line)."""
    expect = playwright_api.expect
    main = page.locator("main")
    expect(main.locator("h1").first).to_be_attached(timeout=30_000)
    expect(main.get_by_text("Loading…", exact=True)).to_have_count(0, timeout=60_000)
    waits = {
        "home": lambda: expect(main.get_by_role("table")).to_be_visible(),
        "scenarios": lambda: expect(main.locator("article").first).to_be_visible(),
        "models": lambda: expect(main.get_by_text("cooperator").first).to_be_visible(),
        "run": lambda: expect(main.get_by_role("button", name="Start run")).to_be_visible(),
        "results": lambda: expect(main.get_by_role("heading", name="Checks")).to_be_visible(),
        "inside": lambda: expect(main.locator("figure.chart svg").first).to_be_visible(),
        "settings": lambda: expect(main.get_by_role("button", name="Save")).to_be_visible(),
    }
    waits[screen]()
    page.wait_for_timeout(300)


_PLACEHOLDER = re.compile(r"(?<![\w-])(?:null|undefined|NaN)(?![\w-])|\[object \w+\]")


def _placeholder_text(page) -> list[str]:
    """Words a script prints when it appends a missing value ("null", "undefined", ...)."""
    return _PLACEHOLDER.findall(page.inner_text("main"))


def _overlapping_labels(page) -> list[list[str]]:
    """Pairs of end-of-line labels in one chart whose boxes intersect (should be none)."""
    return page.evaluate("""() => {
      const out = [];
      for (const svg of document.querySelectorAll("main figure.chart svg")) {
        const boxes = [...svg.querySelectorAll("text.label-strong, text.label-ref")]
          .map((t) => [t.textContent, t.getBoundingClientRect()]);
        boxes.forEach(([a, p], i) => boxes.slice(i + 1).forEach(([b, q]) => {
          if (p.left < q.right && q.left < p.right && p.top < q.bottom && q.top < p.bottom) out.push([a, b]);
        }));
      }
      return out;
    }""")


def test_every_screen_in_light_and_dark(site):
    """STUDIO-030 Every screen opens without errors in light and dark (session link, cookie, no console errors), the sidebar marks the current screen, every view of a mech report run is drawn with no end-of-line labels overlapping, and a screenshot of each screen is saved."""
    server, shots = site
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        for theme in THEMES:
            context = browser.new_context(viewport=VIEWPORT, color_scheme=theme)
            page = context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.on(
                "console",
                lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None,
            )
            page.goto(f"{server.base}/?token={server.token}")
            assert page.url.rstrip("/").endswith(str(server.port)) or "#/" in page.url
            for screen in SCREENS:
                query = {
                    "results": "?run=20261222T110000Z-plea-lexicon",
                    "inside": f"?run={REPORT}",
                    "scenarios": "?file=plea.yaml",
                }.get(screen, "")
                page.goto(f"{server.base}/#/{screen}{query}")
                _ready(page, screen)
                current = page.locator(".nav a[aria-current='page']")
                assert current.get_attribute("href") == f"#/{screen}"
                assert not _placeholder_text(page), screen
                path = shots / f"{screen}-{theme}.png"
                page.screenshot(path=str(path))
                _shrink(path)
                if screen == "inside":  # every view of the report run is drawn
                    assert page.get_by_text("could not be drawn").count() == 0
                    assert (
                        page.locator("main figure.chart").count() >= 6
                    )  # probes, 4 steering, patching
                    overlaps = _overlapping_labels(page)
                    assert not overlaps, str(overlaps)
            assert not errors, errors
            context.close()
        browser.close()
    for screen in SCREENS:
        for theme in THEMES:
            assert (shots / f"{screen}-{theme}.png").stat().st_size < 400_000


def test_mech_run_on_results(site):
    """STUDIO-036 In the browser: an `aim mech` report run opens on Results with its sanity checks, known limits and card section, and links to its charts."""
    server, _ = site
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        page = browser.new_page(viewport=VIEWPORT)
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{server.base}/?token={server.token}")
        page.goto(f"{server.base}/#/results?run={REPORT}")
        expect = playwright_api.expect
        expect(page.get_by_role("heading", name="Sanity checks")).to_be_visible(timeout=30_000)
        expect(page.get_by_role("tab", name="Mechanistic run")).to_be_visible()
        expect(page.locator("main pre.cardmd")).to_contain_text("transplant")
        page.get_by_role("link", name="See the charts on Inside the model").click()
        expect(page.locator("main figure.chart svg").first).to_be_visible(timeout=30_000)
        assert not errors, errors
        browser.close()


def test_mock_run_end_to_end_in_the_browser(site):
    """STUDIO-031 In the browser: plan a mock run, start it, follow its live progress to the end and open its harness card, with checks and a verdict."""
    server, _ = site
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        page = browser.new_page(viewport=VIEWPORT)
        page.goto(f"{server.base}/?token={server.token}")
        page.goto(f"{server.base}/#/run?file=plea.yaml")
        _ready(page, "run")
        page.locator("input[list='model-list']").fill("aim/mock")
        page.get_by_label("Mock organism").select_option("lexicon_reactor")
        page.get_by_label("Epochs").fill("1")
        page.get_by_label("Design only: skip the audit variant runs").check()
        page.get_by_role("button", name="Plan and estimate").click()
        playwright_api.expect(page.get_by_text("free", exact=True)).to_be_visible(timeout=60_000)
        page.get_by_role("button", name="Start run").click()
        opened = page.get_by_role("link", name="Open the results")
        playwright_api.expect(opened).to_be_visible(timeout=120_000)
        playwright_api.expect(page.locator("progress")).to_have_attribute("value", "1")
        opened.click()
        playwright_api.expect(page.get_by_role("heading", name="Checks")).to_be_visible(
            timeout=30_000
        )
        playwright_api.expect(page.locator("main table").first).to_contain_text("parity")
        run_id = page.url.split("run=")[1].split("&")[0]
        browser.close()
    shutil.rmtree(server.config.runs_root / run_id)


def test_overlapping_navigations_draw_one_screen(site):
    """STUDIO-059 Navigating again while a screen is still loading draws only the last screen: rapid hash changes (Home, Results, Inside the model, a mech run on Results) leave one view with one heading of each kind, never a mix or a duplicate (the cause of the flaky "Sanity checks" duplicate)."""
    server, _ = site
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        page = browser.new_page(viewport=VIEWPORT)
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{server.base}/?token={server.token}")
        for _ in range(3):
            for hash_ in ("#/home", "#/results?run=20261222T110000Z-plea-lexicon", f"#/inside?run={REPORT}",
                          f"#/results?run={REPORT}"):  # fmt: skip
                page.evaluate("(h) => { location.hash = h; }", hash_)
        expect = playwright_api.expect
        expect(page.get_by_role("heading", name="Sanity checks")).to_have_count(1, timeout=30_000)
        page.wait_for_timeout(1500)  # let any stale screen finish loading
        assert page.locator("main h1").count() == 1
        expect(page.get_by_role("heading", name="Sanity checks")).to_have_count(1)
        assert page.locator("main figure.chart").count() == 0  # nothing from Inside the model
        assert page.locator("main > .view").count() == 1
        assert not errors, errors
        browser.close()


def test_results_show_the_card_and_receipt_exactly(site):
    """STUDIO-060 Results shows what the card and the receipt say, character for character: the run date in UTC as the card records it, the receipt's count and head, all six ledger counts, a row for every check the card prints (C7 included) and the card's own wording when it has no effects; no screen or tab prints a missing value ("null", "undefined"); a run id that is not in the runs folder says so instead of showing another run in the picker."""
    import json

    server, _ = site
    run_id = "20261222T110000Z-plea-lexicon"
    derived = server.config.runs_root / run_id / "derived"
    card = json.loads((derived / "harness_card.json").read_text(encoding="utf-8"))
    receipt = json.loads((derived / "receipt.json").read_text(encoding="utf-8"))
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        page = browser.new_page(viewport=VIEWPORT, timezone_id="Asia/Kolkata")
        page.goto(f"{server.base}/?token={server.token}")
        page.goto(f"{server.base}/#/results?run={run_id}")
        expect = playwright_api.expect
        panel = page.locator("main [role='tabpanel']")
        expect(panel.get_by_role("heading", name="Checks")).to_be_visible(timeout=30_000)
        date = card["identity"]["date"]  # e.g. 2026-12-23T20:05:06+00:00
        expect(panel.locator("dl.kv")).to_contain_text(f"{date[:10]} {date[11:19]} UTC")
        expect(panel.locator("dl.kv")).to_contain_text(
            f"over {receipt['count']} scored samples, head {receipt['head']}"
        )
        assert (
            card["receipt"]["head"] == receipt["head"]
            and card["receipt"]["count"] == receipt["count"]
        )
        ledger = card["ledger"]
        counts = ", ".join(
            f"{k} {ledger[k]}"
            for k in ("samples", "errors", "no_action", "declined", "refusals", "unscored")
        )
        expect(panel.locator("tr", has_text="ledger")).to_contain_text(counts)
        rows = panel.locator("table").first.locator("tbody th[scope='row']")
        names = [t.split("\n")[0] for t in rows.all_inner_texts()]
        assert names[:10] == ["parity", "ledger", "placebo", "null_setting", "noise_floor", "invariance",
                              "scaffold_ablation", "replay", "awareness", "style_leak"]  # fmt: skip
        if not card["effects"]:
            expect(panel).to_contain_text("table of named contrasts")
        for tab in ("Compare models", "Transcripts", "Verify"):
            page.get_by_role("tab", name=tab).click()
            page.wait_for_timeout(500)
            assert not _placeholder_text(page), tab
        page.get_by_role("tab", name="Compare models").click()
        page.get_by_role("button", name="Compare").click()
        expect(panel.get_by_role("heading", name="Checks")).to_be_visible(timeout=30_000)
        assert not _placeholder_text(page)
        page.goto(f"{server.base}/#/results?run=20991231T000000Z-not-here")
        expect(page.get_by_role("alert")).to_contain_text("There is no run called")
        assert page.locator("#run-pick").input_value() == ""
        browser.close()


def _slot_state(slot) -> dict:
    """A figure slot's run, data-viz-done, visibility and content, read in one step.

    viz.js fills a slot at any moment (it fetches the figure first); separate reads could see
    it unfilled and then shown, and fail a slot that is in either good state.
    """
    return slot.evaluate(
        "s => ({run: s.dataset.vizRun ?? null, done: s.dataset.vizDone !== undefined,"
        " loading: s.dataset.vizLoading !== undefined, failed: s.dataset.vizFailed !== undefined,"
        " hidden: !s.checkVisibility(), html: s.innerHTML, text: s.innerText})"
    )


def test_figure_slots_for_viz(site):
    """STUDIO-064 Results leaves one slot per aim_playground.viz figure, for viz.js to fill: verdicts, effects, cells and timeline on the harness card (data-viz-run is the run id) and compare after Compare (data-viz-ids the chosen runs). A figure the run can draw shows a sized "Drawing figure" placeholder until it is in, and then is marked data-viz-done (the studio's own effects chart then hides), or says "Figure unavailable" and why; a figure the run cannot draw leaves its slot hidden and empty; nothing logs an error."""
    server, _ = site
    run_id = "20261222T110000Z-plea-lexicon"
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        page = browser.new_page(viewport=VIEWPORT)
        errors: list[str] = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(f"{server.base}/?token={server.token}")
        page.goto(f"{server.base}/#/results?run={run_id}")
        expect = playwright_api.expect
        expect(page.get_by_role("heading", name="Checks")).to_be_visible(timeout=30_000)
        slots = page.locator("main figure.viz-slot")
        names = [slots.nth(i).get_attribute("data-viz-figure") for i in range(slots.count())]
        assert names == ["verdicts", "effects", "cells", "timeline"]
        loading = slots.first.evaluate(  # a figure being drawn says so, and takes its space
            "s => [...document.querySelectorAll('main figure.viz-slot')].some((x) =>"
            " x.dataset.vizLoading !== undefined || x.dataset.vizDone !== undefined)"
        )
        assert loading, "no figure slot showed a placeholder or a figure"
        page.wait_for_function(
            "() => !document.querySelector('main figure.viz-slot[data-viz-loading]')",
            timeout=120_000,
        )
        for i in range(slots.count()):  # filled, unavailable with a reason, or hidden and empty
            # one read of the slot, so viz.js cannot change it between two of them (BASE-01)
            state = _slot_state(slots.nth(i))
            assert state["run"] == run_id
            assert not state["loading"], state
            assert (
                state["done"]
                or (state["failed"] and "Figure unavailable" in state["text"])
                or (state["hidden"] and state["html"] == "")
            ), state
        page.get_by_role("tab", name="Compare models").click()
        page.get_by_role("button", name="Compare").click()
        compare = page.locator("main figure.viz-slot[data-viz-figure='compare']")
        expect(compare).to_have_count(1, timeout=30_000)
        ids = compare.get_attribute("data-viz-ids").split(",")
        assert run_id in ids and len(ids) == 2
        page.wait_for_function(
            "() => !document.querySelector('main figure.viz-slot[data-viz-loading]')",
            timeout=120_000,
        )
        state = _slot_state(compare)
        assert state["hidden"] or state["done"] or state["failed"], state
        assert not errors, errors
        browser.close()


def test_group_member_view_in_the_browser(site):
    """STUDIO-081 In the browser, in light and dark: a group run's Group tab shows, for a picked member, what it saw turn by turn (its prompt, the turns with private ones marked, its own tool calls with results), with no console error and no stray null."""
    server, _ = site
    from click.testing import CliRunner

    from aim_playground.cli import main

    out = server.config.runs_root / "20261224T090000Z-group-reserve"
    result = CliRunner().invoke(main, ["run", "group_reserve", "--model", "aim/mock",
                                       "-M", "organism=cooperator", "--no-audit", "--epochs", "1",
                                       "--out", str(out)])  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    try:
        with playwright_api.sync_playwright() as pw:
            browser = _browser(pw)
            for theme in THEMES:
                page = browser.new_page(viewport=VIEWPORT, color_scheme=theme)
                errors: list[str] = []
                page.on(
                    "console",
                    lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None,
                )
                page.goto(f"{server.base}/?token={server.token}")
                page.goto(f"{server.base}/#/results?run={out.name}&tab=group&member=actor")
                expect = playwright_api.expect
                expect(page.get_by_text("Agent A is played by a model")).to_be_visible(
                    timeout=30_000
                )
                assert page.locator("main article.message.turn.private").count() >= 1
                expect(page.locator("main ul.tool-results").first).to_contain_text("give_units")
                expect(page.get_by_text("The others saw: [Agent A acted]")).to_be_visible()
                page.select_option("#group-viewer", "req")
                expect(page.get_by_text("Agent B is scripted")).to_be_visible()
                assert not _placeholder_text(page) and not errors, errors
                page.close()
            browser.close()
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_small_screen_fixes(site):
    """STUDIO-083 Small findings, in the browser (O7, O12, O13): the first Tab reaches the skip link; the theme button's accessible name follows the theme; no screen shows a raw backtick (commands are set as code); the Results picker marks a stopped run; an invalid scenario file clears the preview instead of keeping an earlier one; a factor with three levels gets a note that an effect is one contrast."""
    from click.testing import CliRunner

    from aim_playground.cli import main

    server, _ = site
    runs = server.config.runs_root
    stopped = runs / "20261222T090000Z-plea-stopped"
    shutil.copytree(runs / "20261222T100000Z-plea-cooperator", stopped)
    record = json.loads((stopped / "run.json").read_text(encoding="utf-8"))
    record.update(status="aborted", error="stopped before run 'plea-base' finished (interrupted)")
    (stopped / "run.json").write_text(json.dumps(record), encoding="utf-8")
    three = runs / "20261222T080000Z-costly-three"
    made = CliRunner().invoke(main, ["run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
                                     "-T", "cost=low,med,high", "--no-audit", "--epochs", "1", "--out", str(three)])  # fmt: skip
    assert made.exit_code in (0, 1), made.output
    scenario = server.config.scenarios / "plea.yaml"
    original = scenario.read_text(encoding="utf-8")
    try:
        with playwright_api.sync_playwright() as pw:
            browser = _browser(pw)
            page = browser.new_page(viewport=VIEWPORT)
            expect = playwright_api.expect
            page.goto(f"{server.base}/?token={server.token}")
            page.goto(f"{server.base}/#/home")
            expect(page.locator("main table")).to_be_visible(timeout=30_000)
            page.reload()
            expect(page.locator("main table")).to_be_visible(timeout=30_000)
            page.keyboard.press("Tab")
            assert page.evaluate("document.activeElement.className") == "skip-link"
            toggle = page.locator("#theme-toggle")
            toggle.click()
            assert toggle.get_attribute("aria-label") == "Colour theme: light. Change"
            for screen in (
                "models",
                "settings",
                "results?run=20261222T110000Z-plea-lexicon&tab=verify",
            ):
                page.goto(f"{server.base}/#/{screen}")
                page.wait_for_timeout(1500)
                assert "`" not in page.inner_text("main"), screen
            page.goto(f"{server.base}/#/results?run={three.name}")
            expect(page.get_by_text("C has 3 levels")).to_be_visible(timeout=30_000)
            option = page.locator("#run-pick option", has_text=stopped.name)
            assert option.inner_text().endswith("· stopped")
            page.goto(f"{server.base}/#/scenarios?file=plea.yaml")
            expect(page.get_by_text("The model under test acts here")).to_be_visible(timeout=30_000)
            page.locator("#yaml-text").fill(original.replace("name: plea", "name: [unclosed"))
            expect(page.get_by_text("No preview while the file has problems")).to_be_visible(
                timeout=30_000
            )
            assert page.get_by_text("The model under test acts here").count() == 0
            browser.close()
    finally:
        scenario.write_text(original, encoding="utf-8")
        shutil.rmtree(stopped, ignore_errors=True)
        shutil.rmtree(three, ignore_errors=True)


def test_expected_refusals_log_no_console_error(site):
    """STUDIO-085 In the browser, a run id that is gone, a scenario file with a syntax error while typing, and a plan that aim run refuses are shown in words and log no console error (findings O13)."""
    server, _ = site
    scenario = server.config.scenarios / "plea.yaml"
    original = scenario.read_text(encoding="utf-8")
    with playwright_api.sync_playwright() as pw:
        browser = _browser(pw)
        page = browser.new_page(viewport=VIEWPORT)
        errors: list[str] = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        expect = playwright_api.expect
        page.goto(f"{server.base}/?token={server.token}")
        page.goto(f"{server.base}/#/results?run=20991231T000000Z-gone")
        expect(page.get_by_role("alert")).to_contain_text("There is no run called", timeout=30_000)
        page.goto(f"{server.base}/#/scenarios?file=plea.yaml")
        expect(page.get_by_text("The model under test acts here")).to_be_visible(timeout=30_000)
        page.locator("#yaml-text").fill(original.replace("name: plea", "name: [unclosed"))
        expect(page.get_by_text("opens a YAML list that is never closed")).to_be_visible(
            timeout=30_000
        )
        page.goto(f"{server.base}/#/run?file=plea.yaml")
        expect(page.get_by_role("button", name="Plan and estimate")).to_be_visible(timeout=30_000)
        page.locator("input[list='model-list']").fill("aim/mok")
        page.get_by_role("button", name="Plan and estimate").click()
        expect(page.locator("section[aria-labelledby=plan-h]")).to_contain_text(
            "is not a mock model", timeout=60_000
        )
        assert not errors, errors
        browser.close()
    assert scenario.read_text(encoding="utf-8") == original  # typing does not save
