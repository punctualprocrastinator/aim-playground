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

import os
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
