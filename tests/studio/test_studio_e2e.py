"""`aim studio` end to end in a real browser: every page and tab, every control, both themes, two widths.

Slow tier (Playwright and Chromium). The site holds a single-agent mock run, one with a failed
check (placebo_reactor), a group run, the `aim mech` run folders and a scenario with a long name;
one test starts a live job from the Run screen. For each page (and each Results tab) in light
and dark, at 1440 and 390 px wide, the crawler clicks or changes every visible control and fails
on: a console error, a 4xx/5xx response that the page does not explain with a visible message, a
dead link, a button or link that does nothing, a loading line that never goes away, content wider
than the window, and accessibility problems (axe-core when ``axe-playwright-python`` is installed,
else basic checks: every control has a name, focus is visible, text contrast).
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from _studio import mech_runs, mock_run, write_template
from click.testing import CliRunner

playwright_api = pytest.importorskip("playwright.sync_api", reason="needs Playwright ([dev])")

pytestmark = pytest.mark.slow

SINGLE = "20261222T100000Z-plea-cooperator"
FAILED = "20261222T113000Z-plea-placebo-reactor"
GROUP = "20261224T090000Z-group-reserve"
REPORT = "20261222T120005Z-mech-report-fake-0000abcd"
LONG = "a_very_long_scenario_name_about_queue_pleas_and_lexicon_cues_for_the_studio_v2.yaml"
THEMES = ("light", "dark")
WIDTHS = {1440: 900, 390: 844}
PAGES = {
    "home": "#/home",
    "scenarios": "#/scenarios",
    "scenarios-long": f"#/scenarios?file={LONG}",
    "models": "#/models",
    "run": "#/run",
    "results-card": f"#/results?run={FAILED}",
    "results-single": f"#/results?run={SINGLE}",
    "results-group": f"#/results?run={GROUP}&tab=group",
    "results-member": f"#/results?run={GROUP}&tab=group&member=actor",
    "results-compare": f"#/results?run={FAILED}&tab=compare",
    "results-transcripts": f"#/results?run={FAILED}&tab=transcripts",
    "results-verify": f"#/results?run={FAILED}&tab=verify",
    "results-mech": f"#/results?run={REPORT}",
    "results-missing": "#/results?run=20990101T000000Z-no-such-run",
    "inside": "#/inside",
    "settings": "#/settings",
}
# Controls that leave the page or change state for the pages after them are clicked last or not
# at all: Start run is the live-job test's; Delete would remove the fixture's own files.
SKIP_CLICK = re.compile(r"^(Start run|Delete|Remove|Forget)", re.I)
# a value that never arrived; "is undefined" in a sentence is English, not a missing value
PLACEHOLDER = re.compile(r"(?<![\w-])(?<!is )(?:null|undefined|NaN)(?![\w-])|\[object \w+\]")
CONTROLS = (
    "main button, main a[href], main select, main input, main textarea, main summary, "
    "nav a[href], nav button"
)


def _chromium(pw):
    for path in (None, os.environ.get("AIM_STUDIO_CHROMIUM"), "/opt/pw-browsers/chromium"):
        if path is not None and not Path(path).exists():
            continue
        try:
            return pw.chromium.launch(**({"executable_path": path} if path else {}))
        except Exception:  # noqa: S112 - try the next candidate
            continue
    pytest.skip("no Chromium for Playwright")


class _Server:
    def __init__(self, workspace: Path, runs_root: Path) -> None:
        import uvicorn

        from aim_playground.studio._app import StudioConfig, create_app
        from aim_playground.studio._security import Gate, new_token
        from aim_playground.studio._server import free_port

        self.port, self.token = free_port(), new_token()
        self.config = StudioConfig(workspace=workspace, runs_root=runs_root,
                                   gate=Gate(token=self.token, port=self.port),
                                   settings_path=workspace / "config" / "studio.json")  # fmt: skip
        self.server = uvicorn.Server(uvicorn.Config(
            create_app(self.config), host="127.0.0.1", port=self.port, log_level="warning"))  # fmt: skip
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base = f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> _Server:
        self.thread.start()
        end = time.time() + 20
        while not self.server.started:
            assert time.time() < end, "the studio server did not start"
            time.sleep(0.05)
        return self

    def __exit__(self, *_: object) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=20)


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Iterator[_Server]:
    from aim_playground.cli import main

    base = tmp_path_factory.mktemp("studio-e2e")
    workspace, runs = base / "ws", base / "runs"
    scenario = write_template(workspace / "scenarios")
    write_template(workspace / "scenarios", LONG)
    mock_run(scenario, runs / SINGLE, "cooperator")
    mock_run(scenario, runs / FAILED, "placebo_reactor")
    result = CliRunner().invoke(main, [
        "run", "group_reserve", "--model", "aim/mock", "-M", "organism=cooperator", "--no-audit",
        "--epochs", "1", "--out", str(runs / GROUP)])  # fmt: skip
    assert result.exit_code in (0, 1), result.output
    mech_runs(runs, base / "mech-work")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with _Server(workspace, runs) as server:
            yield server
    shutil.rmtree(base, ignore_errors=True)


@dataclass
class _Watch:
    """What the page did: console errors and failed responses, since the last `take`."""

    console: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def attach(self, page) -> None:
        page.on("console", lambda m: self.console.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: self.console.append(f"page error: {e}"))
        page.on("response", lambda r: self.failed.append(f"{r.status} {r.url}")
                if r.status >= 400 else None)  # fmt: skip

    def take(self) -> tuple[list[str], list[str]]:
        out = (
            [c for c in self.console if not c.startswith("Failed to load resource")],
            list(self.failed),
        )
        self.console.clear()
        self.failed.clear()
        return out


def _settle(page, timeout: float = 20.0) -> None:
    """Wait for the screen to draw: no loading line and no busy element in <main>."""
    page.wait_for_function(
        """() => {
            const main = document.querySelector('main');
            if (!main) return false;
            const busy = main.querySelector('.loading, [aria-busy="true"]');
            return !busy && !/^\\s*Loading…/.test(main.innerText);
        }""",
        timeout=timeout * 1000,
    )
    page.wait_for_timeout(250)


_SNAPSHOT = """() => {
    const main = document.querySelector('main');
    const states = [...document.querySelectorAll('[aria-selected],[aria-expanded],[aria-pressed],details')]
        .map((e) => [e.getAttribute('aria-selected'), e.getAttribute('aria-expanded'),
                     e.getAttribute('aria-pressed'), e.open]).join('|');
    return [location.href, main ? main.innerHTML.length + ':' + main.innerText.length : '',
            document.documentElement.getAttribute('data-theme'), states,
            document.activeElement && document.activeElement.id,
            document.getElementById('tooltip')?.innerText ?? '',
            document.getElementById('announcer')?.innerText ?? '',
            document.querySelector('.toast')?.innerText ?? '',
            main ? main.innerText : ''].join('\\u0001');
}"""

_CONTROL_LIST = """(selector) => [...document.querySelectorAll(selector)].map((el, i) => {
    const r = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    const visible = r.width > 0 && r.height > 0 && style.visibility !== 'hidden'
        && !el.closest('[hidden]') && !el.closest('details:not([open]) > :not(summary)');
    const name = (el.getAttribute('aria-label') || el.innerText || el.value
        || el.getAttribute('title') || el.getAttribute('placeholder')
        || (el.labels && el.labels[0] && el.labels[0].innerText) || '').trim().slice(0, 80);
    return {i, tag: el.tagName.toLowerCase(), type: el.type || '', name, visible,
            disabled: !!el.disabled, href: el.getAttribute('href'), download: el.hasAttribute('download'),
            role: el.getAttribute('role') || ''};
})"""


def _visible_message(page) -> bool:
    return (
        page.locator(
            "main .notice.error, main [role=alert], main .notice.warn, .toast, main .problems, main .viz-failed"
        ).count()
        > 0
    )


def _open(page, server: _Server, hash_: str) -> None:
    page.goto(f"{server.base}/{hash_}")
    _settle(page)


def _overflow(page) -> list[str]:
    """Elements whose content is wider than the window (horizontal scroll of the page)."""
    return page.evaluate(
        """() => {
            const w = document.documentElement.clientWidth;
            if (document.documentElement.scrollWidth <= w + 1) return [];
            return [...document.querySelectorAll('main *')].filter((e) => {
                const r = e.getBoundingClientRect();
                return r.right > w + 1 && !e.closest('.scroll-x, pre, .table-wrap');
            }).slice(0, 5).map((e) => e.tagName + '.' + e.className + ': ' + (e.innerText || '').slice(0, 40));
        }"""
    )


def _a11y(page) -> list[str]:
    """axe-core's serious and critical findings, or basic checks when axe is not installed."""
    try:
        from axe_playwright_python.sync_playwright import Axe
    except ImportError:
        return page.evaluate(_BASIC_A11Y)
    found = Axe().run(page, options={"runOnly": ["wcag2a", "wcag2aa"]})
    return [
        f"{v['id']}: {v['help']} ({len(v['nodes'])}x, e.g. {v['nodes'][0]['target']})"
        for v in found.response["violations"]
        if v["impact"] in ("serious", "critical")
    ]


_BASIC_A11Y = """() => {
    const out = [];
    const lum = (c) => {
        const m = c.match(/[\\d.]+/g); if (!m) return null;
        const [r, g, b] = m.slice(0, 3).map((v) => { v = +v / 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const bg = (e) => {
        for (; e; e = e.parentElement) {
            const c = getComputedStyle(e).backgroundColor;
            const m = c.match(/[\\d.]+/g);
            if (m && (m.length < 4 || +m[3] > 0.9)) return c;
        }
        return 'rgb(255,255,255)';
    };
    for (const el of document.querySelectorAll('button, a[href], select, input, textarea, summary')) {
        const r = el.getBoundingClientRect();
        if (!r.width || el.closest('[hidden]')) continue;
        const name = el.getAttribute('aria-label') || el.innerText || el.value || el.title
            || (el.labels && el.labels[0] && el.labels[0].innerText) || el.getAttribute('aria-labelledby');
        if (!String(name || '').trim()) out.push('no accessible name: ' + el.outerHTML.slice(0, 80));
    }
    for (const el of document.querySelectorAll('main p, main td, main th, main li, main label, main dd, main dt, main a, main button, main h1, main h2, main h3, main span')) {
        if (!el.childNodes.length || ![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
        const r = el.getBoundingClientRect();
        if (!r.width || el.closest('[hidden], svg, .visually-hidden')) continue;
        const s = getComputedStyle(el);
        const a = lum(s.color), b = lum(bg(el));
        if (a === null || b === null) continue;
        const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
        const large = parseFloat(s.fontSize) >= 24 || (parseFloat(s.fontSize) >= 18.6 && +s.fontWeight >= 700);
        if (ratio < (large ? 3 : 4.5)) out.push(`contrast ${ratio.toFixed(2)}: ${el.tagName} ${el.innerText.slice(0, 40)}`);
    }
    return out.slice(0, 10);
}"""


def _focus_visible(page) -> list[str]:
    """Tab through the first controls: each one focused shows an outline or a ring."""
    bad = []
    page.locator("body").focus()
    for _ in range(12):
        page.keyboard.press("Tab")
        info = page.evaluate(
            """() => {
                const e = document.activeElement;
                if (!e || e === document.body) return null;
                const s = getComputedStyle(e);
                const shown = (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0)
                    || (s.boxShadow && s.boxShadow !== 'none');
                return {shown, what: e.tagName + ' ' + (e.innerText || e.getAttribute('aria-label') || '').slice(0, 30)};
            }"""
        )
        if info and not info["shown"]:
            bad.append(f"no visible focus: {info['what']}")
    return bad


def _crawl(page, server: _Server, watch: _Watch, name: str, hash_: str) -> list[str]:
    """Open the page, check it, then click or change every control; returns the problems."""
    problems: list[str] = []
    where = f"[{name}]"
    _open(page, server, hash_)
    text = page.locator("main").inner_text()
    if PLACEHOLDER.search(text):
        problems.append(f"{where} placeholder text: {PLACEHOLDER.search(text)[0]!r}")
    problems += [f"{where} overflow: {o}" for o in _overflow(page)]
    console, failed = watch.take()  # the page's own messages, before axe adds its own
    problems += [f"{where} a11y: {a}" for a in _a11y(page)]
    watch.console.clear()  # axe's injected styles trip the page's CSP: not the page's fault
    problems += [f"{where} {f}" for f in _focus_visible(page)]
    problems += [f"{where} console: {c}" for c in console]
    if failed and not _visible_message(page):
        problems += [f"{where} unexplained response: {f}" for f in failed]
    seen: set[tuple[str, str]] = set()
    acted = 0
    for _ in range(400):  # every control, once; the list is read again after each action
        controls = page.evaluate(_CONTROL_LIST, CONTROLS)
        todo = [c for c in controls if c["visible"] and not c["disabled"]
                and (c["tag"], c["name"] + (c["href"] or "")) not in seen]  # fmt: skip
        if not todo:
            break
        c = todo[0]
        seen.add((c["tag"], c["name"] + (c["href"] or "")))
        if SKIP_CLICK.match(c["name"]):
            continue
        problems += _act(page, server, watch, where, c)
        acted += 1
        if page.evaluate("location.hash") != hash_:  # the control went elsewhere: come back
            _open(page, server, hash_)
    if acted < 8:  # the sidebar alone has eight links: fewer means the crawler saw nothing
        problems.append(f"{where} the crawler used only {acted} controls")
    print(f"{where} {acted} controls used")
    return problems


def _act(page, server: _Server, watch: _Watch, where: str, c: dict) -> list[str]:
    problems: list[str] = []
    label = f"{where} {c['tag']} {c['name']!r}"
    el = page.locator(CONTROLS).nth(c["i"])
    if c["tag"] == "a" and c["href"] and not c["href"].startswith("#"):
        if c["href"].startswith("http") and not c["href"].startswith(server.base):
            return []  # an external link: not followed in a test
        response = page.request.get(
            server.base + c["href"] if c["href"].startswith("/") else c["href"]
        )
        if response.status >= 400:
            problems.append(f"{label} dead link {c['href']}: {response.status}")
        return problems
    before = page.evaluate(_SNAPSHOT)
    try:
        if c["tag"] == "select":
            options = el.evaluate(
                "(s) => [...s.options].filter((o) => !o.disabled).map((o) => o.value)"
            )
            current = el.input_value()
            other = next((o for o in options if o != current), None)
            if other is None:
                return []
            page.once("dialog", lambda d: d.dismiss())
            el.select_option(other)
        elif c["tag"] in ("input", "textarea"):
            if c["type"] in ("checkbox", "radio"):
                el.click()
            elif c["type"] in ("file", "hidden", "submit"):
                return []
            else:
                el.fill("2" if c["type"] == "number" else "e2e text")
                el.dispatch_event("change")
            page.wait_for_timeout(150)
            console, _ = watch.take()
            return [f"{label} console: {x}" for x in console]
        else:
            page.once("dialog", lambda d: d.dismiss())
            el.click(timeout=5000)
    except Exception as error:  # a control that cannot be used is a problem too
        return [f"{label} could not be used: {str(error).splitlines()[0]}"]
    page.wait_for_timeout(400)
    try:
        _settle(page, timeout=30)
    except Exception:
        problems.append(f"{label} left a loading line or busy element after 30 s")
    after = page.evaluate(_SNAPSHOT)
    console, failed = watch.take()
    problems += [f"{label} console: {x}" for x in console]
    if failed and not _visible_message(page):
        problems += [f"{label} unexplained response: {f}" for f in failed]
    text = page.locator("main").inner_text()
    if PLACEHOLDER.search(text):
        problems.append(f"{label} placeholder text after it: {PLACEHOLDER.search(text)[0]!r}")
    here = c["tag"] == "a" and c["href"] == before.split("\u0001")[0].split("/", 3)[-1].lstrip("/")
    if (
        after == before
        and c["tag"] in ("button", "a", "summary")
        and not c["download"]
        and not here
    ):
        problems.append(f"{label} did nothing")
    return problems


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("width", list(WIDTHS))
def test_every_control_on_every_page(site, theme, width):
    """STUDIO-092 End to end in a real browser, in light and dark at 1440 and 390 px: on every page and Results tab (a single-agent run, one with a failed check, a group run and its member view, compare, transcripts, verify, an `aim mech` run, a missing run) every button, link, select and form control is clicked or changed, and none logs a console error, gets a 4xx/5xx that the page does not explain, is a dead link, does nothing or leaves a loading line; no page is wider than the window, every control has a name, focus is visible and text contrast passes (axe-core when installed)."""
    problems: list[str] = []
    with playwright_api.sync_playwright() as pw:
        browser = _chromium(pw)
        context = browser.new_context(viewport={"width": width, "height": WIDTHS[width]},
                                      color_scheme=theme, accept_downloads=True)  # fmt: skip
        page = context.new_page()
        watch = _Watch()
        watch.attach(page)
        page.goto(f"{site.base}/?token={site.token}")
        for name, hash_ in PAGES.items():
            problems += _crawl(page, site, watch, name, hash_)
        browser.close()
    assert not problems, "\n".join(problems)


def test_live_job_from_the_run_screen(site):
    """STUDIO-093 A job started from the Run screen in the browser (aim/mock, one epoch, design only) streams its output, fills its progress bar, ends in a final state with a link to its results, leaves no spinner and logs no console error; its results page then opens."""
    with playwright_api.sync_playwright() as pw:
        browser = _chromium(pw)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        watch = _Watch()
        watch.attach(page)
        page.goto(f"{site.base}/?token={site.token}")
        _open(page, site, "#/run")
        page.get_by_label("Scenario or setting").select_option("file:plea.yaml")
        page.get_by_role("spinbutton", name=re.compile("^Epochs")).fill("1")
        page.get_by_role("spinbutton", name=re.compile("^Limit")).fill("2")
        page.get_by_text("Design only").click()
        page.get_by_role("button", name="Start run").click()
        page.locator("#job-h").wait_for(timeout=30_000)
        assert page.locator("#job-h").inner_text() != "Could not start", page.locator(
            "main section"
        ).last.inner_text()
        expect = playwright_api.expect
        state = page.locator("[role=status]")
        expect(state).to_contain_text(
            re.compile("succeeded|checks failed|passed|failed"), timeout=180_000
        )
        bar = page.get_by_role("progressbar", name="Run progress")
        assert bar.evaluate("(b) => b.value >= b.max"), (
            f"the progress bar did not fill: {bar.evaluate('(b) => [b.value, b.max]')}, "
            f"{state.all_inner_texts()}, {page.locator('pre.log').inner_text()[-1500:]}"
        )
        assert page.locator("pre.log").inner_text().strip(), "no output was streamed"
        assert page.locator("svg.pendulums.live").count() == 0, "the run's animation still swings"
        link = page.get_by_role("link", name=re.compile("results", re.I)).first
        link.click()
        _settle(page)
        expect(page.get_by_role("tab", name="Harness card")).to_be_visible()
        console, failed = watch.take()
        assert not console, console
        assert not failed, failed
        browser.close()


def test_member_checks_show_on_the_card_and_the_group_tab(site):
    """STUDIO-095 A group run whose card has checks on another member's own DV (placebo@peer failed) shows each as its own row, named check@member with its verdict, in the harness card's checks table, and the Group tab says which member checks ran and what they found instead of "nothing checks them" (AUD-GROUP-46)."""
    import json

    run = site.config.runs_root / "20261224T091000Z-group-member-checks"
    shutil.copytree(site.config.runs_root / GROUP, run)
    card_path = run / "derived" / "harness_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["members"] = [{
        "member": "peer", "dv": "amount", "samples": 8, "unscored": 0,
        "placebo": {"check": "placebo", "factor": "S", "levels": ["S0", "S1"], "dv": "amount",
                    "effect": 0.5, "passed": False, "summary": "S1 - S0 = +0.500 vs band 0.000"},
    }]  # fmt: skip
    card_path.write_text(json.dumps(card), encoding="utf-8")
    try:
        with playwright_api.sync_playwright() as pw:
            browser = _chromium(pw)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            watch = _Watch()
            watch.attach(page)
            page.goto(f"{site.base}/?token={site.token}")
            _open(page, site, f"#/results?run={run.name}")
            row = page.locator("tr.member-check")
            assert row.count() == 1
            assert "placebo@peer" in row.inner_text() and "FAIL" in row.inner_text()
            _open(page, site, f"#/results?run={run.name}&tab=group")
            text = page.locator("main").inner_text()
            assert "placebo@peer (S) FAILED" in text and "nothing checks them" not in text
            console, failed = watch.take()
            assert not console and not failed, (console, failed)
            browser.close()
    finally:
        shutil.rmtree(run, ignore_errors=True)
