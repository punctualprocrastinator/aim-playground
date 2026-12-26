"""The brand system (brand/BRAND.md) as the studio and the docs apply it: tokens, contrast, fonts.

Everything is read from the shipped files: the studio's ``static/css/tokens.css`` and the docs'
``docs/stylesheets/aim.css``. Since 23 Dec 2026 the two are one edition: the same roles, values,
faces and font files. Pure file checks: no browser, no [studio] extra needed.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "aim_playground" / "studio" / "static"
TOKENS = STATIC / "css" / "tokens.css"
DOCS_CSS = ROOT / "docs" / "stylesheets" / "aim.css"

ROLES = ("canvas", "surface", "text", "text-muted", "rule", "action", "on-action", "info",
         "state-success", "state-warning", "state-error")  # fmt: skip
TEXT_ROLES = (
    "text",
    "text-muted",
    "action",
    "info",
    "state-success",
    "state-warning",
    "state-error",
)
DOCS_FACES = {
    "gentium-book-plus-latin-400-normal.woff2", "gentium-book-plus-latin-400-italic.woff2",
    "gentium-book-plus-latin-700-normal.woff2", "ibm-plex-mono-latin-400-normal.woff2",
    "ibm-plex-mono-latin-500-normal.woff2",
}  # fmt: skip
FACES = DOCS_FACES  # the studio ships the docs' faces, byte for byte
DOCS_BRIEF = {  # brand/BRAND.md's palette table (studio and docs)
    "light": {"canvas": "#F7F8F5", "surface": "#FFFFFF", "text": "#17191A", "text-muted": "#575E5A",
              "rule": "#D3D8D1", "action": "#1E5A44", "on-action": "#FFFFFF", "info": "#2F5383",
              "state-success": "#2F6B3A", "state-warning": "#80540A", "state-error": "#A3341F"},
    "dark": {"canvas": "#111513", "surface": "#181E1B", "text": "#E7ECE8", "text-muted": "#A3ADA7",
             "rule": "#2D3631", "action": "#8FC9AA", "on-action": "#111513", "info": "#9DB4D6",
             "state-success": "#6FB07A", "state-warning": "#E0A84A", "state-error": "#E8765A"},
}  # fmt: skip
BRIEF = DOCS_BRIEF


def _block(css: str, selector: str) -> dict[str, str]:
    """The colour custom properties set by every rule whose selector is exactly `selector`."""
    pattern = re.compile(r"(?:^|\n)\s*" + re.escape(selector) + r"\s*\{([^}]*)\}")
    bodies = pattern.findall(css)
    assert bodies, f"no rule {selector!r}"
    return {k: v.upper() for body in bodies
            for k, v in re.findall(r"--([a-z-]+):\s*(#[0-9A-Fa-f]{6})\s*;", body)}  # fmt: skip


def _themes(path: Path, light: str, dark: str) -> dict[str, dict[str, str]]:
    css = path.read_text(encoding="utf-8")
    return {"light": _block(css, light), "dark": _block(css, dark)}


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two sRGB colours."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.fixture(scope="module")
def studio_tokens() -> dict[str, dict[str, str]]:
    return _themes(TOKENS, ":root", ':root[data-theme="dark"]')


@pytest.fixture(scope="module")
def docs_tokens() -> dict[str, dict[str, str]]:
    return _themes(DOCS_CSS, '[data-md-color-scheme="default"]', '[data-md-color-scheme="slate"]')


def test_tokens_match_the_brand(studio_tokens, docs_tokens):
    """STUDIO-040 The studio's token file defines every role in both themes with the brand's values; the dark theme under prefers-color-scheme repeats the explicit dark theme; the docs stylesheet defines the same roles with the same values."""
    for theme, values in studio_tokens.items():
        assert set(ROLES) <= set(values), theme
        assert {k: values[k] for k in BRIEF[theme]} == BRIEF[theme], theme
    assert studio_tokens == docs_tokens
    css = TOKENS.read_text(encoding="utf-8")
    media = css[css.index("@media (prefers-color-scheme: dark)") :]
    assert _block(media, ':root:where(:not([data-theme="light"]))') == studio_tokens["dark"]
    assert docs_tokens == DOCS_BRIEF
    assert set(ROLES) == set(docs_tokens["light"]) == set(docs_tokens["dark"])
    assert studio_tokens["light"] != studio_tokens["dark"]


@pytest.mark.parametrize("surface", ["studio", "docs"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_text_and_state_pair_passes_wcag_aa(studio_tokens, docs_tokens, surface, theme):
    """STUDIO-041 Contrast computed from the token files (studio and docs): every text and state colour on the canvas and on raised surfaces is at least 4.5:1 (WCAG AA), text on the action colour too, and the focus ring (action) is at least 3:1 against both backgrounds."""
    t = (studio_tokens if surface == "studio" else docs_tokens)[theme]
    for role in TEXT_ROLES:
        for ground in ("canvas", "surface"):
            ratio = contrast(t[role], t[ground])
            assert ratio >= 4.5, f"{theme}: {role} on {ground} is {ratio:.2f}:1"
    assert contrast(t["on-action"], t["action"]) >= 4.5
    for ground in ("canvas", "surface"):
        assert contrast(t["action"], t[ground]) >= 3.0
    assert contrast(t["text"], t["canvas"]) >= 12  # body text is far above the floor


def test_contrast_formula():
    """STUDIO-042 The contrast function reproduces known WCAG values (black on white 21:1, the brief's measured text pair 14.8:1)."""
    assert contrast("#000000", "#FFFFFF") == pytest.approx(21.0)
    assert contrast("#1F1A15", "#F3EDE1") == pytest.approx(14.8, abs=0.1)
    assert contrast("#777777", "#777777") == pytest.approx(1.0)


def test_fonts_are_self_hosted():
    """STUDIO-043 Only the brand's OFL faces, in the listed weights, are shipped (latin subsets) with their licences, in the studio and the docs each; nothing loads from another origin and no off-brand face is named."""
    folders = {
        STATIC / "fonts": (FACES, {"OFL-Gentium-Book-Plus.txt", "OFL-IBM-Plex-Mono.txt"}, TOKENS),
        ROOT / "docs" / "stylesheets" / "fonts": (DOCS_FACES, {"OFL-Gentium-Book-Plus.txt", "OFL-IBM-Plex-Mono.txt"}, DOCS_CSS),
    }  # fmt: skip
    for folder, (faces, licences, stylesheet) in folders.items():
        assert {p.name for p in folder.glob("*.woff2")} == faces, folder
        assert {p.name for p in folder.glob("OFL-*.txt")} == licences, folder
        for licence in folder.glob("OFL-*.txt"):
            assert "SIL OPEN FONT LICENSE" in licence.read_text(encoding="utf-8").upper()
        css = stylesheet.read_text(encoding="utf-8")
        for face in faces:
            assert face in css, face
            assert (folder / face).read_bytes() == (
                ROOT / "docs" / "stylesheets" / "fonts" / face
            ).read_bytes()
    shipped = [*STATIC.rglob("*.css"), *STATIC.rglob("*.js"), STATIC / "index.html", DOCS_CSS]
    for path in shipped:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?:src|href|url)\s*[=(]\s*[\"']?(?:https?:)?//", text), path
        assert not re.search(r"\b(Inter|Roboto)\b", text), path
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for name in (
        "IBM Plex Mono",
        "Gentium Book Plus",
        "@fontsource",
    ):
        assert name in notices, name


def test_docs_theme_keys():
    """STUDIO-044 The docs site uses the brand: two schemes with a toggle, self-hosted fonts (theme.font false), the aim.css stylesheet, the mark as logo and the favicon."""

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda *_: None)
    config = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_Loader)  # noqa: S506 - SafeLoader subclass
    theme = config["theme"]
    assert theme["font"] is False and theme["favicon"] == "assets/brand/favicon.svg"
    assert [p["scheme"] for p in theme["palette"]] == ["default", "slate"]
    assert all("toggle" in p for p in theme["palette"])
    assert "stylesheets/aim.css" in config["extra_css"]
    logo = ROOT / theme["custom_dir"] / "partials" / "logo.html"
    assert "currentColor" in logo.read_text(encoding="utf-8")
    assert (ROOT / "docs" / theme["favicon"]).is_file()
    assert (ROOT / "brand" / "BRAND.md").is_file()


def test_the_ui_draws_no_glyph_icons():
    """STUDIO-045 The studio uses one SVG icon set: no emoji or Unicode symbols stand in for icons, and states always pair an icon with a word."""
    allowed = set("–—…·×−α≥≤’‘“”Δ")
    for path in [*STATIC.rglob("*.js"), *STATIC.rglob("*.css"), STATIC / "index.html"]:
        odd = {c for c in path.read_text(encoding="utf-8") if ord(c) > 0x2000 and c not in allowed}
        assert not odd, (path.name, odd)
    ui = (STATIC / "js" / "ui.js").read_text(encoding="utf-8")
    assert 'h("span", { class: `state ${kind}` }, icon(name), word)' in ui


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_disabled_buttons_are_distinct_and_legible(studio_tokens, theme):
    """STUDIO-046 A disabled button (Save with nothing to save) has no fill and a dashed border, so it differs from the enabled one by shape and colour; its text passes AA on its surface and the enabled action fill passes 3:1 on the page, in both themes; nothing is dimmed with opacity."""
    css = (STATIC / "css" / "studio.css").read_text(encoding="utf-8")
    rule = re.search(r"button:disabled, button\.primary:disabled \{([^}]*)\}", css)
    assert rule, "no disabled-button rule"
    body = rule[1]
    assert "dashed" in body and "var(--surface)" in body and "var(--text-muted)" in body
    assert "opacity" not in body
    t = studio_tokens[theme]
    assert contrast(t["text-muted"], t["surface"]) >= 4.5
    assert contrast(t["text-muted"], t["canvas"]) >= 3.0  # the dashed border
    assert contrast(t["action"], t["canvas"]) >= 3.0 and contrast(t["action"], t["surface"]) >= 3.0


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_heatmap_is_diverging_in_brand_colours(studio_tokens, theme):
    """STUDIO-047 The patching heatmap is diverging around 0 in brand roles only (green above 0, ink below, empty cells dashed), prints each cell's signed value, and that value stays legible on a full-strength cell in both themes."""
    css = (STATIC / "css" / "studio.css").read_text(encoding="utf-8")
    assert re.search(r"\.chart \.heat\.pos \{ fill: var\(--action\); \}", css)
    assert re.search(r"\.chart \.heat\.neg \{ fill: var\(--text\); \}", css)
    heat_rules = re.findall(
        r"\.(?:chart \.heat[\w.-]*|legend \.swatch\.heat-key[\w.-]*) \{([^}]*)\}", css
    )
    for body in heat_rules:
        assert not re.search(r"#[0-9A-Fa-f]{3,6}\b|rgb|hsl", body), body  # roles only, no new hues
    js = (STATIC / "js" / "charts.js").read_text(encoding="utf-8")
    assert 'class: `heat ${v < 0 ? "neg" : "pos"}`' in js and "heat-value" in js
    t = studio_tokens[theme]
    assert contrast(t["canvas"], t["action"]) >= 4.5 and contrast(t["canvas"], t["text"]) >= 4.5


def test_transplant_bars_show_the_sign():
    """STUDIO-049 The transplant 2x2 draws each cell as a bar from a centre line, green to the right for positive and ink to the left for negative, and prints the signed value; no new hues."""
    css = (STATIC / "css" / "studio.css").read_text(encoding="utf-8")
    assert re.search(r"\.dbar-fill\.pos \{ left: 50%; background: var\(--action\); \}", css)
    assert re.search(r"\.dbar-fill\.neg \{ right: 50%; background: var\(--text\); \}", css)
    for body in re.findall(r"\.dbar[\w.:-]* \{([^}]*)\}", css):
        assert not re.search(r"#[0-9A-Fa-f]{3,6}\b|rgb|hsl", body), body
    js = (STATIC / "js" / "charts.js").read_text(encoding="utf-8")
    assert (
        'class: `dbar-fill ${v < 0 ? "neg" : "pos"}`' in js and 'signed(v).replace("-", "−")' in js
    )


def test_docs_wordmark_motion_is_accessible():
    """STUDIO-070 The docs header wordmark ("AIM" opening to "AI Morality"): screen readers get the full name once (the logo link and a hidden text name; the moving letters are aria-hidden), the opening only runs under html.aim-wm-play, which the partial's script never sets under reduced motion, and the stylesheet turns every wordmark animation and transition off under prefers-reduced-motion; the animation is about 1.2 s and moves no hard-coded colour."""
    overrides = ROOT / "docs" / "overrides" / "partials"
    header = (overrides / "header.html").read_text(encoding="utf-8")
    assert '{% include "partials/wordmark.html" %}' in header
    assert (
        'aria-label="AI Morality Playground"' in header
        and 'title="AI Morality Playground"' in header
    )
    mark = (overrides / "wordmark.html").read_text(encoding="utf-8")
    body = re.sub(r"\{#.*?#\}", "", mark, flags=re.S)
    assert body.count("AI Morality Playground") == 1  # read once, as one string
    assert re.search(r'<span class="aim-wm__name">AI Morality Playground</span>', body)
    ink = re.search(r'<span class="aim-wm__ink" aria-hidden="true">(.*)</span></span>', body)
    assert ink, "the visible letters are hidden from screen readers"
    assert re.sub(r"<[^>]+>|&nbsp;", "", ink.group(1)) == "AIMorality Playground"
    assert "prefers-reduced-motion: reduce" in body and "aim-wm-play" in body
    css = DOCS_CSS.read_text(encoding="utf-8")
    reduced = re.search(r"@media \(prefers-reduced-motion: reduce\) \{(.*?)\n\}", css, re.S)
    assert reduced, "aim.css has a reduced-motion block"
    assert re.search(r"\.aim-wm__grow, \.aim-wm__grow > span, [^{]*\{ animation: none !important; transition: none !important; \}",
                     reduced.group(1))  # fmt: skip
    assert ".aim-wm__name { position: absolute;" in css  # visually hidden, not display: none
    for rule in re.findall(r"html\.aim-wm-play [^{]+\{ animation: [^}]*\}", css):
        assert "1.2s" in rule, rule
    keyframes = re.findall(r"@keyframes aim-wm-\w+ \{(.*?)\}\s*\}", css, re.S)
    assert len(keyframes) == 3  # open, ink, swing
    for frames in keyframes:
        assert not re.search(r"#[0-9A-Fa-f]{3,6}\b|rgb|hsl", frames), frames
