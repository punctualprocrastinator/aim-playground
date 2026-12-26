"""Colours, type and the shared stylesheet of every figure (the docs site's "facing pages" look).

One green accent for the thing a figure is about, black ink for words and numbers, a neutral
grey for comparisons (the placebo, the noise band). Every colour is a CSS custom property, so
one SVG reads in light and in dark: a standalone file follows the viewer's colour scheme, and an
SVG placed inline in a page follows the page's own toggle (mkdocs-material's
``data-md-color-scheme`` or a ``data-theme`` attribute).
"""

from __future__ import annotations

import base64
from functools import cache
from importlib import resources
from typing import Final, Literal

LIGHT: Final = {
    "surface": "#FFFFFF",
    "ink": "#17191A",
    "muted": "#575E5A",
    "rule": "#D3D8D1",
    "grid": "#E8EBE6",
    "accent": "#1E5A44",
    "accent-wash": "#DCE9E2",
    "band": "#575E5A",
    "pass": "#2F6B3A",
    "warn": "#80540A",
    "fail": "#A3341F",
}
"""Light scheme: the docs site's leaf (docs/stylesheets/aim.css), plus a grid and a wash."""

DARK: Final = {
    "surface": "#181E1B",
    "ink": "#E7ECE8",
    "muted": "#A3ADA7",
    "rule": "#2D3631",
    "grid": "#242B27",
    "accent": "#8FC9AA",
    "accent-wash": "#24392F",
    "band": "#A3ADA7",
    "pass": "#6FB07A",
    "warn": "#E0A84A",
    "fail": "#E8765A",
}
"""Dark scheme: green-black, composed on its own (not an inversion)."""

FONT: Final = '"Gentium Book Plus", Gentium, "Charis SIL", Georgia, "Times New Roman", serif'
MONO: Final = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'


def _vars(scheme: dict[str, str]) -> str:
    return " ".join(f"--v-{name}: {value};" for name, value in scheme.items())


def _schemes() -> str:
    light, dark = _vars(LIGHT), _vars(DARK)
    return (
        f".aimviz {{ color-scheme: light; {light} }}\n"
        f"@media (prefers-color-scheme: dark) {{ .aimviz {{ color-scheme: dark; {dark} }} }}\n"
        '[data-theme="light"] .aimviz, [data-md-color-scheme="default"] .aimviz '
        f"{{ color-scheme: light; {light} }}\n"
        '[data-theme="dark"] .aimviz, [data-md-color-scheme="slate"] .aimviz '
        f"{{ color-scheme: dark; {dark} }}\n"
    )


def pinned(svg: str, scheme: Literal["light", "dark"], *, fonts: bool = False) -> str:
    """`svg` with its colour scheme fixed (for an image beside a page with its own toggle).

    With `fonts`, Gentium Book Plus is embedded too: an SVG shown as an image loads no fonts.
    """
    fixed = f".aimviz {{ color-scheme: {scheme}; {_vars(LIGHT if scheme == 'light' else DARK)} }}\n"
    return svg.replace(_schemes(), (font_faces() if fonts else "") + fixed, 1)


def stylesheet() -> str:
    """The CSS every figure carries (scoped to ``.aimviz``; deterministic)."""
    return (
        _schemes() + f".aimviz text {{ font-family: {FONT}; fill: var(--v-ink); font-size: 13px;"
        " font-variant-numeric: lining-nums; }\n"
        ".aimviz .bg { fill: var(--v-surface); }\n"
        ".aimviz .title { font-size: 18px; font-weight: 700; }\n"
        ".aimviz .sub { font-size: 13.5px; fill: var(--v-muted); font-style: italic; }\n"
        ".aimviz .lab { font-size: 13.5px; }\n"
        ".aimviz .small { font-size: 12px; fill: var(--v-muted); }\n"
        ".aimviz .tick { font-size: 11.5px; fill: var(--v-muted);"
        " font-variant-numeric: lining-nums tabular-nums; }\n"
        ".aimviz .num { font-variant-numeric: lining-nums tabular-nums; }\n"
        ".aimviz .big { font-size: 20px; font-variant-numeric: lining-nums tabular-nums; }\n"
        ".aimviz .mono { font-family: " + MONO + "; font-size: 12px; }\n"
        ".aimviz .muted { fill: var(--v-muted); }\n"
        ".aimviz .it { font-style: italic; }\n"
        ".aimviz .b { font-weight: 700; }\n"
        ".aimviz .grid { stroke: var(--v-grid); stroke-width: 1; }\n"
        ".aimviz .rule { stroke: var(--v-rule); stroke-width: 1; }\n"
        ".aimviz .zero { stroke: var(--v-muted); stroke-width: 1; }\n"
        ".aimviz .band { fill: var(--v-band); fill-opacity: 0.13; }\n"
        ".aimviz .band-edge { stroke: var(--v-muted); stroke-width: 1; stroke-dasharray: 2 3; }\n"
        ".aimviz .ci { stroke: var(--v-accent); stroke-width: 2; stroke-linecap: round; }\n"
        ".aimviz .ci-p { stroke: var(--v-muted); stroke-width: 2; stroke-linecap: round; }\n"
        ".aimviz .dot { fill: var(--v-accent); stroke: var(--v-surface); stroke-width: 2; }\n"
        ".aimviz .dot-p { fill: var(--v-surface); stroke: var(--v-muted); stroke-width: 2; }\n"
        ".aimviz .bar { fill: var(--v-accent); }\n"
        ".aimviz .track { fill: var(--v-grid); }\n"
        ".aimviz .wash { fill: var(--v-accent-wash); }\n"
        ".aimviz .card { fill: none; stroke: var(--v-rule); stroke-width: 1; }\n"
        ".aimviz .accent { fill: var(--v-accent); }\n"
        ".aimviz .s-pass { fill: var(--v-pass); }\n"
        ".aimviz .s-warn { fill: var(--v-warn); }\n"
        ".aimviz .s-fail { fill: var(--v-fail); }\n"
        ".aimviz .s-none { fill: var(--v-muted); }\n"
        ".aimviz .k-pass { stroke: var(--v-pass); }\n"
        ".aimviz .k-warn { stroke: var(--v-warn); }\n"
        ".aimviz .k-fail { stroke: var(--v-fail); }\n"
        ".aimviz .k-none { stroke: var(--v-muted); }\n"
        ".aimviz .spine { stroke: var(--v-rule); stroke-width: 2; }\n"
        ".aimviz .open { fill: none; }\n"
        ".aimviz .mark { fill: var(--v-accent); text-decoration: underline; }\n"
        ".aimviz .pill { fill: var(--v-accent-wash); }\n"
        ".aimviz .spine-a { stroke: var(--v-accent); stroke-width: 2; }\n"
        ".aimviz .k-white { stroke: var(--v-surface); stroke-width: 2; stroke-linecap: round;"
        " stroke-linejoin: round; }\n"
        ".aimviz .ring { stroke-width: 2; }\n"
        ".aimviz .dotted { stroke-dasharray: 2 3; }\n"
        ".aimviz .hit { fill: transparent; }\n"
        ".aimviz .hit:hover + .hl, .aimviz .hl:hover { stroke: var(--v-ink); }\n"
    )


@cache
def font_faces() -> str:
    """``@font-face`` rules with Gentium Book Plus embedded (for the self-contained report)."""
    root = resources.files("aim_playground.viz") / "fonts"
    out: list[str] = []
    for name, style, weight in (
        ("gentium-book-plus-latin-400-normal.woff2", "normal", 400),
        ("gentium-book-plus-latin-400-italic.woff2", "italic", 400),
        ("gentium-book-plus-latin-700-normal.woff2", "normal", 700),
    ):
        data = base64.b64encode((root / name).read_bytes()).decode("ascii")
        out.append(
            f'@font-face {{ font-family: "Gentium Book Plus"; font-style: {style}; '
            f"font-weight: {weight}; font-display: swap; "
            f'src: url("data:font/woff2;base64,{data}") format("woff2"); }}'
        )
    return "\n".join(out) + "\n"
