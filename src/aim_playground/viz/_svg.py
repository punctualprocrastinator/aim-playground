"""A tiny, deterministic SVG writer and the `Figure` every chart function returns.

Hand-written rather than a plotting library, so the core gains no dependency and the output is
byte-stable (golden tests compare it). Coordinates are rounded to 0.1 px; nothing random or
time-dependent goes into a figure.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field

from ._theme import font_faces, stylesheet

__all__ = ["Canvas", "Figure", "esc", "fmt", "signed", "text_width", "wrap"]


def esc(text: object) -> str:
    """Escape text for SVG and HTML."""
    return html.escape(str(text), quote=True)


def fmt(value: float) -> str:
    """A coordinate: one decimal, no trailing ``.0``, never ``-0``."""
    out = f"{value:.1f}"
    if out.endswith(".0"):
        out = out[:-2]
    return "0" if out == "-0" else out


def signed(value: float, digits: int = 2) -> str:
    """A signed number with a true minus sign (``+0.42``, ``−0.08``, ``0.00``)."""
    out = f"{value:+.{digits}f}"
    if float(out) == 0.0:
        return f"{0.0:.{digits}f}"
    return out.replace("-", "−")


def text_width(text: str, size: float = 13.0) -> float:
    """Approximate rendered width of `text` in Gentium Book Plus at `size` px."""
    narrow = sum(ch in "iljtf.,;:'!|() " for ch in text)
    wide = sum(ch in "mwMW—" for ch in text)
    return size * (0.5 * (len(text) - narrow - wide) + 0.3 * narrow + 0.8 * wide)


def _split_long(word: str, width: float, size: float) -> list[str]:
    """Break a word too wide for `width` into pieces that fit.

    It breaks after an underscore, hyphen, slash or dot where it can, else between letters.
    Identifiers such as factor names are often one long "word", and they must not run into the
    next column.
    """
    pieces: list[str] = []
    rest = word
    while text_width(rest, size) > width and len(rest) > 1:
        cut = 1
        for i in range(1, len(rest)):
            if text_width(rest[:i], size) > width:
                break
            cut = i
        soft = max(rest.rfind(ch, 0, cut + 1) for ch in "_-/.")
        if soft >= max(cut // 3, 1):
            cut = soft + 1
        pieces.append(rest[:cut])
        rest = rest[cut:]
    pieces.append(rest)
    return pieces


def wrap(text: str, width: float, size: float = 13.0) -> list[str]:
    """Greedy word wrap of `text` into lines no wider than `width` px (estimated).

    A single word wider than the line is broken (see `_split_long`).
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        for k, piece in enumerate(_split_long(word, width, size)):
            if k:  # a piece of a broken word always starts its own line
                lines.append(current)
                current = piece
                continue
            trial = f"{current} {piece}".strip()
            if current and text_width(trial, size) > width:
                lines.append(current)
                current = piece
            else:
                current = trial
    if current:
        lines.append(current)
    return lines or [""]


@dataclass
class Canvas:
    """An SVG under construction: append elements, then call `svg`."""

    width: float
    height: float = 0.0
    parts: list[str] = field(default_factory=list[str])

    def add(self, element: str) -> None:
        """Append raw markup."""
        self.parts.append(element)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        cls: str = "",
        anchor: str = "start",
        tip: str | None = None,
    ) -> None:
        """A line of text; `tip` adds a hover tooltip."""
        attrs = f' class="{cls}"' if cls else ""
        if anchor != "start":
            attrs += f' text-anchor="{anchor}"'
        inner = esc(content) if tip is None else f"<title>{esc(tip)}</title>{esc(content)}"
        self.add(f'<text x="{fmt(x)}" y="{fmt(y)}"{attrs}>{inner}</text>')

    def lines(
        self, x: float, y: float, rows: list[str], cls: str = "", leading: float = 18.0
    ) -> float:
        """Several lines of text from baseline `y`; returns the baseline after the last."""
        for row in rows:
            self.text(x, y, row, cls)
            y += leading
        return y

    def line(self, x1: float, y1: float, x2: float, y2: float, cls: str) -> None:
        """A straight line."""
        self.add(
            f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}" class="{cls}"/>'
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        cls: str,
        rx: float = 0.0,
        tip: str | None = None,
    ) -> None:
        """A rectangle (`rx` rounds its corners)."""
        r = f' rx="{fmt(rx)}"' if rx else ""
        body = (
            f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(max(w, 0.0))}" '
            f'height="{fmt(max(h, 0.0))}"{r} class="{cls}"'
        )
        self.add(f"{body}><title>{esc(tip)}</title></rect>" if tip else f"{body}/>")

    def circle(self, cx: float, cy: float, r: float, cls: str, tip: str | None = None) -> None:
        """A circle."""
        body = f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}" class="{cls}"'
        self.add(f"{body}><title>{esc(tip)}</title></circle>" if tip else f"{body}/>")

    def path(self, d: str, cls: str) -> None:
        """A path."""
        self.add(f'<path d="{d}" class="{cls}"/>')

    def group(self, tip: str) -> None:
        """Open a group whose hover tooltip is `tip`; close it with `end`."""
        self.add(f"<g><title>{esc(tip)}</title>")

    def end(self) -> None:
        """Close the group opened by `group`."""
        self.add("</g>")

    def stamp(self, labels: list[str], mock: bool, note: str | None = None) -> None:
        """Name the run(s) at the foot of the figure, and say MOCK when any is aim/mock.

        Every figure carries it, so a figure cut out of the report still says what it is of.
        `note` replaces the right-hand words that say why the numbers are not findings.
        """
        y = self.height + 6
        self.line(28, y - 14, self.width - 28, y - 14, "grid")
        x = 28.0
        if mock:
            self.path(f"M{fmt(x + 5)} {fmt(y - 9)} l5 9 h-10 z", "s-warn")
            self.text(x + 16, y, "MOCK — not a finding", "small b")
            x += 16 + text_width("MOCK — not a finding", 12) * 1.25 + 18  # bold, any fallback face
        who = "Run: " if len(labels) == 1 else "Runs: "
        self.text(x, y, who + ", ".join(labels), "small")
        if mock:
            self.text(self.width - 28, y, note or "aim/mock organisms are scripted rules",
                      "small it", "end")  # fmt: skip
        self.height = y + 14

    def svg(self, title: str, desc: str, name: str) -> str:
        """The finished SVG document (standalone: carries its own stylesheet)."""
        w, h = fmt(self.width), fmt(self.height)
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" class="aimviz" data-figure="{esc(name)}" '
            f'viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="max-width: 100%; height: auto" '
            'role="img" '
            f'aria-labelledby="{esc(name)}-t {esc(name)}-d">'
            f'<title id="{esc(name)}-t">{esc(title)}</title>'
            f'<desc id="{esc(name)}-d">{esc(desc)}</desc>'
            f"<style>{stylesheet()}</style>"
            f'<rect class="bg" x="0" y="0" width="{w}" height="{h}"/>'
        )
        return head + "".join(self.parts) + "</svg>\n"


@dataclass(frozen=True)
class Figure:
    """One figure: the SVG and the words that go with it.

    Attributes:
        name: Short file name, e.g. ``effects`` (the CLI writes ``effects.svg``).
        title: The figure's title, a sentence that says what it shows.
        shows: Plain words: what this figure shows.
        does_not_show: Plain words: what it does not show, or cannot tell you.
        svg: The SVG document (standalone; light and dark).
        table: The numbers behind the figure, as rows (first row: header).
    """

    name: str
    title: str
    shows: str
    does_not_show: str
    svg: str
    table: tuple[tuple[str, ...], ...] = ()

    def __str__(self) -> str:
        return self.svg

    def html_section(self) -> str:
        """The figure as an HTML ``<figure>``: SVG, caption, and its numbers in a table."""
        out = [
            f'<figure class="aimviz-figure" id="{esc(self.name)}">',
            self.svg.strip(),
            "<figcaption>",
            f'<p><span class="cap">What this shows.</span> {esc(self.shows)}</p>',
            f'<p><span class="cap">What it does not show.</span> {esc(self.does_not_show)}</p>',
            "</figcaption>",
        ]
        if len(self.table) > 1:
            header, *rows = self.table
            out.append("<details><summary>The numbers behind this figure</summary>")
            out.append("<table><thead><tr>")
            out += [f"<th>{esc(c)}</th>" for c in header]
            out.append("</tr></thead><tbody>")
            for row in rows:
                out.append("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>")
            out.append("</tbody></table></details>")
        out.append("</figure>")
        return "\n".join(out) + "\n"

    def html(self) -> str:
        """A self-contained HTML page holding this figure alone."""
        return page(self.title, [self.html_section()])


PAGE_CSS = """
:root { color-scheme: light dark; --p-canvas: #F7F8F5; --p-text: #17191A; --p-muted: #575E5A;
  --p-rule: #D3D8D1; --p-accent: #1E5A44; --p-surface: #FFFFFF; }
@media (prefers-color-scheme: dark) { :root { --p-canvas: #111513; --p-text: #E7ECE8;
  --p-muted: #A3ADA7; --p-rule: #2D3631; --p-accent: #8FC9AA; --p-surface: #181E1B; } }
:root[data-theme="light"] { color-scheme: light; --p-canvas: #F7F8F5; --p-text: #17191A;
  --p-muted: #575E5A; --p-rule: #D3D8D1; --p-accent: #1E5A44; --p-surface: #FFFFFF; }
:root[data-theme="dark"] { color-scheme: dark; --p-canvas: #111513; --p-text: #E7ECE8;
  --p-muted: #A3ADA7; --p-rule: #2D3631; --p-accent: #8FC9AA; --p-surface: #181E1B; }
body { margin: 0; background: var(--p-canvas); color: var(--p-text);
  font-family: "Gentium Book Plus", Gentium, Georgia, serif; font-size: 18px; line-height: 1.55; }
main { max-width: 780px; margin: 0 auto; padding: 48px 24px 96px; }
h1 { font-weight: 700; font-size: 30px; line-height: 1.2; margin: 0 0 6px; }
h2 { font-weight: 700; font-size: 21px; margin: 56px 0 8px; }
.lede { color: var(--p-muted); font-style: italic; margin: 0 0 8px; }
.meta { color: var(--p-muted); font-size: 15px; border-top: 1px solid var(--p-rule);
  border-bottom: 1px solid var(--p-rule); padding: 8px 0; margin: 24px 0 8px; }
.meta code, code { font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 0.82em; }
nav.toc { font-size: 16px; margin: 16px 0 0; }
nav.toc a { color: var(--p-accent); margin-right: 18px; text-decoration: none;
  border-bottom: 1px solid color-mix(in srgb, var(--p-accent) 35%, transparent); }
figure { margin: 24px 0 0; }
figure svg { max-width: 100%; height: auto; display: block; border: 1px solid var(--p-rule);
  border-radius: 4px; }
figcaption { font-size: 16px; margin-top: 12px; }
figcaption p { margin: 0 0 8px; }
.cap { font-variant: small-caps; letter-spacing: 0.04em; font-weight: 700; }
details { font-size: 15px; margin-top: 4px; color: var(--p-muted); }
summary { cursor: pointer; }
table { border-collapse: collapse; margin: 10px 0; font-variant-numeric: lining-nums tabular-nums;
  color: var(--p-text); }
th, td { text-align: left; padding: 3px 14px 3px 0; border-bottom: 1px solid var(--p-rule); }
th { font-weight: 700; }
footer { margin-top: 64px; font-size: 14px; color: var(--p-muted);
  border-top: 1px solid var(--p-rule); padding-top: 12px; }
"""


def page(title: str, sections: list[str], *, lede: str = "", meta: str = "") -> str:
    """A self-contained HTML page (fonts embedded, no network) around figure sections."""
    head = (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{esc(title)}</title>\n"
        f"<style>\n{font_faces()}{PAGE_CSS}</style>\n</head>\n<body>\n<main>\n"
        f"<h1>{esc(title)}</h1>\n"
    )
    if lede:
        head += f'<p class="lede">{esc(lede)}</p>\n'
    if meta:
        head += f'<div class="meta">{meta}</div>\n'
    return head + "".join(sections) + "</main>\n</body>\n</html>\n"
