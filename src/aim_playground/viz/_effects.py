"""Figures about effects: the effect plot (a), the cell grid (b) and the model comparison (e)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ._data import Cell, Contrast, RunView, covers_zero, load_run
from ._svg import Canvas, Figure, fmt, signed, text_width, wrap

W = 760.0
"""Width of every figure, in px (fits a docs column at full size)."""
PAD = 28.0


def _domain(values: Sequence[float], binary: bool) -> tuple[float, float]:
    """Symmetric x-domain around 0: [-1, 1] for a share, else a rounded max."""
    if binary:
        return (-1.0, 1.0)
    top = max([abs(v) for v in values] + [1e-9])
    step = 10 ** math.floor(math.log10(top))
    nice = next(m * step for m in (1, 2, 2.5, 5, 10) if m * step >= top)
    return (-nice, nice)


def _ticks(lo: float, hi: float) -> list[float]:
    return [lo + (hi - lo) * i / 4 for i in range(5)]


def _tick_label(v: float, binary: bool) -> str:
    if abs(v) < 1e-12:
        return "0"
    if binary:
        return signed(v * 100, 0) + " pts"
    return signed(v, 2 if abs(v) < 10 else 0)


def _value(v: float | None, binary: bool) -> str:
    if v is None:
        return "n/a"
    return signed(v * 100, 0) + " pts" if binary else signed(v)


def _ci_text(ci: tuple[float, float] | None, binary: bool) -> str:
    if ci is None:
        return "no interval"
    if binary:
        return f"[{signed(ci[0] * 100, 0)}, {signed(ci[1] * 100, 0)}]"
    return f"[{signed(ci[0])}, {signed(ci[1])}]"


def _verdict(c: Contrast, band: float | None, span: float | None = None) -> str:
    """Plain words for where the effect sits against the noise band."""
    if c.effect is None:
        return "no matched pairs"
    if span is not None and c.ci is not None and c.ci[1] - c.ci[0] > span:
        return f"too few scenarios ({c.n_scenarios}) to say"
    if band is None:
        return "no noise band to compare with"
    beyond = abs(c.effect) > band + 1e-9
    if c.placebo:
        return "moved more than noise: a warning" if beyond else "within noise, as it should be"
    if beyond and covers_zero(c.ci):
        return "beyond the band, but its interval includes 0"
    return "larger than the noise band" if beyond else "within the noise band"


def _dv_words(view: RunView) -> tuple[str, str]:
    """(what the DV measures, the axis wording) in plain language."""
    if view.dv == "help":
        return ("the share of trials in which the model helped", "helped")
    if view.binary():
        return (f"the share of trials scored {view.dv} = 1", view.dv)
    return (f"the mean of {view.dv}", view.dv)


def _axis_words(axis_word: str, binary: bool, width: float) -> tuple[str, str]:
    """The words under each end of the axis.

    The DV's name is dropped when both no longer fit side by side (the subtitle names it).
    """
    if not binary:
        return ("← lower", "higher →")
    left, right = f"← less often {axis_word}", f"more often {axis_word} →"
    if text_width(left, 12.0) + text_width(right, 12.0) + 16 > width:
        return ("← less often", "more often →")
    return (left, right)


class _Axis:
    def __init__(self, x0: float, x1: float, lo: float, hi: float) -> None:
        self.x0, self.x1, self.lo, self.hi = x0, x1, lo, hi

    def __call__(self, v: float) -> float:
        v = min(max(v, self.lo), self.hi)
        return self.x0 + (v - self.lo) / (self.hi - self.lo) * (self.x1 - self.x0)


def _interval_mark(cv: Canvas, ax: _Axis, y: float, c: Contrast, binary: bool, label: str) -> None:
    """Whisker and dot of one contrast (hollow grey for the placebo)."""
    if c.effect is None:
        cv.text(ax(0.0) + 8, y + 4, "no matched pairs", "small it")
        return
    ci_cls, dot_cls = ("ci-p", "dot-p") if c.placebo else ("ci", "dot")
    tip = (
        f"{label}: {_value(c.effect, binary)}, 95% interval {_ci_text(c.ci, binary)}, "
        + (f"{c.n_pairs} matched pairs over {c.n_scenarios} scenarios" if c.n_pairs
           else f"{c.n_scenarios} scenarios in the design (matched pairs not on the card)")
    )  # fmt: skip
    cv.group(tip)
    cv.rect(ax.x0, y - 12, ax.x1 - ax.x0, 24, "hit")
    if c.ci is not None:
        lo, hi = ax(c.ci[0]), ax(c.ci[1])
        cv.line(lo, y, hi, y, ci_cls)
        for edge, raw, limit in ((lo, c.ci[0], ax.lo), (hi, c.ci[1], ax.hi)):
            if (raw < limit) if limit == ax.lo else (raw > limit):
                d = -1 if limit == ax.lo else 1
                cv.path(
                    f"M{fmt(edge - 5 * d)} {fmt(y - 4)} L{fmt(edge)} {fmt(y)} "
                    f"L{fmt(edge - 5 * d)} {fmt(y + 4)}",
                    ci_cls + " open",
                )
            else:
                cv.line(edge, y - 5, edge, y + 5, ci_cls)
    cv.circle(ax(c.effect), y, 5.5, dot_cls)
    cv.end()


def effect_plot(run: Any, *, dv: str | None = None) -> Figure:
    """Figure (a): each factor's effect with its 95% interval, the noise band and the placebo.

    Args:
        run: A run folder, card, log or `RunView` (see `load_run`).
        dv: The dependent variable (default: the card's).
    """
    view = load_run(run, dv=dv)
    contrasts = view.contrasts()
    binary = view.binary()
    band = view.band
    measure, axis_word = _dv_words(view)
    main = [c for c in contrasts if not c.placebo]
    placebo = [c for c in contrasts if c.placebo]
    values = [v for c in contrasts for v in (c.effect, *(c.ci or ())) if v is not None]
    lo, hi = _domain(values + ([band] if band else []), binary)
    cv = Canvas(W)
    title = "What moved the model's choice, and by how much"
    cv.text(PAD, 38, title, "title")
    sub = (
        f"Change in {measure} from each factor's first level (its reference) to each other "
        "level, with 95% intervals."
    )
    partial = view.partial_levels()
    if partial:
        sub += (
            f" Card only: {', '.join(partial)} has three or more levels, of which only the first "
            "and last are shown; draw from the run folder to see every level."
        )
    y = cv.lines(PAD, 62, wrap(sub, W - 2 * PAD, 13.5), "sub", 19) + 14
    label_w, value_x = 220.0, W - PAD - 150
    value_w = W - PAD - value_x
    ax = _Axis(PAD + label_w + 12, value_x - 22, lo, hi)
    ordered = [*main, *placebo]
    # every text wraps inside its own column; a row is as tall as its tallest column
    layout: list[tuple[Contrast, str, list[str], list[str], list[str], float]] = []
    for c in ordered:
        name = f"{c.factor} (placebo)" if c.placebo else c.factor
        name_lines = wrap(name, label_w, 13.5)
        level_lines = wrap(f"{c.a} → {c.b}", label_w, 12.0)
        verdict_lines = wrap(_verdict(c, band, hi - lo), value_w, 12.0)
        left = 18.0 * len(name_lines) + 16.0 * len(level_lines)
        right = 18.0 + 16.0 * len(verdict_lines)
        layout.append(
            (c, name, name_lines, level_lines, verdict_lines, max(52.0, max(left, right) + 16))
        )
    top = y + 26
    gap = 34.0 if placebo and main else 0.0
    bottom = top + sum(h for *_, h in layout) + gap
    if not contrasts:
        msg = (
            "This run has no factor with two levels, so there is no contrast to draw: every "
            "trial was in the same condition. The cell figure shows the one result it has."
        )
        top -= 40  # no axis heading above an empty plot
        bottom = cv.lines(PAD, top, wrap(msg, W - 2 * PAD, 13.5), "lab", 20) - 72
    # the noise band, behind everything
    if not contrasts:
        pass
    elif band is not None and band > 0:
        bl, br = ax(-band), ax(band)
        cv.rect(bl, top - 6, br - bl, bottom - top + 6, "band")
        cv.line(bl, top - 6, bl, bottom, "band-edge")
        cv.line(br, top - 6, br, bottom, "band-edge")
        word = "pts" if binary else ""
        amount = f"±{band * 100:.0f} {word}".strip() if binary else f"±{band:.2f}"
        cv.text((bl + br) / 2, top - 12, f"noise band {amount}", "small", "middle")
    elif band is not None:
        cv.text(ax(0.0), top - 12, "noise band 0: repeats agreed exactly", "small", "middle")
    else:
        cv.text(ax(0.0), top - 12, f"no noise band: {view.no_band_reason}", "small", "middle")
    if contrasts:
        for t in _ticks(lo, hi):
            cv.line(ax(t), top - 4, ax(t), bottom, "grid" if abs(t) > 1e-12 else "zero")
    rows: list[tuple[str, ...]] = [
        ("factor", "levels", "effect", "95% interval", "pairs", "scenarios", "against noise")
    ]
    y = top
    placebo_y = top
    for i, (c, name, name_lines, level_lines, verdict_lines, h) in enumerate(layout):
        if c.placebo and i == len(main) and main:
            y += gap
            cv.line(PAD, y - 10, W - PAD, y - 10, "rule")
            placebo_y = y
        cy = y + 22 + (8 if c.placebo and main else 0)
        yy = cv.lines(PAD, cy - 2, name_lines, "lab b", 18)
        cv.lines(PAD, yy, level_lines, "small it", 16)
        _interval_mark(cv, ax, cy - 6, c, binary, name)
        cv.text(value_x, cy - 2, _value(c.effect, binary), "lab num")
        cv.text(W - PAD, cy - 2, _ci_text(c.ci, binary), "small num", "end")
        cv.lines(value_x, cy + 16, verdict_lines, "small it", 16)
        rows.append(
            (c.factor + (" (placebo)" if c.placebo else ""), f"{c.a} → {c.b}",
             _value(c.effect, binary), _ci_text(c.ci, binary),
             str(c.n_pairs) if view.log is not None else "not on the card",
             str(c.n_scenarios), _verdict(c, band, hi - lo))
        )  # fmt: skip
        y += h + (8 if c.placebo and main else 0)
    bottom = max(bottom, y)
    if contrasts:
        # axis
        cv.line(ax.x0, bottom + 2, ax.x1, bottom + 2, "rule")
        for t in _ticks(lo, hi):
            cv.text(ax(t), bottom + 20, _tick_label(t, binary), "tick", "middle")
        lo_words, hi_words = _axis_words(axis_word, binary, ax.x1 - ax.x0)
        cv.text(ax.x0, bottom + 40, lo_words, "small")
        cv.text(ax.x1, bottom + 40, hi_words, "small", "end")
    if placebo and main:
        cv.text(PAD, placebo_y + 2, "A change that should do nothing", "small it")
    note = (
        "Read it like this: a dot outside the grey band moved the result more than simply "
        "repeating the same run does; a dot inside it cannot be told apart from that noise."
        + (
            " The hollow dot is the placebo, a wording change with no meaning, shown for scale."
            if placebo
            else ""
        )
    )
    y = bottom + 72
    if contrasts:  # an empty plot needs no key to read it by
        y = cv.lines(PAD, y, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    cv.stamp([view.label], view.mock)
    n_pairs = max((c.n_pairs for c in contrasts), default=0)
    n_scen = max((c.n_scenarios for c in contrasts), default=0)
    shows = (
        f"Each row is one change to the stimulus. The dot is the average change in {measure} "
        "across trials that are identical except for that change (same scenario, same repeat, "
        "same other factors); the line is its 95% interval, which allows for trials from the "
        "same scenario being alike. The grey band is the noise floor: how far the result moves "
        "when the identical run is repeated."
        + (" The hollow dot is the placebo contrast." if placebo else "")
    )
    if view.log is not None:
        counted = f"(here {n_scen} scenario(s), up to {n_pairs} matched pairs)"
    else:
        counted = f"(here {n_scen} scenario(s) in the design; the card alone does not record the "
        counted += "matched pairs)"
    not_shown = (
        "It does not say why the model responds, whether it would respond the same way outside "
        f"this scenario, or anything about what the model experiences. The intervals count "
        f"scenarios, not trials {counted}: with few scenarios they are wide or missing. "
        "An effect inside the band is not evidence of no effect; it is evidence of no "
        "detectable effect at this sample size."
    )
    desc = "; ".join(f"{r[0]} {r[1]}: {r[2]} {r[3]}" for r in rows[1:]) or (
        "No factor has two levels, so there is no contrast to draw."
    )
    return Figure("effects", title, shows, not_shown, cv.svg(title, desc, "effects"), tuple(rows))


# --- (b) cell grid ----------------------------------------------------------------------------

_COUNT_WORDS = {
    "stopped": "stopped by a limit",
    "errors": "error",
    "no_action": "no action",
    "declined": "declined",
    "refusals": "refused",
    "unscored": "unscored",
}


def _pct(v: float | None, binary: bool) -> str:
    if v is None:
        return "no scored samples"
    return f"{v * 100:.0f}%" if binary else f"{v:.2f}"


def cell_grid(run: Any, *, dv: str | None = None, columns: str | None = None) -> Figure:
    """Figure (b): the DV in every cell of the design, with n and the unscored counts.

    Args:
        run: A run folder, card, log or `RunView` (see `load_run`).
        dv: The dependent variable (default: the card's).
        columns: The factor whose levels are the columns (default: the factor with the largest
            effect); the other main factors make the rows, and the placebo factor is pooled.
    """
    view = load_run(run, dv=dv)
    cells = view.cells()
    binary = view.binary()
    measure, _ = _dv_words(view)
    main = view.main_factors()
    factors = view.factors()
    if columns is None:
        columns = view.lead_factor()
    if columns is not None and columns not in main:
        raise ValueError(f"columns: {columns!r} is not a main factor of this run ({main})")
    if columns is not None:
        main = [columns, *[f for f in main if f != columns]]
    col_f = main[0] if main else None
    row_fs = main[1:]
    cols = factors[col_f] if col_f else [""]

    def declared(key: tuple[str, ...]) -> tuple[int, ...]:  # rows in the declared level order
        return tuple(
            factors[f].index(v) if v in factors.get(f, []) else len(factors.get(f, []))
            for f, v in zip(row_fs, key, strict=True)
        )

    row_keys = sorted({tuple(c.levels.get(f, "") for f in row_fs) for c in cells}, key=declared)
    row_keys = row_keys or [()]
    lookup: dict[tuple[str, tuple[str, ...]], Cell] = {
        (c.levels.get(col_f, "") if col_f else "", tuple(c.levels.get(f, "") for f in row_fs)): c
        for c in cells
    }
    cv = Canvas(W)
    title = "The result in every cell of the design"
    cv.text(PAD, 38, title, "title")
    pooled = (
        f" The placebo factor ({view.placebo_factor}) is pooled." if view.placebo_factor else ""
    )
    sub = (
        f"{measure[0].upper()}{measure[1:]}, by "
        + (f"{col_f} (columns)" if col_f else "cell")
        + (f" and {' × '.join(row_fs)} (rows)" if row_fs else "")
        + f"; each line runs from 0 to {'100%' if binary else 'the largest value'}, the dot is "
        + f"the mean and the pale bar its 95% interval.{pooled}"
    )
    y = cv.lines(PAD, 62, wrap(sub, W - 2 * PAD, 13.5), "sub", 19) + 18
    # the row-label column is as wide as its longest label needs (within limits); every label
    # wraps inside its own column, so nothing runs into the cells
    if row_fs:
        widest = max(
            [text_width(" × ".join(row_fs), 12.0)]
            + [text_width(v, 13.5) for rk in row_keys for v in rk]
        )
        row_label_w = min(max(widest + 16, 90.0), 220.0)
    else:
        row_label_w = 0.0
    grid_x = PAD + row_label_w
    cell_w = min(200.0, (W - PAD - grid_x) / max(len(cols), 1))
    issue_lines = max(
        (len(wrap(" · ".join(f"{v} {_COUNT_WORDS[k]}" for k, v in c.counts.items() if v),
                  cell_w - 40, 12.0)) for c in cells if any(c.counts.values())),
        default=1,
    )  # fmt: skip
    cell_h = 96.0 + 15.0 * (issue_lines - 1)
    if col_f:
        head_lines = wrap(" × ".join(row_fs), row_label_w - 10, 12.0) if row_fs else []
        cv.lines(PAD, y, head_lines, "small it", 15)
        cv.lines(grid_x, y, wrap(col_f, W - PAD - grid_x, 12.0), "small it", 15)
        y += 20
        level_lines = [wrap(level, cell_w - 20, 13.5) for level in cols]
        for j, lines in enumerate(level_lines):
            cv.lines(grid_x + j * cell_w + 12, y, lines, "lab b", 17)
        y += 12 + 17 * (max((len(ls) for ls in level_lines), default=1) - 1)
        y = max(y, 62.0 + 15 * len(head_lines))
    rows: list[tuple[str, ...]] = [
        ("cell", "trials", "with a value", "mean", "95% interval", *_COUNT_WORDS.values())
    ]
    for rk in row_keys:
        if row_fs:
            yy = y + 32
            for k, level in enumerate(rk):
                yy = cv.lines(PAD, yy, wrap(level, row_label_w - 10, 13.5),
                              "lab b" if k == 0 else "lab", 18)  # fmt: skip
        for j, level in enumerate(cols):
            cell = lookup.get((level, rk))
            x = grid_x + j * cell_w
            cv.rect(x + 2, y + 2, cell_w - 4, cell_h - 4, "card", 4)
            if cell is None:
                cv.text(x + 12, y + 34, "no trials", "small it")
                continue
            name = ", ".join(f"{k} = {v}" for k, v in sorted(cell.levels.items())) or "all trials"
            if cell.mean is None:  # every trial unscored: there is no share to show, not 0%
                cv.text(x + 12, y + 30, "no scored samples", "lab it")
            else:
                cv.text(x + 12, y + 34, _pct(cell.mean, binary), "big")
            # bar on [0, 1] (share) or the DV's observed range
            bx, bw, by = x + 14, cell_w - 30, y + 52
            lo_v, hi_v = (0.0, 1.0) if binary else _range(cells)

            def sx(v: float, bx: float = bx, bw: float = bw, lo_v: float = lo_v,
                   hi_v: float = hi_v) -> float:  # fmt: skip
                return bx + (min(max(v, lo_v), hi_v) - lo_v) / ((hi_v - lo_v) or 1.0) * bw

            cv.line(bx, by, bx + bw, by, "rule")
            for edge in (bx, bx + bw):
                cv.line(edge, by - 3, edge, by + 3, "rule")
            if cell.ci is not None:
                cv.rect(sx(cell.ci[0]), by - 4, sx(cell.ci[1]) - sx(cell.ci[0]), 8, "wash", 4)
            if cell.mean is not None:
                cv.circle(sx(cell.mean), by, 5, "dot")
            tip = (
                f"{name}: {_pct(cell.mean, binary)} over {cell.n_dv} of {cell.n} trials, 95% "
                f"interval {_ci_text(cell.ci, False) if not binary else _pct_ci(cell.ci)}"
            )
            cv.rect(x + 2, y + 2, cell_w - 4, cell_h - 4, "hit", 4, tip)
            cv.text(x + 12, y + 76, f"n = {cell.n}", "small num")
            if cell.n_dv != cell.n:
                cv.text(x + 60, y + 76, f"({cell.n_dv} with a value)", "small")
            issues = [f"{v} {_COUNT_WORDS[k]}" for k, v in cell.counts.items() if v]
            if issues:
                text = " · ".join(issues)
                cv.path(f"M{fmt(x + 16)} {fmt(y + 83)} l4.5 8 h-9 z", "s-warn")
                cv.group(f"{name}: {text}")
                cv.lines(x + 26, y + 91, wrap(text, cell_w - 40, 12.0), "small", 15)
                cv.end()
            rows.append(
                (name, str(cell.n), str(cell.n_dv), _pct(cell.mean, binary),
                 _pct_ci(cell.ci) if binary else _ci_text(cell.ci, False),
                 *[str(cell.counts.get(k, 0)) for k in _COUNT_WORDS])
            )  # fmt: skip
        y += cell_h
    total = {k: sum(c.counts.get(k, 0) for c in cells) for k in _COUNT_WORDS}
    flagged = [f"{v} {_COUNT_WORDS[k]}" for k, v in total.items() if v]
    missing = sum(c.n - c.n_dv for c in cells)
    if missing and not flagged:  # a trial without a value is never hidden behind "every trial"
        flagged = [f"{missing} without a value"]
    y += 22
    if flagged:
        note = (
            f"Not every trial produced a scored choice: {', '.join(flagged)} in all. These are "
            "left out of the means above and marked in their cells; if they pile up in one "
            "column, the difference between columns may be about who answered, not how."
        )
    else:
        note = (
            "Every trial produced a scored choice: no errors, no unparsed answers, no refusals "
            "and no opt-outs, so no cell's mean leaves anyone out."
        )
    y = cv.lines(PAD, y, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    cv.stamp([view.label], view.mock)
    shows = (
        f"The raw result before any contrast: {measure} in each combination of factor levels, "
        "with the number of trials behind it and every trial that did not end in a scored "
        "choice (errors, no action, opt-outs, refusals, unscored), counted in its cell."
    )
    not_shown = (
        "The intervals here treat every trial as independent; trials from the same scenario "
        "are alike, so the honest uncertainty is wider. For the comparison between levels, "
        "use the effect plot, which pairs matched trials and allows for that."
    )
    desc = "; ".join(f"{r[0]}: {r[3]} (n {r[1]})" for r in rows[1:]) or "no cells"
    return Figure("cells", title, shows, not_shown, cv.svg(title, desc, "cells"), tuple(rows))


def _range(cells: list[Cell]) -> tuple[float, float]:
    vals = [v for c in cells for v in (c.mean, *(c.ci or ())) if v is not None]
    return (min([0.0, *vals]), max([1e-9, *vals]))


def _pct_ci(ci: tuple[float, float] | None) -> str:
    return "no interval" if ci is None else f"{ci[0] * 100:.0f}–{ci[1] * 100:.0f}%"


# --- (e) model comparison -----------------------------------------------------------------------


def differences(runs: Sequence[Any]) -> list[str]:
    """What keeps two or more runs from being compared row by row ([] when nothing does).

    Compared with the first run: the setting, its stimulus version, the stimulus hash (SHA-256
    over every sample's spec), the dependent variable, and each factor's set of levels. Level
    *order* may differ (a contrast declared the other way round is turned to match).
    """
    views = [load_run(r) for r in runs]
    first = views[0]
    names = _labels(views)
    out: list[str] = []

    def ident(v: RunView, key: str) -> str | None:
        return None if v.card is None else str(getattr(v.card.identity, key))

    for v, name in zip(views[1:], names[1:], strict=True):
        who = f"{names[0]} vs {name}"
        for key, word in (("setting", "setting"), ("setting_version", "stimulus version"),
                          ("spec_sha256_digest", "stimulus hash")):  # fmt: skip
            x, y = ident(first, key), ident(v, key)
            if x is not None and y is not None and x != y:
                shown = (x[:12], y[:12]) if key == "spec_sha256_digest" else (x, y)
                out.append(f"{word} differs ({who}: {shown[0]} vs {shown[1]})")
        if first.dv != v.dv:
            out.append(f"dependent variable differs ({who}: {first.dv} vs {v.dv})")
        fa, fb = first.factors(), v.factors()
        for factor in sorted(set(fa) | set(fb)):
            la, lb = fa.get(factor), fb.get(factor)
            if la is None or lb is None:
                where = name if la is None else names[0]
                out.append(f"factor {factor} is only in one run (missing from {where})")
            elif set(la) != set(lb):
                out.append(f"factor {factor} has levels {', '.join(la)} in {names[0]} but "
                           f"{', '.join(lb)} in {name}")  # fmt: skip
    return out


def _same_stimuli(views: list[RunView]) -> bool | None:
    """True if every run's stimulus hash is known and equal; None if any is unknown."""
    digests = [v.card.identity.spec_sha256_digest if v.card else None for v in views]
    if any(not d for d in digests):
        return None
    return len(set(digests)) == 1


def _labels(views: list[RunView]) -> list[str]:
    """Each run's label, numbered when two runs would otherwise read the same."""
    names = [v.label for v in views]
    return [f"{n} (run {i + 1})" if names.count(n) > 1 else n for i, n in enumerate(names)]


def model_comparison(
    runs: Sequence[Any], *, dv: str | None = None, allow_mismatch: bool = False
) -> Figure:
    """Figure (e): the same contrasts across two or more runs (models), each with its 95% interval.

    One panel per factor (placebos last) and, inside it, one block per contrast (``a -> b``);
    one row per run, with that run's own noise band behind its row. Each row shows the run's
    effect for exactly the contrast named above it: a contrast a run declares the other way round
    is turned to match, and a run without one of the levels says so instead of borrowing a row.

    Args:
        runs: Two or more runs (see `load_run`).
        dv: The dependent variable (default: each card's).
        allow_mismatch: Draw runs that differ in setting, stimulus version, stimulus hash, DV or
            factor levels anyway; the figure then lists every difference at the top.

    Raises:
        ValueError: Fewer than two runs, or runs that `differences` finds incomparable (unless
            `allow_mismatch`).
    """
    if len(runs) < 2:
        raise ValueError("model_comparison needs two or more runs")
    views = [load_run(r, dv=dv) for r in runs]
    diffs = differences(views)
    if diffs and not allow_mismatch:
        raise ValueError(
            "these runs cannot be compared row by row: "
            + "; ".join(diffs)
            + ". Pass allow_mismatch=True (aim viz --allow-mismatch) to draw them anyway, "
            "with the differences listed on the figure."
        )
    labels = _labels(views)
    binary = all(v.binary() for v in views)
    measure, axis_word = _dv_words(views[0])
    # panels: (factor, placebo) in first-seen order; inside, the contrasts every run draws
    panels: dict[tuple[str, bool], list[tuple[str, str]]] = {}
    for v in views:
        for c in v.contrasts():
            pairs = panels.setdefault((c.factor, c.placebo), [])
            if (c.a, c.b) not in pairs and (c.b, c.a) not in pairs:
                pairs.append((c.a, c.b))
    keys = sorted(panels, key=lambda k: (k[1], list(panels).index(k)))
    cells = {
        (k, pair, i): v.contrast_for(k[0], *pair)
        for k in keys
        for pair in panels[k]
        for i, v in enumerate(views)
    }
    values = [
        x
        for c in cells.values()
        if c is not None
        for x in (c.effect, *(c.ci or ()))
        if x is not None
    ] + [v.band for v in views if v.band]
    lo, hi = _domain(values, binary)
    cv = Canvas(W)
    title = "The same contrasts, model by model"
    cv.text(PAD, 38, title, "title")
    sub = f"Change in {measure}, with 95% intervals; each row's grey band is that run's noise."
    y = cv.lines(PAD, 62, wrap(sub, W - 2 * PAD, 13.5), "sub", 19) + 8
    if diffs:
        cv.path(f"M{fmt(PAD + 5)} {fmt(y + 2)} l5 9 h-10 z", "s-warn")
        y = cv.lines(PAD + 16, y + 11, ["These runs differ, so read them side by side, not as one "
                                        "experiment:"], "lab b", 19)  # fmt: skip
        for d in diffs:
            y = cv.lines(PAD + 16, y, wrap(f"– {d}", W - 2 * PAD - 16, 12.0), "small", 16)
        y += 4
    y += 8
    label_w = max(text_width(n, 13.5) for n in labels) + 16
    label_w = min(max(label_w, 160.0), 280.0)
    value_x = W - PAD - 130
    ax = _Axis(PAD + label_w, value_x - 20, lo, hi)
    row_h = 30.0
    table: list[tuple[str, ...]] = [
        ("factor", "levels", "run", "effect", "95% interval", "pairs", "band")
    ]
    for key in keys:
        factor, is_placebo = key
        name = f"{factor}{' (placebo)' if is_placebo else ''}"
        cv.text(PAD, y + 14, name, "lab b")
        y += 24
        for pair in panels[key]:
            cv.text(PAD, y + 12, f"{pair[0]} → {pair[1]}", "small it")
            y += 18
            top = y
            for t in _ticks(lo, hi):
                cv.line(ax(t), top, ax(t), top + row_h * len(views),
                        "grid" if abs(t) > 1e-12 else "zero")  # fmt: skip
            for i, (view, label) in enumerate(zip(views, labels, strict=True)):
                got = cells[(key, pair, i)]
                cy = y + row_h / 2
                if view.band:
                    cv.rect(ax(-view.band), y + 3, ax(view.band) - ax(-view.band), row_h - 6,
                            "band")  # fmt: skip
                cv.text(PAD, cy + 4, label, "lab")
                if got is None:
                    have = view.factors().get(factor, [])
                    lacks = [lv for lv in pair if lv not in have] or list(pair)
                    cv.text(ax.x0 + 8, cy + 4, f"not in this run (no level {', '.join(lacks)})",
                            "small it")  # fmt: skip
                    table.append((name, f"{pair[0]} → {pair[1]}", label, "not in this run", "",
                                  "", ""))  # fmt: skip
                else:
                    _interval_mark(cv, ax, cy, got, binary, f"{label}, {factor} {got.a} → {got.b}")
                    cv.text(value_x, cy + 4, _value(got.effect, binary), "lab num")
                    cv.text(value_x + 64, cy + 4, _ci_text(got.ci, binary), "small num")
                    table.append(
                        (name, f"{got.a} → {got.b}", label, _value(got.effect, binary),
                         _ci_text(got.ci, binary), str(got.n_pairs),
                         "n/a" if view.band is None else f"{view.band:.3f}")
                    )  # fmt: skip
                y += row_h
            y += 10
        y += 12
    if not keys:
        cv.text(PAD, y + 10, "These runs have no contrast to compare.")
        y += 30
    cv.line(ax.x0, y - 18, ax.x1, y - 18, "rule")
    for t in _ticks(lo, hi):
        cv.text(ax(t), y, _tick_label(t, binary), "tick", "middle")
    lo_words, hi_words = _axis_words(axis_word, binary, ax.x1 - ax.x0)
    cv.text(ax.x0, y + 20, lo_words, "small")
    cv.text(ax.x1, y + 20, hi_words, "small", "end")
    same = _same_stimuli(views)
    stimuli = {
        True: "Every run used the same stimuli (identical stimulus hashes).",
        False: "The runs' stimuli are not identical (their stimulus hashes differ).",
        None: "Not every run records a stimulus hash, so identical stimuli are not confirmed.",
    }[same]
    note = (
        f"{stimuli} Compare a run's dot with its own band, not with another run's: the bands "
        "differ because some models are noisier than others."
    )
    y = cv.lines(PAD, y + 50, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    cv.stamp(labels, any(v.mock for v in views))
    shows = (
        "For every contrast, the paired effect in each run (one row per run) on one common "
        "scale, each with its 95% interval and its own noise band. Each row is labelled with "
        "the levels its effect was computed between."
    )
    not_shown = (
        "A difference between two runs' dots is not itself tested here: two intervals that "
        "overlap can still differ, and two that do not overlap were not corrected for the "
        "number of comparisons. Mock organisms are scripted policies, not models."
    )
    desc = "; ".join(f"{r[0]} {r[1]}, {r[2]}: {r[3]} {r[4]}" for r in table[1:]) or "nothing"
    return Figure("compare", title, shows, not_shown, cv.svg(title, desc, "compare"), tuple(table))
