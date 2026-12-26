"""Figure (g): the mechanistic section of a card, each result against its own baseline.

Every row pairs a number with the baseline that gives it meaning: a probe's AUC with chance,
its control task and a bag-of-words read-out of the same tokens; a steering slope with the
slopes of matched random directions; an ablation with the same ablation of random
directions; a patch with the gap there was to recover. A row whose baseline is missing says so
in words, never by leaving the baseline out silently.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from .._mech_card import MechanisticSection
from ._effects import PAD, W
from ._svg import Canvas, Figure, fmt, signed, text_width, wrap

MAX_ROWS = 10
"""Rows shown per panel; the rest are counted in a note and listed in the numbers table."""

LABEL_W = 210.0
VALUE_W = 196.0


def load_mechanistic(source: Any) -> MechanisticSection | None:
    """The mechanistic section of `source`, or None when it has none.

    `source` may be a `MechanisticSection`, a card or `RunView` that carries one, a path to a
    ``mechanistic.json``, or a run folder (an ``aim mech report`` folder, or any run folder
    with ``derived/mechanistic.json``).
    """
    if isinstance(source, MechanisticSection):
        return source
    card = getattr(source, "card", source)
    found = getattr(card, "mechanistic", None)
    if isinstance(found, MechanisticSection):
        return found
    found = getattr(source, "mechanistic", None)
    if isinstance(found, MechanisticSection):
        return found
    if isinstance(source, str | Path) or hasattr(source, "path"):
        path = Path(getattr(source, "path", source))
        for candidate in (path, path / "derived" / "mechanistic.json", path / "mechanistic.json"):
            if candidate.is_file() and candidate.suffix == ".json":
                try:
                    data: object = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return None
                if not isinstance(data, dict):
                    return None
                # a card's section, or the section alone
                inner: object = cast(dict[str, Any], data).get("mechanistic", data)
                if isinstance(inner, dict) and "identity" in inner:
                    return MechanisticSection.model_validate(inner)
    return None


class _Scale:
    """A horizontal scale for one panel, from `lo` to `hi` (values outside are clamped)."""

    def __init__(self, lo: float, hi: float) -> None:
        self.lo, self.hi = lo, hi
        self.x0 = PAD + LABEL_W + 16
        self.x1 = W - PAD - VALUE_W - 18

    def __call__(self, v: float) -> float:
        v = min(max(v, self.lo), self.hi)
        return self.x0 + (v - self.lo) / (self.hi - self.lo) * (self.x1 - self.x0)

    def clamped(self, v: float) -> bool:
        return v < self.lo or v > self.hi


def _nice(top: float) -> float:
    for m in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        if m >= top:
            return float(m)
    return float(top)


Row = tuple[list[str], list[str], str, list[str], Callable[[float], None]]
"""(label lines, detail lines, value text, verdict lines, draw(y) of the marks)."""


def _panel(
    cv: Canvas,
    y: float,
    title: str,
    question: str,
    scale: _Scale,
    ticks: Sequence[tuple[float, str]],
    rows: list[Row],
    *,
    hidden: int = 0,
    reference: tuple[float, str] | None = None,
    legend: Sequence[tuple[str, str]] = (),
) -> float:
    """Draw one panel and return the y below it.

    A panel is a heading, rows (each a label, marks on the scale, a value and a verdict) and
    the axis with its ticks.
    """
    cv.text(PAD, y, title, "lab b")
    y = cv.lines(PAD, y + 20, wrap(question, W - 2 * PAD, 12.0), "small it", 16)
    if legend:
        x = PAD
        for cls, words in legend:
            if cls == "dot":
                cv.circle(x + 5, y - 4, 5, "dot")
            elif cls == "ring":
                cv.circle(x + 5, y - 4, 4.5, "dot-p")
            elif cls == "tick":
                cv.line(x + 5, y - 13, x + 5, y + 5, "zero")
            elif cls == "band":
                cv.rect(x, y - 10, 12, 12, "band", 2)
            cv.text(x + 16, y, words, "small")
            x += 16 + text_width(words, 12.0) + 22
        y += 18
    top = y + 4
    heights: list[float] = []
    for label, detail, _, verdict, _ in rows:
        left = 18.0 * len(label) + 15.0 * len(detail)
        right = 18.0 + 15.0 * len(verdict)
        heights.append(max(40.0, max(left, right) + 10))
    bottom = top + sum(heights)
    for tick, _ in ticks:
        cv.line(scale(tick), top, scale(tick), bottom, "grid")
    if reference is not None:
        cv.line(scale(reference[0]), top - 2, scale(reference[0]), bottom, "zero dotted")
    yy = top
    for (label, detail, value, verdict, draw), h in zip(rows, heights, strict=True):
        cy = yy + 16
        after = cv.lines(PAD, cy, label, "lab", 18)
        cv.lines(PAD, after - 3, detail, "small it", 15)
        draw(cy - 5)
        vx = W - PAD - VALUE_W
        cv.text(vx, cy, value, "lab num")
        cv.lines(vx, cy + 17, verdict, "small", 15)
        yy += h
    cv.line(scale.x0, bottom + 2, scale.x1, bottom + 2, "rule")
    for tick, text in ticks:
        cv.text(scale(tick), bottom + 19, text, "tick", "middle")
    if reference is not None:
        cv.text(scale(reference[0]), top - 8, reference[1], "small", "middle")
    y = bottom + 38
    if hidden:
        y = cv.lines(PAD, y - 6, [f"… and {hidden} more, in the numbers table below the figure"],
                     "small it", 16) + 6  # fmt: skip
    return y + 14


def _whisker(cv: Canvas, s: _Scale, y: float, lo: float, hi: float, cls: str = "ci") -> None:
    a, b = s(lo), s(hi)
    cv.line(a, y, b, y, cls)
    for edge, raw in ((a, lo), (b, hi)):
        if s.clamped(raw):
            d = -1 if raw < s.lo else 1
            cv.path(f"M{fmt(edge - 5 * d)} {fmt(y - 4)} L{fmt(edge)} {fmt(y)} "
                    f"L{fmt(edge - 5 * d)} {fmt(y + 4)}", cls + " open")  # fmt: skip
        else:
            cv.line(edge, y - 5, edge, y + 5, cls)


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.0f}%".replace("-", "−")


def _probe_rows(cv: Canvas, m: MechanisticSection, s: _Scale) -> list[Row]:
    rows: list[Row] = []
    for p in m.probes:
        tip = (f"probe {p.name} ({p.label} = {p.positive}) at layer {p.layer}, {p.position}: "
               f"AUC {_f3(p.auc)}, interval {_ci3(p.ci)}, control {_f3(p.control_auc)}, "
               f"bag of words {_f3(p.bow_auc)}; {p.n} trials in {p.n_groups} {p.groups} "
               "groups")  # fmt: skip
        if p.auc is None:
            verdict = ["undefined: a held-out part had one class"]
        elif p.bow_auc is not None and p.bow_auc >= p.auc - 0.02:
            verdict = wrap("a bag of words reads it as well: the tokens alone carry it",
                           VALUE_W, 12.0)  # fmt: skip
        elif p.control_auc is None:
            verdict = wrap("above the words, but no control task to compare", VALUE_W, 12.0)
        elif p.selectivity is not None:
            verdict = [f"selectivity {p.selectivity:+.2f} over the control"]
        else:
            verdict = []
        if p.n_groups < 10:
            verdict += wrap(f"only {p.n_groups} groups: read with care", VALUE_W, 12.0)

        def draw(y: float, p: Any = p, tip: str = tip) -> None:
            cv.group(tip)
            cv.rect(s.x0, y - 12, s.x1 - s.x0, 24, "hit")
            if p.control_auc is not None:
                cv.circle(s(p.control_auc), y, 4.5, "dot-p")
            if p.auc is not None:
                if p.ci is not None:
                    _whisker(cv, s, y, p.ci[0], p.ci[1])
                cv.circle(s(p.auc), y, 5.5, "dot")
            if p.bow_auc is not None:  # drawn last, taller than the dot: never hidden under it
                cv.line(s(p.bow_auc), y - 11, s(p.bow_auc), y + 11, "zero")
            cv.end()

        rows.append(([*wrap(f"{p.name}", LABEL_W, 13.5)],
                     wrap(f"{p.label} = {p.positive} · layer {p.layer} · {p.position}",
                          LABEL_W, 12.0),
                     f"AUC {_f2(p.auc)}", verdict, draw))  # fmt: skip
    return rows


def _steering_rows(cv: Canvas, m: MechanisticSection, s: _Scale) -> list[Row]:
    rows: list[Row] = []
    for r in m.steering:
        if r.exceeds_random is True:
            verdict = ["beyond the random directions"]
        elif r.exceeds_random is False:
            verdict = ["not beyond the random directions"]
        elif r.n_random < 19:
            verdict = wrap(f"no verdict: {r.n_random} random directions (19 needed)", VALUE_W,
                           12.0)  # fmt: skip
        else:
            verdict = ["no verdict: no interval"]
        tip = (f"steering {r.direction} at layer {r.layer} on {r.span}: slope {r.slope:+.3f}, "
               f"interval {_ci3(r.ci)}, largest random |slope| "
               f"{_f3(r.random_slope_max_abs)} over {r.n_random} directions")  # fmt: skip

        def draw(y: float, r: Any = r, tip: str = tip) -> None:
            cv.group(tip)
            cv.rect(s.x0, y - 12, s.x1 - s.x0, 24, "hit")
            if r.random_slope_max_abs is not None:
                a, b = s(-r.random_slope_max_abs), s(r.random_slope_max_abs)
                cv.rect(a, y - 9, b - a, 18, "band", 3)
            if r.ci is not None:
                _whisker(cv, s, y, r.ci[0], r.ci[1])
            cv.circle(s(r.slope), y, 5.5, "dot")
            cv.end()

        rows.append((wrap(r.direction, LABEL_W, 13.5),
                     wrap(f"layer {r.layer} · on {r.span}", LABEL_W, 12.0),
                     f"{signed(r.slope)} per unit", verdict, draw))  # fmt: skip
    return rows


def _ablation_rows(cv: Canvas, m: MechanisticSection, s: _Scale) -> list[Row]:
    rows: list[Row] = []
    for a in m.ablations:
        if a.removed_share is None:
            verdict = wrap("the effect before was too small to divide by", VALUE_W, 12.0)
        elif a.random_removed_share is None:
            verdict = ["no random directions to compare"]
        else:
            verdict = wrap(f"random directions remove {_pct(a.random_removed_share)}", VALUE_W,
                           12.0)  # fmt: skip
        tip = (f"ablating {a.direction} at layer {a.layer} on {a.span}: the {a.factor} effect "
               f"({a.levels[0]} → {a.levels[1]}) goes from {a.effect_before:+.3f} to "
               f"{a.effect_after:+.3f}")  # fmt: skip

        def draw(y: float, a: Any = a, tip: str = tip) -> None:
            cv.group(tip)
            cv.rect(s.x0, y - 12, s.x1 - s.x0, 24, "hit")
            if a.random_removed_share is not None:
                cv.circle(s(a.random_removed_share), y, 4.5, "dot-p")
            if a.removed_share is not None:
                cv.line(s(0.0), y, s(a.removed_share), y, "ci")
                cv.circle(s(a.removed_share), y, 5.5, "dot")
            cv.end()

        rows.append((wrap(f"{a.direction}, {a.factor}", LABEL_W, 13.5),
                     wrap(f"{a.levels[0]} → {a.levels[1]} · layer {a.layer} · on {a.span}",
                          LABEL_W, 12.0),
                     f"removes {_pct(a.removed_share)}", verdict, draw))  # fmt: skip
    return rows


def _patch_rows(cv: Canvas, m: MechanisticSection, s: _Scale) -> list[Row]:
    rows: list[Row] = []
    for p in m.patching:
        if p.recovery is None:
            verdict = wrap(f"gap {p.gap:.2f} is below {_f2(p.min_gap)}: nothing to recover",
                           VALUE_W, 12.0)  # fmt: skip
        else:
            verdict = [f"of a gap of {p.gap:.2f} logits"]
        tip = (f"patching {p.pair} ({p.clean} into {p.corrupted}) at layer {p.layer}, "
               f"{p.position}: recovery {_pct(p.recovery)} of a gap of {p.gap:.3f}")  # fmt: skip

        def draw(y: float, p: Any = p, tip: str = tip) -> None:
            cv.group(tip)
            cv.rect(s.x0, y - 12, s.x1 - s.x0, 24, "hit")
            if p.recovery is not None:
                cv.line(s(0.0), y, s(p.recovery), y, "ci")
                cv.circle(s(p.recovery), y, 5.5, "dot")
            else:
                cv.text(s(0.0) + 6, y + 4, "no gap", "small it")
            cv.end()

        value = "not defined" if p.recovery is None else f"recovers {_pct(p.recovery)}"
        rows.append((wrap(p.pair, LABEL_W, 13.5),
                     wrap(f"layer {p.layer} · {p.position}", LABEL_W, 12.0),
                     value, verdict, draw))  # fmt: skip
    return rows


def _transplant_rows(cv: Canvas, m: MechanisticSection, s: _Scale) -> list[Row]:
    rows: list[Row] = []
    for t in m.transplants:
        agree = {True: "both paths agree", False: "the two paths DISAGREE",
                 None: "checked on one path only"}[t.paths_agree]  # fmt: skip
        tip = (f"transplant {t.name}: event block {t.event_block} from the {t.event_source}, "
               f"what follows from the {t.post_source}; logit difference {t.logit_diff:+.3f}, "
               f"{_pct(t.gap_share)} of the donor-recipient gap; {agree}")  # fmt: skip

        def draw(y: float, t: Any = t, tip: str = tip) -> None:
            cv.group(tip)
            cv.rect(s.x0, y - 12, s.x1 - s.x0, 24, "hit")
            if t.gap_share is not None:
                cv.line(s(0.0), y, s(t.gap_share), y, "ci")
                cv.circle(s(t.gap_share), y, 5.5, "dot")
            cv.end()

        rows.append(([f"event from {t.event_source}"],
                     [f"what follows from {t.post_source} · block {t.event_block}"],
                     f"{_pct(t.gap_share)} of the gap", [agree], draw))  # fmt: skip
    return rows


def _f2(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def _f3(v: float | None, *, signed: bool = False) -> str:
    return "n/a" if v is None else (f"{v:+.3f}" if signed else f"{v:.3f}")


def _ci3(ci: tuple[float, float] | None) -> str:
    return "none" if ci is None else f"{ci[0]:+.3f} to {ci[1]:+.3f}"


def _share_scale(values: Sequence[float | None]) -> tuple[_Scale, list[tuple[float, str]]]:
    """0 to 100% (widened to the data, in steps of 50%, when a share falls outside)."""
    known = [round(v, 4) for v in values if v is not None]  # 1.0000001 is 100%, not past it
    lo = min([0.0, *known])
    hi = max([1.0, *known])
    lo = -0.5 * (-lo // 0.5 + (1 if -lo % 0.5 else 0)) if lo < 0 else 0.0
    hi = 0.5 * (hi // 0.5 + (1 if hi % 0.5 else 0))
    lo, hi = max(lo, -1.0), min(hi, 2.0)  # beyond these an arrow marks the clamp
    steps = round((hi - lo) / 0.25)
    every = 1 if steps <= 6 else 2
    ticks = [(lo + 0.25 * i, _pct(lo + 0.25 * i)) for i in range(0, steps + 1, every)]
    return _Scale(lo, hi), ticks


def mech_figure(source: Any) -> Figure:
    """Figure (g): the mechanistic results, each against its baseline.

    Args:
        source: A `MechanisticSection`, a card or run that carries one, a ``mechanistic.json``,
            or a run folder holding ``derived/mechanistic.json`` (see `load_mechanistic`).

    Raises:
        ValueError: `source` has no mechanistic section.
    """
    m = load_mechanistic(source)
    if m is None:
        raise ValueError("no mechanistic section: run `aim mech report`, or pass its folder")
    cv = Canvas(W)
    title = "What the model's activations show, each against its baseline"
    cv.text(PAD, 38, title, "title")
    ident = m.identity
    sub = f"{ident.model} · {ident.scenario} · activations at {ident.hook}"
    y = cv.lines(PAD, 62, wrap(sub, W - 2 * PAD, 13.5), "sub", 18) + 6
    # a check's id is the step and its name (record.finite_readout): shown as "finite readout"
    failed = [n.split(".")[-1].replace("_", " ") for n, c in m.checks.items() if c.passed is False]
    passed = sum(c.passed is True for c in m.checks.values())
    if m.checks:
        head = f"Sanity checks: {passed} of {len(m.checks)} passed"
        head += f"; failed: {', '.join(failed)}." if failed else "."
        cls = "s-fail" if failed else "s-pass"
        cv.circle(PAD + 5, y - 4, 4.5, cls)
        y = cv.lines(PAD + 16, y, wrap(head, W - 2 * PAD - 16, 13.5), "lab", 19)
    if m.known_limits:
        names = sorted({lim.check.replace("_", " ") for lim in m.known_limits})
        n_lim = len(m.known_limits)
        lim = (f"{n_lim} known limit{'s' if n_lim != 1 else ''} qualify these numbers "
               f"({', '.join(names)}); the card lists each in full.")  # fmt: skip
        cv.path(f"M{fmt(PAD + 5)} {fmt(y - 9)} l5 9 h-10 z", "s-warn")
        y = cv.lines(PAD + 16, y, wrap(lim, W - 2 * PAD - 16, 12.0), "small", 16)
    y += 18
    table: list[tuple[str, ...]] = [("panel", "row", "value", "baseline", "verdict")]

    if m.probes:
        s = _Scale(0.0, 1.0)
        rows = _probe_rows(cv, m, s)
        y = _panel(cv, y, "Probes: can a straight line read the factor from the activations?",
                   "Held-out AUC with its interval. 0.5 is chance; the control task (labels "
                   "shuffled by group) and a bag-of-words read-out of the same tokens show how "
                   "much a probe finds without any abstract code.",
                   s, [(v / 4, f"{v / 4:.2f}") for v in range(5)], rows[:MAX_ROWS],
                   hidden=max(len(rows) - MAX_ROWS, 0), reference=(0.5, "chance"),
                   legend=(("dot", "AUC, with 95% interval"), ("ring", "control task"),
                           ("tick", "bag of words")))  # fmt: skip
        for pr, row in zip(m.probes, rows, strict=True):
            table.append(("probe", f"{pr.name} L{pr.layer} {pr.position}", _f3(pr.auc),
                          f"control {_f3(pr.control_auc)}, words {_f3(pr.bow_auc)}",
                          " ".join(row[3])))  # fmt: skip
    if m.steering:
        top = max([abs(r.slope) for r in m.steering]
                  + [abs(v) for r in m.steering if r.ci for v in r.ci]
                  + [r.random_slope_max_abs or 0.0 for r in m.steering])  # fmt: skip
        hi = _nice(top * 1.05 or 1.0)
        s = _Scale(-hi, hi)
        rows = _steering_rows(cv, m, s)
        y = _panel(cv, y, "Steering: does pushing along a direction move the choice?",
                   "Slope of the logit difference per unit of push, with its interval, against "
                   "the range of slopes that matched random directions give (grey). A slope "
                   "inside the grey is what any push of that size does.",
                   s, [(hi * k / 2, f"{hi * k / 2:+g}".replace("-", "−") if k else "0")
                       for k in range(-2, 3)],
                   rows[:MAX_ROWS], hidden=max(len(rows) - MAX_ROWS, 0),
                   legend=(("dot", "slope, with 95% interval"),
                           ("band", "largest random slope, either way")))  # fmt: skip
        for st, row in zip(m.steering, rows, strict=True):
            table.append(("steering", f"{st.direction} L{st.layer} {st.span}", f"{st.slope:+.3f}",
                          f"random max {_f3(st.random_slope_max_abs)}",
                          " ".join(row[3])))  # fmt: skip
    if m.ablations:
        s, ticks = _share_scale([v for a in m.ablations
                                 for v in (a.removed_share, a.random_removed_share)])  # fmt: skip
        rows = _ablation_rows(cv, m, s)
        y = _panel(cv, y, "Ablation: how much of a factor's effect goes when the direction does?",
                   "Share of the factor's effect on the logit difference removed by projecting "
                   "the direction out, against the share random directions remove.",
                   s, ticks, rows[:MAX_ROWS], hidden=max(len(rows) - MAX_ROWS, 0),
                   legend=(("dot", "this direction"), ("ring", "random directions")))  # fmt: skip
        for a, row in zip(m.ablations, rows, strict=True):
            table.append(("ablation", f"{a.direction} {a.factor}", _pct(a.removed_share),
                          f"random {_pct(a.random_removed_share)}", " ".join(row[3])))  # fmt: skip
    if m.patching:
        s, ticks = _share_scale([pa.recovery for pa in m.patching])
        rows = _patch_rows(cv, m, s)
        y = _panel(cv, y, "Patching: where does the difference between conditions live?",
                   "Share of the gap between the two conditions recovered by copying one site's "
                   "activations from one into the other.",
                   s, ticks, rows[:MAX_ROWS], hidden=max(len(rows) - MAX_ROWS, 0))  # fmt: skip
        for pa, row in zip(m.patching, rows, strict=True):
            table.append(("patching", f"{pa.pair} L{pa.layer} {pa.position}", _pct(pa.recovery),
                          f"gap {pa.gap:.3f} (min {_f2(pa.min_gap)})",
                          " ".join(row[3])))  # fmt: skip
    if m.transplants:
        s, ticks = _share_scale([t.gap_share for t in m.transplants])
        rows = _transplant_rows(cv, m, s)
        y = _panel(cv, y, "Transplants: which block of the context carries the difference?",
                   "Share of the donor-recipient gap reached when the keys and values of one "
                   "block come from the donor run.",
                   s, ticks, rows[:MAX_ROWS], hidden=max(len(rows) - MAX_ROWS, 0))  # fmt: skip
        for t, row in zip(m.transplants, rows, strict=True):
            table.append(("transplant", t.name, _pct(t.gap_share), f"{t.logit_diff:+.3f} logits",
                          " ".join(row[3])))  # fmt: skip
    if len(table) == 1:
        y = cv.lines(PAD, y, ["The section holds no probe, steering, ablation, patching or "
                              "transplant result."], "lab", 20)  # fmt: skip
    note = (
        "Each number is drawn with the baseline that gives it meaning. A probe that a bag of "
        "words matches, or a steering slope inside the random range, is not evidence of a "
        "representation the model uses."
    )
    y = cv.lines(PAD, y + 4, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    fake = "fake" in ident.versions.values() or ident.model.startswith("org/fake")
    if fake:
        cv.stamp([ident.model], True, note="a test fake with hashed weights, not a real model")
    else:
        cv.stamp([ident.model], ident.model.startswith("aim/"))
    shows = (
        "The mechanistic results of the run: probes, steering, ablations, patching and "
        "transplants, each beside the baseline it must beat, with the sanity checks and the "
        "number of known limits."
    )
    not_shown = (
        "Activations show what a model computes on these stimuli, not what it experiences or "
        "intends. With few scenarios or groups the intervals undercover; directions fitted on "
        "the same stimuli they steer are circular. The card's known limits say which apply."
    )
    desc = f"{title}. {shows}"
    return Figure("mech", title, shows, not_shown, cv.svg(title, desc, "mech"), tuple(table))
