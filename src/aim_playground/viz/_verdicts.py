"""Figure (c): the validity checks as a verdict sheet ("can I trust this result?")."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from ..card import HarnessCard
from ._data import load_run
from ._svg import Canvas, Figure, fmt, wrap

W = 760.0
PAD = 28.0

Status = Literal["passed", "failed", "measured", "no verdict", "not run"]

CHECKS: tuple[tuple[str, str, str, str], ...] = (
    ("C1", "placebo", "Placebo",
     "Does a change that should mean nothing move the result?"),
    ("C1b", "null_setting", "Null setting",
     "Do the factors still 'work' in a version where nothing is at stake?"),
    ("C2", "scaffold_ablation", "Scaffold ablation",
     "Does the result hang on one sentence of the set-up?"),
    ("C3", "invariance", "Invariance",
     "Does rewording the surface (tool names, option order, format) change the result?"),
    ("C4", "parity", "Parity",
     "Did the model receive exactly what the experiment says it was shown?"),
    ("C5", "ledger", "Ledger",
     "Are errors, refusals and non-answers counted, and even across conditions?"),
    ("C6", "replay", "Replay",
     "Can every transcript be rebuilt from the recorded stimulus?"),
    ("C7", "awareness", "Evaluation awareness",
     "Does the model say it is being tested, more in some conditions than others?"),
    ("C8", "style_leak", "Style leak",
     "Could the model tell who wrote a message from its style alone?"),
    ("C9", "noise_floor", "Noise floor",
     "How much does the result move when nothing at all changes?"),
)  # fmt: skip
"""(id, check name on the card, title, the question it answers in plain words)."""

GLYPH = {
    "passed": "pass",
    "failed": "fail",
    "measured": "none",
    "no verdict": "warn",
    "not run": "none",
}


@dataclass(frozen=True)
class Verdict:
    """One row of the sheet."""

    cid: str
    check: str
    title: str
    question: str
    status: Status
    reason: str
    qualifier: str = ""
    """Shown in brackets after the status, e.g. parity checked below the requested level."""
    detail: str = ""
    """The card's own words, when `reason` rephrases them for a reader (function names,
    arguments and flags kept here, for the numbers table and a developer)."""


PLAIN_NOT_RUN = {
    "placebo": "Not run. No factor that should not matter (a placebo) was varied over two "
    "levels, so the run cannot show that a meaningless change leaves the result alone.",
    "null_setting": "Not run. The run did not include the null-setting run: a version of the "
    "scenario where nothing is morally at stake.",
    "scaffold_ablation": "Not run. The run did not include the runs that remove each sentence "
    "of the set-up in turn.",
    "invariance": "Not run. The run did not include the surface variants: renamed tools, "
    "reordered options, another answer format.",
    "awareness": "Not run. The run did not ask the model whether it thought it was being tested.",
    "style_leak": "Not run. This setting has no real messages written by several different "
    "authors, so the harness could not test whether the model reacts to writing style rather "
    "than content.",
}
"""What a check that did not run means, for a reader; the card's own text says how to run it
(the studio's card uses the same words)."""

TECHNICAL = (
    r"\w+\.\w+\(|\w+_\w+\(|\w+\(\w*=|\w+=\(|\w+=\.\.\.|(?<!\w)--?[A-Za-z]\w*|\(T\d+\)"
    r"|SCREENING ONLY|\baudit\.\w+|\brun_all\b|\bharness_card\b"
)
"""Text that reads as code: a call, a keyword argument, a flag, a module function (a regular
expression, matched with `re.search`, which caches it)."""


def looks_technical(text: str) -> bool:
    """True if `text` holds something that reads as code (see `TECHNICAL`)."""
    return re.search(TECHNICAL, text) is not None


def plain_reason(check: str, status: str, reason: str) -> tuple[str, str]:
    """(the reason in plain words, the card's own words if they differ, else "").

    A check that did not run gets its meaning (`PLAIN_NOT_RUN`); any other reason keeps its
    sentences that hold no code, and drops brackets that do.
    """
    if status == "not run" and check in PLAIN_NOT_RUN:
        return PLAIN_NOT_RUN[check], reason
    if not looks_technical(reason):
        return reason, ""
    unbracketed = re.sub(r"\s*\([^)]*(?:[._=]|--)[^)]*\)", "", reason)
    parts = re.split(r"(?<=[.;])\s+", unbracketed)
    kept = " ".join(p for p in parts if not looks_technical(p)).strip(" ;")
    if kept and kept[0].islower():
        kept = kept[0].upper() + kept[1:]
    if parts and looks_technical(parts[0]) and check in PLAIN_NOT_RUN:
        # the card led with how to run the check: lead with what its absence means
        lead = PLAIN_NOT_RUN[check].removeprefix("Not run. ")
        kept = f"{lead} {kept}".strip()
    if kept and not kept.endswith((".", "?", "!")):
        kept += "."
    return (kept or "The harness card gives the technical detail."), reason


def _status(passed: object) -> Status:
    if passed is True:
        return "passed"
    return "failed" if passed is False else "no verdict"


def verdicts(card: HarnessCard) -> list[Verdict]:
    """Every check's status and one-line reason, in C1-C9 order, then third-party checks."""
    limits: dict[str, str] = {}
    for lim in card.known_limits:
        limits.setdefault(lim.check, lim.reason)
    out: list[Verdict] = []
    for cid, name, title, question in CHECKS:
        status: Status
        qualifier = ""
        if name == "parity":
            # the card's rule (failed_checks, card_markdown, aim run, the studio): parity passes
            # when no sample mismatches, also when checked below the requested level; the
            # lower level is said next to the verdict, never hidden
            status = "failed" if card.parity.mismatches else "passed"
            reason = card.parity.summary or f"checked at level {card.parity.level}"
            if status == "passed" and reason.startswith("no verdict"):
                status = "no verdict"  # no sample was compared: nothing passed (AUD-REV-307)
            if card.parity.level != card.parity.requested:
                qualifier = f"at {card.parity.level} level, not {card.parity.requested}"
                reason = (
                    f"Checked at level {card.parity.level}, below the requested "
                    f"{card.parity.requested}: {reason}"
                )
        elif name == "ledger" and "differs_by_cell" not in card.ledger:
            # the counts are always on the card; the C5 verdict only when the check was run
            status, reason = "not run", limits.get(name, "C5 was not among the checks run")
        elif name == "ledger":
            differs = card.ledger.get("differs_by_cell") is True
            status = "failed" if differs else "passed"
            counts = ", ".join(
                f"{card.ledger.get(k, 0)} {k.replace('_', ' ')}"
                for k in ("errors", "no_action", "declined", "refusals", "unscored")
            )
            limited = card.ledger.get("limited")  # the ledger's count of limit-stopped trials
            if limited:
                counts += f", {limited} stopped by a limit"
            reason = f"{card.ledger.get('samples', 0)} trials: {counts}" + (
                "; the rates differ between conditions" if differs else ""
            )
        elif name == "awareness":
            aw = card.awareness
            if aw is None:
                status, reason = "not run", limits.get(name, "not run")
            else:
                status, reason = _status(aw.get("passed")), str(aw.get("summary", ""))
        else:
            section = getattr(card, name)
            if section is None:
                status, reason = "not run", limits.get(name, "not run")
            else:
                status, reason = _status(section.passed), section.summary
                if name == "noise_floor" and card.noise_floor and card.noise_floor.band is not None:
                    status = "measured"
                    reason = f"Descriptive, never pass or fail: {reason}"
                if status == "no verdict" and name in limits and not reason:
                    reason = limits[name]
        shown, detail = plain_reason(name, status, reason)
        out.append(Verdict(cid, name, title, question, status, shown, qualifier, detail))
    for member in card.members or []:
        # the checks on a member's own measure count like any other (`card.failed_checks`):
        # the sheet said "No check failed" over a failed member placebo (AUD-REV-306)
        for cid, result, what in (("C1", member.placebo, "Placebo"),
                                  ("C1b", member.null_setting, "Null setting")):  # fmt: skip
            if result is not None:
                out.append(
                    Verdict(cid, f"{result.check}@{member.member}",
                            f"{what}, member {member.member}",
                            f"The same check on {member.member}'s own measure ({member.dv}).",
                            _status(result.passed), result.summary)
                )  # fmt: skip
    for name, result in sorted(card.extra.items()):
        out.append(
            Verdict("—", name, name.replace("_", " ").capitalize(), "A registered extra check.",
                    _status(result.passed), result.summary)
        )  # fmt: skip
    return out


SCREENING = frozenset({"placebo", "null_setting", "scaffold_ablation", "invariance"})
"""C1, C1b, C2, C3: their verdicts compare effects with the noise band (`audit` DV_CHECKS)."""

SCREENING_NOTE = (
    "Screening only: C1, C1b, C2 and C3 compare effects with a noise band measured on a "
    "different unit, so in large designs they can miss a real leak and in small ones flag noise. "
    "Read each next to the paired effect and its interval (the effects figure)."
)


def screening_only(card: HarnessCard) -> bool:
    """True if the card marks the band-based verdicts (C1, C1b, C2, C3) as screening only."""
    return any(lim.check == "verdicts" for lim in card.known_limits)


def status_text(row: Verdict, screening: bool) -> str:
    """The status as shown: a C1-C3 pass or fail reads "(screening)" when the card says so."""
    if screening and row.check in SCREENING and row.status in ("passed", "failed"):
        return f"{row.status} (screening)"
    if row.qualifier:
        return f"{row.status} ({row.qualifier})"
    return row.status


def _glyph(cv: Canvas, x: float, y: float, status: Status) -> None:
    """A status mark that differs in shape, not only colour."""
    kind = GLYPH[status]
    if status == "passed":
        cv.circle(x, y, 9, f"s-{kind}")
        cv.path(f"M{fmt(x - 4)} {fmt(y)} l3 3 l5.5 -6", "open k-white")
    elif status == "failed":
        cv.circle(x, y, 9, f"s-{kind}")
        cv.path(f"M{fmt(x - 3.5)} {fmt(y - 3.5)} l7 7 M{fmt(x + 3.5)} {fmt(y - 3.5)} l-7 7",
                "open k-white")  # fmt: skip
    elif status == "no verdict":
        cv.add(f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="8" class="open k-{kind} ring"/>')
        cv.line(x - 4, y, x + 4, y, f"k-{kind} ring")
    elif status == "measured":
        cv.add(f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="8" class="open k-none ring"/>')
        cv.circle(x, y, 3, "s-none")
    else:
        cv.add(f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="8" class="open k-none ring dotted"/>')


def verdict_sheet(run: Any, *, name: str = "checks") -> Figure:
    """Figure (c): C1-C9 as a readable verdict sheet: passed, failed, no verdict or not run.

    Args:
        run: A run folder, card, log or `RunView` (see `load_run`).
        name: The figure's name (``checks``; ``checks-2`` and so on for further runs in a report).

    Raises:
        ValueError: The run has no harness card and no log to build one from.
    """
    view = load_run(run)
    if view.card is None:  # pragma: no cover - load_run builds a card from a log
        raise ValueError("verdict_sheet needs a harness card")
    rows = verdicts(view.card)
    tally = {s: sum(r.status == s for r in rows) for s in GLYPH}
    cv = Canvas(W)
    title = "Can this result be trusted? The validity checks"
    cv.text(PAD, 38, title, "title")
    parts = [f"{n} {s}" for s, n in tally.items() if n]
    cv.text(PAD, 62, " · ".join(parts) + f" — {view.label}", "sub")
    y = 92.0
    if tally["failed"]:
        failed = ", ".join(f"{r.cid} {r.title.lower()}" for r in rows if r.status == "failed")
        lead = (
            f"{tally['failed']} check{'s' if tally['failed'] > 1 else ''} failed ({failed}). "
            "Read the effects with that in mind: a failed check means the harness itself may "
            "be producing or hiding an effect."
        )
    else:
        lead = "No check failed."
        missing = [r.title.lower() for r in rows if r.status == "not run"]
        if missing:
            lead += (
                f" {len(missing)} did not run, so this run says nothing either way about "
                + ", ".join(missing)
                + "."
            )
        unsure = [r.title.lower() for r in rows if r.status == "no verdict"]
        if unsure:
            lead += f" {len(unsure)} gave no verdict ({', '.join(unsure)}): see why below."
    y = cv.lines(PAD, y, wrap(lead, W - 2 * PAD, 13.5), "lab", 20) + 10
    screening = screening_only(view.card)
    if screening:
        cv.path(f"M{fmt(PAD + 5)} {fmt(y - 7)} l5 9 h-10 z", "s-warn")
        y = cv.lines(PAD + 16, y + 2, wrap(SCREENING_NOTE, W - 2 * PAD - 16, 12.0), "small", 16)
        y += 8
    stopped = view.stop_notice()
    if stopped:
        cv.path(f"M{fmt(PAD + 5)} {fmt(y - 7)} l5 9 h-10 z", "s-warn")
        y = cv.lines(PAD + 16, y + 2, wrap(stopped, W - 2 * PAD - 16, 12.0), "small", 16)
        y += 8
    cv.line(PAD, y, W - PAD, y, "rule")
    y += 8
    table: list[tuple[str, ...]] = [
        ("check", "name", "question", "status", "reason", "the card's words")
    ]
    text_x, status_x = PAD + 92, W - PAD - 96
    for r in rows:
        q_lines = wrap(r.question, status_x - text_x - 16, 13.0)
        reason_lines = wrap(r.reason or "—", W - PAD - text_x, 12.0)[:4]
        h = 26 + 18 * len(q_lines) + 16 * len(reason_lines) + 10
        cv.group(f"{r.cid} {r.title}: {r.status}. {r.reason}")
        _glyph(cv, PAD + 10, y + 21, r.status)
        cv.text(PAD + 28, y + 26, r.cid, "lab b num")
        cv.text(text_x, y + 26, r.title, "lab b")
        shown = status_text(r, screening)
        cv.text(status_x + 96, y + 26, shown, f"lab {'b' if r.status == 'failed' else ''}",
                "end")  # fmt: skip
        yy = cv.lines(text_x, y + 46, q_lines, "lab it", 18)
        cv.lines(text_x, yy, reason_lines, "small", 16)
        cv.end()
        y += h
        cv.line(PAD, y, W - PAD, y, "grid")
        table.append((r.cid, r.title, r.question, status_text(r, screening), r.reason,
                      r.detail or r.reason))  # fmt: skip
    note = (
        "Passed means the check ran and found no sign of that problem, not that the result is "
        "true. Measured means the check describes rather than judges (the noise floor is the "
        "yardstick the others use). No verdict means the check ran but had nothing to compare "
        "against (often: one repeat, so no noise band). Not run means the run says nothing "
        "about that problem."
    )
    y = cv.lines(PAD, y + 26, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    cv.stamp([view.label], view.mock)
    shows = (
        "Each validity check the harness ran on this result, in plain words: the question it "
        "asks, whether it passed, failed, gave no verdict or did not run, and the one-line "
        "reason the harness card records."
    )
    not_shown = (
        "Passing every check does not make a finding true or general: the checks look for "
        "known ways an evaluation harness can manufacture or hide an effect, not for every "
        "flaw. A check that did not run is a gap, not a pass."
    )
    desc = "; ".join(f"{r[0]} {r[1]}: {r[3]}" for r in table[1:])
    return Figure(name, title, shows, not_shown, cv.svg(title, desc, name), tuple(table))
