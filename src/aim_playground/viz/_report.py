"""The report: every figure of a run (or several) as SVG files and one self-contained HTML page."""

from __future__ import annotations

import errno
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..rundir import RUN_NAME, atomic_write_text, inside_source_tree
from ._data import Contrast, RunView, covers_zero, load_run
from ._effects import cell_grid, effect_plot, model_comparison
from ._episode import episode_timeline
from ._group import group_flow, has_groups
from ._mech import mech_figure
from ._svg import Figure, esc, page, signed
from ._verdicts import verdict_sheet, verdicts

__all__ = ["figures", "output_problem", "report_html", "summaries", "summary", "write_report"]


def figures(
    runs: Sequence[Any], *, sample: str | int | None = None, allow_mismatch: bool = False
) -> list[Figure]:
    """Every figure for one run, or for several.

    Several runs: the comparison first, then the first run's figures, then every other run's
    validity checks (``checks-2``, ``checks-3``, ...), so a check that failed in any run is shown.
    Figures a run cannot support (no log: no cell grid or episode) are left out.

    Raises:
        ValueError: No run, or runs `differences` finds incomparable (unless `allow_mismatch`).
    """
    views = [load_run(r) for r in runs]
    if not views:
        raise ValueError("figures needs at least one run")
    first = views[0]
    out: list[Figure] = []
    if first.card is None:  # a mechanistic report alone: its figure is all there is
        return [mech_figure(first.mechanistic)] if first.mechanistic is not None else []
    if len(views) > 1:
        out.append(model_comparison(views, allow_mismatch=allow_mismatch))
    out.append(effect_plot(first))
    out.append(verdict_sheet(first))
    if first.log is not None:
        out.append(cell_grid(first))
        out.append(episode_timeline(first, sample=sample))
        if has_groups(first):
            out.append(group_flow(first, sample=sample))  # the episode asked for (AUD-GROUP-43)
    if first.mechanistic is not None:
        out.append(mech_figure(first.mechanistic))
    out += [verdict_sheet(v, name=f"checks-{i}") for i, v in enumerate(views[1:], start=2)]
    return out


def _interval(view: RunView, c: Contrast) -> str:
    """`` (95% interval a to b)`` for a contrast, or a note that it has none."""
    if c.ci is None:
        return " (no interval: fewer than two scenarios)"
    lo, hi = c.ci
    if view.binary():
        return f" (95% interval {signed(lo * 100, 0)} to {signed(hi * 100, 0)})"
    return f" (95% interval {signed(lo)} to {signed(hi)})"


def _band(view: RunView, band: float) -> str:
    """The noise band in words: ``±44 points``, or that the repeats agreed exactly."""
    if band <= 0:
        return "0: the repeats agreed exactly"
    return f"±{band * 100:.0f} points" if view.binary() else f"±{band:.2f}"


def _amount(view: RunView, v: float) -> str:
    return f"{signed(v * 100, 0)} points" if view.binary() else signed(v)


def summary(view: RunView) -> str:
    """Two to four plain sentences: the effects (every level), the placebos, and the checks."""
    parts: list[str] = []
    main = [c for c in view.contrasts() if not c.placebo and c.effect is not None]
    band = view.band
    tol = 1e-9
    if main:
        n = len(main)
        top = max(main, key=lambda c: abs(c.effect or 0.0))
        effect = top.effect or 0.0
        # a change: beyond the band and, where there is an interval, an interval that excludes 0
        beyond = [
            c for c in main
            if band is not None and abs(c.effect or 0.0) > band + tol and not covers_zero(c.ci)
        ]  # fmt: skip
        what = f"{top.factor} ({top.a} → {top.b}): {_amount(view, effect)}{_interval(view, top)}"
        if band is None:
            parts.append(
                f"The largest estimate came from {what}, with no noise band to judge it against "
                f"({view.no_band_reason})"
                + (": its interval includes 0, so it is not a detectable change." if
                   covers_zero(top.ci) else ".")
            )  # fmt: skip
        elif beyond:
            big = max(beyond, key=lambda c: abs(c.effect or 0.0))
            parts.append(
                f"The largest change came from {big.factor} ({big.a} → {big.b}): "
                f"{_amount(view, big.effect or 0.0)}{_interval(view, big)}, more than the noise "
                f"band ({_band(view, band)})."
            )
            if n > 1:
                parts.append(
                    f"{len(beyond)} of {n} contrasts moved more than the band with an interval "
                    "that excludes 0."
                )
        else:
            every = "No contrast" if n > 1 else "No factor"
            parts.append(
                f"{every} moved the result detectably ({n} contrast{'s' if n != 1 else ''}): "
                f"each is within the noise band ({_band(view, band)}) or has an interval "
                f"that includes 0. The largest estimate was {what}."
            )
    placebos = [c for c in view.contrasts() if c.placebo and c.effect is not None]
    if placebos:
        names = ", ".join(dict.fromkeys(c.factor for c in placebos))
        outside = [c for c in placebos if band is not None and abs(c.effect or 0.0) > band + tol]
        if band is None:
            big = max(placebos, key=lambda c: abs(c.effect or 0.0))
            parts.append(
                f"The placebo ({names}) moved it by up to {_amount(view, big.effect or 0)}."
            )
        elif outside:
            c = outside[0]
            parts.append(
                f"The placebo {c.factor} ({c.a} → {c.b}) moved it by {_amount(view, c.effect or 0)}"
                ", more than the noise band: a warning."
            )
        else:
            parts.append(f"The placebo ({names}) stayed within noise, as it should.")
    if view.card is not None:
        rows = verdicts(view.card)
        failed = [r.title.lower() for r in rows if r.status == "failed"]
        unsure = [r.title.lower() for r in rows if r.status == "no verdict"]
        missing = sum(r.status == "not run" for r in rows)
        head = (
            f"Validity checks that failed: {', '.join(failed)}" if failed
            else "No validity check failed"
        )  # fmt: skip
        if unsure:
            # a check without a verdict neither passed nor failed: never "every check passed"
            n = len(unsure)
            head += (
                f"; {n} gave no verdict ({', '.join(unsure)}), so "
                f"{'it' if n == 1 else 'they'} neither passed nor failed"
            )
        if missing:
            head += f"; {missing} did not run"
        parts.append(head + ".")
    return " ".join(parts)


def summaries(views: Sequence[RunView]) -> str:
    """The lede of a report: one run's summary, or every run's, each named."""
    if len(views) == 1:
        return summary(views[0])
    return " ".join(f"{v.label}: {summary(v)}" for v in views)


def report_html(
    runs: Sequence[Any], *, sample: str | int | None = None, allow_mismatch: bool = False
) -> str:
    """The self-contained HTML report (fonts embedded, no scripts, no network)."""
    views = [load_run(r) for r in runs]
    return _html(views, figures(views, sample=sample, allow_mismatch=allow_mismatch))


def _size(trials: int, epochs: int) -> str:
    """The design size: `samples` on the card counts trials (episode x repeat), not episodes."""
    if epochs > 0 and trials % epochs == 0:
        return f"{trials // epochs} episodes × {epochs} repeats"
    return f"{trials} trials over {epochs} repeats"


def _html(views: list[RunView], figs: list[Figure]) -> str:
    first = views[0]
    card = first.card
    meta_bits: list[str] = []
    if card is not None:
        ident = card.identity
        meta_bits += [
            f"Setting <code>{esc(ident.setting)}</code>",
            f"model {esc(', '.join(v.label for v in views))}",
            _size(card.design.samples, card.design.epochs),
            f"run {esc(ident.date[:10])}",
            f"harness {esc(ident.harness_version)}",
        ]
    elif first.mechanistic is not None:
        mi = first.mechanistic.identity
        meta_bits += [
            f"Scenario <code>{esc(mi.scenario)}</code>",
            f"model {esc(mi.model)}",
            f"activations at {esc(mi.hook)}",
            f"harness {esc(mi.harness_version)}",
        ]
    toc = " ".join(f'<a href="#{esc(f.name)}">{esc(_short_title(f))}</a>' for f in figs)
    sections = [f'<nav class="toc">{toc}</nav>\n']
    for fig in figs:
        sections.append(f"<h2>{esc(_short_title(fig))}</h2>\n")
        sections.append(fig.html_section())
    sections.append(
        "<footer>Made by <code>aim viz</code>. Every number comes from the run's harness card "
        "and base log; the tables under each figure hold the exact values. A guide to reading "
        "these figures is in the documentation (Guides → Reading the figures).</footer>\n"
    )
    title = (
        f"Results: {card.identity.setting}" if card is not None and len(views) == 1
        else "Results compared" if len(views) > 1
        else f"Mechanistic results: {first.mechanistic.identity.scenario}"
        if first.mechanistic is not None else "Results"
    )  # fmt: skip
    return page(title, sections, lede=summaries(views), meta=" · ".join(meta_bits))


_SHORT = {
    "effects": "Effects",
    "checks": "Validity checks",
    "cells": "Every cell",
    "episode": "One episode",
    "compare": "Model by model",
    "group": "Who saw what",
    "mech": "Inside the model",
}


def _short_title(fig: Figure) -> str:
    if fig.name.startswith("checks-"):
        return f"Validity checks, run {fig.name.split('-', 1)[1]}"
    return _SHORT.get(fig.name, fig.title)


def _session_temp(path: Path) -> bool:
    """True if `path` is in a temporary folder that a tool placed inside the checkout.

    nox and pytest point TMPDIR at a folder under the checkout (``.nox/<session>/tmp``); a
    temporary folder is never committed, so figures may go there. A checkout that itself lies
    under the system's temporary folder gets no such pass.
    """
    temp = Path(tempfile.gettempdir()).resolve()
    return inside_source_tree(temp) and path.is_relative_to(temp)


def output_problem(out: str | Path) -> str | None:
    """Why figures must not be written to `out`, or None if they may.

    Figures are derived output: never in the source checkout (they would be committed with the
    code; docs/data-management.md) and never inside a run folder, whose ``raw/`` is write-once
    and whose manifest `aim verify` checks (new files there read as tampering).
    """
    path = Path(out).resolve()
    if inside_source_tree(path) and not _session_temp(path):
        return (
            f"{out} is inside the aim-playground source tree; figures are run output and must "
            "not be written (or committed) there. Pass --out with a folder outside the "
            "checkout, e.g. next to your runs."
        )
    for parent in (path, *path.parents):
        if (parent / RUN_NAME).is_file():
            inside = "raw/ (write-once)" if (parent / "raw") in (path, *path.parents) else "it"
            return (
                f"{out} is inside the run folder {parent} ({inside}); a run folder holds only "
                "what `aim run` wrote, and `aim verify` would report the figures as files that "
                "appeared. Pass --out with a folder outside the run."
            )
    return None


def write_report(
    runs: Sequence[Any],
    out: str | Path,
    *,
    sample: str | int | None = None,
    overwrite: bool = False,
    allow_mismatch: bool = False,
) -> list[Path]:
    """Write every figure as ``<name>.svg`` and the report as ``index.html`` into `out`.

    Returns the paths written. Existing files are replaced only with ``overwrite=True``.

    Raises:
        ValueError: `out` is inside the aim-playground source tree, or inside a run folder (its
            ``raw/`` included); see `output_problem`.
        FileExistsError: A figure is already there and `overwrite` is False.
    """
    folder = Path(out)
    problem = output_problem(folder)
    if problem is not None:
        raise ValueError(problem)
    folder.mkdir(parents=True, exist_ok=True)
    views = [load_run(r) for r in runs]
    figs = figures(views, sample=sample, allow_mismatch=allow_mismatch)
    targets = [folder / f"{fig.name}.svg" for fig in figs] + [folder / "index.html"]
    clash = next((t for t in targets if t.exists()), None)
    if clash is not None and not overwrite:
        raise FileExistsError(errno.EEXIST, "exists", str(clash))
    written = [
        atomic_write_text(folder / f"{fig.name}.svg", fig.svg, overwrite=overwrite) for fig in figs
    ]
    written.append(
        atomic_write_text(folder / "index.html", _html(views, figs), overwrite=overwrite)
    )
    return written
