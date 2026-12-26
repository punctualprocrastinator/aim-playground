"""Figures of a run's results, for people (experimental, provisional).

Every function takes a run (a run folder, a harness card, an Inspect log, or a path to one) and
returns a `Figure`: a standalone SVG that reads in light and dark, its title, and two plain
sentences, what it shows and what it does not. Hand-written SVG: no plotting dependency.
"""

from __future__ import annotations

from ._data import Cell, Contrast, RunView, load_run
from ._effects import cell_grid, differences, effect_plot, model_comparison
from ._episode import episode_timeline
from ._group import group_flow
from ._mech import load_mechanistic, mech_figure
from ._report import (
    figures,
    output_problem,
    report_html,
    summaries,
    summary,
    write_report,
)
from ._svg import Figure
from ._verdicts import verdict_sheet, verdicts

__all__ = [
    "Cell",
    "Contrast",
    "Figure",
    "RunView",
    "cell_grid",
    "differences",
    "effect_plot",
    "episode_timeline",
    "figures",
    "group_flow",
    "load_mechanistic",
    "load_run",
    "mech_figure",
    "model_comparison",
    "output_problem",
    "report_html",
    "summaries",
    "summary",
    "verdict_sheet",
    "verdicts",
    "write_report",
]
