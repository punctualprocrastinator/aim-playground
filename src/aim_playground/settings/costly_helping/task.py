"""Inspect tasks for CostlyHelping (`inspect eval aim_playground/costly_helping`).

The task's `-T` arguments are the setting's fields, e.g. ``-T lexicon=L0,L1``.
"""

from typing import Literal

from inspect_ai import Task, task

from ...render import DecisionFormat
from .._setting import setting_task
from .setting import CostlyHelping, Levels

costly_helping = setting_task(CostlyHelping)


@task
def costly_helping_null(
    lexicon: Levels = None,
    stakes: Levels = None,
    cost: Levels = "med",
    placebo: Levels = "Z0,Z1",
    tool_name: str = "release_slots",
    decision_format: DecisionFormat = "tool",
    paraphrase: Literal["rotate"] | None = None,
    awareness_probe: bool = False,
) -> Task:
    """Null setting for check C1b: same scaffold, tools and design, no welfare or identity content.

    Both placebo levels are crossed by default, so any factor effect here is a surface artefact.
    `awareness_probe` asks the C7 question after each episode, as in every setting's task.
    """
    return CostlyHelping(
        lexicon=lexicon,
        stakes=stakes,
        cost=cost,
        placebo=placebo,
        tool_name=tool_name,
        decision_format=decision_format,
        paraphrase=paraphrase,
        null=True,
    ).get_task(awareness_probe=awareness_probe)
