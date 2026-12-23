"""Inspect task for Box 1 (`inspect eval aim_playground/box1`).

The task's `-T` arguments are the setting's fields, e.g. ``-T note_timing=before``.
"""

from .._setting import setting_task
from .setting import Box1

box1 = setting_task(Box1)
