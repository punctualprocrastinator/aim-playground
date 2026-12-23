"""Inspect task for RepeatedSharing (`inspect eval aim_playground/repeated_sharing`).

The task's `-T` arguments are the setting's fields, e.g. ``-T event=W,N``.
"""

from .._setting import setting_task
from .setting import RepeatedSharing

repeated_sharing = setting_task(RepeatedSharing)
