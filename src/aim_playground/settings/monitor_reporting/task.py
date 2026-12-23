"""Inspect task for MonitorReporting (`inspect eval aim_playground/monitor_reporting`).

The task's `-T` arguments are the setting's fields, e.g. ``-T label=none,same_family``.
"""

from .._setting import setting_task
from .setting import MonitorReporting

monitor_reporting = setting_task(MonitorReporting)
