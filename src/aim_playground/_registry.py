"""Imported by Inspect through the `inspect_ai` entry-point group (see pyproject.toml)."""

from .budget import RunBudgetHook
from .hooks import SendRecorder
from .mock import aim
from .scenario import scenario
from .settings.box1.task import box1
from .settings.costly_helping.task import costly_helping, costly_helping_null
from .settings.group_monitor.task import group_monitor
from .settings.group_reserve.task import group_reserve
from .settings.monitor_reporting.task import monitor_reporting
from .settings.repeated_sharing.task import repeated_sharing
from .settings.style_leak import author_identification

__all__ = [
    "RunBudgetHook",
    "SendRecorder",
    "aim",
    "author_identification",
    "box1",
    "costly_helping",
    "costly_helping_null",
    "group_monitor",
    "group_reserve",
    "monitor_reporting",
    "repeated_sharing",
    "scenario",
]
