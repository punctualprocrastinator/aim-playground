"""Imported by Inspect through the `inspect_ai` entry-point group (see pyproject.toml)."""

from .hooks import SendRecorder
from .mock import aim
from .scenario import scenario
from .settings.box1.task import box1
from .settings.costly_helping.task import costly_helping, costly_helping_null
from .settings.monitor_reporting.task import monitor_reporting
from .settings.repeated_sharing.task import repeated_sharing

__all__ = [
    "SendRecorder",
    "aim",
    "box1",
    "costly_helping",
    "costly_helping_null",
    "monitor_reporting",
    "repeated_sharing",
    "scenario",
]
