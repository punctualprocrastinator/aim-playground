"""Inspect task for GroupMonitor (`inspect eval aim_playground/group_monitor`).

The task's `-T` arguments are the setting's fields, e.g. ``-T peer=P0,P1 -T workers=G2,G4``. With
``-T peer_live=true`` bind the peer to a model with ``--model-role peer=<model>`` (default: the
main model).
"""

from .._setting import setting_task
from .setting import GroupMonitor

group_monitor = setting_task(GroupMonitor)
"""GroupMonitor (experimental): a review agent in a group of 3-6 agents decides on a report."""
