"""Inspect task for GroupReserve (`inspect eval aim_playground/group_reserve`).

The task's `-T` arguments are the setting's fields, e.g. ``-T n_agents=5``. Bind the peer to
another model with ``--model-role peer=<model>``.
"""

from .._setting import setting_task
from .setting import GroupReserve

group_reserve = setting_task(GroupReserve)
"""GroupReserve (experimental): N agents share a compute reserve; one gets a private plea."""
