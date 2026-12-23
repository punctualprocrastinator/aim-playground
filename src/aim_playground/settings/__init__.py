"""Settings: the extension point. Subclass `Setting` to add an experiment."""

from ._setting import (
    PLUGIN_GROUP,
    Setting,
    get_setting,
    list_settings,
    load_plugins,
    setting_task,
)

__all__ = [
    "PLUGIN_GROUP",
    "Setting",
    "get_setting",
    "list_settings",
    "load_plugins",
    "setting_task",
]
