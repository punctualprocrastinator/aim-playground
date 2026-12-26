"""The studio's own settings (a small JSON file in the user's config folder).

API keys are never stored here: they live in environment variables or the OS keyring.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..rundir import atomic_write_text

__all__ = ["StudioSettings", "config_dir", "load_settings", "save_settings"]


class StudioSettings(BaseModel):
    """What a user can change on the Settings screen."""

    model_config = ConfigDict(extra="ignore")

    prices_file: str | None = None
    """Inspect model cost config (YAML or JSON, $ per million tokens) for estimates and caps."""
    default_cost_cap: float | None = Field(default=5.0, gt=0, allow_inf_nan=False)
    """Cost cap, in US dollars, filled in for runs of paid models."""
    default_epochs: int | None = Field(default=None, ge=1, le=100)
    """Epochs filled in on the Run screen (empty: the scenario's own, else 2)."""
    assumed_output_tokens: int = Field(default=256, ge=1, le=100_000)
    """Output tokens per model call assumed by the rough cost estimate."""


def config_dir() -> Path:
    """The per-user config folder: ``%APPDATA%``, ``~/Library/Application Support`` or XDG."""
    if os.environ.get("AIM_STUDIO_CONFIG"):
        return Path(os.environ["AIM_STUDIO_CONFIG"])
    if os.name == "nt":  # pragma: no cover - Windows only
        return Path(os.environ.get("APPDATA") or Path.home()) / "aim-playground"
    if sys.platform == "darwin":  # pragma: no cover - macOS only
        return Path.home() / "Library" / "Application Support" / "aim-playground"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "aim-playground"


def load_settings(path: Path) -> StudioSettings:
    """Settings from `path` (defaults if the file is missing or unreadable)."""
    try:
        return StudioSettings.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return StudioSettings()


def save_settings(path: Path, settings: StudioSettings) -> None:
    """Write settings to `path` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, settings.model_dump_json(indent=2) + "\n", overwrite=True)
