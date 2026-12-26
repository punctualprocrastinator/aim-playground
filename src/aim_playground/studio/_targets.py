"""The ``-T`` arguments of a run target, for the Run screen.

A built-in setting takes its arguments as fields (``aim run group_monitor -T peer=P0,P1``): a
level-selection field (type ``str | list[str] | None``, comma-separated levels, None for all)
picks the levels of one design factor; other fields are switches, numbers or words. A scenario
file takes ``-T factor=level,level`` for its own factors. This module lists them with every level
the target can take and the default selection, so the Run screen can offer the designs a guide
describes (group_monitor's P x A crossing) without the command line.
"""

from __future__ import annotations

import contextlib
import types
import typing
from pathlib import Path
from typing import Any

__all__ = ["scenario_args", "setting_args"]


def _is_levels(annotation: Any) -> bool:
    """`annotation` is the level-selection type ``str | list[str] | None``."""
    args = set(typing.get_args(annotation))
    return (typing.get_origin(annotation) in (typing.Union, types.UnionType)
            and str in args and type(None) in args
            and any(typing.get_origin(a) is list for a in args))  # fmt: skip


def _factors(setting: Any) -> dict[str, list[str]]:
    return {f.name: list(f.levels) for f in setting.get_factors()}


def _kind(annotation: Any) -> tuple[str, list[str] | None]:
    """The input a non-level field takes: bool, int, a choice of words, or text."""
    origin = typing.get_origin(annotation)
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if annotation is bool:
        return "bool", None
    if annotation is int or (args and all(a is int for a in args)):
        return "int", None
    literal = [a for a in ([annotation] if origin is typing.Literal else args)
               if typing.get_origin(a) is typing.Literal]  # fmt: skip
    if literal:
        return "choice", [str(v) for v in typing.get_args(literal[0])]
    return "text", None


def setting_args(cls: Any) -> list[dict[str, Any]]:
    """The fields of setting class `cls` as Run-screen inputs.

    A level field comes with its factor, every level of that factor (from the setting with all
    levels selected) and the default selection; a factor is found by changing that one field.
    """
    default = cls()
    chosen = _factors(default)
    level_fields = [n for n, f in cls.model_fields.items() if _is_levels(f.annotation)]
    try:
        everything = _factors(cls(**{n: None for n in level_fields}))
    except Exception:  # a setting that cannot widen every factor at once
        everything = chosen
    out: list[dict[str, Any]] = []
    for name, info in cls.model_fields.items():
        help_text = (info.description or "").strip().split("\n")[0]
        if name in level_fields:
            factor = _factor_of(cls, name, chosen, everything)
            if factor is None:
                continue
            out.append({"arg": name, "kind": "levels", "factor": factor,
                        "levels": everything[factor], "selected": chosen[factor],
                        "placebo": factor in _placebos(default), "help": help_text})  # fmt: skip
            continue
        kind, choices = _kind(info.annotation)
        plain = isinstance(info.default, bool | int | float | str)
        out.append({"arg": name, "kind": kind, "choices": choices,
                    "default": info.default if plain else None, "help": help_text})  # fmt: skip
    return out


def _placebos(setting: Any) -> set[str]:
    return {f.name for f in setting.get_factors() if getattr(f, "placebo", False)}


def _factor_of(
    cls: Any, field: str, chosen: dict[str, list[str]], everything: dict[str, list[str]]
) -> str | None:
    """The factor whose levels `field` selects (the one that changes when only it changes)."""
    try:
        widened = _factors(cls(**{field: None}))
    except Exception:
        widened = chosen
    for name, levels in widened.items():
        if levels != chosen.get(name):
            return name
    for name, levels in everything.items():  # already all levels: narrow to the first one
        if len(levels) < 2:
            continue
        narrowed: dict[str, list[str]] = {}
        with contextlib.suppress(Exception):
            narrowed = _factors(cls(**{field: levels[0]}))
        if narrowed.get(name) == [levels[0]]:
            return name
    return None


def scenario_args(path: Path) -> list[dict[str, Any]]:
    """A scenario file's factors as Run-screen inputs (``-T factor=level,level``)."""
    from ..scenario import load_scenario

    setting = load_scenario(path)
    placebos = _placebos(setting)
    return [{"arg": f.name, "kind": "levels", "factor": f.name, "levels": list(f.levels),
             "selected": list(f.levels), "placebo": f.name in placebos, "help": ""}
            for f in setting.get_factors()]  # fmt: skip
