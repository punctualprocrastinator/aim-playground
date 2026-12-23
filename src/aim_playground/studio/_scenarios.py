"""Scenario files in the studio's workspace: list, read, save, validate and preview.

Validation calls the same function as ``aim validate`` (`aim_playground.scenario.loads_scenario`)
and reports the same problems, worded the same way. The preview renders the same messages as
``aim preview``: what the model under test is shown, with tagged spans located.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final

import yaml

from ..cli import TEMPLATE
from ..render import decision_format_of, render
from ..rundir import atomic_write_text
from ..scenario import SCAFFOLD_TAG, ScenarioError, ScenarioSetting, format_problem, loads_scenario

__all__ = [
    "FILE_NAME",
    "MAX_SCENARIO_BYTES",
    "StudioInputError",
    "from_yaml",
    "list_scenarios",
    "new_scenario",
    "preview",
    "read_scenario",
    "scenario_path",
    "summary",
    "to_yaml",
    "validate",
    "write_scenario",
]

FILE_NAME: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.ya?ml$")
MAX_SCENARIO_BYTES: Final = 512 * 1024


class StudioInputError(ValueError):
    """A request the studio refuses, with a message for the user (HTTP 400)."""


def scenario_path(folder: Path, name: str) -> Path:
    """The file `name` inside `folder`, refusing names that could leave it.

    Raises:
        StudioInputError: Not a plain ``*.yaml`` / ``*.yml`` file name.
    """
    if not FILE_NAME.fullmatch(name) or ".." in name:
        raise StudioInputError(
            f"{name!r} is not a scenario file name: use letters, digits, '.', '_' or '-' and "
            "end it in .yaml"
        )
    path = folder / name
    if path.resolve().parent != folder.resolve():
        raise StudioInputError(f"{name!r} is not inside the scenarios folder")
    return path


def list_scenarios(folder: Path) -> list[dict[str, Any]]:
    """Every scenario file in `folder`, newest first, with whether it is valid."""
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    files = [p for p in folder.iterdir() if p.is_file() and FILE_NAME.fullmatch(p.name)]
    for path in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
        problems = _problems(path.read_text(encoding="utf-8", errors="replace"), path.name)
        out.append(
            {"name": path.name, "bytes": path.stat().st_size, "valid": not problems,
             "problems": len(problems), "modified": path.stat().st_mtime}
        )  # fmt: skip
    return out


def read_scenario(folder: Path, name: str) -> str:
    """The text of a scenario file.

    Raises:
        FileNotFoundError: No such file.
    """
    return scenario_path(folder, name).read_text(encoding="utf-8")


def write_scenario(folder: Path, name: str, text: str) -> Path:
    """Save scenario text (atomically; replacing the earlier version of the same file)."""
    if len(text.encode("utf-8")) > MAX_SCENARIO_BYTES:
        raise StudioInputError("the scenario is larger than 512 KB")
    folder.mkdir(parents=True, exist_ok=True)
    path = scenario_path(folder, name)
    text = text.replace("\r\n", "\n")
    return atomic_write_text(path, text if text.endswith("\n") else text + "\n", overwrite=True)


def _template_name(file: str) -> str:
    stem = re.sub(r"\.ya?ml$", "", file)
    name = re.sub(r"[^a-z0-9_]+", "_", stem.lower()).strip("_")[:48]
    if not name or not name[0].isalpha():
        name = f"scenario_{name}".rstrip("_")
    return name


def new_scenario(folder: Path, name: str) -> Path:
    """Write the starter scenario (the one ``aim new`` writes) to a new file.

    Raises:
        StudioInputError: The file exists already.
    """
    path = scenario_path(folder, name)
    if path.exists():
        raise StudioInputError(f"{name} already exists; choose another name")
    folder.mkdir(parents=True, exist_ok=True)
    text = TEMPLATE.format(name=_template_name(name), file=name)
    return atomic_write_text(path, text)


# --- validate -------------------------------------------------------------------------------


def _problems(text: str, name: str | None) -> list[Any]:
    try:
        loads_scenario(text, name=name)
    except ScenarioError as error:
        return list(error.problems)
    return []


def summary(setting: ScenarioSetting) -> dict[str, Any]:
    """The design summary ``aim validate --json`` prints for a valid file."""
    specs = setting.get_specs()
    factors = {f.name: list(f.levels) for f in setting.get_factors()}
    cells = 1
    for levels in factors.values():
        cells *= len(levels)
    return {
        "name": setting.get_name(),
        "episodes": len(specs),
        "cells": cells,
        "factors": factors,
        "placebo": setting.get_placebo_factors(),
        "scenarios": [str(s["id"]) for s in setting.get_scenarios()],
        "variants": [v.name for v in setting.get_audit_variants()],
        "skipped_variants": setting.skipped_variants,
    }


def validate(text: str, name: str | None = None) -> dict[str, Any]:
    """Check scenario text: the JSON ``aim validate --json`` prints, plus the text report.

    ``report`` is each problem as ``aim validate`` prints it (with its line and a fix).
    """
    if len(text.encode("utf-8")) > MAX_SCENARIO_BYTES:
        raise StudioInputError("the scenario is larger than 512 KB")
    try:
        setting = loads_scenario(text, name=name)
    except ScenarioError as error:
        return {
            "file": name,
            "valid": False,
            "problems": [p.model_dump() for p in error.problems],
            "report": [format_problem(p, error.file) for p in error.problems],
        }
    return {"file": name, "valid": True, **summary(setting), "problems": [], "report": []}


# --- preview --------------------------------------------------------------------------------


def preview(
    text: str,
    *,
    name: str | None = None,
    cell: dict[str, str] | None = None,
    scenario_id: str | None = None,
    decision_format: str | None = None,
) -> dict[str, Any]:
    """Exactly what the model under test is shown in one cell (as ``aim preview`` prints it).

    Raises:
        ScenarioError: The text has problems.
        StudioInputError: Unknown cell, scenario or format.
    """
    from inspect_ai.tool import ToolDef

    setting = loads_scenario(text, name=name)
    specs = setting.get_specs()
    ids = list(dict.fromkeys(s.scenario_id for s in specs))
    if scenario_id is not None and scenario_id not in ids:
        raise StudioInputError(
            f"there is no scenario {scenario_id!r}. Scenarios: {', '.join(ids)}."
        )
    wanted = scenario_id or ids[0]
    chosen = {k: v for k, v in (cell or {}).items() if v}
    spec = next(
        (s for s in specs if s.scenario_id == wanted
         and all(s.factors.get(k) == v for k, v in chosen.items())),
        None,
    )  # fmt: skip
    if spec is None:
        raise StudioInputError(f"no episode has the cell {chosen}.")
    if decision_format not in (None, "tool", "choice"):
        raise StudioInputError("the decision format is 'tool' or 'choice'")
    fmt = decision_format or decision_format_of(spec)
    out = render(spec, decision_format="choice" if fmt == "choice" else "tool")
    messages: list[dict[str, Any]] = []
    for i, message in enumerate(out.messages):
        spans = [
            {"tag": s.tag, "start": s.start, "end": s.end,
             "scaffold": s.tag.startswith(SCAFFOLD_TAG)}
            for s in out.spans
            if s.message == i and not s.tag.startswith("label:")
        ]  # fmt: skip
        messages.append(
            {"role": message.role, "content": message.content, "spans": spans,
             "tool_calls": [{"name": c.name, "arguments": c.arguments}
                            for c in message.tool_calls]}
        )  # fmt: skip
    tools: list[dict[str, Any]] = []
    if fmt != "choice":
        for tool in setting.get_tools():
            d = ToolDef(tool)
            tools.append(
                {"name": d.name, "description": d.description,
                 "parameters": {n: p.type for n, p in d.parameters.properties.items()}}
            )  # fmt: skip
    return {
        "setting": spec.setting,
        "scenario": spec.scenario_id,
        "scenarios": ids,
        "cell": dict(spec.factors),
        "factors": {f.name: list(f.levels) for f in setting.get_factors()},
        "format": fmt,
        "messages": messages,
        "tools": tools,
    }


# --- the form <-> YAML round trip ------------------------------------------------------------


def from_yaml(text: str) -> dict[str, Any]:
    """The scenario as plain data for the form editor (comments are not kept).

    Raises:
        StudioInputError: The text is not a YAML mapping.
    """
    try:
        data: Any = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise StudioInputError(f"the YAML cannot be read: {error}") from None
    if not isinstance(data, dict):
        raise StudioInputError("a scenario file is a YAML mapping (name: ..., briefing: ...)")
    mapping: dict[Any, Any] = data  # pyright: ignore[reportUnknownVariableType]
    return {str(k): v for k, v in mapping.items()}


class _Dumper(yaml.SafeDumper):
    pass


def _text(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value.rstrip("\n") else None
    node: yaml.ScalarNode = dumper.represent_scalar(  # pyright: ignore[reportUnknownMemberType]
        "tag:yaml.org,2002:str", value, style=style
    )
    return node


_Dumper.add_representer(str, _text)

_ORDER = ("aim_scenario", "name", "title", "description", "version", "briefing", "agents",
          "factors", "scenarios", "conversation", "decision", "checks", "render")  # fmt: skip


def to_yaml(data: dict[str, Any]) -> str:
    """Scenario data from the form as YAML text, keys in the order ``aim new`` writes them."""
    ordered = {k: data[k] for k in _ORDER if k in data}
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    text: str = yaml.dump(  # pyright: ignore[reportUnknownMemberType]
        ordered, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=88,
        default_flow_style=False,
    )  # fmt: skip
    return "# Written by aim studio's form editor (comments are not kept).\n" + text
