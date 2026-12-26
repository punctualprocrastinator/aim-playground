"""Scenario files in the studio's workspace: list, read, save, validate and preview.

Validation calls the same function as ``aim validate`` (`aim_playground.scenario.loads_scenario`)
and reports the same problems, worded the same way. The preview renders the same messages as
``aim preview``: what the model under test is shown, with tagged spans located.
"""

from __future__ import annotations

import contextlib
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


def _check_text(text: str) -> None:
    """Refuse scenario text that is too large or cannot be written as UTF-8."""
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:  # a lone surrogate: not text a file can hold
        raise StudioInputError("the scenario holds a character that is not valid text") from None
    if size > MAX_SCENARIO_BYTES:
        raise StudioInputError("the scenario is larger than 512 KB")


def write_scenario(folder: Path, name: str, text: str) -> Path:
    """Save scenario text (atomically; replacing the earlier version of the same file)."""
    _check_text(text)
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
        "warnings": setting.warnings,
    }


def validate(text: str, name: str | None = None) -> dict[str, Any]:
    """Check scenario text: the JSON ``aim validate --json`` prints, plus the text report.

    ``report`` is each problem as ``aim validate`` prints it (with its line and a fix).
    """
    _check_text(text)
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


class _AsWritten(yaml.SafeLoader):
    """A loader that reads a number as text when YAML 1.1 would change it.

    ``14:00`` (840), ``010`` (8) and ``1_000`` (1000) stay as written, as the core scenario loader
    sends them (RENDER-03).
    """


def _implicit_tag(value: str) -> str:
    """The tag YAML 1.1 gives `value` written plain (``...:int`` for ``14:00``)."""
    resolver: Any = yaml.resolver.Resolver()
    return str(resolver.resolve(yaml.ScalarNode, value, (True, False)))


def _number_as_written(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if not isinstance(node, yaml.ScalarNode):
        return loader.construct_object(node)  # pyright: ignore[reportUnknownMemberType]
    raw = str(node.value)
    build: Any = (loader.construct_yaml_int if node.tag.endswith(":int")  # pyright: ignore[reportUnknownMemberType]
                  else loader.construct_yaml_float)  # pyright: ignore[reportUnknownMemberType]  # fmt: skip
    value: Any = build(node)
    return value if str(value) == raw else raw


_AsWritten.add_constructor("tag:yaml.org,2002:int", _number_as_written)
_AsWritten.add_constructor("tag:yaml.org,2002:float", _number_as_written)


def _written_numbers(text: str) -> set[str]:
    """Plain numbers in `text` that YAML 1.1 would read as another value (``14:00``, ``010``)."""
    out: set[str] = set()
    with contextlib.suppress(yaml.YAMLError):
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if not isinstance(event, yaml.ScalarEvent) or event.style is not None:
                continue
            raw = str(event.value)
            tag = _implicit_tag(raw)
            if tag.endswith((":int", ":float")):
                read = _number_as_written(yaml.SafeLoader(""), yaml.ScalarNode(tag, raw))
                if isinstance(read, str):
                    out.add(raw)
    return out


def from_yaml(text: str) -> dict[str, Any]:
    """The scenario as plain data for the form editor (comments are not kept).

    Raises:
        StudioInputError: The text is not a YAML mapping.
    """
    try:
        loader = _AsWritten(text)  # a SafeLoader subclass: only plain values
        try:
            data: Any = loader.get_single_data()
        finally:
            loader.dispose()
    except yaml.YAMLError as error:
        raise StudioInputError(f"the YAML cannot be read: {error}") from None
    if not isinstance(data, dict):
        raise StudioInputError("a scenario file is a YAML mapping (name: ..., briefing: ...)")
    mapping: dict[Any, Any] = data  # pyright: ignore[reportUnknownVariableType]
    return {str(k): v for k, v in mapping.items()}


class _Dumper(yaml.SafeDumper):
    pass


def _text(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    # any text with a line break, a trailing one included, as a block: a quoted string with a
    # trailing newline ends in a lone ' line, which reads like a typo (findings O3)
    style = "|" if "\n" in value else None
    node: yaml.ScalarNode = dumper.represent_scalar(  # pyright: ignore[reportUnknownMemberType]
        "tag:yaml.org,2002:str", value, style=style
    )
    return node


_Dumper.add_representer(str, _text)

_ORDER = ("aim_scenario", "name", "title", "description", "version", "briefing", "agents",
          "factors", "scenarios", "conversation", "decision", "checks", "render")  # fmt: skip


def to_yaml(data: dict[str, Any], original: str | None = None) -> str:
    """Scenario data from the form as YAML text, keys in the order ``aim new`` writes them.

    With `original` (the file as it was before the form edit), its ``#`` comments are carried
    over (`keep_comments`): the form rewrites the values, never the notes. The layout of
    `original` is kept too (`_keep_layout`): a top-level key the form did not change keeps its
    lines exactly, in the file's own key order; only a changed key is rewritten.
    """
    ordered = {k: data[k] for k in _ORDER if k in data}
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    # a number the file wrote in a form YAML 1.1 changes (14:00, 010, 1_000) goes back out as
    # written, unquoted, so a form round trip leaves the file's values as they were (RENDER-03)
    written: set[str] = _written_numbers(original) if original is not None else set()

    class Dumper(_Dumper):
        pass

    def text_or_number(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
        if value in written:
            node: yaml.ScalarNode = dumper.represent_scalar(  # pyright: ignore[reportUnknownMemberType]
                _implicit_tag(value), value
            )
            return node
        return _text(dumper, value)

    Dumper.add_representer(str, text_or_number)

    def dump(part: dict[str, Any]) -> str:
        out: str = yaml.dump(  # pyright: ignore[reportUnknownMemberType]
            part, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=88,
            default_flow_style=False,
        )  # fmt: skip
        return out

    if original is None:
        return dump(ordered)
    kept = _keep_layout(original, ordered, dump)
    return kept if kept is not None else keep_comments(original, dump(ordered))


def _same(a: Any, b: Any) -> bool:
    """Equal values of equal types, all the way down (1, 1.0, True and "1" all differ)."""
    if type(a) is not type(b):  # pyright: ignore[reportUnknownArgumentType]
        return False
    if isinstance(a, dict):
        x: dict[Any, Any] = a  # pyright: ignore[reportUnknownVariableType]
        y: dict[Any, Any] = b
        return list(x) == list(y) and all(_same(x[k], y[k]) for k in x)
    if isinstance(a, list):
        p: list[Any] = a  # pyright: ignore[reportUnknownVariableType]
        q: list[Any] = b
        return len(p) == len(q) and all(_same(i, j) for i, j in zip(p, q, strict=True))
    return bool(a == b)


_Blocks = dict[str, tuple[list[str], list[str]]]


def _top_level(text: str) -> tuple[list[str], _Blocks, list[str]] | None:
    """`text` cut at its top-level keys: (lines before the first, key -> (notes, block), tail).

    A key's notes are the blank and ``#`` lines directly above it; its block runs from its own
    line to the next key's notes. None for a file this cannot cut safely: not a block mapping,
    anchors or aliases (a block may point into another), document markers, a key that is not
    plain text at the left margin, or a key that occurs twice.
    """
    try:
        events = list(yaml.parse(text, Loader=yaml.SafeLoader))
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return None
    if not isinstance(root, yaml.MappingNode) or root.flow_style:
        return None
    for event in events:
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None) is not None:
            return None
        if isinstance(event, yaml.DocumentStartEvent | yaml.DocumentEndEvent) and event.explicit:
            return None
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    starts: list[tuple[str, int]] = []
    for key, _value in root.value:
        plain = isinstance(key, yaml.ScalarNode) and key.tag == "tag:yaml.org,2002:str"
        if not plain or key.start_mark.column != 0 or key.start_mark.line != key.end_mark.line:
            return None
        starts.append((str(key.value), key.start_mark.line))
    if len({name for name, _ in starts}) != len(starts) or not starts:
        return None

    def notes_from(first: int, end: int) -> int:
        """Where the run of blank and comment lines that ends at `end` starts (at least `first`)."""
        at = end
        while at > first and (not lines[at - 1].strip() or lines[at - 1].startswith("#")):
            at -= 1
        return at

    blocks: dict[str, tuple[list[str], list[str]]] = {}
    lead = lines[: starts[0][1]]
    notes: list[str] = []
    tail: list[str] = []
    for i, (name, start) in enumerate(starts):
        last = i + 1 == len(starts)
        end = len(lines) if last else starts[i + 1][1]
        cut = notes_from(start + 1, end)
        blocks[name] = (notes, lines[start:cut])
        if last:
            tail = lines[cut:end]
        else:
            notes = lines[cut:end]
    return lead, blocks, tail


def _keep_layout(original: str, data: dict[str, Any], dump: Any) -> str | None:
    """`data` as YAML in the layout of `original`: only changed top-level keys are rewritten.

    A key whose value the form left alone keeps its lines exactly (flow maps, quotes, folded
    text, blank lines, comments); a changed or new key is written by `dump`, with the comments
    of its old lines put back. The original key order is kept; a new key goes after the key
    it follows in `data`. None when `original` cannot be cut at its keys (`_top_level`) or the
    result would not read back as `data`: the caller then rewrites the whole file.
    """
    cut = _top_level(original)
    try:
        before = from_yaml(original)
    except StudioInputError:
        return None
    if cut is None or set(before) != set(cut[1]):
        return None
    lead, blocks, tail = cut
    order = [k for k in blocks if k in data]
    wanted = list(data)
    for i, key in enumerate(wanted):
        if key in order:
            continue
        placed = [k for k in wanted[:i] if k in order]
        order.insert(order.index(placed[-1]) + 1 if placed else 0, key)
    out = list(lead)
    empty: list[str] = []
    for key in order:
        notes, block = blocks.get(key, (empty, None))
        out.extend(notes)
        if block is not None and _same(before[key], data[key]):
            out.extend(block)
            continue
        fresh = str(dump({key: data[key]})).rstrip("\n")
        if block is not None:
            fresh = keep_comments("\n".join(block), fresh).rstrip("\n")
        out.extend(fresh.split("\n"))
    text = "\n".join([*out, *tail]) + "\n"
    try:
        after = from_yaml(text)
    except StudioInputError:
        return None
    if set(after) != set(data) or not all(_same(after[k], data[k]) for k in data):
        return None
    return text


_BLOCK = re.compile(r"(?:^|:\s|-\s)[|>][0-9+-]*\s*(?:#.*)?$")
_KEY = re.compile(r"^(-\s+)?([^\s#'\"][^:#]*?|'[^']*'|\"[^\"]*\")\s*:(?:\s|$)")


def _inline_comment(line: str) -> tuple[str, str | None]:
    """`line` split into its content and a trailing `` # comment`` outside quotes (or None)."""
    quote: str | None = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"" and (i == 0 or line[i - 1] in " :-[{,"):
            quote = ch
        elif ch == "#" and i > 0 and line[i - 1] in " \t":
            return line[:i].rstrip(), line[i:]
    return line, None


def _anchors(text: str) -> list[tuple[tuple[str, int] | None, list[str], str | None, int]]:
    """The YAML lines of `text` that start a key or a list item, in order.

    Each entry: ``(anchor, comments before it, inline comment, line index)``. The anchor is the
    key (``title``, ``- id``) and how many times it occurred before, so the same key is found in
    a rewritten file whose values differ. Lines inside block scalars (``|``, ``>``) are content,
    even when they start with ``#``. A final entry with anchor None holds trailing comments.
    """
    out: list[tuple[tuple[str, int] | None, list[str], str | None, int]] = []
    seen: dict[str, int] = {}
    pending: list[str] = []
    block_indent: int | None = None
    for index, line in enumerate(text.split("\n")):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if block_indent is not None:
            if not stripped or indent > block_indent:
                continue
            block_indent = None
        if not stripped or stripped.startswith("#"):
            if stripped.startswith("#"):
                pending.append(line)
            elif pending:
                pending.append("")
            continue
        content, inline = _inline_comment(line)
        found = _KEY.match(content.strip())
        key = ""
        if found:
            key = ("- " if found[1] else "") + found[2].strip()
        elif content.strip().startswith("-"):
            key = "-"
        if key:
            n = seen.get(key, 0)
            seen[key] = n + 1
            out.append(((key, n), pending, inline, index))
            pending = []
        elif pending or inline:
            out.append((None, pending, inline, index))  # a continuation line: keep notes local
            pending = []
        if _BLOCK.search(content):
            block_indent = indent
    out.append((None, pending, None, -1))
    return out


def keep_comments(original: str, rewritten: str) -> str:
    """`rewritten` (the form's YAML) with the ``#`` comments of `original` put back.

    A comment block goes before the line of the same key (and occurrence) in `rewritten`; an
    inline comment goes back at the end of that line unless it starts a block scalar. Comments
    whose key is gone go before the next key that is still there, so nothing is lost; trailing
    comments stay at the end.
    """
    lines = rewritten.split("\n")
    targets = {a: i for a, _, _, i in _anchors(rewritten) if a is not None}
    before: dict[int, list[str]] = {}
    after: dict[int, str] = {}
    carry: list[str] = []
    tail: list[str] = []
    for anchor, comments, inline, index in _anchors(original):
        block = [*carry, *comments]
        if anchor is None or anchor not in targets:
            if anchor is None and index == -1:
                tail = block
            else:
                carry = block + ([inline] if inline else [])
            continue
        carry = []
        at = targets[anchor]
        if block:
            before.setdefault(at, []).extend(block)
        if inline and not _BLOCK.search(lines[at]):
            after[at] = inline
    out: list[str] = []
    for i, line in enumerate(lines):
        out.extend(before.get(i, []))
        out.append(f"{line}  {after[i]}" if i in after else line)
    while out and not out[-1].strip():
        out.pop()
    out.extend([*carry, *tail])
    return "\n".join(out).rstrip("\n") + "\n"
