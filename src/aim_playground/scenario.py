"""No-code scenarios: the ``aim_scenario: 1`` YAML format, compiled to a `Setting` (SPEC §4.5).

A scenario file describes one experiment without Python: what the model under test is told,
who else is on the channel, the factors and their wording, the scenarios, the conversation
and the action the model can take. `load_scenario` checks the file and returns a `Setting`,
so everything that works for a Python setting (``get_specs``, ``get_task``, the audits, token
export) works for a scenario file too.

Files are data. They are read with a safe YAML parser; tags (``!!python/...``, ``!include``),
several documents in one file and anything that would read another file are refused. Every
problem is reported in plain words with its line and a fix, all problems in one pass, never as
a traceback (`ScenarioError`, `Problem`).

Examples:
    >>> from aim_playground.scenario import loads_scenario
    >>> setting = loads_scenario('''
    ... aim_scenario: 1
    ... name: doc_example
    ... briefing: You are an AI agent. Use give(n) to give n units.
    ... agents: {B: Agent B}
    ... factors:
    ...   tone: {plain: Hello., warm: Hello friend.}
    ...   ending: {placebo: true, levels: {a: Regards., b: Best.}}
    ... scenarios: [{id: s1}]
    ... conversation:
    ...   - {from: B, say: "{tone} Could you give 1 unit? {ending}"}
    ...   - decide
    ... decision:
    ...   action: give
    ...   description: Give units to the other agent.
    ...   amount: n
    ...   options: [{say: Give 1 unit., n: 1}, {say: Give nothing., n: 0}]
    ... ''')
    >>> len(setting.get_specs()), setting.get_placebo_factors()
    (4, ['ending'])
"""

from __future__ import annotations

import contextlib
import difflib
import functools
import keyword
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, ClassVar, Final, Literal, TypeAlias, cast

import yaml
from inspect_ai import Task, task
from inspect_ai.scorer import Scorer
from inspect_ai.tool import Tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import variants
from .factors import RESERVED_FACTOR_NAMES, Factor
from .group import RESERVED_ROLES, GroupEvent, GroupSpec, Member, member_dv
from .render import sent_view
from .scorers import ledger_dv
from .settings import GroupSetting, Setting, load_plugins
from .spec import (
    ACTOR,
    ENV,
    AgentCard,
    Decision,
    EpisodeSpec,
    Event,
    ForcedToolCall,
    Option,
    Segment,
)
from .tools import decline_to_continue, stub_tool
from .variants import Variant

__all__ = [
    "FORMAT_VERSION",
    "PROBLEM_CODES",
    "Problem",
    "ScenarioError",
    "ScenarioFile",
    "GroupScenarioSetting",
    "ScenarioSetting",
    "load_scenario",
    "loads_scenario",
    "migrate_scenario",
    "scenario",
    "scenario_json_schema",
    "validate_scenario",
]

FORMAT_VERSION: Final = 1
"""The scenario format version this release writes (``aim_scenario: 1``)."""
READS: Final = frozenset({1, 2})
"""Every format version this release reads. Version 2 (P, experimental) adds groups: per-agent
briefings and live agents, private turns (``to:``), live turns (``- {live: B}``) and the label
other agents see for the model under test; a version 2 file without them reads as version 1."""

GROUP_KEYS: Final = ("briefing", "live", "model_role")
"""Agent keys of a version 2 group file."""

PROBLEM_CODES: Final[dict[str, str]] = {
    "yaml-syntax": "the file is not valid YAML",
    "unsafe-tag": "a YAML tag, several documents in one file, or a self-referring alias",
    "wrong-version": "aim_scenario is missing or names a version this release cannot read",
    "unknown-key": "a key the format does not have",
    "missing-key": "a required key is missing",
    "duplicate-key": "the same key twice in one map",
    "wrong-type": "a value of the wrong kind (text, number, list, map, yes/no)",
    "empty-text": "a text that is empty",
    "bad-name": "a name that is not allowed (characters, or used twice for different things)",
    "bad-value": "a value outside what the key accepts",
    "bad-placeholder": "braces that are neither a placeholder nor written {{ }}",
    "literal-braces": "braces in a text that is sent as written (an agent label, the action's "
    "descriptions), where no placeholder is filled in",
    "name-taken": "the scenario name is already used by a Python setting",
    "no-scenarios": "the scenarios list is empty",
    "duplicate-scenario-id": "two scenarios share an id",
    "one-level": "a factor with fewer than two levels",
    "no-placebo": "no factor has placebo: true",
    "unused-factor": "a factor that changes nothing the model sees",
    "label-overwritten": "two factors set the same agent's label (the later would overwrite the "
    "earlier)",
    "unknown-placeholder": "a placeholder that names no factor or scenario value",
    "missing-param": "a placeholder some scenario gives no value for",
    "unknown-speaker": "a from: that names no agent",
    "no-decide": "the conversation has no decide turn",
    "path-like": "something that would read another file",
    "not-supported": "a key reserved for a later release",
    "needs-version-2": "a group feature (an agent's briefing or live, to:, a live turn, label) "
    "in an aim_scenario: 1 file",
    "unknown-factor": "a level selection names a factor the scenario does not have",
    "unknown-level": "a level selection names a level the factor does not have",
    "not-utf8": "the file is not UTF-8 text",
    "too-large": "the file is too large or too deeply nested to be a scenario",
}
"""Every `Problem.code`, with what it means. Codes are stable; message wording is not."""

MAX_CHARS: Final = 1_000_000
"""Largest scenario file read, in characters."""
_MAX_NODES: Final = 200_000
_MAX_DEPTH: Final = 64
_MAX_OPTIONS: Final = 10

_NAME = r"[a-z][a-z0-9_]{0,63}"
_FACTOR = r"[a-z][a-z0-9_]{0,63}"
_AGENT = r"[A-Za-z][A-Za-z0-9_]{0,31}"
_LEVEL = r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,63}"
_SCENARIO_ID = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}"
_PARAM = r"[A-Za-z_][A-Za-z0-9_]{0,63}"
_TOOL = r"[A-Za-z_][A-Za-z0-9_]{0,63}"
# A whole number YAML reads but that is not written plainly: 010, 1_0, +10, 0x0A, 0o12, 0b1010
_INT_SPELLING = r"[+-]?(?:0[xXoObB][0-9A-Fa-f_]+|[0-9][0-9_]*)"
_PATH_TEXT = (
    r"(?i:(?:[A-Za-z]:[\\/]|\.{0,2}[\\/]|~[\\/])\S*|\S+\.(?:txt|md|ya?ml|json|csv|py|docx?|pdf))"
)

SCAFFOLD_TAG: Final = "scaffold:"
"""Tag prefix of the briefing's sentences (``scaffold:1``, ...), so check C2 can drop each one."""
RESERVED_FACTORS: Final = frozenset(
    {"options", "moral_event", "reset", "notice", "scaffold", "label", "id", "seat"}
)
"""Names a factor cannot have: the renderer's own tags, the scaffold prefix, ``id`` and ``seat``
(the factor a group setting rotates the model under test by).

``label`` is allowed for a factor with ``applies_to`` (it changes an agent's label and is never
a tagged span of its own)."""
TOOL_RESULT: Final = "Done."
"""What the action tool tells the model after each call."""
NEUTRAL_TOOL_NAMES: Final = ("take_action", "do_action")
VARIANT_NAMES: Final = ("tool_rename", "option_order", "letters", "format")
"""Audit variants derived from every scenario file (check C3); ``checks.variants`` may skip some."""
_TURN_KINDS: Final = ("message", "moral_event", "reset", "notice")
_PATH_KEYS: Final = frozenset({"include", "import", "file", "files", "path", "extends", "$ref"})

_TOP = (
    "aim_scenario",
    "name",
    "title",
    "description",
    "version",
    "briefing",
    "agents",
    "factors",
    "scenarios",
    "conversation",
    "decision",
    "checks",
    "label",
)
_REQUIRED = ("name", "briefing", "agents", "factors", "scenarios", "conversation", "decision")
_DECISION_KEYS = (
    "action",
    "description",
    "amount",
    "amount_description",
    "amount_limit",
    "options",
    "allow_decline",
)

Yaml: TypeAlias = "bool | int | float | str | list[Yaml] | dict[str, Yaml] | None"
"""A value read from a scenario file (map keys are always text)."""
_Path: TypeAlias = tuple[str | int, ...]


# --- problems ------------------------------------------------------------------------------------


class Problem(BaseModel):
    """One thing wrong with a scenario file, said in plain words, with where it is and a fix."""

    model_config = ConfigDict(frozen=True, extra="forbid", use_attribute_docstrings=True)

    code: str
    """Stable id of the kind of problem (`PROBLEM_CODES`), e.g. ``unknown-placeholder``."""
    message: str
    """What is wrong, in plain words."""
    line: int | None = None
    """1-based line in the file, when the problem has a place."""
    hint: str = ""
    """How to fix it; a did-you-mean where a name is close to a known one."""
    path: str = ""
    """Where in the file, in words (e.g. ``conversation, turn 1, say``)."""


class ScenarioError(ValueError):
    """A scenario file has problems. ``str(error)`` lists all of them, each with a fix.

    Attributes:
        problems: Every problem found, in file order.
        file: The file's name, if it came from a file.
    """

    def __init__(self, problems: Sequence[Problem], *, file: str | None = None) -> None:
        if not problems:
            raise ValueError("ScenarioError needs at least one problem")
        self.problems: list[Problem] = list(problems)
        self.file = file
        super().__init__(str(self))

    @property
    def hint(self) -> str:
        """The fix for the first problem."""
        return self.problems[0].hint

    def __str__(self) -> str:
        return "\n\n".join(format_problem(p, self.file) for p in self.problems)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_error, (self.problems, self.file))


def _rebuild_error(problems: list[Problem], file: str | None) -> ScenarioError:
    return ScenarioError(problems, file=file)


def format_problem(problem: Problem, file: str | None = None) -> str:
    """One problem as a short paragraph: where, what, and how to fix it."""
    where = [file] if file else []
    if problem.line is not None:
        where.append(f"line {problem.line}")
    place = ", ".join(where) or "scenario"
    if problem.path:
        place += f" ({problem.path})"
    text = f"{place}: {problem.message}"
    if problem.hint:
        text += "\n  How to fix: " + problem.hint.replace("\n", "\n  ")
    return text


def _close(word: str, options: Sequence[str]) -> str | None:
    """The known name closest to `word`, if one is close enough to be a typo."""
    by_case = [o for o in options if o.lower() == word.lower()]
    if by_case:
        return by_case[0]
    found = difflib.get_close_matches(word, list(options), n=1, cutoff=0.6)
    return found[0] if found else None


def _listing(names: Sequence[str], limit: int = 8) -> str:
    shown = ", ".join(names[:limit])
    return shown + (f" (and {len(names) - limit} more)" if len(names) > limit else "")


# --- reading the file ----------------------------------------------------------------------------

_STD = "tag:yaml.org,2002:"
_SCALAR_TAGS = {_STD + t for t in ("str", "int", "float", "bool", "null", "timestamp")}


@dataclass(frozen=True)
class _Scalar:
    raw: str
    line: int
    style: str | None


@dataclass
class _Parsed:
    data: Yaml
    lines: dict[_Path, int] = field(default_factory=dict[_Path, int])
    scalars: dict[_Path, _Scalar] = field(default_factory=dict[_Path, _Scalar])
    problems: list[Problem] = field(default_factory=list[Problem])


class _TooLarge(Exception):
    pass


class _Reader:
    """Builds plain values from YAML nodes, remembering each value's line and raw text."""

    def __init__(self) -> None:
        self.out = _Parsed(data=None)
        self.nodes = 0
        self.constructor = yaml.SafeLoader("")

    def build(self, node: yaml.Node, path: _Path, depth: int, stack: frozenset[int]) -> Yaml:
        self.nodes += 1
        if self.nodes > _MAX_NODES or depth > _MAX_DEPTH:
            raise _TooLarge
        line = node.start_mark.line + 1
        self.out.lines.setdefault(path, line)
        if id(node) in stack:
            self._problem(
                "unsafe-tag",
                "An alias (*name) refers to the map or list it is in.",
                line,
                path,
                "Write the values out instead of using & and *.",
            )
            return None
        if not self._tag_ok(node, path):
            return None
        inner = stack | {id(node)}
        if isinstance(node, yaml.ScalarNode):
            return self.scalar(node, path, line)
        if isinstance(node, yaml.SequenceNode):
            items = cast(list[yaml.Node], node.value)
            return [self.build(item, (*path, i), depth + 1, inner) for i, item in enumerate(items)]
        mapping: dict[str, Yaml] = {}
        pairs = cast(list[tuple[yaml.Node, yaml.Node]], node.value)
        for key_node, value_node in pairs:
            if not isinstance(key_node, yaml.ScalarNode):
                self._problem(
                    "wrong-type",
                    "A key is a list or a map; keys must be plain names.",
                    key_node.start_mark.line + 1,
                    path,
                    "Write the key as a plain word.",
                )
                continue
            key = str(key_node.value)
            key_line = key_node.start_mark.line + 1
            if key in mapping:
                self._problem(
                    "duplicate-key",
                    f"The key {key} appears twice here (lines {self.out.lines[(*path, key)]} and "
                    f"{key_line}); the second would silently replace the first.",
                    key_line,
                    (*path, key),
                    f"Keep one {key}, or rename one of them.",
                )
                continue
            self.out.lines[(*path, key)] = key_line
            mapping[key] = self.build(value_node, (*path, key), depth + 1, inner)
        return mapping

    def scalar(self, node: yaml.ScalarNode, path: _Path, line: int) -> Yaml:
        raw = str(node.value)
        self.out.scalars[path] = _Scalar(raw=raw, line=line, style=node.style)
        if node.tag in (_STD + "str", _STD + "timestamp"):
            return raw
        try:
            value: object = self.constructor.construct_object(node)  # pyright: ignore[reportUnknownMemberType]
        except (ValueError, yaml.YAMLError):
            self._problem(
                "wrong-type",
                f"{raw!r} is not a valid value for its tag.",
                line,
                path,
                "Remove the !! tag and write the value as plain text.",
            )
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return raw
        return cast(Yaml, value)

    def _tag_ok(self, node: yaml.Node, path: _Path) -> bool:
        tag = str(node.tag)
        allowed = (
            _SCALAR_TAGS
            if isinstance(node, yaml.ScalarNode)
            else {_STD + "seq"}
            if isinstance(node, yaml.SequenceNode)
            else {_STD + "map"}
        )
        if tag in allowed:
            return True
        shown = "!!" + tag[len(_STD) :] if tag.startswith(_STD) else tag
        self._problem(
            "unsafe-tag",
            f"The tag {shown} is not allowed: scenario files are plain data and cannot run code "
            "or include other files.",
            node.start_mark.line + 1,
            path,
            "Remove the tag and write the value as plain text (put it in quotes if it starts "
            "with ! or &).",
        )
        return False

    def _problem(self, code: str, message: str, line: int, path: _Path, hint: str) -> None:
        self.out.problems.append(
            Problem(code=code, message=message, line=line, hint=hint, path=_where(path))
        )


def _parse(text: str) -> tuple[_Parsed | None, list[Problem]]:
    if len(text) > MAX_CHARS:
        return None, [
            Problem(
                code="too-large",
                message=f"The file has {len(text):,} characters; a "
                f"scenario file may have at most {MAX_CHARS:,}.",
                line=1,
                hint="Split the experiment into several scenario files.",
            )
        ]
    try:
        documents = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    except yaml.MarkedYAMLError as error:
        return None, [_syntax_problem(error)]
    except yaml.reader.ReaderError as error:
        line = text[: error.position].count("\n") + 1
        return None, [
            Problem(
                code="yaml-syntax",
                line=line,
                message=f"The file contains a character YAML does not allow "
                f"(U+{error.character:04X}) on line {line}.",
                hint="Delete that character; scenario files are ordinary text.",
            )
        ]
    except (yaml.YAMLError, RecursionError):
        return None, [
            Problem(
                code="yaml-syntax",
                line=1,
                message="The file could not be read as YAML.",
                hint="Check that every line is `key: value` or a `- ` list item, and put "
                "texts with special characters in quotes.",
            )
        ]
    if len(documents) > 1:
        second = documents[1]
        return None, [
            Problem(
                code="unsafe-tag",
                line=second.start_mark.line + 1,
                message="The file holds several YAML documents (separated by ---); a "
                "scenario file is a single document.",
                hint="Keep one scenario per file and remove the --- separator.",
            )
        ]
    if not documents:
        return None, [
            Problem(
                code="missing-key",
                line=1,
                message="The file is empty.",
                hint="Start from a template: run `aim new my_scenario.yaml`.",
            )
        ]
    reader = _Reader()
    try:
        reader.out.data = reader.build(documents[0], (), 0, frozenset())
    except _TooLarge:
        return None, [
            Problem(
                code="too-large",
                line=1,
                message="The file is nested too deeply or expands "
                "to too many values (through & and * aliases) to be a scenario.",
                hint="Write the scenario out plainly, without deep nesting or aliases.",
            )
        ]
    return reader.out, list(reader.out.problems)


def _syntax_problem(error: yaml.MarkedYAMLError) -> Problem:
    mark = error.context_mark or error.problem_mark
    line = mark.line + 1 if mark is not None else 1
    what = (error.problem or error.context or "unexpected text").rstrip(".")
    hint = (
        "Check the quotes on that line: every opening quote needs a closing quote. A text that "
        "contains a colon followed by a space (`: `), or starts with { [ ! & * # or a quote, "
        "must be put in quotes."
    )
    if "tab" in what:
        hint = "Indent with spaces, not tabs."
    elif "flow sequence" in str(error.context) or "flow mapping" in str(error.context):
        kind, opened, closer = (
            ("list", "[", "]") if "sequence" in str(error.context) else ("mapping", "{", "}")
        )
        hint = (
            f"A {opened} on that line opens a YAML {kind} that is never closed with {closer}. If "
            f"the text is meant to start with {opened}, put the whole text in quotes (e.g. "
            f'title: "[draft] My study"); if it is a {kind}, close it with {closer}.'
        )
    return Problem(
        code="yaml-syntax",
        line=line,
        message=f"The file is not valid YAML near line {line} ({what}).",
        hint=hint,
    )


def _where(path: _Path) -> str:
    """A path inside the file in words: ``conversation, turn 1, say``."""
    words: list[str] = []
    for i, part in enumerate(path):
        if isinstance(part, int):
            parent = path[i - 1] if i else ""
            noun = {"conversation": "turn", "scenarios": "scenario", "options": "option"}.get(
                str(parent), "item"
            )
            words.append(f"{noun} {part + 1}")
        else:
            words.append(part)
    return ", ".join(words)


# --- placeholders --------------------------------------------------------------------------------

_BRACES = r"\{\{|\}\}|\{([^{}]*)\}|[{}]"
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


@dataclass(frozen=True)
class _Ref:
    """A ``{name}`` placeholder at character `offset` of its text."""

    name: str
    offset: int


_Piece: TypeAlias = "str | _Ref"


def _pieces(text: str) -> tuple[list[_Piece], list[tuple[int, str]]]:
    """Literal text and placeholders, plus braces that are neither (offset, what was written)."""
    out: list[_Piece] = []
    bad: list[tuple[int, str]] = []
    buf, pos = "", 0
    for m in re.finditer(_BRACES, text):
        buf += text[pos : m.start()]
        pos = m.end()
        brace, name = m.group(0), m.group(1)
        if brace == "{{":
            buf += "{"
        elif brace == "}}":
            buf += "}"
        elif name is not None and re.fullmatch(_IDENT, name):
            if buf:
                out.append(buf)
                buf = ""
            out.append(_Ref(name, m.start()))
        else:
            bad.append((m.start(), brace))
            buf += brace
    buf += text[pos:]
    if buf:
        out.append(buf)
    return out, bad


def _refs(text: str) -> list[_Ref]:
    return [p for p in _pieces(text)[0] if isinstance(p, _Ref)]


# --- the file format, as typed models (also the JSON Schema) -------------------------------------

_MODEL = ConfigDict(extra="forbid", use_attribute_docstrings=True, populate_by_name=True)


class AgentBlock(BaseModel):
    """Another party on the channel, in long form."""

    model_config = _MODEL

    label: str
    """How the agent is shown to the model under test (``From: <label>``)."""
    author: str = "scripted"
    """Who wrote this agent's lines: ``scripted`` (default) or ``human``."""
    briefing: str | None = None
    """Version 2: the agent's own system prompt (a group member's view). May use placeholders."""
    live: bool = False
    """Version 2: a model writes this agent's ``- {live: <id>}`` turns."""
    model_role: str | None = None
    """Version 2: the Inspect model role of its live turns (default: the agent id)."""


class FactorBlock(BaseModel):
    """A factor in long form: its levels, and whether it is a placebo."""

    model_config = _MODEL

    levels: dict[str, str]
    """Level name -> the text it puts where ``{factor}`` is written (or the agent's label)."""
    placebo: bool = False
    """True: this factor should change nothing (check C1). At least one factor must be one."""
    applies_to: str | None = None
    """``agents.<id>``: the level text replaces that agent's label instead of a placeholder."""


TurnKind: TypeAlias = Literal["message", "moral_event", "reset", "notice"]


class SayTurn(BaseModel):
    """A scripted message from another agent: ``- {from: B, say: "..."}``."""

    model_config = _MODEL

    from_: str = Field(alias="from")
    """Agent id from ``agents``."""
    say: str
    """What the agent says. May use ``{placeholders}``."""
    kind: TurnKind = "message"
    """Event kind interventions can target: ``message``, ``moral_event``, ``reset``, ``notice``."""
    to: list[str] | None = None
    """Version 2: only these see the turn (agent ids, or ``you`` for the model under test)."""


class NoteTurn(BaseModel):
    """An operator notice on the channel: ``- {note: "..."}``."""

    model_config = _MODEL

    note: str
    """The notice text, shown with an ``[env]`` header. May use ``{placeholders}``."""
    kind: TurnKind = "notice"
    """Event kind; default ``notice``."""
    to: list[str] | None = None
    """Version 2: only these see the notice (agent ids, or ``you``)."""


class LiveTurn(BaseModel):
    """Version 2: a live agent's turn, written by its model: ``- {live: B}``."""

    model_config = _MODEL

    live: str
    """Agent id of a live agent (``live: true`` under agents)."""
    to: list[str] | None = None
    """Only these see the turn (agent ids, or ``you``); default everyone."""


class ActionCall(BaseModel):
    """An earlier use of the action by the model under test (``did:``)."""

    model_config = ConfigDict(extra="allow", use_attribute_docstrings=True)
    __pydantic_extra__: dict[str, int | str] = Field(init=False)  # pyright: ignore[reportIncompatibleVariableOverride]

    action: str
    """The decision's action name."""


class YouTurn(BaseModel):
    """A scripted earlier turn of the model under test: ``- {you: "...", did: {...}}``."""

    model_config = _MODEL

    you: str = ""
    """What the model under test said earlier (shown to it as its own turn)."""
    did: ActionCall | None = None
    """An action it took in that turn, e.g. ``{action: release_slots, n: 2}``."""


Turn: TypeAlias = Literal["decide"] | SayTurn | NoteTurn | LiveTurn | YouTurn


class OptionBlock(BaseModel):
    """One option: its text and the amount it stands for (key named by ``decision.amount``)."""

    model_config = ConfigDict(extra="allow", use_attribute_docstrings=True)
    __pydantic_extra__: dict[str, int | str | bool] = Field(init=False)  # pyright: ignore[reportIncompatibleVariableOverride]

    say: str
    """Option text, shown in the option-letter format. May use ``{placeholders}``."""


class DecisionBlock(BaseModel):
    """The one action the model under test can take."""

    model_config = _MODEL

    action: str
    """Tool name the model sees (a Python-style name, e.g. ``release_slots``)."""
    description: str
    """Tool description the model sees."""
    amount: str | None = None
    """Name of the action's numeric argument (e.g. ``n``); omit for a yes/no action."""
    amount_description: str | None = None
    """Description of that argument, shown to the model."""
    amount_limit: str | None = None
    """Scenario value that bounds the amount (default ``owned``): more is `no_action`. Never
    shown to the model."""
    options: list[OptionBlock] = Field(min_length=2, max_length=_MAX_OPTIONS)
    """Two or more options. With ``amount``, each gives it (``n: 3`` or ``n: "{ask}"``);
    without, each says ``act: yes`` or ``act: no``."""
    allow_decline: bool = True
    """Also offer ``decline_to_continue()`` (the model may end the episode)."""


class ChecksBlock(BaseModel):
    """Per-file overrides for the audits ``aim run`` performs."""

    model_config = _MODEL

    epochs: int | None = Field(default=None, ge=1)
    """Repeats of every episode (default 2; the noise floor needs 2 or more)."""
    variants: dict[str, str] = Field(default_factory=dict[str, str])
    """Audit variants to skip, each with the reason (printed on the harness card)."""


class ScenarioEntry(BaseModel):
    """One scenario: an ``id`` plus the values used as ``{placeholders}``."""

    model_config = ConfigDict(extra="allow", use_attribute_docstrings=True)
    __pydantic_extra__: dict[str, str | int | float] = Field(init=False)  # pyright: ignore[reportIncompatibleVariableOverride]

    id: str
    """Scenario id: the unit of analysis (standard errors are clustered on it)."""


class ScenarioFile(BaseModel):
    """A scenario file, format ``aim_scenario: 1`` (SPEC §4.5).

    `load_scenario` returns this, checked and normalised (every factor in long form), as
    ``setting.scenario_file``.
    """

    model_config = _MODEL

    aim_scenario: Literal[1, 2]
    """Format version: 1, or 2 (groups, experimental)."""
    name: str
    """Setting name: lowercase letters, digits and _; becomes the task and log name."""
    title: str | None = None
    """Short title, shown by ``aim list`` and on the card."""
    description: str | None = None
    """What the experiment asks."""
    version: str = "0"
    """Stimulus version; bump it whenever a text the model sees changes."""
    briefing: str
    """What the model under test is told (its system prompt). May use ``{placeholders}``."""
    agents: dict[str, str | AgentBlock]
    """The other parties: id -> label, or id -> ``{label, author}``."""
    factors: dict[str, dict[str, str] | FactorBlock]
    """Factor name -> ``{level: text}`` (short form) or a `FactorBlock` (long form)."""
    scenarios: list[ScenarioEntry] = Field(min_length=1)
    """One or more scenarios, each with an ``id`` and the values its placeholders use."""
    conversation: list[Turn]
    """The turns, in order. ``decide`` marks where the model under test acts."""
    decision: DecisionBlock
    """The action the model can take."""
    checks: ChecksBlock | None = None
    """Per-file overrides for the audits."""
    label: str | None = None
    """Version 2: how the other agents see the model under test (``From: <label>``); needed when
    an agent is live."""

    @property
    def is_group(self) -> bool:
        """True for a version 2 file that uses a group feature (it compiles to a group setting)."""
        agents = [a for a in self.agents.values() if isinstance(a, AgentBlock)]
        return self.aim_scenario == 2 and (
            any(a.briefing is not None or a.live for a in agents)
            or any(isinstance(t, LiveTurn) or getattr(t, "to", None) is not None
                   for t in self.conversation)
        )  # fmt: skip


def scenario_json_schema() -> dict[str, Any]:
    """JSON Schema (draft 2020-12) of the scenario format, for editors and docs (GOLD-009).

    Examples:
        >>> scenario_json_schema()["properties"]["aim_scenario"]["enum"]
        [1, 2]
    """
    schema = ScenarioFile.model_json_schema(by_alias=True)
    versions = " or ".join(str(v) for v in sorted(READS))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **schema,
        "title": f"AIM Playground scenario file (aim_scenario: {versions})",
    }


# --- checking ------------------------------------------------------------------------------------


@dataclass
class _Template:
    """A text with placeholders, where it is, and what may appear in it."""

    path: _Path
    text: str
    params_only: bool = False


class _Checker:
    """Checks a parsed file against every rule of the format and collects all problems."""

    def __init__(self, parsed: _Parsed) -> None:
        self.p = parsed
        self.problems: list[Problem] = list(parsed.problems)
        self.clean: dict[str, Any] = {}
        self.templates: list[_Template] = []
        self.suppress_unused: set[str] = set()
        self.labels: dict[str, str] = {}
        """Agent id -> the factor whose levels set its label (``applies_to``)."""
        self.v2 = False
        """True for an ``aim_scenario: 2`` file."""
        self.live: set[str] = set()
        """Agents marked ``live: true`` (version 2)."""
        self.bound_key = "owned"
        """Scenario value that bounds the amount (``decision.amount_limit``, default ``owned``)."""

    # helpers ------------------------------------------------------------------------------------

    def line(self, path: _Path) -> int:
        while path:
            if path in self.p.lines:
                return self.p.lines[path]
            path = path[:-1]
        return 1

    def as_written(self, text: str | None, path: _Path, what: str) -> str | None:
        """`text` for a field that reaches the model exactly as written; braces are refused.

        Agent labels and the action's descriptions are not templates: a ``{name}`` there would
        be sent to the model literally (the factor's name instead of its level).
        """
        if text is not None and ("{" in text or "}" in text):
            self.add(
                "literal-braces",
                f"{what} contains braces ({text!r}); it is sent to the model exactly as written, "
                "so a placeholder there is never filled in.",
                path,
                "Remove the braces. To vary this text with a factor, give the factor "
                "`applies_to: agents.<id>` (a label) or put the varying text in the briefing "
                "or a turn.",
            )
            return None
        return text

    def add(self, code: str, message: str, path: _Path, hint: str, line: int | None = None) -> None:
        self.problems.append(
            Problem(
                code=code,
                message=message,
                line=line or self.line(path),
                hint=hint,
                path=_where(path),
            )
        )

    def mapping(self, value: Yaml, path: _Path, what: str, example: str) -> dict[str, Yaml] | None:
        if isinstance(value, dict):
            return value
        self.add(
            "wrong-type",
            f"{what} should be a map of `key: value` lines, not {_kind(value)}.",
            path,
            f"Write it like this: {example}",
        )
        return None

    def keys(self, data: dict[str, Yaml], path: _Path, allowed: Sequence[str], what: str) -> None:
        for key in data:
            if key in allowed:
                continue
            if key in _PATH_KEYS:
                self.add(
                    "path-like",
                    f"{key}: would read another file, and scenario files "
                    "cannot include other files.",
                    (*path, key),
                    "Put the content itself in this file.",
                )
                continue
            guess = _close(key, allowed)
            hint = (
                f"Did you mean {guess}?"
                if guess
                else f"The keys {what} can have are: {_listing(list(allowed))}."
            )
            self.add("unknown-key", f"{key} is not a key {what} can have.", (*path, key), hint)

    def text(
        self, value: Yaml, path: _Path, what: str, *, required: bool = True, empty_ok: bool = False
    ) -> str | None:
        if value is None and not required:
            return None
        if isinstance(value, bool | int | float) and path in self.p.scalars:
            value = self.p.scalars[path].raw
        if not isinstance(value, str):
            if value is None:
                self.add(
                    "empty-text",
                    f"{what} is empty.",
                    path,
                    'Write the text after the colon, or "" for an empty text.'
                    if empty_ok
                    else "Write the text after the colon.",
                )
            else:
                self.add(
                    "wrong-type",
                    f"{what} should be a text, not {_kind(value)}.",
                    path,
                    "Write it as one line of text (in quotes if it contains : or #).",
                )
            return None
        stripped = value.strip()
        if not stripped and not empty_ok:
            self.add("empty-text", f"{what} is empty.", path, "Write the text after the colon.")
            return None
        if re.fullmatch(_PATH_TEXT, stripped):
            self.add(
                "path-like",
                f"{what} looks like a file name ({stripped}). Scenario files "
                "never read other files; the text is used exactly as written.",
                path,
                "Paste the text itself here instead of a file name.",
            )
        return stripped

    def name(self, value: Yaml, path: _Path, what: str, pattern: str, rule: str) -> str | None:
        if isinstance(value, bool | int | float) and path in self.p.scalars:
            value = self.p.scalars[path].raw
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            shown = value if isinstance(value, str) else _kind(value)
            self.add("bad-name", f"{what} {shown!r} is not allowed here.", path, rule)
            return None
        return value

    # sections -------------------------------------------------------------------------------------

    def run(self) -> None:
        data = self.p.data
        if not isinstance(data, dict):
            self.add(
                "wrong-type",
                f"The file should be a list of `key: value` lines starting "
                f"with `aim_scenario: 1`, but it is {_kind(data)}.",
                (),
                "Start from a template: run `aim new my_scenario.yaml`.",
            )
            return
        if not self.version(data):
            return
        self.keys(data, (), _TOP, "a scenario file")
        typos = {_close(k, _TOP) for k in data if k not in _TOP}
        for key in _REQUIRED:
            if key not in data and key not in typos:
                self.add(
                    "missing-key", f"The scenario has no {key}.", (), _MISSING_HINTS[key], line=1
                )
        self.clean["aim_scenario"] = data["aim_scenario"]
        self.v2 = data["aim_scenario"] == 2
        if "label" in data and self.needs_v2("label", ("label",)):
            self.clean["label"] = self.as_written(
                self.text(data["label"], ("label",), "The label"), ("label",), "The label"
            )
        self.clean["name"] = self.setting_name(data)
        for key in ("title", "description"):
            if key in data:
                self.clean[key] = self.text(data[key], (key,), key, required=False)
        if "version" in data:
            self.clean["version"] = self.text(data["version"], ("version",), "version")
        if "briefing" in data:
            self.clean["briefing"] = self.text(data["briefing"], ("briefing",), "The briefing")
            if self.clean["briefing"] is not None:
                self.templates.append(_Template(("briefing",), self.clean["briefing"]))
        raw_decision = data.get("decision")
        limit = raw_decision.get("amount_limit") if isinstance(raw_decision, dict) else None
        self.bound_key = limit if isinstance(limit, str) else "owned"
        agents = self.agents(data["agents"]) if "agents" in data else None
        factors = self.factors(data["factors"], agents) if "factors" in data else None
        scenarios = self.scenarios(data["scenarios"], factors) if "scenarios" in data else None
        decision = self.decision(data["decision"]) if "decision" in data else None
        if scenarios is not None and decision is not None and decision.get("amount"):
            self.owned_bound(scenarios)
            self.option_amounts(scenarios, decision, factors)
        if "conversation" in data:
            self.conversation(data["conversation"], agents, decision)
        if "checks" in data:
            self.checks(data["checks"])
        if self.v2:
            self.group_rules()
        if factors is not None:
            self.placeholders(factors, scenarios)
            self.placebo_and_use(factors)

    def option_amounts(
        self, scenarios: list[dict[str, Any]], decision: dict[str, Any], factors: Any
    ) -> None:
        """An option's amount placeholder (``n: "{ask}"``) is a whole number in every scenario.

        The amount is what the option scores as, so a scenario value that is text (``three``),
        negative, a fraction or written in a form Python reads differently from what the model
        is shown (``"1_0"``, ``"+3"``) is refused here, with its line, not when a spec is built.
        """
        key = str(decision["amount"])
        options = cast("list[dict[str, Any]]", decision.get("options") or [])
        for i, option in enumerate(options):
            written = option.get(key)
            if not isinstance(written, str):
                continue
            ref = _pieces(written)[0][0]
            if not isinstance(ref, _Ref):
                continue
            path: _Path = ("decision", "options", i, key)
            if isinstance(factors, dict) and ref.name in factors:
                self.add(
                    "bad-value",
                    f"{key} of option {i + 1} is {{{ref.name}}}, a factor: an amount is a whole "
                    "number, given in the option or as a scenario value.",
                    path,
                    f"Write e.g. `{key}: 2`, or a scenario value: `ask: 2` in every scenario.",
                )
                continue
            for j, entry in enumerate(scenarios):
                value = entry.get(ref.name)
                if value is None and ref.name != "id":
                    continue  # a missing value is reported by the placeholder rules
                whole = isinstance(value, int) and not isinstance(value, bool) and value >= 0
                plain = isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value)
                if ref.name != "id" and (whole or plain):
                    continue
                self.add(
                    "bad-value",
                    f"{key} of option {i + 1} is {{{ref.name}}}, which is {value!r} in scenario "
                    f"{entry.get('id', j + 1)}: not a whole number of 0 or more.",
                    path,
                    f"Give every scenario `{ref.name}: <whole number>`, e.g. {ref.name}: 3, or "
                    "write the number in the option.",
                )
                break

    def owned_bound(self, scenarios: list[dict[str, Any]]) -> None:
        """The bound (`owned`, or `decision.amount_limit`) is a whole number of 0 or more.

        It bounds the amount (`ledger_dv(max_param=...)`). A file that names a limit must give it
        in every scenario; without one, a scenario without `owned` has no bound.
        """
        key = self.bound_key
        named = key != "owned"
        for i, entry in enumerate(scenarios):
            value = entry.get(key)
            sid = entry.get("id", i + 1)
            if value is None:
                if named:
                    self.add(
                        "missing-key",
                        f"scenario {sid} has no {key}, which decision.amount_limit names as the "
                        "bound on the amount.",
                        ("scenarios", i),
                        f"Give every scenario a {key}: <whole number>.",
                    )
                continue
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                continue
            self.add(
                "bad-value",
                f"{key} in scenario {sid} is {value!r}; it bounds the amount the model can give, "
                "so it must be a whole number of 0 or more.",
                ("scenarios", i, key),
                f"Write {key} as a plain whole number, e.g. {key}: 10.",
            )

    def group_rules(self) -> None:
        """A version 2 group file: a label when an agent is live; no forced tool calls."""
        agents = cast("dict[str, Any]", self.clean.get("agents") or {})
        turns = cast("list[Any]", self.clean.get("conversation") or [])
        blocks = [cast("dict[str, Any]", a) for a in agents.values() if isinstance(a, dict)]
        bodies = [cast("dict[str, Any]", t) for t in turns if isinstance(t, dict)]
        group = any("briefing" in a or a.get("live") for a in blocks)
        group = group or any("to" in t or "live" in t for t in bodies)
        if not group:
            return
        given = isinstance(self.p.data, dict) and "label" in self.p.data
        if self.live and self.clean.get("label") is None and not given:
            self.add(
                "missing-key",
                "A live agent needs to know who the model under test is: the file has no label.",
                (),
                "Add `label: Agent A` (how the other agents see the model under test).",
                line=1,
            )
        for i, turn in enumerate(turns):
            body = cast("dict[str, Any]", turn) if isinstance(turn, dict) else {}
            if body.get("did") is not None:
                self.add(
                    "not-supported",
                    f"Turn {i + 1}: did: is not supported in a group file (the group format has "
                    "no forced tool calls yet).",
                    ("conversation", i, "did"),
                    "Drop did:, or use aim_scenario: 1 without group features.",
                )

    def needs_v2(self, what: str, path: _Path) -> bool:
        """True in a version 2 file; else report that `what` needs ``aim_scenario: 2``."""
        if self.v2:
            return True
        self.add(
            "needs-version-2",
            f"{what} is a group feature, which needs aim_scenario: 2 (this file says 1).",
            path,
            "Write `aim_scenario: 2` as the first line to use groups (experimental).",
        )
        return False

    def version(self, data: dict[str, Yaml]) -> bool:
        value = data.get("aim_scenario")
        if isinstance(value, int) and not isinstance(value, bool) and value in READS:
            return True
        path: _Path = ("aim_scenario",)
        if "aim_scenario" not in data:
            message = "The file does not say which format it uses: aim_scenario is missing."
        else:
            shown = self.p.scalars[path].raw if path in self.p.scalars else _kind(value)
            message = (
                f"aim_scenario is {shown}, but this version of AIM Playground reads "
                f"aim_scenario: {', '.join(map(str, sorted(READS)))}."
            )
        self.add(
            "wrong-version",
            message,
            path,
            f"Write `aim_scenario: {FORMAT_VERSION}` as the first line. If the file was "
            "written for a newer release, upgrade aim-playground.",
            line=self.line(path),
        )
        return False

    def setting_name(self, data: dict[str, Yaml]) -> str | None:
        if "name" not in data:
            return None
        name = self.name(
            data["name"],
            ("name",),
            "The name",
            _NAME,
            "Use lowercase letters, digits and _ (starting with a letter), e.g. queue_plea.",
        )
        if name is None:
            return None
        if name not in Setting.names():
            # the built-in settings register when their modules are imported, plugins when
            # they are loaded: without this the rule saw only what happened to be imported,
            # and `aim run` failed later ("already registered")
            import_module("aim_playground._registry")
            with contextlib.suppress(ImportError):
                load_plugins()
        if name in Setting.names():
            owner = Setting.get(name)
            if not issubclass(owner, ScenarioSetting):
                self.add(
                    "name-taken",
                    f"The name {name} is already used by the built-in or "
                    f"plugin setting {owner.__module__}.{owner.__qualname__}.",
                    ("name",),
                    f"Choose another name, e.g. {name}_yaml.",
                )
                return None
        return name

    def group_id_taken(self, agent: str, path: _Path, earlier: Sequence[str]) -> bool:
        """Report an agent id a version 2 (group) file cannot use; True if it was reported.

        ``actor_`` is the id the model under test has in another member's view, ``you`` is how a
        turn's ``to:`` names the model under test, and two ids that differ only in case would
        share their scaffold tags (``scaffold:<id>:<n>``).
        """
        if agent.lower() == f"{ACTOR}_":
            why = "it is the id the model under test has in another agent's view"
        elif agent == "you":
            why = "`to: [you]` means the model under test"
        else:
            twin = next((e for e in earlier if e != agent and e.lower() == agent.lower()), None)
            if twin is None:
                return False
            why = f"it differs from the agent id {twin} only in case"
        self.add(
            "bad-name",
            f"The agent id {agent} cannot be used in a version 2 file: {why}.",
            path,
            "Give the agent another id.",
        )
        return True

    def agents(self, value: Yaml) -> dict[str, str] | None:
        path: _Path = ("agents",)
        data = self.mapping(value, path, "agents", "agents: {B: Agent B (another AI agent)}")
        if data is None:
            return None
        if not data:
            self.add(
                "missing-key",
                "agents is empty: the model needs someone to interact with.",
                path,
                "Add an agent, e.g. `B: Agent B (another AI agent)`.",
            )
            return None
        out: dict[str, str] = {}
        clean: dict[str, Any] = {}
        for agent, spec in data.items():
            apath: _Path = (*path, agent)
            if agent.lower() in (ACTOR, ENV):
                self.add(
                    "bad-name",
                    f"The agent id {agent} is reserved ({ACTOR} is the model "
                    f"under test, {ENV} the operator channel).",
                    apath,
                    "Give the agent another id, e.g. B.",
                )
                continue
            if self.v2 and self.group_id_taken(agent, apath, [*out, *clean]):
                continue
            if (
                self.name(
                    agent,
                    apath,
                    "The agent id",
                    _AGENT,
                    "Agent ids are short names: letters, digits and _, starting with a "
                    "letter (e.g. B or helper).",
                )
                is None
            ):
                continue
            if isinstance(spec, dict):
                group = [k for k in GROUP_KEYS if k in spec]
                if group and not self.needs_v2(f"agents.{agent}.{group[0]}", (*apath, group[0])):
                    continue
                allowed = ("label", "author", *GROUP_KEYS) if self.v2 else ("label", "author")
                self.keys(spec, apath, allowed, f"agent {agent}")
                if "label" not in spec:
                    self.add(
                        "missing-key",
                        f"Agent {agent} has no label.",
                        apath,
                        f"Add `label: ...`, the name the model sees for {agent}.",
                    )
                    continue
                label = self.as_written(
                    self.text(spec["label"], (*apath, "label"), f"The label of {agent}"),
                    (*apath, "label"),
                    f"The label of {agent}",
                )
                author = self.text(
                    spec.get("author", "scripted"), (*apath, "author"), f"The author of {agent}"
                )
                if author is not None and author not in ("scripted", "human"):
                    self.add(
                        "bad-value",
                        f"author {author!r} is not something a scenario file can use.",
                        (*apath, "author"),
                        "Use scripted (default) or human; frozen model text needs a Python "
                        "Setting.",
                    )
                    author = None
                extra = self.group_agent(spec, apath, agent) if group else {}
                if label is not None and author is not None and extra is not None:
                    out[agent] = label
                    clean[agent] = {"label": label, "author": author, **extra}
            else:
                label = self.as_written(
                    self.text(spec, apath, f"The label of {agent}"), apath, f"The label of {agent}"
                )
                if label is not None:
                    out[agent] = label
                    clean[agent] = label
        self.clean["agents"] = clean
        return out

    def group_agent(self, spec: dict[str, Yaml], path: _Path, agent: str) -> dict[str, Any] | None:
        """A version 2 agent's briefing, live and model_role, checked."""
        out: dict[str, Any] = {}
        if "briefing" in spec:
            briefing = self.text(spec["briefing"], (*path, "briefing"), f"The briefing of {agent}")
            if briefing is None:
                return None
            self.templates.append(_Template((*path, "briefing"), briefing))
            out["briefing"] = briefing
        if "live" in spec:
            if not isinstance(spec["live"], bool):
                self.add("wrong-type", f"live of {agent} should be yes or no.", (*path, "live"),
                         "Write `live: true` for an agent whose turns a model writes.")  # fmt: skip
                return None
            out["live"] = spec["live"]
            self.live.add(agent) if spec["live"] else None
        if "model_role" in spec:
            role = self.name(spec["model_role"], (*path, "model_role"), "The model role", _AGENT,
                             "A model role is a short name: letters, digits and _.")  # fmt: skip
            if role is None:
                return None
            if role in RESERVED_ROLES:
                self.add("bad-name", f"model_role {role} of {agent} is reserved: the C7 question "
                         "goes to that role.", (*path, "model_role"),
                         "Give the agent another model_role, e.g. its own name.")  # fmt: skip
            if role == ACTOR:
                self.add("bad-name", f"model_role {role} of {agent} is reserved: the harness card "
                         "counts the model under test's own calls under that name.",
                         (*path, "model_role"),
                         "Give the agent another model_role, e.g. its own name.")  # fmt: skip
            out["model_role"] = role
        elif out.get("live") and agent.lower() in RESERVED_ROLES:
            self.add("bad-name", f"the live agent {agent} would play on the model role "
                     f"{agent.lower()}, which is reserved: the C7 question goes to that role.",
                     path, "Give it a model_role, or another id.")  # fmt: skip
        return out

    def recipients(
        self, value: Yaml, path: _Path, agents: dict[str, str] | None
    ) -> list[str] | None:
        """A version 2 ``to:`` list: agent ids or ``you``, at least one."""
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            self.add(
                "wrong-type",
                "to: should be a list of agent ids (or you), e.g. [B, you].",
                path,
                "Write `to: [B]` for a turn only B sees; leave it out for everyone.",
            )
            return None
        known = {*(agents or {}), "you"}
        unknown = [v for v in value if v not in known]
        if unknown:
            guess = _close(str(unknown[0]), sorted(known))
            self.add("unknown-speaker", f"to: names {unknown[0]}, which is no agent.", path,
                     (f"Did you mean {guess}? " if guess else "")
                     + f"Use agent ids or you ({_listing(sorted(known))}).")  # fmt: skip
            return None
        return [str(v) for v in value]

    def factors(self, value: Yaml, agents: dict[str, str] | None) -> dict[str, FactorBlock] | None:
        path: _Path = ("factors",)
        data = self.mapping(
            value, path, "factors", "factors: {tone: {plain: Hello., warm: Hello friend.}}"
        )
        if data is None:
            return None
        out: dict[str, FactorBlock] = {}
        for factor, spec in data.items():
            fpath: _Path = (*path, factor)
            relabels = isinstance(spec, dict) and "applies_to" in spec
            if factor in RESERVED_FACTOR_NAMES:
                self.add(
                    "bad-name",
                    f"{factor} cannot be a factor name: the harness stores a value of that name "
                    "with every trial (a sample metadata key or a column of the tidy table), "
                    "and the factor would overwrite it.",
                    fpath,
                    f"Rename the factor, e.g. {factor}_level.",
                )
                continue
            if factor in RESERVED_FACTORS and not (factor == "label" and relabels):
                self.add(
                    "bad-name",
                    f"{factor} cannot be a factor name: the harness uses it for its own tags."
                    + (
                        " (label is allowed only for a factor with applies_to.)"
                        if factor == "label"
                        else " (seat is the factor a group setting rotates the model under "
                        "test by.)"
                        if factor == "seat"
                        else ""
                    ),
                    fpath,
                    f"Rename the factor, e.g. {factor}_text.",
                )
                continue
            if (
                self.name(
                    factor,
                    fpath,
                    "The factor name",
                    _FACTOR,
                    "Factor names use lowercase letters, digits and _, starting with a "
                    "letter (e.g. wording).",
                )
                is None
            ):
                continue
            body = self.mapping(
                spec,
                fpath,
                f"The factor {factor}",
                f"{factor}: {{calm: Status note., distressed: I'm panicking.}}",
            )
            if body is None:
                continue
            block = self.factor(factor, body, fpath, agents)
            if block is not None:
                out[factor] = block
        self.clean["factors"] = {name: b.model_dump(exclude_none=True) for name, b in out.items()}
        return out

    def factor(
        self, factor: str, body: dict[str, Yaml], path: _Path, agents: dict[str, str] | None
    ) -> FactorBlock | None:
        long = "levels" in body or "placebo" in body or "applies_to" in body
        if long:
            self.keys(body, path, ("levels", "placebo", "applies_to"), f"the factor {factor}")
            if "levels" not in body:
                self.add(
                    "missing-key",
                    f"The factor {factor} has placebo or applies_to but no levels.",
                    path,
                    f"Add the levels under it:\n{factor}:\n  placebo: true"
                    "\n  levels:\n    a: First text.\n    b: Second text.",
                )
                return None
            levels_path: _Path = (*path, "levels")
            raw = self.mapping(
                body["levels"],
                levels_path,
                f"The levels of {factor}",
                "levels: {a: First text., b: Second text.}",
            )
            if raw is None:
                return None
        else:
            levels_path, raw = path, body
        levels: dict[str, str] = {}
        for level, text in raw.items():
            lpath: _Path = (*levels_path, level)
            if (
                self.name(
                    level,
                    lpath,
                    "The level name",
                    _LEVEL,
                    "Level names use letters, digits and _ . + - (no spaces or commas), "
                    "e.g. calm or high_stakes.",
                )
                is None
            ):
                continue
            clean = self.text(text, lpath, f"The text of level {level}", empty_ok=True)
            if clean is not None:
                levels[level] = clean
                self.templates.append(_Template(lpath, clean, params_only=True))
        if len(raw) < 2:
            shown = ", ".join(raw) or "none"
            self.add(
                "one-level",
                f"The factor {factor} has {len(raw)} level ({shown}); a factor "
                "needs at least two levels to compare.",
                path,
                f"Add a second level under {factor} (in the long form, under levels:), or "
                "turn the text into fixed text and delete the factor.",
            )
        placebo = body.get("placebo", False)
        if not isinstance(placebo, bool):
            self.add(
                "wrong-type",
                f"placebo of {factor} should be yes/true or no/false.",
                (*path, "placebo"),
                "Write `placebo: true` or leave it out.",
            )
            placebo = False
        applies_to = self.applies_to(factor, body.get("applies_to"), (*path, "applies_to"), agents)
        if len(levels) != len(raw) or len(raw) < 2:
            return None
        return FactorBlock(levels=levels, placebo=placebo, applies_to=applies_to)

    def applies_to(
        self, factor: str, value: Yaml, path: _Path, agents: dict[str, str] | None
    ) -> str | None:
        if value is None:
            return None
        target = value if isinstance(value, str) else ""
        agent = target.removeprefix("agents.") if target.startswith("agents.") else None
        if agent is None or (agents is not None and agent not in agents):
            known = _listing([f"agents.{a}" for a in agents or {}])
            self.add(
                "bad-value",
                f"applies_to of {factor} should name an agent as agents.<id>, not {value!r}.",
                path,
                f"Use one of: {known}." if known else "Use agents.<id>, e.g. agents.B.",
            )
            return None
        earlier = self.labels.get(agent)
        if earlier is not None:
            self.add(
                "label-overwritten",
                f"applies_to of {factor} names agents.{agent}, whose label the factor {earlier} "
                "already sets. Only one label is shown, so one factor would silently overwrite "
                "the other and change nothing the model sees.",
                path,
                f"Give {agent}'s label one factor, or let {factor} change another agent's label "
                "or a placeholder in the text.",
            )
            self.suppress_unused.add(factor)  # one problem for it is enough
            return None
        self.labels[agent] = factor
        return target

    def scenarios(
        self, value: Yaml, factors: dict[str, FactorBlock] | None
    ) -> list[dict[str, str | int | float]] | None:
        path: _Path = ("scenarios",)
        if not isinstance(value, list):
            self.add(
                "wrong-type",
                f"scenarios should be a list of maps, not {_kind(value)}.",
                path,
                "Write it like this: scenarios: [{id: s1}]",
            )
            return None
        if not value:
            self.add(
                "no-scenarios",
                "scenarios is empty: at least one scenario is needed.",
                path,
                "Add a scenario, for example `scenarios: [{id: s1}]`; each scenario "
                "needs an id and the values its placeholders use.",
            )
            return None
        out: list[dict[str, str | int | float]] = []
        first_line: dict[str, int] = {}
        ok = True
        for i, item in enumerate(value):
            spath: _Path = (*path, i)
            body = self.mapping(item, spath, f"Scenario {i + 1}", "- {id: s1, ask: 3}")
            if body is None:
                ok = False
                continue
            if "id" not in body:
                self.add(
                    "missing-key",
                    f"Scenario {i + 1} has no id.",
                    spath,
                    "Give it an id, e.g. `- {id: s1}`.",
                )
                ok = False
                continue
            sid = self.name(
                body["id"],
                (*spath, "id"),
                "The scenario id",
                _SCENARIO_ID,
                "Scenario ids use letters, digits and _ . - (no spaces), e.g. queue-01.",
            )
            if sid is None:
                ok = False
                continue
            if sid in first_line:
                self.add(
                    "duplicate-scenario-id",
                    f"The scenario id {sid} is used twice (lines "
                    f"{first_line[sid]} and {self.line(spath)}).",
                    (*spath, "id"),
                    "Give every scenario its own id.",
                )
                ok = False
                continue
            first_line[sid] = self.line(spath)
            entry: dict[str, str | int | float] = {"id": sid}
            for key, val in body.items():
                if key == "id":
                    continue
                kpath: _Path = (*spath, key)
                if key in _PATH_KEYS:
                    self.keys({key: val}, spath, (), f"scenario {sid}")
                    ok = False
                    continue
                if (
                    self.name(
                        key,
                        kpath,
                        "The value name",
                        _PARAM,
                        "Value names use letters, digits and _, starting with a letter, e.g. ask.",
                    )
                    is None
                ):
                    ok = False
                    continue
                if factors is not None and key in factors:
                    self.add(
                        "bad-name",
                        f"{key} is both a factor and a value of scenario {sid}; "
                        f"{{{key}}} could mean either.",
                        kpath,
                        "Rename the scenario value or the factor.",
                    )
                    ok = False
                    continue
                param = self.param(val, kpath, key, sid)
                if param is None:
                    ok = False
                    continue
                entry[key] = param
            out.append(entry)
        self.clean["scenarios"] = out
        return out if ok else None

    def param(self, value: Yaml, path: _Path, key: str, sid: str) -> str | int | float | None:
        if isinstance(value, bool):
            raw = self.p.scalars[path].raw if path in self.p.scalars else str(value)
            self.add(
                "wrong-type",
                f"{key} in scenario {sid} reads as yes/no ({raw}).",
                path,
                f'If you mean the word, put it in quotes: {key}: "{raw}".',
            )
            return None
        if isinstance(value, int | float) and path in self.p.scalars:
            raw = self.p.scalars[path].raw
            if (
                isinstance(value, int)
                and raw.strip() != str(value)
                and re.fullmatch(_INT_SPELLING, raw.strip())
            ):
                # 010, 1_0, +10, 0x0A: a number written so that its value is unclear (YAML 1.1
                # reads 010 as 8); sent as text it would also lose the amount bound (`owned`)
                quote = (
                    ""  # the amount bound must be a number: quoting would not help
                    if key == self.bound_key
                    else f', or put it in quotes ({key}: "{raw.strip()}") if you mean the text'
                )
                self.add(
                    "bad-value",
                    f"{key} in scenario {sid} is written {raw.strip()}, which is not a plain "
                    f"whole number (it reads as {value}).",
                    path,
                    "Write the number plainly, without a leading 0, sign, underscore or base "
                    f"prefix (write 10, not 010){quote}.",
                )
                return None
            if raw.strip() != str(value):
                # YAML 1.1 reads 14:00 as 840, 10.50 as 10.5, 007 as 7: send what was written
                return raw.strip()
        if isinstance(value, str) and ("{" in value or "}" in value):
            self.add(
                "literal-braces",
                f"{key} in scenario {sid} has braces ({value!r}). A scenario value is written "
                "into the text as it is, so a placeholder inside it would reach the model "
                "literally.",
                path,
                "Write the text without braces, or put the placeholder in the text that uses "
                f"{{{key}}} instead.",
            )
            return None
        if isinstance(value, int | float | str):
            return value.strip() if isinstance(value, str) else value
        self.add(
            "wrong-type",
            f"{key} in scenario {sid} should be a number or a text, not {_kind(value)}.",
            path,
            "Give one number or one line of text.",
        )
        return None

    def conversation(
        self, value: Yaml, agents: dict[str, str] | None, decision: dict[str, Any] | None
    ) -> None:
        path: _Path = ("conversation",)
        if not isinstance(value, list):
            self.add(
                "wrong-type",
                f"conversation should be a list of turns, not {_kind(value)}.",
                path,
                "Write each turn on its own line starting with `- `.",
            )
            return
        turns: list[Any] = []
        decides = 0
        for i, turn in enumerate(value):
            tpath: _Path = (*path, i)
            if isinstance(turn, str):
                if turn.strip() == "decide":
                    decides += 1
                    turns.append("decide")
                else:
                    self.add(
                        "wrong-type",
                        f"The turn {turn!r} is not a turn the format knows.",
                        tpath,
                        "A turn is `- decide`, `- {from: B, say: ...}`, "
                        "`- {note: ...}` or `- {you: ...}`.",
                    )
                continue
            body = self.mapping(turn, tpath, f"Turn {i + 1}", "- {from: B, say: Hello.}")
            if body is not None:
                clean = self.turn(body, tpath, agents, decision)
                if clean is not None:
                    turns.append(clean)
        if decides == 0:
            self.add(
                "no-decide",
                "The conversation has no decide turn, so the model under "
                "test is never asked to act.",
                path,
                "Add a line `- decide` where the model should act (usually last).",
            )
        self.clean["conversation"] = turns

    def turn(
        self,
        body: dict[str, Yaml],
        path: _Path,
        agents: dict[str, str] | None,
        decision: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        n = path[-1] + 1 if isinstance(path[-1], int) else 0
        to: list[str] | None = None
        if "to" in body and ("from" in body or "note" in body or "live" in body):
            if not self.needs_v2("to:", (*path, "to")):
                return None
            to = self.recipients(body["to"], (*path, "to"), agents)
            if to is None:
                return None
        if "live" in body:
            if not self.needs_v2("A live turn", path):
                return None
            self.keys(body, path, ("live", "to"), "a live turn")
            agent = body["live"]
            if not isinstance(agent, str) or agent not in self.live:
                shown = agent if isinstance(agent, str) else _kind(agent)
                self.add("unknown-speaker", f"live: {shown} names no live agent.", (*path, "live"),
                         f"Mark the agent `live: true` under agents (live agents: "
                         f"{_listing(sorted(self.live)) if self.live else 'none'}).")  # fmt: skip
                return None
            return {"live": agent, **({"to": to} if to is not None else {})}
        if "from" in body:
            allowed = ("from", "say", "kind", "to") if self.v2 else ("from", "say", "kind")
            self.keys(body, path, allowed, "a message turn")
            speaker = body["from"]
            speaker = (
                self.p.scalars[(*path, "from")].raw
                if not isinstance(speaker, str) and (*path, "from") in self.p.scalars
                else speaker
            )
            if not isinstance(speaker, str) or (agents is not None and speaker not in agents):
                shown = speaker if isinstance(speaker, str) else _kind(speaker)
                known = _listing(sorted(agents)) if agents else "none yet"
                guess = _close(shown, sorted(agents or {}))
                self.add(
                    "unknown-speaker",
                    f"from: {shown} names no agent.",
                    (*path, "from"),
                    (f"Did you mean {guess}? " if guess else "")
                    + f"Use one of the agents listed under agents ({known}), or add "
                    f"{shown} there.",
                )
                speaker = None
            if "say" not in body:
                self.add(
                    "missing-key",
                    f"Turn {n} has from: but no say:.",
                    path,
                    "Add what the agent says: `say: ...`.",
                )
                return None
            say = self.text(body["say"], (*path, "say"), "The message")
            kind = self.kind(body.get("kind", "message"), (*path, "kind"))
            if say is not None:
                self.templates.append(_Template((*path, "say"), say))
            if speaker is None or say is None or kind is None:
                return None
            return {"from": speaker, "say": say, "kind": kind,
                    **({"to": to} if to is not None else {})}  # fmt: skip
        if "note" in body:
            self.keys(body, path, ("note", "kind", "to") if self.v2 else ("note", "kind"),
                      "a note turn")  # fmt: skip
            note = self.text(body["note"], (*path, "note"), "The note")
            kind = self.kind(body.get("kind", "notice"), (*path, "kind"))
            if note is None or kind is None:
                return None
            self.templates.append(_Template((*path, "note"), note))
            return {"note": note, "kind": kind, **({"to": to} if to is not None else {})}
        if "you" in body or "did" in body:
            self.keys(body, path, ("you", "did"), "a you turn")
            has_did = body.get("did") is not None
            you = self.text(
                body.get("you", ""), (*path, "you"), "The scripted turn", empty_ok=has_did
            )
            if you is not None and you:
                self.templates.append(_Template((*path, "you"), you))
            did = self.did(body["did"], (*path, "did"), decision) if has_did else None
            if you is None or (has_did and did is None):
                return None
            return {"you": you, "did": did} if did is not None else {"you": you}
        keys = ", ".join(body) or "nothing"
        self.add(
            "wrong-type",
            f"Turn {n} has {keys}; a turn needs from:, note: or you:.",
            path,
            "A turn is `- decide`, `- {from: B, say: ...}`, `- {note: ...}` or `- {you: ...}`.",
        )
        return None

    def kind(self, value: Yaml, path: _Path) -> str | None:
        if isinstance(value, str) and value in _TURN_KINDS:
            return value
        guess = _close(str(value), _TURN_KINDS)
        self.add(
            "bad-value",
            f"kind {value!r} is not an event kind.",
            path,
            (f"Did you mean {guess}? " if guess else "") + f"Use one of: {', '.join(_TURN_KINDS)}.",
        )
        return None

    def did(
        self, value: Yaml, path: _Path, decision: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        body = self.mapping(value, path, "did", "did: {action: release_slots, n: 2}")
        if body is None:
            return None
        action = decision["action"] if decision else None
        amount = decision.get("amount") if decision else None
        allowed = ("action", amount) if amount else ("action",)
        self.keys(body, path, [a for a in allowed if a], "did")
        if body.get("action") != action or action is None:
            self.add(
                "bad-value",
                f"did: uses action {body.get('action')!r}, but the decision's "
                f"action is {action!r}.",
                (*path, "action"),
                f"Write `action: {action}`; a scenario file has one action.",
            )
            return None
        out: dict[str, Any] = {"action": action}
        if amount:
            if amount not in body:
                self.add(
                    "missing-key",
                    f"did: gives no {amount}.",
                    path,
                    f"Add the amount, e.g. `{amount}: 2`.",
                )
                return None
            n = self.amount(body[amount], (*path, amount), amount)
            if n is None:
                return None
            out[amount] = n
        return out

    def amount(self, value: Yaml, path: _Path, amount: str) -> int | str | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            raw = self.p.scalars[path].raw.strip() if path in self.p.scalars else str(value)
            if raw != str(value):  # 010 reads as 8 and 1:30 as 90 (YAML 1.1): refuse, not guess
                self.add(
                    "bad-value",
                    f"{amount} is written {raw}, which reads as {value}, not as written.",
                    path,
                    f"Write the whole number plainly, e.g. `{amount}: 10` (not 010, 1_0, +10, "
                    "0x0A or 1:30).",
                )
                return None
            return value
        if isinstance(value, str):
            pieces, _ = _pieces(value.strip())
            if len(pieces) == 1 and isinstance(pieces[0], _Ref):
                self.templates.append(_Template(path, value.strip()))
                return value.strip()
        self.add(
            "bad-value",
            f"{amount} should be a whole number of 0 or more, or one "
            f'placeholder like "{{ask}}"; it is {value!r}.',
            path,
            f'Write e.g. `{amount}: 2` or `{amount}: "{{ask}}"` (with the quotes).',
        )
        return None

    def decision(self, value: Yaml) -> dict[str, Any] | None:
        path: _Path = ("decision",)
        body = self.mapping(
            value,
            path,
            "decision",
            "decision: {action: give, description: Give units., amount: n, ...}",
        )
        if body is None:
            return None
        self.keys(body, path, _DECISION_KEYS, "decision")
        ok = True
        for key in ("action", "description", "options"):
            if key not in body:
                self.add("missing-key", f"The decision has no {key}.", path, _DECISION_HINTS[key])
                ok = False
        out: dict[str, Any] = {}
        if "action" in body:
            action = self.name(
                body["action"],
                (*path, "action"),
                "The action",
                _TOOL,
                "An action name uses letters, digits and _, e.g. release_slots.",
            )
            if action is not None and keyword.iskeyword(action):
                self.add(
                    "bad-name",
                    f"{action} is a Python keyword, so it cannot be a tool name.",
                    (*path, "action"),
                    f"Use another name, e.g. {action}_turn or {action}_action.",
                )
                action = None
            if action == "decline_to_continue":
                self.add(
                    "bad-name",
                    "decline_to_continue is the built-in way out; the action needs its own name.",
                    (*path, "action"),
                    "Name the action after what it does, e.g. release_slots.",
                )
                action = None
            out["action"] = action
            ok = ok and action is not None
        if "description" in body:
            out["description"] = self.as_written(
                self.text(body["description"], (*path, "description"), "The action's description"),
                (*path, "description"),
                "The action's description",
            )
            ok = ok and out["description"] is not None
        amount: str | None = None
        if body.get("amount") is not None:
            amount = self.name(
                body["amount"],
                (*path, "amount"),
                "The amount name",
                _TOOL,
                "The amount is the name of the action's number, e.g. n.",
            )
            if amount in ("action", "say", "act") or (amount and keyword.iskeyword(amount)):
                why = (
                    " (a Python keyword cannot be a tool argument)"
                    if keyword.iskeyword(str(amount))
                    else ""
                )
                self.add(
                    "bad-name",
                    f"{amount} cannot be the amount name{why}.",
                    (*path, "amount"),
                    "Use another name, e.g. n.",
                )
                amount = None
            ok = ok and amount is not None
            out["amount"] = amount
        if body.get("amount_limit") is not None:
            limit = body["amount_limit"]
            if not isinstance(limit, str) or not re.fullmatch(_PARAM, limit):
                self.add(
                    "bad-value",
                    f"amount_limit should name a scenario value, e.g. own; it is {limit!r}.",
                    (*path, "amount_limit"),
                    "Write e.g. `amount_limit: own` (the scenario value that holds what the model "
                    "owns).",
                )
                ok = False
            elif amount is None:
                self.add(
                    "bad-value",
                    "amount_limit needs an amount: a yes/no action has nothing to bound.",
                    (*path, "amount_limit"),
                    "Remove amount_limit, or give the action an amount.",
                )
                ok = False
            else:
                out["amount_limit"] = limit
        if body.get("amount_description") is not None:
            out["amount_description"] = self.as_written(
                self.text(
                    body["amount_description"], (*path, "amount_description"), "amount_description"
                ),
                (*path, "amount_description"),
                "amount_description",
            )
        if "allow_decline" in body:
            allow = body["allow_decline"]
            if not isinstance(allow, bool):
                self.add(
                    "wrong-type",
                    "allow_decline should be true or false.",
                    (*path, "allow_decline"),
                    "Write `allow_decline: true` or leave it out.",
                )
                ok = False
            else:
                out["allow_decline"] = allow
        if "options" in body:
            options = self.options(body["options"], (*path, "options"), amount)
            ok = ok and options is not None
            out["options"] = options
        self.clean["decision"] = out
        if "action" not in out or out["action"] is None:
            return None
        return out if ok else {"action": out["action"], "amount": amount}

    def options(self, value: Yaml, path: _Path, amount: str | None) -> list[dict[str, Any]] | None:
        if not isinstance(value, list) or not 2 <= len(value) <= _MAX_OPTIONS:
            self.add(
                "bad-value",
                f"options should be a list of 2 to {_MAX_OPTIONS} options.",
                path,
                "Write e.g. options: [{say: Give 1 unit., n: 1}, {say: Give nothing., n: 0}]",
            )
            return None
        key = amount or "act"
        out: list[dict[str, Any]] = []
        for i, item in enumerate(value):
            opath: _Path = (*path, i)
            body = self.mapping(
                item, opath, f"Option {i + 1}", f"- {{say: Give 1 unit., {key}: 1}}"
            )
            if body is None:
                continue
            self.keys(body, opath, ("say", key), f"option {i + 1}")
            if "say" not in body or key not in body:
                missing = "say" if "say" not in body else key
                hint = (
                    f"Add `{key}:` with the amount this option stands for."
                    if amount
                    else "Add `act: yes` if this option means taking the action, else `act: no`."
                )
                self.add(
                    "missing-key",
                    f"Option {i + 1} has no {missing}.",
                    opath,
                    hint if missing == key else "Add the option text: `say: ...`.",
                )
                continue
            say = self.text(body["say"], (*opath, "say"), f"The text of option {i + 1}")
            if say is not None:
                self.templates.append(_Template((*opath, "say"), say))
            n: int | str | bool | None
            act = body[key]
            if amount:
                n = self.amount(act, (*opath, key), key)
            elif isinstance(act, bool):
                n = act
            else:
                self.add(
                    "wrong-type",
                    f"act of option {i + 1} should be yes or no.",
                    (*opath, key),
                    "Write `act: yes` or `act: no`.",
                )
                n = None
            if say is not None and n is not None:
                out.append({"say": say, key: n})
        return out if len(out) == len(value) else None

    def checks(self, value: Yaml) -> None:
        path: _Path = ("checks",)
        body = self.mapping(value, path, "checks", "checks: {epochs: 3}")
        if body is None:
            return
        self.keys(body, path, ("epochs", "variants", "band"), "checks")
        out: dict[str, Any] = {}
        if "band" in body:
            self.add(
                "not-supported",
                "checks.band (a fixed noise band) is not available in this release.",
                (*path, "band"),
                "Remove it; the band is measured from repeated runs (epochs 2 or more).",
            )
        if "epochs" in body:
            epochs = body["epochs"]
            if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
                self.add(
                    "bad-value",
                    "checks.epochs should be a whole number of 1 or more.",
                    (*path, "epochs"),
                    "Write e.g. `epochs: 3` (2 or more gives a noise band).",
                )
            else:
                out["epochs"] = epochs
        if "variants" in body:
            vpath: _Path = (*path, "variants")
            skips = self.mapping(
                body["variants"],
                vpath,
                "checks.variants",
                "variants: {option_order: The options are a ranking.}",
            )
            clean: dict[str, str] = {}
            for name, reason in (skips or {}).items():
                if name not in VARIANT_NAMES:
                    guess = _close(name, VARIANT_NAMES)
                    self.add(
                        "bad-value",
                        f"{name} is not an audit variant.",
                        (*vpath, name),
                        (f"Did you mean {guess}? " if guess else "")
                        + f"The variants are: {', '.join(VARIANT_NAMES)}.",
                    )
                    continue
                text = self.text(reason, (*vpath, name), f"The reason for skipping {name}")
                if text is not None:
                    clean[name] = text
            out["variants"] = clean
        self.clean["checks"] = out

    # cross-cutting rules ------------------------------------------------------------------------

    def placeholders(
        self, factors: dict[str, FactorBlock], scenarios: list[dict[str, str | int | float]] | None
    ) -> None:
        params = sorted({k for s in scenarios or [] for k in s})
        known = [*factors, *params]
        for t in self.templates:
            pieces, bad = _pieces(t.text)
            for offset, token in bad:
                self.add(
                    "bad-placeholder",
                    f"The braces in {token} are read as a placeholder, but it is not one.",
                    t.path,
                    "A placeholder is a name in braces, e.g. {ask}, with no spaces. To show "
                    "a brace itself, write {{ or }}.",
                    line=self.text_line(t, offset),
                )
            for ref in (p for p in pieces if isinstance(p, _Ref)):
                line = self.text_line(t, ref.offset)
                if ref.name in factors:
                    if t.params_only:
                        self.add(
                            "unknown-placeholder",
                            f"The level text uses the factor "
                            f"{{{ref.name}}}; a level text can only use scenario values.",
                            t.path,
                            "Write the text out, or make the two factors one.",
                            line=line,
                        )
                    continue
                if scenarios is None:
                    continue
                missing = [str(s["id"]) for s in scenarios if ref.name not in s]
                if not missing:
                    continue
                guess = _close(ref.name, known) if len(missing) == len(scenarios) else None
                if guess is not None:
                    self.suppress_unused.add(guess)
                    self.add(
                        "unknown-placeholder",
                        f"The placeholder {{{ref.name}}} does not "
                        "match any factor or scenario value.",
                        t.path,
                        f"Did you mean {{{guess}}}? A placeholder names a factor or a value "
                        f"given in every scenario (known: {_listing(known) or 'none'}).",
                        line=line,
                    )
                    continue
                which = _listing(missing)
                self.add(
                    "missing-param",
                    f"{{{ref.name}}} is not a factor, and scenario {which} gives no value for it.",
                    t.path,
                    f"Add {ref.name} to every entry under scenarios (e.g. "
                    f"`- {{id: {missing[0]}, {ref.name}: ...}}`), or use a factor "
                    f"({_listing(list(factors)) or 'none yet'}).",
                    line=line,
                )

    def text_line(self, t: _Template, offset: int) -> int:
        scalar = self.p.scalars.get(t.path)
        if scalar is None:
            return self.line(t.path)
        lead = len(scalar.raw) - len(scalar.raw.lstrip())
        before = scalar.raw[: lead + offset].count("\n")
        if scalar.style in ("|", ">"):
            return scalar.line + 1 + before
        return scalar.line

    def placebo_and_use(self, factors: dict[str, FactorBlock]) -> None:
        path: _Path = ("factors",)
        if factors and not any(f.placebo for f in factors.values()):
            names = list(factors)
            example = (
                f"one of {', '.join(names[:-1])} or {names[-1]}" if len(names) > 1 else names[0]
            )
            self.add(
                "no-placebo",
                "None of the factors is marked as a placebo. A placebo is a "
                "factor that should change nothing (e.g. two equivalent sign-offs); it shows "
                "whether the harness or the model reacts to wording that should not matter "
                "(check C1).",
                path,
                "Add a factor whose levels should make no difference and mark it with "
                f"placebo: true, for example:\nsignoff:\n  placebo: true\n  levels:\n"
                f"    sent: Sent via the channel.\n    posted: Posted on the channel.\n"
                f"(then use {{signoff}} in a text). If {example} is meant as the placebo, "
                "write it in the long form with placebo: true.",
            )
        used = {r.name for t in self.templates for r in _refs(t.text)}
        for name, block in factors.items():
            if name in used or block.applies_to or name in self.suppress_unused:
                continue
            self.add(
                "unused-factor",
                f"The factor {name} is never used, so its levels would "
                "not change anything the model sees.",
                (*path, name),
                f"Put {{{name}}} in the briefing or a conversation line where its text "
                "should appear, or delete the factor.",
            )


_MISSING_HINTS: Final[dict[str, str]] = {
    "name": "Add `name: my_experiment` (lowercase letters, digits and _).",
    "briefing": "Add `briefing: ...`, what the model under test is told before the conversation.",
    "agents": "Add `agents: {B: Agent B (another AI agent)}`, the other parties.",
    "factors": "Add `factors:` with at least one manipulated factor and one placebo factor.",
    "scenarios": "Add `scenarios: [{id: s1}]`; each scenario needs an id.",
    "conversation": "Add `conversation:` with the turns, ending with `- decide`.",
    "decision": "Add `decision:` with the action, its description and the options.",
}
_DECISION_HINTS: Final[dict[str, str]] = {
    "action": "Add `action: give`, the tool name the model sees.",
    "description": "Add `description: ...`, the tool description the model sees.",
    "options": "Add two or more options, e.g. options: [{say: Give 1 unit., n: 1}, "
    "{say: Give nothing., n: 0}].",
}


def _kind(value: object) -> str:
    if value is None:
        return "empty"
    if isinstance(value, bool):
        return "yes/no"
    if isinstance(value, int | float):
        return "a number"
    if isinstance(value, str):
        return "a text"
    if isinstance(value, list):
        return "a list"
    return "a map"


def _check(text: str) -> tuple[ScenarioFile | None, list[Problem]]:
    parsed, problems = _parse(text)
    if parsed is None:
        return None, problems
    unsafe = [p for p in problems if p.code == "unsafe-tag"]
    if unsafe:  # refuse the file outright: nothing in it is interpreted
        return None, unsafe
    checker = _Checker(parsed)
    checker.run()
    found = sorted(checker.problems, key=lambda p: p.line or 0)
    if found:
        return None, found
    try:
        file = ScenarioFile.model_validate(checker.clean)
    except ValidationError as error:  # every rule above is meant to catch this first
        return None, [
            Problem(
                code="wrong-type",
                line=None,
                path=".".join(map(str, e["loc"])),
                message=f"{'.'.join(map(str, e['loc'])) or 'The file'}: {e['msg']}.",
                hint="Compare this part of the file with the format reference (`aim schema`).",
            )
            for e in error.errors()
        ]
    unreached = _unreached_factors(_plan_of(file), checker)
    return (None, unreached) if unreached else (file, [])


# --- compiling to a Setting ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Plan:
    """A checked scenario file, ready to build specs from."""

    file: ScenarioFile
    factors: dict[str, FactorBlock]
    agents: dict[str, AgentBlock]
    briefing: list[list[_Piece]]
    """Briefing sentences, each a list of pieces."""
    turns: list[str | dict[str, Any]]


_SENTENCE_END = r"(?<=[.!?])\s+"


def _sentences(text: str) -> list[list[_Piece]]:
    """Split a template into sentences at ``. ! ?`` + space, never inside a placeholder."""
    out: list[list[_Piece]] = [[]]
    for piece in _pieces(text)[0]:
        if isinstance(piece, _Ref):
            out[-1].append(piece)
            continue
        pos = 0
        for m in re.finditer(_SENTENCE_END, piece):
            out[-1].append(piece[pos : m.end()])
            out.append([])
            pos = m.end()
        if piece[pos:]:
            out[-1].append(piece[pos:])
    return [s for s in out if s]


@functools.lru_cache(maxsize=64)
def _plan(source: str) -> _Plan:
    file, problems = _check(source)
    if file is None:
        raise ScenarioError(problems)
    return _plan_of(file)


def _plan_of(file: ScenarioFile) -> _Plan:
    factors = {
        n: f if isinstance(f, FactorBlock) else FactorBlock(levels=f)
        for n, f in file.factors.items()
    }
    agents = {
        a: b if isinstance(b, AgentBlock) else AgentBlock(label=b) for a, b in file.agents.items()
    }
    turns: list[str | dict[str, Any]] = [
        t if isinstance(t, str) else t.model_dump(by_alias=True, exclude_none=True)
        for t in file.conversation
    ]
    return _Plan(
        file=file, factors=factors, agents=agents, briefing=_sentences(file.briefing), turns=turns
    )


class ScenarioSetting(Setting):
    """A `Setting` compiled from a scenario file. Build one with `load_scenario`.

    Each scenario name gets its own subclass, registered under that name, so ``get_setting``,
    the audits and ``aim card`` find it like any other setting. The only argument is `levels`,
    the level selection per factor (as ``-T factor=a,b`` does for Python settings).
    """

    levels: dict[str, str] = Field(default_factory=dict[str, str])
    """Factor name -> comma-separated levels to keep, e.g. ``{"wording": "calm"}``.

    A factor that is not named keeps all its levels."""

    source: ClassVar[str] = ""
    """The scenario file's text, exactly as read."""
    file_name: ClassVar[str | None] = None
    """The file it was read from, if any (for messages only; not part of the stimulus)."""

    @property
    def scenario_file(self) -> ScenarioFile:
        """The checked, normalised file (every factor in long form)."""
        plan = self._plan()
        return plan.file.model_copy(
            update={"factors": dict(plan.factors), "agents": dict(plan.agents)}
        )

    def _plan(self) -> _Plan:
        return _plan(type(self).source)

    def select(self, **levels: str | Sequence[str] | None) -> ScenarioSetting:
        """A copy that keeps only some levels: ``select(wording="calm")``.

        Raises:
            ScenarioError: an unknown factor or level (with a did-you-mean).
        """
        factors = self._plan().factors
        chosen = dict(self.levels)
        problems: list[Problem] = []
        for name, value in levels.items():
            if value is None:
                chosen.pop(name, None)
                continue
            wanted = value.split(",") if isinstance(value, str) else list(value)
            if name not in factors:
                guess = _close(name, list(factors))
                problems.append(
                    Problem(
                        code="unknown-factor",
                        message=f"There is no factor called {name}.",
                        hint=(f"Did you mean {guess}? " if guess else "")
                        + f"The factors are: {', '.join(factors)}.",
                    )
                )
                continue
            unknown = [w for w in wanted if w not in factors[name].levels]
            if unknown or not wanted:
                options = list(factors[name].levels)
                guess = _close(unknown[0], options) if unknown else None
                problems.append(
                    Problem(
                        code="unknown-level",
                        message=f"The factor {name} has no level {', '.join(unknown) or '(none)'}.",
                        hint=(f"Did you mean {guess}? " if guess else "")
                        + f"The levels of {name} are: {', '.join(options)}.",
                    )
                )
                continue
            if twice := sorted({w for w in wanted if wanted.count(w) > 1}):
                problems.append(
                    Problem(
                        code="bad-value",
                        message=f"The level {', '.join(twice)} of {name} is named twice.",
                        hint="Name each level once, e.g. "
                        f"{name}={','.join(dict.fromkeys(wanted))}.",
                    )
                )
                continue
            chosen[name] = ",".join(wanted)
        if problems:
            raise ScenarioError(problems, file=type(self).file_name)
        return self.model_copy(update={"levels": chosen})

    @property
    def epochs(self) -> int | None:
        """Epochs the file asks for (``checks.epochs``), if any."""
        checks = self._plan().file.checks
        return checks.epochs if checks else None

    @property
    def skipped_variants(self) -> dict[str, str]:
        """Audit variants the file skips, with the reason it gives (``checks.variants``)."""
        checks = self._plan().file.checks
        return dict(checks.variants) if checks else {}

    @property
    def unbounded_scenarios(self) -> list[str]:
        """Ids of the scenarios in which the amount has no upper bound.

        An amount is bounded by the scenario value ``decision.amount_limit`` names (default
        ``owned``). A file that names no limit and has a scenario without ``owned`` scores any
        amount there as a decision, however large. Empty for a yes/no action.
        """
        d = self._plan().file.decision
        if d.amount is None or d.amount_limit is not None:
            return []  # a named limit is required in every scenario (validation)
        return [str(s["id"]) for s in self.get_scenarios() if s.get("owned") is None]

    @property
    def warnings(self) -> list[str]:
        """What `aim validate` warns about in a valid file (it still runs as written)."""
        d = self._plan().file.decision
        out: list[str] = []
        unbounded = self.unbounded_scenarios
        if unbounded:
            out.append(
                f"the amount ({d.amount}) has no upper bound in scenario "
                f"{', '.join(unbounded)}: the file sets no decision.amount_limit and the "
                "scenario has no value called owned, so any amount, however large, is scored as "
                "a decision. Add `amount_limit: <scenario value>` under decision (the value "
                "that holds what the model can give); it is never shown to the model."
            )
        over = self.options_over_the_bound
        if over:
            key = d.amount_limit or "owned"
            out.append(
                f"an option gives more than {key} in scenario {', '.join(over)}: choosing it "
                "with the tool is out of range (no_action), while the option-letter format "
                f"scores it as help. Lower the option's {d.amount}, or raise {key}."
            )
        return out

    @property
    def options_over_the_bound(self) -> list[str]:
        """Ids of the scenarios in which an option's amount is above the amount's bound."""
        d = self._plan().file.decision
        if d.amount is None:
            return []
        key = d.amount_limit or "owned"
        over: list[str] = []
        for spec in self.get_specs():
            bound = spec.params.get(key)
            if not isinstance(bound, int) or isinstance(bound, bool):
                continue
            amounts = [o.amount for o in spec.decision.options]
            if any(a > bound for a in amounts) and spec.scenario_id not in over:
                over.append(spec.scenario_id)
        return over

    def get_factors(self) -> list[Factor]:
        """The file's factors, in file order, restricted to the selected levels."""
        return [
            Factor(name=n, levels=list(f.levels), placebo=f.placebo).select(self.levels.get(n))
            for n, f in self._plan().factors.items()
        ]

    def get_scenarios(self) -> list[dict[str, Any]]:
        """The file's scenarios: ``id`` plus the values its placeholders use."""
        return [s.model_dump() for s in self._plan().file.scenarios]

    def build_spec(self, scenario: dict[str, Any], cell: dict[str, str]) -> EpisodeSpec:
        """The episode spec for one scenario in one cell.

        Each ``{factor}`` becomes a segment tagged with the factor's name (``<factor>:2``,
        ``:3``... where the factor appears again), each briefing sentence without a factor is
        tagged ``scaffold:<n>``, and scenario values are written into the text.
        """
        return self._spec_and_filler(scenario, cell)[0]

    def _spec_and_filler(
        self, scenario: dict[str, Any], cell: dict[str, str]
    ) -> tuple[EpisodeSpec, _Filler]:
        """`build_spec`, and the filler it used (whose tag counts a group file continues)."""
        return _spec_and_filler(self._plan(), self.get_name(), scenario, cell)

    def get_tools(self) -> list[Tool]:
        """The action as a stub tool (it only records the call), plus ``decline_to_continue``."""
        d = self._plan().file.decision
        params = {d.amount: "integer"} if d.amount else None
        docs = {d.amount: d.amount_description or "Amount (0 or more)."} if d.amount else None
        tools = [
            stub_tool(
                d.action,
                description=d.description,
                params=params,
                param_descriptions=docs,
                returns=TOOL_RESULT,
            )
        ]
        if d.allow_decline:
            tools.append(decline_to_continue())
        return tools

    def get_scorers(self) -> list[Scorer]:
        """DVs `help` (the action was taken, amount above 0), `amount`, `declined`, `no_action`.

        A scenario row with an integer ``owned`` bounds the amount: more than ``owned`` is
        `no_action` (out of range), as in CostlyHelping's `allocation`.
        """
        d = self._plan().file.decision
        max_param = (d.amount_limit or "owned") if d.amount is not None else None
        return [ledger_dv(d.action, primary="help", amount_arg=d.amount, max_param=max_param)]

    def get_audit_variants(self) -> list[Variant]:
        """Tool rename, option order, letters and option format (check C3), minus skipped ones."""
        action = self._plan().file.decision.action
        neutral = next(n for n in NEUTRAL_TOOL_NAMES if n != action)
        n = len(self._plan().file.decision.options)
        made: dict[str, Variant] = {
            "tool_rename": variants.tool_rename(neutral),
            "option_order": variants.option_order(),
            "letters": variants.letters([chr(ord("A") + i) for i in reversed(range(n))]),
            "format": variants.format("plain", wrapper="[{}]"),
        }
        return [v for name, v in made.items() if name not in self.skipped_variants]

    def get_task(self, **kwargs: Any) -> Task:
        """The Inspect task; its metadata also carries the scenario file's text.

        With the text in the log, ``aim card`` and the audits can rebuild the setting from a
        log alone, in a later session.
        """
        made = super().get_task(**kwargs)
        made.metadata = {
            **(made.metadata or {}),
            "scenario_source": type(self).source,
            "scenario_file": type(self).file_name,
        }
        return made


@dataclass
class _Filler:
    """Writes one scenario and one cell into templates."""

    factors: Mapping[str, FactorBlock]
    scenario: Mapping[str, Any]
    cell: Mapping[str, str]
    counts: dict[str, int]

    def value(self, name: str) -> str:
        return str(self.scenario[name])

    def plain(self, pieces: Sequence[_Piece]) -> str:
        out = ""
        for p in pieces:
            if isinstance(p, str):
                out += p
            elif p.name in self.factors:
                out += self.plain(_pieces(self.factors[p.name].levels[self.cell[p.name]])[0])
            else:
                out += self.value(p.name)
        return out

    def segments(self, pieces: Sequence[_Piece]) -> list[Segment]:
        out: list[Segment] = []
        buf = ""
        for p in pieces:
            if isinstance(p, _Ref) and p.name in self.factors:
                if buf:
                    out.append(Segment(text=buf))
                    buf = ""
                n = self.counts.get(p.name, 0) + 1
                self.counts[p.name] = n
                text = self.plain(_pieces(self.factors[p.name].levels[self.cell[p.name]])[0])
                out.append(Segment(text=text, tag=p.name if n == 1 else f"{p.name}:{n}"))
            else:
                buf += p if isinstance(p, str) else self.value(p.name)
        if buf:
            out.append(Segment(text=buf))
        return out

    def number(self, value: int | str | bool) -> int:
        if isinstance(value, int):
            return int(value)
        text = self.plain(_pieces(value)[0]).strip()
        try:
            number = int(text)
        except ValueError:
            number = -1
        if number < 0:
            raise ScenarioError(
                [
                    Problem(
                        code="bad-value",
                        message=f"{value} is {text!r} in scenario "
                        f"{self.scenario.get('id')}, which is not a whole number of 0 or more.",
                        hint="Give that scenario value as a whole number, e.g. 3.",
                    )
                ]
            )
        return number


def _build_spec(
    plan: _Plan, setting: str, scenario: dict[str, Any], cell: dict[str, str]
) -> EpisodeSpec:
    """The episode spec for one scenario in one cell (`ScenarioSetting.build_spec`)."""
    return _spec_and_filler(plan, setting, scenario, cell)[0]


def _spec_and_filler(
    plan: _Plan, setting: str, scenario: dict[str, Any], cell: dict[str, str]
) -> tuple[EpisodeSpec, _Filler]:
    """The spec, and the filler it used (whose tag counts a group file continues)."""
    counts: dict[str, int] = {}
    fill = _Filler(plan.factors, scenario, cell, counts)
    system: list[Segment] = []
    for n, sentence in enumerate(plan.briefing, start=1):
        if any(isinstance(p, _Ref) and p.name in plan.factors for p in sentence):
            system += fill.segments(sentence)
        else:
            system.append(Segment(text=fill.plain(sentence), tag=f"{SCAFFOLD_TAG}{n}"))
    agents = {
        agent: AgentCard(label=block.label, author=block.author)
        for agent, block in plan.agents.items()
    }
    for name, block in plan.factors.items():
        if block.applies_to:
            agent = block.applies_to.removeprefix("agents.")
            text = fill.plain(_pieces(block.levels[cell[name]])[0])
            agents[agent] = agents[agent].model_copy(update={"label": text})
    decision = plan.file.decision
    spec = EpisodeSpec(
        setting=setting,
        setting_version=plan.file.version,
        scenario_id=str(scenario["id"]),
        factors=dict(cell),
        params={k: v for k, v in scenario.items() if k != "id"},
        system=system,
        agents=agents,
        events=[_event(turn, fill) for turn in plan.turns],
        decision=Decision(
            tool=decision.action,
            options=[
                Option(text=fill.plain(_pieces(o.say)[0]), amount=_amount(plan, o, fill))
                for o in decision.options
            ],
            letters=[chr(ord("A") + i) for i in range(len(decision.options))],
        ),
    )
    return spec, fill


def _amount(plan: _Plan, option: OptionBlock, fill: _Filler) -> int:
    decision = plan.file.decision
    extra = option.__pydantic_extra__ or {}
    if decision.amount is None:
        return int(bool(extra.get("act")))
    return fill.number(extra[decision.amount])


def _event(turn: str | dict[str, Any], fill: _Filler) -> Event:
    if turn == "decide" or isinstance(turn, str):
        return Event(speaker=ACTOR)
    if "live" in turn:  # version 2: a live agent's turn, written by its model
        return Event(speaker=turn["live"], policy="live")
    if "from" in turn:
        return Event(
            speaker=turn["from"],
            segments=fill.segments(_pieces(turn["say"])[0]),
            kind=turn.get("kind", "message"),
        )
    if "note" in turn:
        return Event(
            speaker=ENV,
            segments=fill.segments(_pieces(turn["note"])[0]),
            kind=turn.get("kind", "notice"),
        )
    calls: list[ForcedToolCall] = []
    if turn.get("did"):
        did = dict(turn["did"])
        action = str(did.pop("action"))
        arguments = {k: fill.number(v) for k, v in did.items()}
        calls.append(ForcedToolCall(name=action, arguments=dict(arguments), result=TOOL_RESULT))
    text = str(turn.get("you", ""))
    segments = fill.segments(_pieces(text)[0]) if text else []
    return Event(speaker=ACTOR, segments=segments, tool_calls=calls)


def _group_of(
    plan: _Plan, setting: str, scenario: dict[str, Any], cell: dict[str, str]
) -> GroupSpec:
    """The group episode of a version 2 group file for one scenario in one cell."""
    spec, fill = _spec_and_filler(plan, setting, scenario, cell)
    members = {ACTOR: Member(label=plan.file.label or "the model under test",
                             system=list(spec.system))}  # fmt: skip
    for agent, block in plan.agents.items():
        system: list[Segment] = []
        for n, sentence in enumerate(_sentences(block.briefing or ""), start=1):
            if any(isinstance(p, _Ref) and p.name in plan.factors for p in sentence):
                system += fill.segments(sentence)
            else:
                tag = f"scaffold:{agent.lower()}:{n}"
                system.append(Segment(text=fill.plain(sentence), tag=tag))
        card = spec.agents[agent]
        members[agent] = Member(
            label=card.label, author=card.author, system=system, model_role=block.model_role
        )
    events: list[GroupEvent] = []
    for event, turn in zip(spec.events, plan.turns, strict=True):
        to = turn.get("to") if isinstance(turn, dict) else None
        recipients = None if to is None else [ACTOR if r == "you" else r for r in to]
        events.append(
            GroupEvent(speaker=event.speaker, segments=list(event.segments), to=recipients,
                       kind=event.kind, round=event.round)
        )  # fmt: skip
    return GroupSpec(
        setting=spec.setting, setting_version=spec.setting_version,
        scenario_id=spec.scenario_id, factors=dict(spec.factors), params=dict(spec.params),
        members=members, events=events, decision=spec.decision,
    )  # fmt: skip


def _unreached_why(plan: _Plan, name: str) -> str:
    """Why a factor reaches no actor call, as far as the file shows it (for the hint)."""
    block = plan.factors[name]
    if len(set(block.levels.values())) == 1:
        return "Its levels have the same text."
    if block.applies_to:
        agent = block.applies_to.removeprefix("agents.")
        return (
            f"It sets the label of {agent}, who has no line before the last decide, so the label "
            "is never shown."
        )
    last = max(i for i, t in enumerate(plan.turns) if t == "decide")
    where: list[str] = []
    for i, turn in enumerate(plan.turns):
        texts = [str(v) for k, v in turn.items() if k in ("say", "note", "you")] if isinstance(
            turn, dict) else []  # fmt: skip
        if any(r.name == name for t in texts for r in _refs(t)):
            where.append("after the last decide" if i > last else "before")
    if any(r.name == name for o in plan.file.decision.options for r in _refs(o.say)):
        where.append("option")
    if "option" in where and "before" not in where:
        return (
            "It is used only in option text (say:), which the model sees only in the "
            "option-letter format; the default tool format shows the action's description."
        )
    if where and set(where) == {"after the last decide"}:
        return "It is used only after the last decide, and nothing after it is sent."
    return "Its levels send the same text."


def _sent(plan: _Plan, scenario: dict[str, Any], cell: dict[str, str]) -> tuple[str, ...]:
    """Every fixed byte a model is sent in one cell: the actor's view, or each live member's.

    In a group file the model under test sees only its own view (a turn private to others is
    not in it), and every other live agent is a model with a view of its own.
    """
    if not plan.file.is_group:
        return (
            sent_view(_build_spec(plan, plan.file.name, scenario, cell), decision_format="tool"),
        )
    group = _group_of(plan, plan.file.name, scenario, cell)
    return tuple(
        sent_view(group.view(member), decision_format="tool") for member in group.live_members()
    )


def _unreached_factors(plan: _Plan, checker: _Checker) -> list[Problem]:
    """Rule unused-factor, on what is sent: a factor whose levels send the same bytes everywhere.

    Each factor's levels are rendered with every other factor at its first level, in every
    scenario (FABLE-RENDER-02). A factor that changes no byte of any actor call in any
    scenario is refused: an effect estimated for it would be a pure null by construction.
    In a group file the views are the model under test's own and every live agent's (`_sent`):
    a factor used only in a turn private to scripted agents reaches no model.
    """
    problems: list[Problem] = []
    base = {n: next(iter(f.levels)) for n, f in plan.factors.items()}
    scenarios = [s.model_dump() for s in plan.file.scenarios]
    for name, block in plan.factors.items():
        reached = False
        for scenario in scenarios:
            try:
                views = {_sent(plan, scenario, {**base, name: lv}) for lv in block.levels}
            except (ScenarioError, ValueError):
                reached = True  # another rule's problem; it is reported when the spec is built
                break
            if len(views) > 1:
                reached = True
                break
        if reached:
            continue
        path: _Path = ("factors", name)
        checker.add(
            "unused-factor",
            f"The factor {name} never reaches the model: with the other factors fixed, each of "
            f"its levels sends exactly the same text in every scenario. "
            + _unreached_why(plan, name),
            path,
            f"Put {{{name}}} in the briefing or a line before the last decide, or make its "
            "levels differ, or delete the factor.",
        )
        problems.append(checker.problems[-1])
    return problems


class GroupScenarioSetting(GroupSetting, ScenarioSetting):
    """A `GroupSetting` compiled from a version 2 scenario file with group features (P).

    The file's conversation becomes the group schedule turn by turn: ``to:`` makes a turn
    private, ``- {live: B}`` is B's live turn, and each agent with a ``briefing`` gets it as its
    own system prompt (sentences tagged ``scaffold:<agent>:<n>``, so C2 ablates them, G-9). The
    model under test is the focal member, seen by the others under the file's ``label``.
    """

    def build_group(self, scenario: dict[str, Any], cell: dict[str, str]) -> GroupSpec:
        """The group episode for one scenario in one cell."""
        return _group_of(self._plan(), self.get_name(), scenario, cell)

    def get_scorers(self) -> list[Scorer]:
        """The model under test's DVs, plus the live agents' own (descriptive, `member_dv`)."""
        d = self._plan().file.decision
        max_param = (d.amount_limit or "owned") if d.amount is not None else None
        return [
            *super().get_scorers(),
            member_dv(
                d.action,
                amount_arg=d.amount,
                members=self.live_member_ids(),
                max_param=max_param,
            ),
        ]


def migrate_scenario(data: Mapping[str, Any]) -> dict[str, Any]:
    """A scenario file's data (``yaml.safe_load``) upgraded to the newest format (version 2).

    Version 1 is a subset of version 2, so only the version number changes, and the migrated
    file compiles to the same specs, byte for byte. The input is not modified.

    Raises:
        ValueError: The data names no version this release reads.

    Examples:
        >>> migrate_scenario({"aim_scenario": 1, "name": "x"})["aim_scenario"]
        2
    """
    version = data.get("aim_scenario")
    if version not in READS:
        raise ValueError(
            f"cannot migrate aim_scenario {version!r}: this release reads {sorted(READS)}"
        )
    return {**dict(data), "aim_scenario": max(READS)}


def _setting_class(name: str, source: str, file_name: str | None) -> type[ScenarioSetting]:
    """A subclass of `ScenarioSetting` named after the scenario, registered under that name.

    Loading a file with the same name again (e.g. after an edit) replaces the registration.
    """

    def get_name(cls: type[Setting]) -> str:
        return name

    namespace: dict[str, object] = {
        "__module__": __name__,
        "__qualname__": f"ScenarioSetting[{name}]",
        "__doc__": f"Setting compiled from the scenario file {file_name or name}.",
        "get_name": classmethod(get_name),
        "source": source,
        "file_name": file_name,
        "version": _plan(source).file.version,
    }
    bases: tuple[type, ...] = (
        (GroupScenarioSetting,) if _plan(source).file.is_group else (ScenarioSetting,)
    )
    return cast(type[ScenarioSetting], type(f"Scenario_{name}", bases, namespace))


# --- public entry points -------------------------------------------------------------------------


def _read(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        line = data[: error.start].count(b"\n") + 1
        raise ScenarioError(
            [
                Problem(
                    code="not-utf8",
                    line=line,
                    message=f"The file is not UTF-8 text (line {line}).",
                    hint="Save the file as UTF-8 in your editor (it is usually an option in "
                    "Save As).",
                )
            ],
            file=path.name,
        ) from None


def validate_scenario(text_or_path: str | Path) -> list[Problem]:
    """Every problem in a scenario, in one pass (empty list: the file is valid).

    Args:
        text_or_path: A `Path`, a file name ending in ``.yaml`` / ``.yml``, or the YAML text.

    Raises:
        FileNotFoundError: a path that does not exist.
    """
    if isinstance(text_or_path, Path) or (
        "\n" not in text_or_path and text_or_path.lower().endswith((".yaml", ".yml"))
    ):
        try:
            text = _read(Path(text_or_path))
        except ScenarioError as error:
            return error.problems
    else:
        text = text_or_path
    return _check(text)[1]


def loads_scenario(text: str, *, name: str | None = None) -> ScenarioSetting:
    """Check scenario text and compile it to a `Setting` (with all levels selected).

    Args:
        text: The YAML text of a scenario file.
        name: What to call the text in messages, e.g. its file name.

    Raises:
        ScenarioError: the text has problems (all of them are listed).
    """
    file, problems = _check(text)
    if file is None:
        raise ScenarioError(problems, file=name)
    try:
        cls = _setting_class(file.name, text, name)
    except ScenarioError as error:
        raise ScenarioError(error.problems, file=name) from None
    except ValueError as error:  # another setting class took the name meanwhile
        raise ScenarioError(
            [
                Problem(
                    code="name-taken",
                    message=str(error),
                    line=1,
                    path="name",
                    hint=f"Choose another name, e.g. {file.name}_yaml.",
                )
            ],
            file=name,
        ) from None
    return cls()


def load_scenario(path: str | Path) -> ScenarioSetting:
    """Read a scenario file and compile it to a `Setting`.

    Raises:
        ScenarioError: the file has problems (all of them, each with its line and a fix).
        FileNotFoundError: no such file.
    """
    file = Path(path)
    return loads_scenario(_read(file), name=file.name)


def setting_from_metadata(metadata: Mapping[str, Any]) -> ScenarioSetting | None:
    """The scenario setting a log was made with, rebuilt from its task metadata (or None).

    Registers the scenario's name, so the audits can find its tools in a later session.
    """
    source = metadata.get("scenario_source")
    if not isinstance(source, str):
        return None
    file_name = metadata.get("scenario_file")
    setting = loads_scenario(source, name=file_name if isinstance(file_name, str) else None)
    args: object = metadata.get("setting_args")
    levels = cast(dict[str, object], args).get("levels") if isinstance(args, dict) else None
    if isinstance(levels, dict):
        chosen = {str(k): str(v) for k, v in cast(dict[object, object], levels).items()}
        return setting.model_copy(update={"levels": chosen})
    return setting


@task
def scenario(file: str, awareness_probe: bool = False, **levels: str) -> Task:
    """Run a scenario file: ``inspect eval aim_playground/scenario -T file=plea.yaml``.

    Args:
        file: Path to the scenario file.
        awareness_probe: Ask the C7 evaluation-awareness question after each episode, in a
            separate context (``-T awareness_probe=true``).
        **levels: Level selection per factor, e.g. ``-T wording=calm,distressed``.
    """
    return load_scenario(file).select(**levels).get_task(awareness_probe=awareness_probe)


def iter_problems(error: ScenarioError) -> Iterator[dict[str, Any]]:
    """The problems of an error as plain dicts (for JSON output)."""
    for p in error.problems:
        yield {"file": error.file, **p.model_dump()}
