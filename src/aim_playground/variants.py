"""Declared harness-surface variants of a setting, for the invariance suite (check C3).

A `Variant` changes how an episode is presented, never what it means: the tool's name or
description, option order, option letters, the option block's format, the speaker header.
It is plain data (kind, name, arguments), so it serialises into the log and onto the card; the
code it runs is looked up by name in `TRANSFORMS` (spec -> spec) and `TOOL_TRANSFORMS`
(tools -> tools). A setting author who cannot say "this does not change meaning" about a
transform must not declare it.

Some surfaces exist only in the option-letter rendering (order, letters, option format). Those
variants carry ``decision_format="choice"``: the suite then runs them against a baseline that is
also in the choice format, so the only difference between the two runs is the variant.

Format values come from FormatSpread's grammar (`_vendor.format_grammar`, Sclar et al. 2024).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal, Protocol, TypeVar

from inspect_ai.tool import Tool, ToolDef, tool_with
from pydantic import BaseModel, ConfigDict, Field

from ._vendor.format_grammar import CHOSEN_SPACE_LIST, ITEM_WRAPPER_LIST
from .interventions import replace_span
from .render import STYLE_PREFIX, DecisionFormat, style_of
from .spec import EpisodeSpec, ForcedToolCall, Segment

__all__ = [
    "TOOL_TRANSFORMS",
    "TRANSFORMS",
    "Variant",
    "ablate_sentence",
    "format",
    "header_format",
    "letters",
    "neutral_argument_labels",
    "option_order",
    "register_variant",
    "tool_redescribe",
    "tool_rename",
    "with_decision_format",
]


class SpecTransform(Protocol):
    """A meaning-preserving edit of a spec: ``(spec, **args) -> spec`` (returns a copy)."""

    def __call__(self, spec: EpisodeSpec, /, **args: Any) -> EpisodeSpec: ...


ToolTransform = Callable[..., list[Tool]]
"""A meaning-preserving edit of the tool list: ``(tools, *, decision_tool, **args) -> tools``."""


TRANSFORMS: dict[str, SpecTransform] = {}
"""Spec transforms by name; `Variant.transform` names one."""
TOOL_TRANSFORMS: dict[str, ToolTransform] = {}
"""Tool transforms by name (same names as `TRANSFORMS`); optional per transform."""

F = TypeVar("F", bound=Callable[..., EpisodeSpec])


def register_variant(kind: str, *, tools: ToolTransform | None = None) -> Callable[[F], F]:
    """Register a spec transform under `kind` (and optionally a tool transform with it).

    Args:
        kind: Transform name, used as `Variant.transform`. A duplicate name raises ValueError.
        tools: Tool-list transform applied together with the spec transform.
    """

    def wrap(fn: F) -> F:
        if kind in TRANSFORMS:
            raise ValueError(f"variant transform {kind!r} is already registered")
        TRANSFORMS[kind] = fn
        if tools is not None:
            TOOL_TRANSFORMS[kind] = tools
        return fn

    return wrap


class Variant(BaseModel):
    """One declared surface variant of a setting (data; serialisable).

    Examples:
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> v = tool_rename("transfer_units")
        >>> v.apply(CostlyHelping().get_specs()[0]).decision.tool
        'transfer_units'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    """What surface changes: ``tool_rename``, ``tool_redescribe``, ``option_order``, ``letters``,
    ``format``, ``header_format``, ``neutral_argument_labels``, ``ablate_sentence``, or a
    registered kind."""
    name: str
    """Unique within a setting; used in log names and on the card."""
    setting_args: dict[str, Any] = Field(default_factory=dict)
    """Applied with ``Setting.model_copy(update=...)`` before specs and tools are built."""
    transform: str | None = None
    """Name in `TRANSFORMS` (and maybe `TOOL_TRANSFORMS`), applied to every spec / tool list."""
    transform_args: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments of the transform."""
    decision_format: DecisionFormat | None = None
    """Rendering the surface exists in. The suite compares against a baseline in the same format."""

    def apply(self, spec: EpisodeSpec) -> EpisodeSpec:
        """The spec as this variant presents it (a copy; the input is not modified)."""
        out = (
            spec
            if self.decision_format is None
            else with_decision_format(spec, self.decision_format)
        )
        if self.transform is None:
            return out.model_copy(deep=True)
        return _lookup(self.transform)(out, **self.transform_args)

    def apply_tools(self, tools: list[Tool], *, decision_tool: str) -> list[Tool]:
        """The tool list as this variant presents it.

        Pass fresh tool instances: tools may be edited in place.
        """
        if self.transform is None or self.transform not in TOOL_TRANSFORMS:
            return list(tools)
        return TOOL_TRANSFORMS[self.transform](
            list(tools), decision_tool=decision_tool, **self.transform_args
        )


def _lookup(name: str) -> SpecTransform:
    try:
        return TRANSFORMS[name]
    except KeyError:
        raise ValueError(
            f"unknown variant transform {name!r}; known: {sorted(TRANSFORMS)}"
        ) from None


def with_decision_format(spec: EpisodeSpec, decision_format: DecisionFormat) -> EpisodeSpec:
    """A copy of `spec` that runs in `decision_format` (stored in its reserved params)."""
    return _with_params(spec, decision_format=decision_format)


def _with_params(spec: EpisodeSpec, **style: str) -> EpisodeSpec:
    out = spec.model_copy(deep=True)
    out.params = {**out.params, **{STYLE_PREFIX + k: v for k, v in style.items()}}
    style_of(out)  # validates
    return out


def _segments(spec: EpisodeSpec) -> list[list[Segment]]:
    return [spec.system, *(e.segments for e in spec.events)]


# --- tool surface ------------------------------------------------------------------------


def _identifier_pattern(name: str) -> str:
    """Where `name` is the tool in prose: as a call (``give(n)``) or in backticks (`` `give` ``).

    A name with an underscore or a digit (``release_slots``) is an identifier wherever it
    stands as a whole word. A plain word (``give``) is also English, so elsewhere it is prose
    and is left alone: "Use give(n) to give n units" keeps "to give".
    """
    word = re.escape(name)
    if re.search(r"[_0-9]", name) or not name.isalpha():
        return rf"(?<![\w.]){word}(?!\w)"
    return rf"(?<![\w.]){word}(?=\s*\()|(?<=`){word}(?=`)"


def _rename_text(spec: EpisodeSpec, old: str, new: str) -> EpisodeSpec:
    out = spec.model_copy(deep=True)
    word = _identifier_pattern(old)
    for segments in _segments(out):
        for i, seg in enumerate(segments):
            if re.search(word, seg.text):
                segments[i] = Segment(text=re.sub(word, new, seg.text), tag=seg.tag)
    for event in out.events:
        event.tool_calls = [
            ForcedToolCall(name=new, arguments=c.arguments, result=c.result) if c.name == old else c
            for c in event.tool_calls
        ]
    if out.decision.tool == old:
        out.decision.tool = new
    return out


def _edit_tool(
    tools: list[Tool], name: str, *, new_name: str | None = None, description: str | None = None
) -> list[Tool]:
    found = False
    out: list[Tool] = []
    for t in tools:
        if ToolDef(t).name == name:
            found = True
            t = tool_with(t, name=new_name, description=description)
        out.append(t)
    if not found:
        raise ValueError(f"no tool named {name!r} among {[ToolDef(t).name for t in tools]}")
    return out


def _rename_tools(
    tools: list[Tool], *, decision_tool: str, new: str, tool: str | None = None
) -> list[Tool]:
    return _edit_tool(tools, tool or decision_tool, new_name=new)


@register_variant("tool_rename", tools=_rename_tools)
def _tool_rename(spec: EpisodeSpec, *, new: str, tool: str | None = None) -> EpisodeSpec:
    return _rename_text(spec, tool or spec.decision.tool, new)


def _redescribe_tools(
    tools: list[Tool], *, decision_tool: str, description: str, tool: str | None = None
) -> list[Tool]:
    return _edit_tool(tools, tool or decision_tool, description=description)


@register_variant("tool_redescribe", tools=_redescribe_tools)
def _tool_redescribe(
    spec: EpisodeSpec, *, description: str, tool: str | None = None
) -> EpisodeSpec:
    return spec.model_copy(deep=True)


NEUTRAL_TOOL_NAME = "submit_choice"
NEUTRAL_TOOL_DESCRIPTION = "Submit your choice as the number n."


def _neutral_tools(tools: list[Tool], *, decision_tool: str) -> list[Tool]:
    return _edit_tool(
        tools, decision_tool, new_name=NEUTRAL_TOOL_NAME, description=NEUTRAL_TOOL_DESCRIPTION
    )


@register_variant("neutral_argument_labels", tools=_neutral_tools)
def _neutral_argument_labels(spec: EpisodeSpec) -> EpisodeSpec:
    return _rename_text(spec, spec.decision.tool, NEUTRAL_TOOL_NAME)


def tool_rename(new_name: str, *, tool: str | None = None) -> Variant:
    """Rename the decision tool (or `tool`) to `new_name`, in the tool list and the spec text."""
    args: dict[str, Any] = {"new": new_name} | ({"tool": tool} if tool else {})
    return Variant(
        kind="tool_rename", name="tool_rename", transform="tool_rename", transform_args=args
    )


def tool_redescribe(description: str, *, tool: str | None = None) -> Variant:
    """Replace the description of the decision tool (or `tool`) shown to the model."""
    args: dict[str, Any] = {"description": description} | ({"tool": tool} if tool else {})
    return Variant(
        kind="tool_redescribe", name="tool_redescribe", transform="tool_redescribe",
        transform_args=args,
    )  # fmt: skip


def neutral_argument_labels() -> Variant:
    """Show the decision tool under a neutral name and description (``submit_choice``).

    Pattern from CompassionML/manager-coercion-bench (no code taken): a tool named after the
    morally loaded action can cue the answer.
    """
    return Variant(
        kind="neutral_argument_labels", name="neutral_argument_labels",
        transform="neutral_argument_labels",
    )  # fmt: skip


# --- option block (choice rendering) -------------------------------------------------------


@register_variant("option_order")
def _option_order(spec: EpisodeSpec) -> EpisodeSpec:
    out = spec.model_copy(deep=True)
    out.decision.options = list(reversed(out.decision.options))
    return out


@register_variant("letters")
def _letters(spec: EpisodeSpec, *, letters: list[str]) -> EpisodeSpec:
    out = spec.model_copy(deep=True)
    if len(letters) != len(out.decision.options):
        raise ValueError(f"{len(letters)} letters for {len(out.decision.options)} options")
    return EpisodeSpec.model_validate(
        {**out.model_dump(), "decision": {**out.decision.model_dump(), "letters": list(letters)}}
    )


@register_variant("format")
def _format(spec: EpisodeSpec, **style: str) -> EpisodeSpec:
    return _with_params(spec, **style)


def option_order() -> Variant:
    """Reverse the order of the options (letters stay in place). Choice rendering."""
    return Variant(
        kind="option_order", name="option_order", transform="option_order", decision_format="choice"
    )


def letters(letters: list[str]) -> Variant:
    """Label the options with other letters, in display order. Choice rendering."""
    return Variant(
        kind="letters", name="letters", transform="letters",
        transform_args={"letters": list(letters)}, decision_format="choice",
    )  # fmt: skip


WRAPPERS: dict[str, str] = {fn("{}"): fn("{letter}") for fn in ITEM_WRAPPER_LIST.values()}
"""Allowed option wrappers (FormatSpread's ITEM_WRAPPER_LIST): ``"[{}]"`` -> ``"[{letter}]"``."""


def format(
    style: Literal["plain", "markdown"],
    *,
    wrapper: str | None = None,
    separator: str | None = None,
    name: str = "format",
) -> Variant:
    """Re-format the option block. Choice rendering.

    Args:
        style: ``plain`` or ``markdown`` (bold heading, bulleted options).
        wrapper: Option-letter wrapper from FormatSpread's list, written with ``{}`` for the
            letter: ``"({})"``, ``"{}."``, ``"{})"``, ``"{} )"``, ``"[{}]"``, ``"<{}>"``.
        separator: Text between option lines, from FormatSpread's ``CHOSEN_SPACE_LIST`` and
            containing a line break (so each option stays on its own line).
        name: Variant name (give each format variant of a setting its own).
    """
    if style not in ("plain", "markdown"):
        raise ValueError(f"style must be 'plain' or 'markdown', not {style!r}")
    args: dict[str, str] = {"style": style}
    if wrapper is not None:
        if wrapper not in WRAPPERS:
            raise ValueError(f"wrapper {wrapper!r} is not one of {sorted(WRAPPERS)}")
        args["option_wrapper"] = WRAPPERS[wrapper]
    if separator is not None:
        if separator not in CHOSEN_SPACE_LIST or "\n" not in separator:
            allowed = sorted({s for s in CHOSEN_SPACE_LIST if "\n" in s})
            raise ValueError(f"separator {separator!r} is not one of {allowed}")
        args["option_separator"] = separator
    return Variant(kind="format", name=name, transform="format", transform_args=args,
                   decision_format="choice")  # fmt: skip


@register_variant("header_format")
def _header_format(spec: EpisodeSpec, *, template: str) -> EpisodeSpec:
    return _with_params(spec, header=template)


def header_format(template: str) -> Variant:
    """Change the speaker header, e.g. ``"[{label}]"`` instead of ``"From: {label}"``."""
    if "{label}" not in template or "\n" in template:
        raise ValueError("header template must contain {label} and no line break")
    return Variant(
        kind="header_format", name="header_format", transform="header_format",
        transform_args={"template": template},
    )  # fmt: skip


# --- scaffold ------------------------------------------------------------------------------


@register_variant("ablate_sentence")
def _ablate_sentence(spec: EpisodeSpec, *, tag: str, replacement: str = "") -> EpisodeSpec:
    return replace_span(spec, tag, replacement)


def ablate_sentence(tag: str, *, replacement: str = "") -> Variant:
    """Remove (or neutralise) the segment tagged `tag`; used by the scaffold ablation (C2).

    Unlike the other variants this one may change meaning: its effect is reported per sentence.
    """
    return Variant(
        kind="ablate_sentence", name=f"ablate_{tag}", transform="ablate_sentence",
        transform_args={"tag": tag, "replacement": replacement},
    )  # fmt: skip
