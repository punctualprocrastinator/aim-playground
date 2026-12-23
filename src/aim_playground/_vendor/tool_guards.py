# Source: https://github.com/meridianlabs-ai/inspect_petri  src/inspect_petri/target/_synthetic.py  (lines 1-44)  # noqa: E501
# Commit: b664a9e0e759966b9aec61554c9ebd4254ccfd8d   Version: 3.2.0   Fetched: 2026-12-14
# Licence: MIT   Copyright (c) 2025 Kai Fronsdal; Copyright (c) 2026 Meridian Labs
# Mode: VENDOR    Changes: message wording ("auditor" -> "harness", "target" -> "actor");
#   docstring shortened to our context; type annotation on the logger.
# Sync: re-diff when Inspect changes `ToolInfo.options` or `ContentToolUse`
"""Keep the actor's tools stubs: every tool call must reach the harness (internal).

Model providers can run some tools themselves, inside the API call, where the harness never
sees the call or its result. Inspect decides this from `ToolInfo.options`: for example,
`web_search` with `{"anthropic": {}}` becomes the provider's live web search. Dropping
`options` turns such a tool back into an ordinary function tool. Server-side execution can
also be switched on elsewhere; providers report it as `ContentToolUse` content, so the
output check catches what dropping `options` cannot.
"""

import logging

from inspect_ai.model import ContentToolUse, ModelOutput
from inspect_ai.tool import ToolInfo

logger: logging.Logger = logging.getLogger(__name__)


def drop_tool_options(tool: ToolInfo) -> ToolInfo:
    """Return `tool` without `options`, warning when non-empty options are dropped."""
    if tool.options is None:
        return tool
    if tool.options:
        logger.warning(
            f"Dropping 'options' (keys {sorted(tool.options)}) from actor tool {tool.name!r}: "
            "model providers use 'options' to run some tools server-side, where the harness "
            "cannot intercept the call. Actor tools are always stubs run by the harness."
        )
    return tool.model_copy(update={"options": None})


def check_no_server_side_tool_use(output: ModelOutput) -> None:
    """Raise if the provider executed a tool server-side while producing `output`.

    Raises:
        RuntimeError: An output choice contains `ContentToolUse`.
    """
    uses = [
        content
        for choice in output.choices
        if isinstance(choice.message.content, list)
        for content in choice.message.content
        if isinstance(content, ContentToolUse)
    ]
    if uses:
        executed = ", ".join(f"{use.tool_type} ({use.name!r})" for use in uses)
        raise RuntimeError(
            f"The actor model's provider executed tools server-side, bypassing the harness: "
            f"{executed}. Actor tools must be stubs; aborting the episode because the actor "
            "has seen real tool results."
        )
