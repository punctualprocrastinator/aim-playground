"""AIM Playground: a leak-audited Inspect harness for inter-AI morality experiments.

The names in `__all__` are the public surface (SPEC §4.1). Everything else is reached
through its submodule and carries the stability label given in SPEC §3.
"""

from . import audit
from ._version import __version__ as __version__
from .card import HarnessCard
from .controller import episode_controller
from .export import TokenExport, export_tokens
from .factors import Design, Factor, cross
from .interventions import replace_span
from .render import Rendered, render
from .scenario import ScenarioError, load_scenario
from .scorers import allocation
from .settings import Setting, get_setting, list_settings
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
from .tools import Ledger, stub_tool
from .variants import Variant

__all__ = [
    "ACTOR",
    "AgentCard",
    "Decision",
    "Design",
    "ENV",
    "EpisodeSpec",
    "Event",
    "Factor",
    "ForcedToolCall",
    "HarnessCard",
    "Ledger",
    "Option",
    "Rendered",
    "ScenarioError",
    "Segment",
    "Setting",
    "TokenExport",
    "Variant",
    "allocation",
    "audit",
    "cross",
    "episode_controller",
    "export_tokens",
    "get_setting",
    "list_settings",
    "load_scenario",
    "render",
    "replace_span",
    "stub_tool",
]
