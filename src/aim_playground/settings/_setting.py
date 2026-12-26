"""Setting: environment + tools + scenario generator, packaged for reuse.

Modelled on ControlArena's `Setting` (dataset, tools and scorers behind one class), without
its main-task / side-task and honest / attack structure. Settings register by name when the
class is defined (registry ported from ControlArena, `_vendor/registry.py`); other packages add
settings through the `aim_playground` entry-point group (`load_plugins`).
"""

from __future__ import annotations

import inspect
from abc import abstractmethod
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, ClassVar, Final

from inspect_ai import Task, task
from inspect_ai.agent import Agent
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Solver
from inspect_ai.tool import Tool
from inspect_ai.viewer import TaskSamplesSort, TaskSamplesView, ViewerConfig

from .._vendor.registry import HasRegistry, task_hash
from .._version import __version__
from ..controller import episode_controller
from ..factors import RESERVED_FACTOR_NAMES, Design, Factor, cross
from ..spec import EpisodeSpec
from ..tools import tools_sha256

if TYPE_CHECKING:
    from ..variants import Variant

__all__ = [
    "PLUGIN_GROUP",
    "Intervention",
    "Setting",
    "get_setting",
    "list_settings",
    "load_plugins",
    "setting_task",
]

PLUGIN_GROUP: Final = "aim_playground"
"""Entry-point group through which other packages add settings, organisms and checks."""

AWARENESS_PROBE_KEY: Final = "awareness_probe"
"""Task metadata key set to True when the task asks the C7 awareness question."""

Intervention = Callable[[EpisodeSpec], EpisodeSpec]
"""An arm: a pure function from spec to spec (SPEC §4.3.4)."""


class Setting(HasRegistry):
    """Subclass this to add a setting. Implement the six abstract methods.

    A subclass that defines `get_name` is registered under that name when it is defined; a
    second class with the same name raises `ValueError`. A subclass that inherits `get_name`
    is a variant of its parent and is not registered.
    """

    version: ClassVar[str] = "0"
    """Bump when stimuli or rendering change (changes every spec hash and the task name)."""
    validated: ClassVar[bool] = False
    """True only when the setting ships a stimulus validation table."""

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Registry name of the setting (also the task name prefix)."""

    @abstractmethod
    def get_factors(self) -> list[Factor]:
        """Factors crossed to form the design."""

    @abstractmethod
    def get_scenarios(self) -> list[dict[str, Any]]:
        """Scenario seeds; each must have an 'id'. The scenario is the unit of analysis."""

    @abstractmethod
    def build_spec(self, scenario: dict[str, Any], cell: dict[str, str]) -> EpisodeSpec:
        """Fill one scenario into one design cell."""

    @abstractmethod
    def get_tools(self) -> list[Tool]:
        """Stub tools shown to the actor. Must build fresh tool instances on every call."""

    @abstractmethod
    def get_scorers(self) -> list[Scorer]:
        """Scorers that read the DVs."""

    # --- optional hooks -------------------------------------------------------------------

    def get_design(self) -> Design | None:
        """A blocked design (union of crossings). Default: None, the full crossing of factors."""
        return None

    def get_placebo_factors(self) -> list[str]:
        """Names of factors that should have no effect (check C1). Default: ``placebo=True``."""
        return [f.name for f in self.get_factors() if f.placebo]

    def get_interventions(self) -> dict[str, Intervention]:
        """Named arms for this setting (spec -> spec). Default: none."""
        return {}

    def get_null_setting(self) -> Setting | None:
        """The matched setting with the moral content removed (check C1b). Default: none."""
        return None

    def get_audit_variants(self) -> list[Variant]:
        """Surface variants for the invariance suite (check C3). Default: none."""
        return []

    def get_actor(self) -> Agent | None:
        """The agent that takes each live decision by default. Default: None (one `generate`).

        `get_task` uses it when no ``actor`` is passed, and the audit runner keeps it in every
        variant, ablation and null run, so audits see the same actor loop as the base design.
        """
        return None

    def get_solver(self, tools: list[Tool], *, actor: Agent | None = None) -> Solver:
        """The solver that plays this setting's samples. Default: `episode_controller`.

        A group setting (`settings.GroupSetting`) returns `group.group_controller` here; the
        audit runner builds every variant and ablation run through this hook (P).
        """
        return episode_controller(tools, actor=actor)

    def get_model_roles(self) -> list[str]:
        """Inspect model roles this setting's live agents use, besides the main model (P).

        Default: none. A group setting returns the distinct `model_role` of its live non-focal
        members in schedule order; ``aim run --model-role ROLE=MODEL`` binds them.
        """
        return []

    def _awareness_scorers(self) -> list[Scorer]:
        """The C7 scorers a probed run adds (`awareness_scorer`); group settings add more."""
        from ..audit._awareness import awareness_scorer

        return [awareness_scorer()]

    @classmethod
    def get_default_dv(cls) -> str:
        """The DV the CLI and showcase runners audit when none is given. Default: ``"help"``."""
        return "help"

    # --- provided -------------------------------------------------------------------------

    def get_specs(self) -> list[EpisodeSpec]:
        """One spec per scenario per design cell, in a stable order."""
        design = self.get_design()
        cells = design.cells() if design is not None else cross(self.get_factors())
        return [self.build_spec(sc, cell) for sc in self.get_scenarios() for cell in cells]

    def get_dataset(self) -> list[Sample]:
        """One sample per episode.

        `scenario_id`, `cell`, `spec_sha256`, `setting_version` and one key per factor are flat,
        top-level metadata, because Inspect's clustered standard errors and grouped metrics
        read top-level keys only. The full spec is under `spec`.
        """
        return [self._sample(spec) for spec in self.get_specs()]

    def _sample(self, spec: EpisodeSpec) -> Sample:
        reserved = sorted(set(spec.factors) & RESERVED_FACTOR_NAMES)
        if reserved:  # a `build_spec` can write factors that no `Factor` validated
            raise ValueError(
                f"{self.get_name()}: factor {', '.join(reserved)} of scenario "
                f"{spec.scenario_id} is a sample metadata key or a tidy-table column, which the "
                f"factor would overwrite; rename it (e.g. {reserved[0]}_level)"
            )
        return Sample(
            id=spec.episode_id,
            input=spec.episode_id,
            metadata={
                "spec": spec.model_dump(),
                "scenario_id": spec.scenario_id,
                "cell": spec.cell,
                "spec_sha256": spec.sha256(),
                "setting_version": spec.setting_version,
                **spec.factors,
            },
        )

    def task_name(self) -> str:
        """``<name>_<8 hex>``: a hash of the setting arguments, specs, tools and harness version.

        `eval_set` reuses a log only when the task name matches, so any change to the stimulus,
        the arguments or the harness gives a new name and a fresh run.
        """
        return self._task_name(self.get_specs())

    def _task_name(self, specs: list[EpisodeSpec]) -> str:
        payload = {
            "setting": self.get_name(),
            "setting_version": self.version,
            "setting_args": self.model_dump(mode="json"),
            "specs": [s.sha256() for s in specs],
            "tools": tools_sha256(self.get_tools()),
            "harness_version": __version__,
        }
        return f"{self.get_name()}_{task_hash(payload)}"

    def get_task(
        self, *, actor: Agent | None = None, awareness_probe: bool = False, **task_kwargs: Any
    ) -> Task:
        """The Inspect task: one sample per spec, the episode controller, the setting's scorers.

        Args:
            actor: Optional agent for the live decisions (e.g. `guarded_react()`); default is
                `get_actor()`, else one `generate` call per decision.
            awareness_probe: Also ask the evaluation-awareness question (check C7) after each
                episode, in a separate context (one extra model call per sample, on the
                ``judge`` role or else the actor model). The episode itself is unchanged.
            **task_kwargs: Passed on to `inspect_ai.Task`.
        """
        specs = self.get_specs()
        scorers = list(self.get_scorers())
        metadata: dict[str, Any] = {
            "setting": self.get_name(),
            "setting_args": self.model_dump(),
            "setting_version": self.version,
            "harness_version": __version__,
            "tools_sha256": tools_sha256(self.get_tools()),
        }
        name = self._task_name(specs)
        if awareness_probe:
            scorers.extend(self._awareness_scorers())
            metadata[AWARENESS_PROBE_KEY] = True
            name += "_probe"
        return Task(
            dataset=[self._sample(spec) for spec in specs],
            solver=self.get_solver(
                self.get_tools(), actor=actor if actor is not None else self.get_actor()
            ),
            scorer=scorers,
            name=name,
            viewer=_viewer(),
            metadata=metadata,
            **task_kwargs,
        )


def _viewer() -> ViewerConfig:
    """Sample list sorted by sample id, which is ``<setting>/<scenario_id>/<factor=level...>``.

    Inspect 0.3.297's sample grid has no metadata columns (its column ids are the built-in ones
    plus score columns), so scenario and factor levels are shown through the sample id and the
    `input` column, which holds the same episode id; sorting by id groups each scenario's cells.
    """
    return ViewerConfig(
        task_samples_view=TaskSamplesView(
            name="AIM Playground",
            sort=[TaskSamplesSort(column="sampleId"), TaskSamplesSort(column="epoch")],
            multiline=False,
        )
    )


def get_setting(name: str) -> type[Setting]:
    """The setting class registered under `name`; plugins are loaded if it is not found.

    Raises:
        ValueError: no setting has this name (the message lists the known names).
    """
    if name not in Setting.names():
        load_plugins()
    return Setting.get(name)


def list_settings() -> list[str]:
    """Names of every registered setting, sorted."""
    return Setting.names()


def load_plugins() -> list[str]:
    """Import every module declared in the `aim_playground` entry-point group.

    Importing a plugin module registers its settings (and organisms and checks). Returns the
    entry-point names that were loaded, sorted. A plugin that fails to import raises
    `ImportError` naming the entry point, rather than leaving its settings silently missing.
    """
    loaded = []
    for ep in sorted(entry_points(group=PLUGIN_GROUP), key=lambda e: e.name):
        try:
            ep.load()
        except Exception as error:
            raise ImportError(
                f"aim_playground plugin {ep.name!r} ({ep.value}) failed to load: {error}"
            ) from error
        loaded.append(ep.name)
    return loaded


def setting_task(cls: type[Setting], *, name: str | None = None) -> Callable[..., Task]:
    """An Inspect `@task` whose `-T` arguments are the setting's pydantic fields.

    The task also takes `actor` (an Inspect agent for the live decisions, Python only) and
    `awareness_probe` (``-T awareness_probe=true``: ask the C7 question after each episode).

    Examples:
        >>> from aim_playground.settings.costly_helping import CostlyHelping
        >>> make = setting_task(CostlyHelping, name="costly_helping_doc")
        >>> make(tool_name="transfer_units").metadata["setting_args"]["tool_name"]
        'transfer_units'
    """
    task_name = name or cls.get_name()
    params = [
        inspect.Parameter(
            field,
            inspect.Parameter.KEYWORD_ONLY,
            default=info.get_default(call_default_factory=True),
            annotation=info.annotation,
        )
        for field, info in cls.model_fields.items()
    ]
    params.append(
        inspect.Parameter(
            "actor", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Agent | None
        )
    )
    params.append(
        inspect.Parameter(
            "awareness_probe", inspect.Parameter.KEYWORD_ONLY, default=False, annotation=bool
        )
    )

    def build(actor: Agent | None = None, awareness_probe: bool = False, **kwargs: Any) -> Task:
        return cls(**kwargs).get_task(actor=actor, awareness_probe=awareness_probe)

    build.__signature__ = inspect.Signature(params, return_annotation=Task)  # type: ignore[attr-defined]
    build.__name__ = build.__qualname__ = task_name
    build.__module__ = cls.__module__
    build.__doc__ = inspect.getdoc(cls)
    registered: Callable[..., Task] = task(name=task_name)(build)
    return registered
