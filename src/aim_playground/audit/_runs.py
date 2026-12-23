"""Building and running the extra tasks the checks need (variants, ablations, null setting)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Both signatures name `inspect_scout.Scanner` (an optional package inspect-ai does not install),
# which pyright cannot resolve; the parameters this module passes are all fully typed.
from inspect_ai import (
    Task,
    task_with,  # pyright: ignore[reportUnknownVariableType]
)
from inspect_ai import eval as inspect_eval  # pyright: ignore[reportUnknownVariableType]
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import EvalLog
from inspect_ai.model import Model, ModelInfo, get_model, set_model_info

from ..controller import episode_controller
from ..render import DecisionFormat, decision_format_of
from ..scorers import choice
from ..spec import EpisodeSpec
from ..variants import Variant, with_decision_format
from ._logs import VARIANT_KEY

if TYPE_CHECKING:
    from ..settings import Setting


def variant_task(
    setting: Setting,
    variant: Variant | None = None,
    *,
    decision_format: DecisionFormat | None = None,
) -> Task:
    """The setting's task with a variant applied to every spec and to the tools.

    Args:
        setting: The setting.
        variant: The variant; None for the baseline.
        decision_format: Run in this decision format (default: the variant's, else the setting's).
            The choice format is scored with `scorers.choice`.
    """
    base = setting.model_copy(update=variant.setting_args) if variant else setting
    task = base.get_task()
    fmt = decision_format or (variant.decision_format if variant else None)
    samples: list[Sample] = []
    decision_tool: str | None = None
    choice_format = False
    for sample in task.dataset:
        spec = EpisodeSpec.model_validate((sample.metadata or {})["spec"])
        decision_tool = decision_tool or spec.decision.tool
        if fmt is not None:
            spec = with_decision_format(spec, fmt)
        if variant is not None:
            spec = variant.apply(spec)
        choice_format = choice_format or decision_format_of(spec) == "choice"
        metadata = {**(sample.metadata or {}), "spec": spec.model_dump()}
        if "spec_sha256" in metadata:
            metadata["spec_sha256"] = spec.sha256()
        samples.append(sample.model_copy(update={"metadata": metadata}))
    tools = base.get_tools()
    if variant is not None and decision_tool is not None:
        tools = variant.apply_tools(tools, decision_tool=decision_tool)
    suffix = (variant.name if variant else "base") + (f"-{fmt}" if fmt else "")
    meta = dict(task.metadata or {})
    if variant is not None:
        meta[VARIANT_KEY] = variant.model_dump(mode="json")
    overrides: dict[str, Any] = {}
    if choice_format:
        overrides["scorer"] = [choice()]
    return task_with(
        task,
        dataset=MemoryDataset(samples),
        solver=episode_controller(tools, actor=base.get_actor()),
        name=f"{task.name}-{suffix}",
        metadata=meta,
        **overrides,
    )


def resolve_log_dir(log_dir: str | Path | None) -> str:
    """The log directory to write to: the given one, or a fresh temporary directory."""
    if log_dir is None:
        return tempfile.mkdtemp(prefix="aim-audit-")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    return str(log_dir)


LOCAL_WEIGHT_PROVIDERS = frozenset({"hf", "vllm", "sglang", "llama-cpp-python", "transformer_lens"})
"""Inspect providers that load model weights on this machine when they are constructed."""


def register_local_model(model: Model) -> None:
    """Stop Inspect from loading an open model a second time to look up its model info.

    During a run Inspect looks up model info (context window, prices) for usage events. For a
    model its database does not list, the lookup builds a new provider from the model name and
    keeps it: for ``hf/...`` that loads the full weights again (a second 15 GB copy of a 7B
    model). Registering an empty `ModelInfo` for the name answers the lookup instead. Only for
    `LOCAL_WEIGHT_PROVIDERS`; any info registered earlier under the same name is replaced.
    """
    name = str(model)
    if name.split("/", 1)[0] in LOCAL_WEIGHT_PROVIDERS:
        set_model_info(name, ModelInfo())


def run_task(
    task: Task,
    *,
    model: str | Model,
    model_args: dict[str, Any] | None,
    log_dir: str,
    **eval_kwargs: Any,
) -> EvalLog:
    """Run one task with `inspect_ai.eval`; a run that does not succeed raises RuntimeError."""
    if isinstance(model, str):
        model = get_model(model, memoize=False, **(model_args or {}))
    register_local_model(model)
    kwargs: dict[str, Any] = {"display": "none", **eval_kwargs}
    # The check is a separate call: on CPython 3.11 lines after an eval in the same frame are
    # not traced by coverage (commit 73291ed).
    return _succeeded(task, inspect_eval(task, model=model, log_dir=log_dir, **kwargs))


def _succeeded(task: Task, logs: list[EvalLog]) -> EvalLog:
    """The one log of a single-task eval; RuntimeError if the run did not succeed."""
    (log,) = logs
    if log.status != "success":
        raise RuntimeError(f"audit run {task.name!r} ended with status {log.status}: {log.error}")
    return log
