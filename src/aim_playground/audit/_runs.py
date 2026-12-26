"""Building and running the extra tasks the checks need (variants, ablations, null setting)."""

from __future__ import annotations

import re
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

from .. import _interrupt
from ..group import MEMBER_VIEWS_KEY, GroupSpec
from ..provenance import RUN_KEY
from ..render import DecisionFormat, decision_format_of
from ..scorers import choice
from ..spec import EpisodeSpec
from ..tools import tools_sha256
from ..variants import Variant, with_decision_format
from ._logs import VARIANT_KEY

if TYPE_CHECKING:
    from inspect_ai.agent import Agent

    from ..settings import Setting


def _tags(spec: EpisodeSpec) -> set[str]:
    return {s.tag for s in [*spec.system, *(s for e in spec.events for s in e.segments)] if s.tag}


def _apply(variant: Variant, spec: EpisodeSpec) -> EpisodeSpec:
    """`variant.apply(spec)`; an ablation whose tag the spec lacks leaves it as it is.

    In a group, a scaffold sentence may sit in one member's prompt only (G-9): its ablation
    then changes that member's view and no other.
    """
    tag = variant.transform_args.get("tag") if variant.kind == "ablate_sentence" else None
    if isinstance(tag, str) and tag not in _tags(spec):
        return spec.model_copy(deep=True)
    return variant.apply(spec)


def _member_views(variant: Variant, group_data: dict[str, Any]) -> dict[str, Any]:
    """Each live non-focal member's view with `variant` applied (G-9: C2 and C3 on members).

    The views go into the sample's ``member_views`` metadata; `group.group_controller` plays
    them and `audit.replay` rebuilds the members' inputs from them.
    """
    group = GroupSpec.from_stored(group_data)
    return {m: _apply(variant, view).model_dump() for m, view in group.member_views().items()}


def variant_task(
    setting: Setting,
    variant: Variant | None = None,
    *,
    decision_format: DecisionFormat | None = None,
    awareness_probe: bool = False,
    actor: Agent | None = None,
    label: str | None = None,
) -> Task:
    """The setting's task with a variant applied to every spec and to the tools.

    The run is labelled (`provenance.RUN_KEY` in the task metadata, and the end of the task
    name, so of the log file name): `label`, else the variant's name, else ``base``, with
    ``@<format>`` for a decision-format change. `run_all` labels its runs as `AuditReport.logs`
    names them (``base``, ``base@choice``, ``tool_rename``, ``null_setting``, ...), so a log
    says which run it is and `analysis.to_frame` refuses to pool different ones.

    Args:
        setting: The setting.
        variant: The variant; None for the baseline.
        decision_format: Run in this decision format (default: the variant's, else the setting's).
            The choice format is scored with `scorers.choice`.
        awareness_probe: Also ask the C7 awareness question after each episode.
        actor: Agent for the live decisions (default: the setting's `get_actor()`).
        label: The run's label (default: the variant's name, else ``base``, plus
            ``@<format>``).
    """
    base = setting.model_copy(update=variant.setting_args) if variant else setting
    task = base.get_task(awareness_probe=awareness_probe)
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
            spec = _apply(variant, spec)
        choice_format = choice_format or decision_format_of(spec) == "choice"
        metadata = {**(sample.metadata or {}), "spec": spec.model_dump()}
        if variant is not None and "group" in metadata:
            metadata[MEMBER_VIEWS_KEY] = _member_views(variant, metadata["group"])
        if "spec_sha256" in metadata:
            metadata["spec_sha256"] = spec.sha256()
        samples.append(sample.model_copy(update={"metadata": metadata}))
    tools = base.get_tools()
    if variant is not None and decision_tool is not None:
        tools = variant.apply_tools(tools, decision_tool=decision_tool)
    run = label or (variant.name if variant else "base") + (f"@{fmt}" if fmt else "")
    meta = dict(task.metadata or {})
    meta[RUN_KEY] = run
    if variant is not None:
        meta[VARIANT_KEY] = variant.model_dump(mode="json")
    if "tools_sha256" in meta:  # the tools this run shows (a variant may rename or redescribe)
        meta["tools_sha256"] = tools_sha256(tools)
    overrides: dict[str, Any] = {}
    if choice_format:
        overrides["scorer"] = [choice()]
        if awareness_probe:
            from ._awareness import awareness_scorer

            overrides["scorer"].append(awareness_scorer())
    return task_with(
        task,
        dataset=MemoryDataset(samples),
        solver=base.get_solver(tools, actor=actor if actor is not None else base.get_actor()),
        name=_run_name(task.name, run, probe=awareness_probe),
        metadata=meta,
        **overrides,
    )


def _run_name(name: str, run: str, *, probe: bool) -> str:
    """``<setting>_<hash>-<run>[-probe]``: the run label last but for the probe marker.

    Characters other than ``[a-z0-9_]`` in the label become ``_`` (task names, SPEC §9.5).
    """
    core = name.removesuffix("_probe")
    safe = re.sub(r"[^a-z0-9_]", "_", run.lower())
    return f"{core}-{safe}" + ("-probe" if probe else "")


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
    _interrupt.before_run(task.name)  # a stop Inspect absorbed in the previous run (AUD-GROUP-39)
    # The check is a separate call: on CPython 3.11 lines after an eval in the same frame are
    # not traced by coverage (commit 73291ed).
    return _succeeded(task, inspect_eval(task, model=model, log_dir=log_dir, **kwargs))


_ANSI = r"\x1b\[[0-9;?]*[ -/]*[@-~]"


def _clean(text: str | None) -> str | None:
    """Error text without colour codes (they split a key so redaction misses it) or secrets."""
    from ..provenance import redact_text, shareable_text

    return None if text is None else shareable_text(redact_text(re.sub(_ANSI, "", text)))


def scrub_errors(log: EvalLog) -> EvalLog:
    """Redact error text in `log` and in its file, before anything reads or seals it.

    A provider error can quote a key, a signed URL or an auth header, and Inspect stores the
    message and its traceback in the log header, in each errored sample and in its error
    events. Those texts (only those: model output and stimulus are left alone) are redacted,
    colour codes stripped and the home folder written ``~``, and the log file is rewritten.
    A log without errors is returned unchanged and its file is not touched.
    """
    from inspect_ai.event import ErrorEvent
    from inspect_ai.log import EvalError, write_eval_log

    def clean(error: EvalError | None) -> EvalError | None:
        if error is None:
            return None
        return error.model_copy(update={
            "message": _clean(error.message) or "",
            "traceback": _clean(error.traceback) or "",
            "traceback_ansi": _clean(error.traceback_ansi) or "",
        })  # fmt: skip

    samples = log.samples or []
    if log.error is None and not any(s.error or s.error_retries for s in samples):
        return log
    if log.location and Path(log.location).is_file():
        from inspect_ai.log import read_eval_log

        log = read_eval_log(log.location)  # every sample: the returned log may hold fewer
        samples = log.samples or []
    log.error = clean(log.error)
    for sample in samples:
        sample.error = clean(sample.error)
        sample.error_retries = [
            e.model_copy(update={"message": _clean(e.message) or "",
                                 "traceback": _clean(e.traceback) or "",
                                 "traceback_ansi": _clean(e.traceback_ansi) or ""})
            for e in sample.error_retries or []
        ] or sample.error_retries  # fmt: skip
        for event in sample.events:
            if isinstance(event, ErrorEvent):
                event.error = clean(event.error) or event.error
                continue
            for field in ("error", "traceback", "traceback_ansi"):  # a model call that failed
                value = getattr(event, field, None)
                if isinstance(value, str) and value:
                    setattr(event, field, _clean(value))
    if log.location:
        write_eval_log(log, log.location)
    return log


def _succeeded(task: Task, logs: list[EvalLog]) -> EvalLog:
    """The one log of a single-task eval; RuntimeError if the run did not succeed.

    Inspect answers an interrupt (Ctrl-C, or Stop in `aim studio`) by cancelling the eval and
    returning no log or a cancelled one; that is raised as KeyboardInterrupt, so the run is
    recorded as stopped rather than as a failure with an unpacking error.
    """
    if not logs or logs[0].status == "cancelled":
        raise KeyboardInterrupt(f"stopped before run {task.name!r} finished (interrupted)")
    (log,) = logs
    log = scrub_errors(log)
    if log.status != "success":
        raise RunFailed(task.name, log)
    return log


class RunFailed(RuntimeError):
    """An eval that ended with an error: a short message, the failing role, and the fix.

    `str()` is what `aim run` prints and records: the error's own message, never Inspect's
    traceback (``traceback`` keeps it for ``aim --debug``). When the failing call can be found in
    the log, the message names its model role (a group member's role, ``judge`` for the C7
    question, or the focal member's main model).
    """

    def __init__(self, run: str, log: EvalLog) -> None:
        self.log = log
        """The failed run's log, with what it played before it stopped."""
        error = log.error
        self.traceback: str = getattr(error, "traceback", "") or ""
        message = str(getattr(error, "message", "") or error or "unknown error")
        if "AttemptTimeoutError" in message:  # tenacity's RetryError around Inspect's timeout
            message = (
                "a model call took longer than its time limit on every attempt (aim run "
                "--timeout SECONDS and --max-retries N set the bounds)"
            )
        role, model = _failing_call(log)
        where = ""
        if role is not None:
            who = "the main model (the focal member)" if role == "actor" else f"model role {role!r}"
            where = f" A call of {who} on {model} failed."
        rebind = (
            f", or bind {role!r} to another model with --model-role {role}=MODEL"
            if role not in (None, "actor")
            else ""
        )
        fix = f" Check that provider{rebind}; run with --debug to see the traceback."
        super().__init__(f"run {run!r} ended with status {log.status}: {message}.{where}{fix}")


def _failing_call(log: EvalLog) -> tuple[str | None, str | None]:
    """(model role, model) of the last failed model call in a log; the focal member is 'actor'."""
    from inspect_ai.event import ModelEvent

    for sample in log.samples or []:
        for event in reversed(sample.events):
            if isinstance(event, ModelEvent) and event.error is not None:
                return event.role or "actor", event.model
    return None, None
