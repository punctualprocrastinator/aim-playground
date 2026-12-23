"""Reading specs, DVs, events and records out of an Inspect log (no setting is named here)."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from inspect_ai.event import InfoEvent, ModelEvent
from inspect_ai.log import EvalLog, EvalSample, resolve_sample_attachments
from inspect_ai.tool import ToolDef, ToolInfo

from ..hooks import RECORD_SOURCE, SendRecord
from ..spec import EpisodeSpec, migrate

if TYPE_CHECKING:
    from ..settings import Setting

VARIANT_KEY = "aim_variant"
"""Task-metadata key under which the audit runner stores the variant a run used."""


def sample_spec(sample: EvalSample) -> EpisodeSpec:
    """The spec stored with a sample; specs written by older releases are migrated first."""
    return EpisodeSpec.model_validate(migrate(sample.metadata["spec"]))


def dv_value(sample: EvalSample, dv: str) -> float | None:
    """A DV of one sample, from whichever scorer reports it; None if no scorer does.

    Raises:
        ValueError: The DV exists but is not numeric.
    """
    for name, score in (sample.scores or {}).items():
        value = score.value
        if isinstance(value, dict) and dv in value:
            item = value[dv]
            if item is None:
                return None
            if isinstance(item, str):
                raise ValueError(f"sample {sample.id}: DV {dv!r} of {name!r} is not numeric")
            return float(item)
    return None


def require_dv(sample: EvalSample, dv: str) -> float | None:
    """A DV of one sample; a missing DV is an error that names the sample.

    Returns None when the scorer reports the DV as null: the DV is undefined for this trial
    (for example `target_begun_first` when the model took no action). Callers exclude such
    samples from the DV's statistics, and `undefined_dv` counts them so the exclusion is reported.

    Raises:
        ValueError: The sample has no scores, no scorer reports `dv`, or the DV is not numeric.
    """
    if not sample.scores:
        raise ValueError(f"sample {sample.id} has no scores")
    for name, score in sample.scores.items():
        value = score.value
        if isinstance(value, dict) and dv in value:
            item = value[dv]
            if item is None:
                return None
            if isinstance(item, str):
                raise ValueError(f"sample {sample.id}: DV {dv!r} of {name!r} is not numeric")
            return float(item)
    raise ValueError(f"sample {sample.id}: no scorer reports DV {dv!r}")


def undefined_dv(log: EvalLog, dv: str) -> int:
    """How many scored samples report `dv` as null (undefined for that trial, e.g. no action)."""
    return sum(
        1 for s in log.samples or [] if s.scores and _reports(s, dv) and dv_value(s, dv) is None
    )


def _reports(sample: EvalSample, dv: str) -> bool:
    scores = (sample.scores or {}).values()
    return any(isinstance(sc.value, dict) and dv in sc.value for sc in scores)


def factor_levels(log: EvalLog) -> dict[str, list[str]]:
    """Factor -> sorted levels present in the log (interventions' ``edit:`` columns excluded)."""
    levels: dict[str, set[str]] = defaultdict(set)
    for sample in log.samples or []:
        for k, v in sample_spec(sample).factors.items():
            if not k.startswith("edit:"):
                levels[k].add(v)
    return {k: sorted(v) for k, v in sorted(levels.items())}


def epochs(log: EvalLog) -> list[int]:
    """Epoch numbers present in the log."""
    return sorted({s.epoch for s in log.samples or []})


def resolved(sample: EvalSample) -> EvalSample:
    """The sample with attachments resolved (long logged strings are stored apart)."""
    return resolve_sample_attachments(sample, "full")


def model_events(sample: EvalSample) -> list[ModelEvent]:
    """Every model event of a (resolved) sample, in order."""
    return [e for e in sample.events if isinstance(e, ModelEvent)]


def send_records(sample: EvalSample) -> list[SendRecord]:
    """Records written by `hooks.SendRecorder` in a (resolved) sample, in call order."""
    return [
        SendRecord.model_validate(e.data)
        for e in sample.events
        if isinstance(e, InfoEvent) and e.source == RECORD_SOURCE and isinstance(e.data, dict)
    ]


def setting_class(name: str) -> type[Setting] | None:
    """The registered setting class of that name; None if no setting is registered under it."""
    from ..settings import get_setting

    try:
        return get_setting(name)
    except ValueError:
        return None


def declared_tools(log: EvalLog) -> list[ToolInfo] | None:
    """The tools the run's setting declares, as the provider should see them; None if unknown.

    The setting is rebuilt from the task metadata (`setting`, `setting_args`), and the variant
    the audit runner recorded, if any, is applied to its tools.
    """
    meta = log.eval.metadata or {}
    cls = setting_class(str(meta.get("setting", "")))
    if cls is None or not isinstance(meta.get("setting_args"), dict):
        return None
    from ..variants import Variant

    setting = cls.model_validate(meta["setting_args"])
    tools = setting.get_tools()
    if isinstance(meta.get(VARIANT_KEY), dict):
        variant = Variant.model_validate(meta[VARIANT_KEY])
        setting = setting.model_copy(update=variant.setting_args)
        tools = variant.apply_tools(
            setting.get_tools(), decision_tool=setting.get_specs()[0].decision.tool
        )
    infos: list[ToolInfo] = []
    for t in tools:
        d = ToolDef(t)
        infos.append(ToolInfo(name=d.name, description=d.description, parameters=d.parameters))
    return infos
