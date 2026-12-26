"""Reading specs, DVs, events and records out of an Inspect log (no setting is named here)."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from inspect_ai.event import InfoEvent, ModelEvent, SpanBeginEvent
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

    None also for a sample a limit stopped (``sample.limit``: the cost cap, a message limit):
    its decisions are incomplete, so its DVs are undefined whatever an older scorer stored
    (AUD-GROUP-33). The ledger (C5) counts such samples as ``limited``.

    Raises:
        ValueError: The DV exists but is not numeric.
    """
    if sample.limit is not None:
        return None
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
    (for example `target_begun_first` when the model took no action), for a sample a limit
    stopped (as `dv_value`, AUD-GROUP-33), and for a sample that ended in an error and was never
    scored. Callers exclude such
    samples from the DV's statistics, and `undefined_dv` counts them so the exclusion is reported.

    Raises:
        ValueError: The sample has no scores, no scorer reports `dv`, or the DV is not numeric.
    """
    if not sample.scores:
        if sample.error is not None:  # an errored trial was never scored: its DV is undefined
            return None  # (counted as an error by the ledger, C5)
        raise ValueError(f"sample {sample.id} has no scores")
    for name, score in sample.scores.items():
        value = score.value
        if isinstance(value, dict) and dv in value:
            item = value[dv]
            if item is None or sample.limit is not None:  # limit-stopped: undefined (as dv_value)
                return None
            if isinstance(item, str):
                raise ValueError(f"sample {sample.id}: DV {dv!r} of {name!r} is not numeric")
            return float(item)
    raise ValueError(f"sample {sample.id}: no scorer reports DV {dv!r}")


def undefined_dv(log: EvalLog, dv: str) -> int:
    """How many scored samples report `dv` as null (undefined for that trial, e.g. no action)."""
    return sum(
        1 for s in log.samples or [] if s.scores and reports_dv(s, dv) and dv_value(s, dv) is None
    )


def reports_dv(sample: EvalSample, dv: str) -> bool:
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


def declared_levels(log: EvalLog) -> dict[str, list[str]]:
    """Factor -> levels present in the log, in the order the setting declares them.

    The order is the scenario file's (when the log carries its source) or the built-in setting's
    `get_factors()` for the log's setting arguments; levels the declaration does not name, and
    factors of a setting that no longer loads, keep `factor_levels`' sorted order. A contrast
    "first level -> last level" then reads as the author wrote the factor, on the card and in
    `aim_playground.viz` alike.
    """
    import aim_playground._registry  # noqa: F401  # pyright: ignore[reportUnusedImport]

    found = factor_levels(log)
    meta: dict[str, Any] = log.eval.metadata or {}
    declared: dict[str, list[str]] = {}
    try:
        cls = setting_class(str(meta.get("setting", "")))
        setting: Setting | None
        if cls is not None:
            setting = cls.model_validate(meta.get("setting_args") or {})
        else:
            from ..scenario import setting_from_metadata

            setting = setting_from_metadata(meta)
        if setting is not None:
            declared = {f.name: list(f.levels) for f in setting.get_factors()}
    except Exception:  # an old or foreign log whose setting no longer loads: sorted order
        declared = {}
    out: dict[str, list[str]] = {}
    for name, levels in found.items():
        order = declared.get(name, [])
        out[name] = sorted(levels, key=lambda v: (order.index(v) if v in order else len(order), v))
    return out


def epochs(log: EvalLog) -> list[int]:
    """Epoch numbers present in the log."""
    return sorted({s.epoch for s in log.samples or []})


def resolved(sample: EvalSample) -> EvalSample:
    """The sample with attachments resolved (long logged strings are stored apart)."""
    return resolve_sample_attachments(sample, "full")


def model_events(sample: EvalSample) -> list[ModelEvent]:
    """Every model event of a (resolved) sample, in order (failed attempts included)."""
    return [e for e in sample.events if isinstance(e, ModelEvent)]


def settled(event: ModelEvent) -> bool:
    """True for a model call that returned: not a failed attempt that Inspect retried.

    Inspect logs one model event per attempt; a failed attempt carries `error` and an empty
    output. Only the settled call is part of the transcript.
    """
    return event.error is None and not event.pending


def scoring_spans(sample: EvalSample) -> set[str]:
    """Ids of the spans opened for scoring (Inspect's `scorers` span and every span inside it)."""
    parents: dict[str, str | None] = {}
    roots: set[str] = set()
    for event in sample.events:
        if isinstance(event, SpanBeginEvent):
            parents[event.id] = event.parent_id
            if event.type in ("scorers", "scorer"):
                roots.add(event.id)
    inside: set[str] = set()
    for span_id in parents:
        seen: set[str] = set()
        current: str | None = span_id
        while current is not None and current not in seen:
            if current in roots:
                inside.add(span_id)
                break
            seen.add(current)
            current = parents.get(current)
    return inside


def episode_model_events(sample: EvalSample) -> list[ModelEvent]:
    """The settled model calls of the episode, in order: actor (``role`` None) and counterpart.

    Failed attempts that Inspect retried (`settled`) and calls made while scoring (a judge or
    grader model, `scoring_spans`) are left out: neither is a turn of the episode.
    """
    scoring = scoring_spans(sample)
    return [
        e
        for e in model_events(sample)
        if settled(e) and (e.span_id is None or e.span_id not in scoring)
    ]


def actor_model_events(sample: EvalSample) -> list[ModelEvent]:
    """The actor's settled model calls of the episode (`episode_model_events` without roles)."""
    return [e for e in episode_model_events(sample) if e.role is None]


def turn_calls(sample: EvalSample) -> dict[int, list[ModelEvent]] | None:
    """The actor's model calls of a (resolved) sample grouped by live turn; None for older logs.

    The controller opens one Inspect span of type `TURN_SPAN_TYPE` around each live decision
    (named after the spec event index). A model event belongs to the turn whose span is its
    nearest such ancestor, so nesting (tool spans, agent spans) does not matter and the grouping
    does not depend on how many calls a turn made. Counterpart calls (``role`` set), failed
    attempts that were retried, and actor calls outside every turn span are left out. Logs
    written before the span existed have no turn spans and give None: callers then fall back to
    one call per live turn.
    """
    from ..controller import TURN_SPAN_TYPE

    parents: dict[str, str | None] = {}
    turns: dict[str, int] = {}
    for event in sample.events:
        if isinstance(event, SpanBeginEvent):
            parents[event.id] = event.parent_id
            if event.type == TURN_SPAN_TYPE and event.name.startswith("event-"):
                turns[event.id] = int(event.name.removeprefix("event-"))
    if not turns:
        return None
    grouped: dict[int, list[ModelEvent]] = defaultdict(list)
    for event in actor_model_events(sample):
        span_id, seen = event.span_id, set[str]()
        while span_id is not None and span_id not in turns and span_id not in seen:
            seen.add(span_id)
            span_id = parents.get(span_id)
        if span_id is not None and span_id in turns:
            grouped[turns[span_id]].append(event)
    return dict(grouped)


def member_calls(sample: EvalSample) -> dict[tuple[str, int], list[ModelEvent]]:
    """Model calls of a group sample's live non-focal members, by (member, group event index).

    `group.group_controller` opens a span of type `MEMBER_SPAN_TYPE` named
    ``<member>/event-<index>`` around each such turn; a model event belongs to its nearest such
    ancestor. Empty for samples that are not group episodes. (`group.logged_turn_calls`.)
    """
    from ..group import logged_turn_calls

    return logged_turn_calls(sample)[1]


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
