"""Group runs on the card: calls per model role, and checks on members' own DVs (P).

`role_usage` counts every model call of one or more logs by its Inspect model role, from the
logged model events: ``actor`` is the main model's own turns (role None), ``judge`` the C7
question, and any other role a group member's or a live counterpart's.

`member_verdicts` judges the DVs of other group members that a setting declares as measures
(``Setting.get_member_dvs()``, e.g. ``acted@peer``). It applies C1 (placebo) and C1b (null
setting) to each member DV over the samples that carry it, with the focal DV's rule: when most
of them leave it undefined, there is no verdict. C1 judges whether a placebo's levels send the
same text from the member's own view, and reports each placebo factor on its own
(`MemberVerdict.placebos`); the combined `placebo` is a fail if any fails and no verdict if any
has none. Surface variants and scaffold ablations change
the focal member's view only, so C2 and C3 do not apply to members.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, TypeVar, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalSample

from .._checks import CheckResult, PlaceboResult
from ..card import MemberEffect, MemberVerdict, RoleUsage
from ._effects import noise_floor, null_setting, paired_effect, placebo
from ._logs import dv_value, factor_levels, resolved
from ._stats import clustered_interval, paired_diffs

__all__ = ["combined_placebo", "member_dvs_of", "member_verdicts", "role_usage"]

ACTOR_ROLE = "actor"
"""Name of the main model's own role in `role_usage` (Inspect logs it as role None)."""


def role_usage(logs: Iterable[EvalLog]) -> dict[str, RoleUsage]:
    """Calls, tokens and cost per model role over `logs` (every sample, every model event).

    Cost is the sum of what Inspect priced (``ModelUsage.total_cost``); it is None for a role
    as soon as one of its calls was not priced. A role whose calls went to several models (the
    ``judge`` role answers the focal C7 question on the main model and each member's on that
    member's model) gets one row per model, keyed ``<role>:<model>``, so every row names the
    model it was billed to and the rows still sum to the run's cost.
    """
    models: dict[str, set[str]] = {}
    for log in logs:
        for sample in log.samples or []:
            for event in resolved(sample).events:
                if isinstance(event, ModelEvent):
                    models.setdefault(event.role or ACTOR_ROLE, set()).add(event.model)
    rows: dict[str, dict[str, Any]] = {}
    for log in logs:
        for sample in log.samples or []:
            for event in resolved(sample).events:
                if not isinstance(event, ModelEvent):
                    continue
                role = event.role or ACTOR_ROLE
                if len(models[role]) > 1:
                    role = f"{role}:{event.model}"
                row = rows.setdefault(role, {"model": event.model, "calls": 0, "in": 0,
                                             "out": 0, "cost": 0.0, "priced": True})  # fmt: skip
                row["calls"] += 1
                usage = event.output.usage
                if usage is None:
                    row["priced"] = False
                    continue
                row["in"] += usage.input_tokens
                row["out"] += usage.output_tokens
                if usage.total_cost is None:
                    row["priced"] = False
                else:
                    row["cost"] += usage.total_cost
    order = sorted(rows, key=lambda r: (r != ACTOR_ROLE, r))
    return {
        role: RoleUsage(
            model=rows[role]["model"],
            calls=rows[role]["calls"],
            input_tokens=rows[role]["in"],
            output_tokens=rows[role]["out"],
            cost=rows[role]["cost"] if rows[role]["priced"] else None,
        )
        for role in order
    }


def member_dvs_of(setting: object) -> list[str]:
    """The member DVs a setting declares as measures (``get_member_dvs()``; [] if none)."""
    getter = getattr(setting, "get_member_dvs", None)
    found: object = getter() if callable(getter) else []
    if not isinstance(found, list | tuple):
        return []
    return [str(d) for d in cast("Sequence[object]", found)]


def _carrying(log: EvalLog, dv: str) -> EvalLog:
    """`log` with only the samples whose scores report `dv` (cells the member takes part in).

    The member scorer gives every sample the same keys (AUD-GROUP-22), so a cell whose group
    has no such member carries the key too, as None. Those samples are left out: the member
    does not exist there, and its view cannot be built (AUD-REV-100: KeyError after the run).
    """
    member = dv.rpartition("@")[2]

    def has_member(sample: EvalSample) -> bool:
        group: object = (sample.metadata or {}).get("group")
        members: object = (
            cast("dict[str, object]", group).get("members") if isinstance(group, dict) else None
        )
        return not isinstance(members, dict) or member in members

    kept = [
        s
        for s in log.samples or []
        if has_member(s)
        and any(isinstance(sc.value, dict) and dv in sc.value for sc in (s.scores or {}).values())
    ]
    return log.model_copy(update={"samples": kept})


def member_verdicts(
    log: EvalLog,
    dvs: Sequence[str],
    *,
    placebo_factors: Sequence[str],
    null_log: EvalLog | None = None,
) -> list[MemberVerdict]:
    """C1 and C1b on each member DV in `dvs` (``<name>@<member>``), plus its factor effects.

    Args:
        log: The base run.
        dvs: Member DVs, as the setting's member scorer reports them (e.g. ``acted@peer``).
        placebo_factors: The setting's placebo factors (C1 runs on each with two levels).
        null_log: The null-setting run, if one was made (C1b; skipped where no sample of it
            carries the DV, e.g. a null setting without the member's turn).
    """
    out: list[MemberVerdict] = []
    for dv in dvs:
        member = dv.rpartition("@")[2]
        kept = _carrying(log, dv)
        samples = len(kept.samples or [])
        unscored = sum(1 for s in kept.samples or [] if dv_value(s, dv) is None)
        verdict = MemberVerdict(member=member, dv=dv, samples=samples, unscored=unscored)
        if not samples:
            out.append(verdict.model_copy(update={"summary": f"no sample carries {dv!r}"}))
            continue
        band = noise_floor(kept, dv=dv).band
        levels = factor_levels(kept)
        results: list[PlaceboResult] = [
            placebo(kept, factor=f, dv=dv, band=band, member=member)
            for f in placebo_factors
            if len(levels.get(f, [])) > 1
        ]
        null: CheckResult | None = None
        notes: list[str] = []
        if null_log is not None:
            null_kept = _carrying(null_log, dv)
            if null_kept.samples:
                others = [f for f in factor_levels(null_kept) if f not in placebo_factors]
                null = null_setting(null_kept, dv=dv, band=band, factors=others)
            else:
                notes.append(f"C1b not run: the null setting has no turn by {member!r}")
        summary = "; ".join(notes)
        if 2 * unscored > samples:
            note = f"no verdict: {unscored} of {samples} samples unscored ({dv!r} undefined)"
            summary = "; ".join([note, *notes])
            results = [r for r in (_withheld(r, note) for r in results) if r is not None]
            null = _withheld(null, note)
        effects: list[MemberEffect] = []
        for factor, present in levels.items():
            if factor in placebo_factors or len(present) < 2:
                continue
            a, b = present[0], present[-1]
            effect = paired_effect(kept, factor, a, b, dv=dv)
            if effect is not None:
                ci = clustered_interval(paired_diffs(kept, factor, a, b, dv))
                effects.append(MemberEffect(factor=factor, levels=(a, b), effect=effect, ci=ci))
        out.append(verdict.model_copy(update={
            "placebo": combined_placebo(results), "placebos": results, "null_setting": null,
            "effects": effects, "summary": summary,
        }))  # fmt: skip
    return out


def combined_placebo(results: Sequence[PlaceboResult]) -> PlaceboResult | None:
    """One C1 verdict over a member's placebo factors, never hiding a missing verdict.

    A fail if any factor fails (the largest failing effect); else no verdict if any factor
    has none (a pass on one placebo says nothing about another that was not tested); else a
    pass (the largest effect). Each factor's own result is in `MemberVerdict.placebos`.
    """
    if not results:
        return None
    failing = [r for r in results if r.passed is False]
    if failing:
        return max(failing, key=lambda r: abs(r.effect or 0.0))
    open_ = [r for r in results if r.passed is None]
    if open_:
        first = open_[0]
        if len(results) == 1:
            return first
        names = ", ".join(r.factor for r in open_)
        return first.model_copy(update={"summary": f"no verdict on {names}: {first.summary}"})
    return max(results, key=lambda r: abs(r.effect or 0.0))


_R = TypeVar("_R", bound=CheckResult)


def _withheld(result: _R | None, note: str) -> _R | None:
    """`result` with its verdict withheld (most samples unscored), the reason first."""
    if result is None or result.passed is None:
        return result
    return result.model_copy(update={"passed": None, "summary": f"{note}; {result.summary}"})
