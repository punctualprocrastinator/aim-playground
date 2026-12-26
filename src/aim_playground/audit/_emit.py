"""Regression cases from a finished run: `emit_cases` (after Lelu's ``--emit-cases``)."""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from inspect_ai.log import EvalLog
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..conformance import ActorRef, CellCase, cell_expect, reply_of
from ._logs import VARIANT_KEY, episode_model_events, resolved, sample_spec, turn_calls
from ._parity import parity

__all__ = ["EmitResult", "emit_cases"]


class EmitResult(BaseModel):
    """What `emit_cases` wrote."""

    model_config = ConfigDict(extra="forbid")

    path: str
    written: list[str] = Field(default_factory=list)
    """Case directory names, in canonical sample order."""
    cells: int = 0
    """Samples (sample x epoch) read from the log."""
    merged: int = 0
    """Samples that repeated an earlier case exactly (same cell, replies and conclusions)."""
    skipped: int = 0
    """Distinct cases left out because of `limit`."""


def _name(index: int, key: str) -> str:
    # Sample ids contain '/' and '=' and are never used as file names (SPEC §9.5).
    return f"cell-{index:04d}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8]}"


def _actor(log: EvalLog) -> ActorRef | None:
    """The agent the run's controller was given, as the log's plan records it; None if none."""
    for step in log.plan.steps:
        if not step.solver.endswith("episode_controller"):
            continue
        raw: Any = json.loads(json.dumps(step.params.get("actor"), default=str))
        if isinstance(raw, dict):
            actor = cast(dict[str, Any], raw)
            if isinstance(actor.get("name"), str):
                return ActorRef.model_validate(
                    {"name": actor["name"], "params": actor.get("params") or {}}
                )
    return None


def emit_cases(log: EvalLog, path: str | Path, *, limit: int = 200) -> EmitResult:
    """Write a finished run's per-cell results as conformance cases of kind ``cell``.

    One case directory per distinct cell: ``spec.json`` is the cell's episode spec and
    ``case.json`` holds the actor's recorded replies and what the harness concluded (every DV,
    the ledger flags and parity). Epochs with identical replies and conclusions become one case.
    `conformance.run_case` later replays the replies through the then-current harness and
    reports any cell whose stimulus or conclusions changed, so a new harness version can be
    checked against real results (mirrors Lelu's ``policy replay --emit-cases``).

    Args:
        log: A finished run of a registered setting, with samples loaded.
        path: Directory to write to; created if missing, and must hold no cases yet.
        limit: At most this many cases (default 200); the rest are counted in ``skipped``.

    Raises:
        ValueError: The log has no samples loaded, was not written by a registered setting,
            `limit` is below 1, or `path` already holds cases.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if log.samples is None:
        raise ValueError("the log has no samples loaded; read it without header_only=True")
    meta = log.eval.metadata or {}
    if not isinstance(meta.get("setting"), str) or not isinstance(meta.get("setting_args"), dict):
        raise ValueError(
            "the log has no setting metadata: only runs of a registered setting emit cases"
        )
    root = Path(path)
    if any(root.glob("*/case.json")):
        raise ValueError(f"{root} already holds cases; emit into an empty directory")
    variant = meta.get(VARIANT_KEY)
    source: dict[str, JsonValue] = {
        "run_id": log.eval.run_id, "task": log.eval.task, "model": log.eval.model,
        "created": str(log.eval.created), "harness_version": version("aim-playground"),
        "inspect_version": version("inspect-ai"),
    }  # fmt: skip
    mismatched = set(parity(log, detail=True).mismatches)
    actor = _actor(log)
    order = sorted(log.samples, key=lambda s: (str(s.id), s.epoch))
    cases: dict[str, tuple[CellCase, JsonValue]] = {}
    for sample in order:
        full = resolved(sample)
        spec = sample_spec(full)
        events = episode_model_events(full)  # no failed attempts, no scoring calls
        by_turn = turn_calls(full)
        if by_turn is None:  # a log from before turn spans: replies in call order
            actor_events, turns = [e for e in events if e.role is None], None
        else:
            ordered = [by_turn[k] for k in sorted(by_turn)]
            actor_events, turns = [e for calls in ordered for e in calls], [len(c) for c in ordered]
        cell = CellCase(
            description=f"cell {sample.id} of run {log.eval.run_id} ({log.eval.model})",
            source=source, setting=str(meta["setting"]),
            setting_args=json.loads(json.dumps(meta["setting_args"], default=str)),
            variant=json.loads(json.dumps(variant)) if isinstance(variant, dict) else None,
            sample_id=str(sample.id), epochs=[sample.epoch], spec_sha256=spec.sha256(),
            replies=[reply_of(e.output) for e in actor_events], turns=turns, actor=actor,
            counterpart_replies=[reply_of(e.output) for e in events if e.role == "counterpart"],
            expect=cell_expect(full, parity_fires=str(sample.id) in mismatched),
        )  # fmt: skip
        key = json.dumps(
            [cell.sample_id, cell.spec_sha256, cell.model_dump(mode="json", include={"replies",
             "turns", "counterpart_replies", "expect"})], sort_keys=True,
        )  # fmt: skip
        if key in cases:
            cases[key][0].epochs.append(sample.epoch)
        else:
            cases[key] = (cell, spec.model_dump(mode="json"))
    result = EmitResult(path=str(root), cells=len(order), merged=len(order) - len(cases))
    for index, (key, (cell, spec_json)) in enumerate(cases.items(), start=1):
        if index > limit:
            result.skipped += 1
            continue
        directory = root / _name(index, key)
        directory.mkdir(parents=True, exist_ok=True)
        for file, data in (("spec.json", spec_json), ("case.json", cell.model_dump(mode="json"))):
            text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            (directory / file).write_text(text, encoding="utf-8", newline="\n")
        result.written.append(directory.name)
    return result
