"""Run folders under the runs root, as the studio's Home and Results screens show them.

Everything here reads; nothing writes into a run folder (runs are immutable). The card is read
from ``derived/harness_card.json`` and rendered with `aim_playground.card.card_markdown`; the
verification is `aim_playground.rundir.verify_run` (what ``aim verify`` prints); transcripts are
the messages of the raw Inspect log.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Final, cast

from ..card import HarnessCard, card_markdown
from ..rundir import MANIFEST_NAME, RUN_NAME, RunDir, verify_run
from ._mech import is_mech_run
from ._scenarios import StudioInputError

__all__ = [
    "RUN_ID",
    "compare",
    "list_runs",
    "read_card",
    "run_detail",
    "run_folder",
    "run_kind",
    "transcripts",
    "verify",
]

RUN_ID: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
MAX_TRANSCRIPTS: Final = 200


def run_folder(root: Path, run_id: str) -> RunDir:
    """The run folder `run_id` under `root`, refusing ids that could leave it.

    Raises:
        StudioInputError: Not a plain run id.
        FileNotFoundError: No such run.
    """
    if not RUN_ID.fullmatch(run_id) or ".." in run_id:
        raise StudioInputError(f"{run_id!r} is not a run id")
    path = root / run_id
    if path.resolve().parent != root.resolve():
        raise StudioInputError(f"{run_id!r} is not inside the runs folder")
    if not (path / RUN_NAME).is_file():
        raise FileNotFoundError(f"no run {run_id} under {root}")
    return RunDir(path)


def _json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def _kind(record: dict[str, Any]) -> str:
    """``"mech"`` for a mechanistic run folder, else ``"behavioural"``."""
    return "mech" if is_mech_run(record) else "behavioural"


def mech_command(run: RunDir) -> str:
    """The `aim mech` command that made a mech run folder (``record``, ``probe``, ...)."""
    return str((_json(run.run_json) or {}).get("command"))


def run_kind(run: RunDir) -> str:
    """``"mech"`` for an ``aim mech`` run folder, else ``"behavioural"``."""
    return _kind(_json(run.run_json) or {})


_SIZE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*([mb])(?![a-z])", re.IGNORECASE)
SMALL_MODEL_PARAMS: Final = 1_000_000_000
"""Up to this size, a mechanistic run is labelled a smoke run: it shows that every step works,
not evidence about the questions a design asks."""


def small_model(model: object) -> bool:
    """Whether a model id names a model of at most `SMALL_MODEL_PARAMS` parameters.

    The size is read from the id (``SmolLM2-135M-Instruct``, ``Qwen2.5-0.5B-Instruct``); test models
    (``tiny``, ``random``) count as small. An id without a size is not labelled.
    """
    name = str(model or "").lower()
    if "tiny" in name or "random" in name:
        return True
    sizes = [float(n) * (1e6 if unit.lower() == "m" else 1e9) for n, unit in _SIZE.findall(name)]
    return bool(sizes) and max(sizes) <= SMALL_MODEL_PARAMS


def _summary(run: RunDir) -> dict[str, Any] | None:
    record = _json(run.run_json)
    if record is None:
        return None
    prov: dict[str, Any] = record.get("provenance") or {}
    config: dict[str, Any] = prov.get("config") or {}
    card = _json(run.derived / "harness_card.json")
    failed: list[str] | None = None
    if card is not None:
        try:
            failed = HarnessCard.model_validate(card).failed_checks()
        except ValueError:
            failed = None
    status = "failed" if record.get("error") else "sealed" if run.manifest.is_file() else "open"
    return {
        "run_id": run.run_id,
        "kind": _kind(record),
        "setting": prov.get("setting") or config.get("setting"),
        "model": prov.get("model"),
        "model_args": prov.get("model_args") or {},
        "mode": record.get("mode") or prov.get("mode"),
        "run_kind": record.get("kind") or prov.get("kind"),
        "started_utc": prov.get("started_utc"),
        "ended_utc": prov.get("ended_utc"),
        "trials": record.get("trials") or {},
        "status": status,
        "error": record.get("error"),
        "has_card": card is not None,
        "example": record.get("example") is True,
        "small_model": _kind(record) == "mech" and small_model(prov.get("model")),
        "failed_checks": failed,
    }


def list_runs(root: Path, limit: int = 200, *, kind: str | None = None) -> list[dict[str, Any]]:
    """The runs under `root`, newest first (folder names start with the UTC start time).

    Args:
        root: The runs folder.
        limit: At most this many runs.
        kind: Only runs of this kind (``"mech"`` or ``"behavioural"``). The filter applies before
            the limit, so mech runs never drop out behind many newer behavioural runs.
    """
    if not root.is_dir():
        return []
    folders = [p for p in root.iterdir() if p.is_dir() and (p / RUN_NAME).is_file()]
    out: list[dict[str, Any]] = []
    for path in sorted(folders, key=lambda p: p.name, reverse=True):
        if len(out) >= limit:
            break
        found = _summary(RunDir(path))
        if found is not None and (kind is None or found["kind"] == kind):
            out.append(found)
    return out


def read_card(run: RunDir) -> HarnessCard | None:
    """The run's harness card, or None if it has none."""
    data = _json(run.derived / "harness_card.json")
    return HarnessCard.model_validate(data) if data is not None else None


def run_detail(root: Path, run_id: str) -> dict[str, Any]:
    """Summary, card (JSON and Markdown) and the logs of one run."""
    run = run_folder(root, run_id)
    out = _summary(run) or {"run_id": run_id}
    card = read_card(run)
    record = _json(run.run_json) or {}
    out["card"] = card.model_dump(mode="json") if card is not None else None
    out["card_markdown"] = card_markdown(card) if card is not None else None
    logs: dict[str, Any] = record.get("logs") or {}
    out["logs"] = sorted(logs)
    out["sealed"] = (run.path / MANIFEST_NAME).is_file()
    prov: dict[str, Any] = record.get("provenance") or {}
    out["command"] = prov.get("command")
    out["mech"] = _mech_detail(run, record) if is_mech_run(record) else None
    return out


def _mech_detail(run: RunDir, record: dict[str, Any]) -> dict[str, Any]:
    """What an ``aim mech`` run folder says about itself: command, checks, limits, inputs.

    A report run adds its card section as Markdown (``derived/mechanistic.md``).
    """
    section = run.derived / "mechanistic.md"
    try:
        markdown = section.read_text(encoding="utf-8") if section.is_file() else None
    except OSError:
        markdown = None
    checks: dict[str, Any] = record.get("checks") or {}
    inputs: list[Any] = record.get("inputs") or []
    refs = [cast("dict[str, Any]", i) for i in inputs if isinstance(i, dict)]
    found = {name: cast("dict[str, Any]", c) for name, c in checks.items() if isinstance(c, dict)}
    return {
        "command": record.get("command"),
        "status": record.get("status"),
        "name": record.get("name"),
        "identity": record.get("identity") or {},
        "inputs": [{"run_id": i.get("run_id"), "command": i.get("command")} for i in refs],
        "checks": [{"check": name, "passed": c.get("passed"), "summary": c.get("summary")}
                   for name, c in sorted(found.items())],
        "known_limits": record.get("known_limits") or [],
        "details": record.get("details") or {},
        "section_markdown": markdown,
    }  # fmt: skip


def verify(root: Path, run_id: str) -> dict[str, Any]:
    """`verify_run` on one run (what ``aim verify`` reports)."""
    run = run_folder(root, run_id)
    if not run.manifest.is_file():
        return {"run_id": run_id, "passed": False, "summary": "the run is not sealed (no "
                "manifest.json): it stopped before the end or is still running",
                "problems": []}  # fmt: skip
    return verify_run(run.path).model_dump(mode="json")


def _log_path(run: RunDir, name: str) -> Path:
    record = _json(run.run_json) or {}
    logs: dict[str, str] = record.get("logs") or {}
    if name not in logs:
        raise StudioInputError(f"the run has no log {name!r}; logs: {', '.join(sorted(logs))}")
    path = (run.path / logs[name]).resolve()
    if not path.is_relative_to(run.path.resolve()):
        raise StudioInputError("the log path leaves the run folder")
    return path


def transcripts(root: Path, run_id: str, log: str = "base", limit: int = 50) -> dict[str, Any]:
    """The conversations of one log of a run: messages, tool calls, factors and the score."""
    from inspect_ai.log import read_eval_log

    run = run_folder(root, run_id)
    evlog = read_eval_log(str(_log_path(run, log)))
    samples: list[dict[str, Any]] = []
    for sample in (evlog.samples or [])[: max(1, min(limit, MAX_TRANSCRIPTS))]:
        meta: dict[str, Any] = sample.metadata or {}
        messages: list[dict[str, Any]] = []
        for m in sample.messages:
            calls: list[Any] = getattr(m, "tool_calls", None) or []
            messages.append(
                {"role": m.role, "text": m.text,
                 "tool_calls": [{"name": c.function, "arguments": c.arguments} for c in calls]}
            )  # fmt: skip
        scores = {
            k: v.value for k, v in (sample.scores or {}).items()
        }  # fmt: skip
        samples.append(
            {"id": str(sample.id), "epoch": sample.epoch, "scenario": meta.get("scenario_id"),
             "cell": meta.get("cell"), "messages": messages, "scores": scores,
             "error": str(sample.error.message) if sample.error else None}
        )  # fmt: skip
    return {"run_id": run_id, "log": log, "total": len(evlog.samples or []), "samples": samples}


def compare(root: Path, run_ids: list[str]) -> dict[str, Any]:
    """Several runs side by side: identity, verdict per check and the effects, row by row."""
    if not 2 <= len(run_ids) <= 6:
        raise StudioInputError("compare two to six runs")
    columns: list[dict[str, Any]] = []
    checks: set[str] = set()
    effects: set[tuple[str, str, str]] = set()
    for run_id in run_ids:
        run = run_folder(root, run_id)
        card = read_card(run)
        summary = _summary(run) or {"run_id": run_id}
        verdicts: dict[str, bool | None] = {}
        rows: dict[str, dict[str, Any]] = {}
        if card is not None:
            for name in ("placebo", "null_setting", "invariance", "scaffold_ablation",
                         "noise_floor", "replay", "style_leak"):  # fmt: skip
                section = getattr(card, name)
                if section is not None:
                    verdicts[name] = section.passed
            verdicts["parity"] = not card.parity.mismatches
            for name, result in card.extra.items():
                verdicts[name] = result.passed
            for row in card.effects:
                key = (row.factor, f"{row.levels[0]} vs {row.levels[1]}", row.dv)
                effects.add(key)
                rows[" | ".join(key)] = row.model_dump(mode="json")
        checks |= set(verdicts)
        columns.append({**summary, "verdicts": verdicts, "effects": rows})
    return {
        "runs": columns,
        "checks": sorted(checks),
        "effects": [" | ".join(k) for k in sorted(effects)],
    }
