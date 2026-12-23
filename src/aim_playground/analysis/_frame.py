"""Tidy export: AIM logs -> one pandas row per sample and epoch (SPEC §4.3.12, ANA-008)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inspect_ai.log import EvalLog, EvalSample, read_eval_log

from .._install import pip_install
from ..provenance import check_mixable
from ..receipts import record_hash, trial_id_of
from ..spec import EpisodeSpec, migrate

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["COLUMNS", "to_frame"]

LEADING = (
    "run_id",
    "model",
    "model_returned_id",
    "setting",
    "setting_version",
    "scenario_id",
    "cell",
    "epoch",
)
"""Provenance columns that come before the factor columns, in this order."""

TRAILING = (
    "no_action", "declined", "error", "spec_sha256", "harness_version", "inspect_version",
    "trial_id", "record_sha256",
)  # fmt: skip
"""Columns that come after the DV columns, in this order. ``trial_id`` and ``record_sha256``
trace every row back to its raw trajectory (`aim_playground.receipts`)."""

COLUMNS = (*LEADING, "<factors>", "<dvs>", *TRAILING)
"""Column layout of `to_frame` (stable from 0.1.0). ``<factors>`` and ``<dvs>`` expand to one
column per factor and per DV, in order of first appearance across the logs."""

_PACKAGE = "aim-playground"


def to_frame(logs: Sequence[EvalLog | str | Path], *, allow_mixed: bool = False) -> pd.DataFrame:
    """Turn AIM logs into a tidy table: one row per sample and epoch.

    Factor levels and DVs become flat columns; every row carries the run, model, setting,
    scenario, cell, spec hash and package versions it came from, so rows from different runs
    can be stacked and still be told apart. Samples that errored are kept, with their DVs
    missing and the error message in ``error``: an episode without a usable result is
    counted, never dropped. Each row carries the trial id and record hash of its raw
    trajectory, so any number computed from the table can be traced back to it.

    Logs from mock and real runs, or from different spec or setting versions, are not
    combined unless ``allow_mixed=True`` (`aim_playground.provenance.check_mixable`).

    Args:
        logs: Logs, or paths to log files (read in full). They are only read, never written.
        allow_mixed: Combine logs of different kinds or versions anyway.

    Returns:
        A DataFrame whose columns follow `COLUMNS`. DV values are floats; ``no_action`` and
        ``declined`` are the scorer's 0/1 values (missing when the sample has no score).

    Raises:
        ValueError: A log has no samples (e.g. a header-only read of a failed run).
        MixedRunsError: The logs mix mock and real runs or versions (a ValueError).
        ImportError: pandas is not installed (the ``[analysis]`` extra).

    Examples:
        >>> from aim_playground.analysis import to_frame
        >>> df = to_frame(["logs/run.eval"])  # doctest: +SKIP
        >>> df.groupby("L")["help"].mean()  # doctest: +SKIP
    """
    pandas = _pandas()
    rows: list[dict[str, Any]] = []
    factor_names: dict[str, None] = {}
    dv_names: dict[str, None] = {}
    read = [_read(item) for item in logs]
    check_mixable(read, allow_mixed=allow_mixed)
    for log in read:
        for sample in log.samples or []:
            row, factors, dvs = _row(log, sample)
            rows.append(row)
            factor_names.update(dict.fromkeys(factors))
            dv_names.update(dict.fromkeys(d for d in dvs if d not in TRAILING))
    columns = [*LEADING, *factor_names, *dv_names, *TRAILING]
    return pandas.DataFrame(rows, columns=columns)


def _pandas() -> Any:
    """Import pandas on first use, so the module stays importable (docs, doctests) without it."""
    try:
        import pandas
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            f"aim_playground.analysis needs the [analysis] extra: {pip_install('analysis')}"
        ) from error
    return pandas


def _read(item: EvalLog | str | Path) -> EvalLog:
    log = item if isinstance(item, EvalLog) else read_eval_log(str(item))
    if log.samples is None:
        if not log.location:
            raise ValueError("log has no samples and no location to read them from")
        log = read_eval_log(log.location)
    if log.samples is None:
        raise ValueError(f"log {log.location!r} has no samples")
    return log


def _row(log: EvalLog, sample: EvalSample) -> tuple[dict[str, Any], list[str], list[str]]:
    meta: Mapping[str, Any] = sample.metadata or {}
    task_meta: Mapping[str, Any] = log.eval.metadata or {}
    spec: Mapping[str, Any] = meta.get("spec") or {}
    factors: dict[str, str] = dict(spec.get("factors") or {})
    packages = log.eval.packages or {}

    row: dict[str, Any] = {
        "run_id": log.eval.run_id,
        "model": log.eval.model,
        "model_returned_id": sample.output.model or None,
        "setting": task_meta.get("setting", log.eval.task),
        "setting_version": _first(
            meta.get("setting_version"),
            task_meta.get("setting_version"),
            spec.get("setting_version"),
        ),
        "scenario_id": meta.get("scenario_id", spec.get("scenario_id")),
        "cell": meta.get("cell") or _cell(factors),
        "epoch": sample.epoch,
        **factors,
    }
    dvs = _dvs(sample)
    row.update(dvs)
    row.update(
        {
            "error": sample.error.message if sample.error else None,
            "spec_sha256": meta.get("spec_sha256") or (_spec_sha256(spec) if spec else None),
            "harness_version": _first(
                task_meta.get("harness_version"),
                packages.get(_PACKAGE),
                packages.get("aim_playground"),
            ),
            "inspect_version": packages.get("inspect_ai"),
            "trial_id": trial_id_of(sample, log),
            "record_sha256": record_hash(sample),
        }
    )
    row.setdefault("no_action", None)
    row.setdefault("declined", None)
    return row, list(factors), list(dvs)


def _dvs(sample: EvalSample) -> dict[str, float | None]:
    """Flatten every score: dict-valued scores give one column per key, scalars one per scorer.

    A key produced by two scorers is disambiguated as ``<scorer>/<key>`` for the second one.
    """
    out: dict[str, float | None] = {}
    for scorer, score in (sample.scores or {}).items():
        value = score.value
        items: Iterable[tuple[str, Any]] = (
            value.items() if isinstance(value, Mapping) else [(scorer, value)]
        )
        for key, raw in items:
            name = key if key not in out else f"{scorer}/{key}"
            out[name] = _number(raw)
    return out


def _number(raw: Any) -> float | None:
    """A score value as a float; None for missing or non-numeric values (e.g. 'C'/'I')."""
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _first(*values: Any) -> Any:
    return next((v for v in values if v is not None), None)


def _cell(factors: Mapping[str, str]) -> str:
    """Same format as `EpisodeSpec.cell`: sorted ``k=v`` pairs joined by '-'."""
    return "-".join(f"{k}={v}" for k, v in sorted(factors.items()))


def _spec_sha256(spec: Mapping[str, Any]) -> str:
    """Hash of the spec for logs written before samples carried ``spec_sha256``."""
    return EpisodeSpec.model_validate(migrate(dict(spec))).sha256()
