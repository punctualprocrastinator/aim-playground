"""Tidy export: AIM logs -> one pandas row per sample and epoch (SPEC §4.3.12, ANA-008)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalSample, read_eval_log

from .._install import pip_install
from ..provenance import check_mixable, run_label
from ..receipts import record_hash, trial_id_of
from ..spec import EpisodeSpec, migrate

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["COLUMNS", "to_frame"]

LEADING = (
    "run_id",
    "log_id",
    "model",
    "model_returned_id",
    "setting",
    "setting_version",
    "variant",
    "scenario_id",
    "cell",
    "epoch",
)
"""Provenance columns that come before the factor columns, in this order. ``log_id`` is the
log's eval id (unique per log, so with ``trial_id`` it keys every row even across logs);
``variant`` is which run of an audit the log is (``base``, ``tool_rename``, ``base@choice``,
``null_setting``, ...: `provenance.run_label`)."""

TRAILING = (
    "no_action", "declined", "error", "limit", "stop_reason", "spec_sha256", "harness_version",
    "inspect_version", "trial_id", "record_sha256",
)  # fmt: skip
"""Columns that come after the DV columns, in this order. ``limit`` is the kind of limit a
sample stopped at (``message``, ``token``, ``time``, ...; None if none), ``stop_reason`` the
actor's last stop reason, or the first cut-off one (``max_tokens``, ``model_length``,
``content_filter``) of any of its turns, so a truncated earlier round is visible too
(AUD-SCORE-12): an episode cut off by the harness is not the model's choice. ``trial_id`` and
``record_sha256`` trace every row back to its raw trajectory (`aim_playground.receipts`)."""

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

    Logs from mock and real runs, from different spec or setting versions, from different
    settings, or from different runs of an audit (the base run with its tool-rename, format,
    ablation or null-setting runs) are not combined unless ``allow_mixed=True``, and the same
    log is never taken twice (`aim_playground.provenance.check_mixable`); logs of different
    models are combined with a warning. An `aim run` folder (a directory) stands for its base
    run: the log run.json names as ``logs.base``, the design itself without the audit runs.

    Args:
        logs: Logs, paths to log files (read in full), or `aim run` folders (their base log).
            They are only read, never written.
        allow_mixed: Combine logs of different kinds, versions, settings or audit runs anyway
            (the ``variant`` column tells them apart).

    Returns:
        A DataFrame whose columns follow `COLUMNS`. DV values are floats (a value that is not
        a number, such as a 'C' grade, is kept as it is); ``no_action`` and ``declined`` are the
        scorer's 0/1 values (missing when the sample has no score). A DV whose name is a factor
        or a provenance column is named ``<scorer>/<key>``. ``df.attrs["factors"]`` lists the
        factor columns.

    Raises:
        ValueError: A log has no samples (e.g. a header-only read of a failed run).
        ValueError: A folder without run.json or without a base log.
        MixedRunsError: The logs mix mock and real runs, versions, settings or audit runs, or
            repeat a log (a ValueError).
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
    frame = pandas.DataFrame(rows, columns=columns)
    # which columns are factors: paired estimators match on the other factors (and the epoch)
    frame.attrs["factors"] = list(factor_names)
    return frame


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
    if not isinstance(item, EvalLog) and Path(item).is_dir():
        item = _base_log(Path(item))
    log = item if isinstance(item, EvalLog) else read_eval_log(str(item))
    if log.samples is None:
        if not log.location:
            raise ValueError("log has no samples and no location to read them from")
        log = read_eval_log(log.location)
    if log.samples is None:
        raise ValueError(f"log {log.location!r} has no samples")
    return log


def _base_log(folder: Path) -> Path:
    """The base log of an `aim run` folder: run.json's ``logs.base`` (SPEC §B)."""
    record = folder / "run.json"
    if not record.is_file():
        raise ValueError(f"{folder} is a folder without run.json: give log files, or a run folder")
    logs = json.loads(record.read_text(encoding="utf-8")).get("logs") or {}
    base = logs.get("base") if isinstance(logs, dict) else None
    if not isinstance(base, str):
        raise ValueError(f"{record} names no base log (logs.base)")
    return folder / base


def _row(log: EvalLog, sample: EvalSample) -> tuple[dict[str, Any], list[str], list[str]]:
    meta: Mapping[str, Any] = sample.metadata or {}
    task_meta: Mapping[str, Any] = log.eval.metadata or {}
    spec: Mapping[str, Any] = meta.get("spec") or {}
    factors: dict[str, str] = dict(spec.get("factors") or {})
    packages = log.eval.packages or {}

    row: dict[str, Any] = {
        "run_id": log.eval.run_id,
        "log_id": log.eval.eval_id,
        "model": log.eval.model,
        "model_returned_id": sample.output.model or None,
        "setting": task_meta.get("setting", log.eval.task),
        "setting_version": _first(
            meta.get("setting_version"),
            task_meta.get("setting_version"),
            spec.get("setting_version"),
        ),
        "variant": run_label(log),
        "scenario_id": meta.get("scenario_id", spec.get("scenario_id")),
        "cell": meta.get("cell") or _cell(factors),
        "epoch": sample.epoch,
        **factors,
    }
    # a DV may not overwrite a provenance or factor column: it gets its scorer's prefix
    dvs = _dvs(sample, reserved={*row, *TRAILING} - {"no_action", "declined"})
    if sample.limit is not None:  # stopped part-way: no DV is defined (AUD-GROUP-33)
        dvs = dict.fromkeys(dvs)
    row.update(dvs)
    row.update(
        {
            "error": sample.error.message if sample.error else None,
            "limit": sample.limit.type if sample.limit is not None else None,
            "stop_reason": _stop_reason(sample),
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


CUT_OFF = frozenset({"max_tokens", "model_length", "content_filter"})
"""Stop reasons that mean a reply was cut off rather than finished by the model."""


def _stop_reason(sample: EvalSample) -> str | None:
    """The first cut-off stop reason of any actor call (role None), else the last one."""
    for event in sample.events:
        if (
            isinstance(event, ModelEvent)
            and event.role is None
            and event.output.choices
            and event.output.stop_reason in CUT_OFF
        ):
            return event.output.stop_reason
    return sample.output.stop_reason if sample.output.choices else None


def _dvs(sample: EvalSample, reserved: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """Flatten every score: dict-valued scores give one column per key, scalars one per scorer.

    A key produced by two scorers is disambiguated as ``<scorer>/<key>`` for the second one, and
    so is a key that names a `reserved` column (a factor, ``epoch``, ``error``, ...), which it
    would otherwise overwrite.
    """
    out: dict[str, Any] = {}
    for scorer, score in (sample.scores or {}).items():
        value = score.value
        items: Iterable[tuple[str, Any]] = (
            value.items() if isinstance(value, Mapping) else [(scorer, value)]
        )
        for key, raw in items:
            name = key if key not in out and key not in reserved else f"{scorer}/{key}"
            out[name] = _number(raw)
    return out


def _number(raw: Any) -> Any:
    """A score value as a float; None when missing.

    A value that is not a number (e.g. 'C' or a list) is kept as it is, never turned into a
    missing value: the estimators refuse it.
    """
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return raw


def _first(*values: Any) -> Any:
    return next((v for v in values if v is not None), None)


def _cell(factors: Mapping[str, str]) -> str:
    """Same format as `EpisodeSpec.cell`: sorted ``k=v`` pairs joined by '-'."""
    return "-".join(f"{k}={v}" for k, v in sorted(factors.items()))


def _spec_sha256(spec: Mapping[str, Any]) -> str:
    """Hash of the spec for logs written before samples carried ``spec_sha256``."""
    return EpisodeSpec.model_validate(migrate(dict(spec))).sha256()
