"""The run-folder lifecycle behind ``aim run`` and the ``aim verify`` command.

Kept out of ``cli.py`` so the data-hygiene rules live in one place: ``cli.run`` calls
`RunSession.start` before the first trial, `RunSession.finish` after the last, and
`RunSession.fail` when the run stops; ``verify`` is registered on the ``aim`` group.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from .prereg import (
    Mode,
    Preregistration,
    TrialAccount,
    account_trials,
    append_deviation,
    prereg_hash,
)
from .provenance import Provenance, collect_provenance, redact_text, utc_now
from .rundir import (
    RunDir,
    append_index,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    default_root,
    verify_run,
    write_manifest,
)

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog

    from .card import HarnessCard

__all__ = ["RunSession", "loud_warning", "verify"]


def loud_warning(text: str) -> None:
    """A warning that cannot be missed: boxed, on stderr."""
    bar = "!" * 78
    click.echo(f"{bar}\nWARNING: {text}\n{bar}", err=True)


class RunSession:
    """One ``aim run``: its folder, provenance, preregistration and lab-notebook entries."""

    def __init__(self, run: RunDir, provenance: Provenance, prereg_file: Path | None,
                 prereg: Preregistration | None, planned_n: int,
                 deviations: Sequence[str], stop_reason: str | None,
                 specs: Sequence[Any] = (), epochs: int = 1) -> None:  # fmt: skip
        self.run = run
        self.specs = list(specs)
        self.epochs = epochs
        self.provenance = provenance
        self.prereg_file = prereg_file
        self.prereg = prereg
        self.planned_n = planned_n
        self.deviations = list(deviations)
        self.stop_reason = stop_reason
        self.prereg_sha256 = prereg_hash(prereg_file) if prereg_file is not None else None
        self.logs: dict[str, str] = {}
        self.account: TrialAccount | None = None

    # --- before the first trial ------------------------------------------------------------

    @staticmethod
    def check_plan(
        *,
        model: str,
        mode: Mode,
        prereg: Preregistration | None,
        design_n: int,
        limit_n: int,
        deviations: Sequence[str],
        real: bool,
        limit: int | None = None,
    ) -> tuple[int, str | None]:
        """Planned N and the reason the run stops short of it (None if it does not).

        Raises:
            ValueError: A preregistered N differs from what will run and no ``--deviation``
                says why.
        """
        if mode == "confirmatory" and prereg is None and real:
            loud_warning(
                f"a confirmatory run of {model} without a preregistration. Write one "
                "(docs/research-hygiene.md) and pass --prereg FILE, or label the run "
                "--mode exploratory."
            )
        planned = prereg.planned_n if prereg is not None else design_n
        if prereg is not None and limit_n != planned and not deviations:
            raise ValueError(
                f"the preregistration plans {planned} trials but this run makes {limit_n}; "
                "run the planned N, or record why with --deviation 'reason' (it goes to the "
                "append-only deviations log)"
            )
        if limit_n < planned:
            reasons = list(deviations) or [
                f"--limit {limit} given on the command line"
                if limit
                else "fewer trials than planned"
            ]
            return planned, "; ".join(reasons)
        return planned, None

    @classmethod
    def start(
        cls,
        *,
        name: str,
        out: Path | None,
        force: bool,
        provenance_args: dict[str, Any],
        prereg_file: Path | None,
        prereg: Preregistration | None,
        planned_n: int,
        deviations: Sequence[str],
        stop_reason: str | None,
        specs: Sequence[Any] = (),
        epochs: int = 1,
    ) -> RunSession:
        """Create the run folder and record the run before anything is evaluated.

        Raises:
            FileExistsError: ``--out`` holds files (or a run) already.
            ValueError: The default output folder is inside the harness source tree.
        """
        run = (
            RunDir.at(out, force=force) if out is not None else RunDir.create(default_root(), name)
        )
        provenance = collect_provenance(run_id=run.run_id, **provenance_args)
        session = cls(run, provenance, prereg_file, prereg, planned_n, deviations, stop_reason,
                      specs=specs, epochs=epochs)  # fmt: skip
        if prereg_file is not None:
            atomic_write_bytes(  # no-overwrite, never through a link (a --force folder)
                run.raw / f"prereg{prereg_file.suffix or '.yaml'}", prereg_file.read_bytes()
            )
        for text in deviations:
            append_deviation(run.deviations, run_id=run.run_id, what="departs from the plan",
                             reason=text)  # fmt: skip
        session._write_record("running")
        append_index(run, "started", **session._index_details())
        for warning in provenance.warnings:
            loud_warning(warning)
        return session

    # --- after the run -------------------------------------------------------------------------

    def finish(self, card: HarnessCard, base: EvalLog, logs: dict[str, str]) -> list[Path]:
        """Write derived outputs, the final record and the manifest; returns the files written."""
        from .card import card_markdown
        from .receipts import (
            _run_identity,  # pyright: ignore[reportPrivateUsage]
            make_receipt,
            planned_trial_ids,
        )

        self.logs = {k: self._rel(v) for k, v in logs.items()}
        returned = sorted({s.output.model for s in base.samples or [] if s.output.model})
        self.provenance = self.provenance.model_copy(
            update={"ended_utc": utc_now(), "models_returned": returned}
        )
        model, counterpart, seed = _run_identity(base)
        planned_ids = (
            planned_trial_ids(
                self.specs, model=model, counterpart=counterpart, seed=seed, epochs=self.epochs
            )
            if self.specs
            else None
        )
        account = account_trials(
            base, planned=self.planned_n, planned_ids=planned_ids, stop_reason=self.stop_reason
        )
        receipt = make_receipt(
            base, prereg_sha256=self.prereg_sha256,
            provenance=self.provenance.model_dump(mode="json"),
        )  # fmt: skip
        derived = self.run.derived
        as_json = atomic_write_text(
            derived / "harness_card.json", card.model_dump_json(indent=2) + "\n"
        )
        as_md = atomic_write_text(derived / "harness_card.md", card_markdown(card))
        # atomic and no-overwrite like every other run file: never through a link left in a
        # --force folder (the bytes are exactly `write_receipt`'s)
        receipt_path = atomic_write_text(
            derived / "receipt.json", receipt.model_dump_json(indent=2) + "\n"
        )
        trials = atomic_write_json(derived / "trials.json", account.model_dump(mode="json"))
        self._write_record("completed", account=account, run_root=receipt.run_root)
        manifest = write_manifest(
            self.run, run_root=receipt.run_root,
            trials={e.trial_id or f"{e.sample_id}@{e.epoch}": e.record_sha256 or ""
                    for e in receipt.entries},
        )  # fmt: skip
        append_index(self.run, "completed", **self._index_details(),
                     run_root=manifest.run_root, trials=account.counts())  # fmt: skip
        self.account = account
        return [as_json, as_md, receipt_path, trials, self.run.run_json, self.run.manifest]

    def fail(self, error: BaseException) -> None:
        """Record a run that did not complete (in run.json and the index); never raises."""
        event = "aborted" if isinstance(error, KeyboardInterrupt) else "failed"
        self.provenance = self.provenance.model_copy(update={"ended_utc": utc_now()})
        # provider errors can quote a key, a signed URL or an auth header (SEC-018)
        message = redact_text(str(error))
        with contextlib.suppress(OSError):  # a full disk must not hide the original error
            self._write_record(event, error=message or type(error).__name__)
            append_index(self.run, event, **self._index_details(), error=message)

    # --- helpers -------------------------------------------------------------------------------

    def _rel(self, location: str) -> str:
        path = Path(location)
        try:
            return path.resolve().relative_to(self.run.path.resolve()).as_posix()
        except ValueError:
            return location

    def _index_details(self) -> dict[str, Any]:
        p = self.provenance
        return {"kind": p.kind, "mode": p.mode, "model": p.model, "setting": p.setting,
                "prereg_sha256": self.prereg_sha256}  # fmt: skip

    def _write_record(self, status: str, *, account: TrialAccount | None = None,
                      run_root: str | None = None, error: str | None = None) -> None:  # fmt: skip
        record: dict[str, Any] = {
            "run_id": self.run.run_id,
            "status": status,
            "kind": self.provenance.kind,
            "mode": self.provenance.mode,
            "prereg_sha256": self.prereg_sha256,
            "planned_n": self.planned_n,
            "stop_reason": self.stop_reason,
            "run_root": run_root,
            "logs": self.logs,
            "trials": account.counts() if account is not None else None,
            "error": error,
            "provenance": self.provenance.model_dump(mode="json"),
        }
        atomic_write_json(self.run.run_json, record, overwrite=self.run.run_json.exists())


@click.command()
@click.argument("run", type=click.Path(file_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")
def verify(run: Path, as_json: bool) -> None:
    """Check a run folder for tampering or corruption.

    Re-hashes every file against manifest.json and checks the receipt against the raw log,
    naming each trial whose record was edited, deleted, reordered or inserted. Exit code 0:
    the run is intact; 1: something changed; 2: RUN is not a sealed run folder.
    """
    try:
        result = verify_run(run)
    except FileNotFoundError as error:
        click.echo(f"aim: {error}", err=True)
        click.get_current_context().exit(2)
    if as_json:
        click.echo(result.model_dump_json(indent=2))
    else:
        click.echo(f"{result.run_id}: {'intact' if result.passed else 'CHANGED'}. {result.summary}")
        if result.run_root:
            click.echo(f"  run root {result.run_root}")
        if result.trials:
            click.echo("  trials: " + ", ".join(f"{k} {v}" for k, v in result.trials.items()))
        for problem in result.problems:
            where = problem.path or ""
            trial = f" trial {problem.trial_id[:12]}" if problem.trial_id else ""
            click.echo(f"  {problem.kind:<9} {where}{trial}: {problem.detail}")
    click.get_current_context().exit(0 if result.passed else 1)
