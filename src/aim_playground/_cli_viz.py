"""``aim viz``: write a run's figures and an HTML report (registered on the ``aim`` group)."""

from __future__ import annotations

from pathlib import Path

import click


@click.command()
@click.argument("runs", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for the figures (default: ./aim-figures/<run name>, or "
    "./aim-figures/<run A>-vs-<run B> for a comparison).",
)
@click.option("--sample", help="Sample id to show as the example episode (default: one is chosen).")
@click.option("--dv", help="Dependent variable (default: the one on the run's card).")
@click.option("--force", is_flag=True, help="Replace figures already in --out.")
@click.option(
    "--allow-mismatch",
    is_flag=True,
    help="Compare runs that differ in setting, stimuli, DV or factor levels anyway; the "
    "comparison lists every difference.",
)
def viz(runs: tuple[Path, ...], out: Path | None, sample: str | None, dv: str | None,
        force: bool, allow_mismatch: bool) -> None:  # fmt: skip
    """Draw the figures of one run, or compare several, and write an HTML report.

    RUNS are run folders (as `aim run` writes them), harness_card.json files, Inspect logs or an
    `aim mech report` folder (which gives the mechanistic figure, mech.svg).
    Writes effects.svg, checks.svg, cells.svg and episode.svg (and compare.svg for two or more
    runs) and index.html, a self-contained report that opens in any browser, offline. Nothing
    is written into the run folders, so `aim verify` still passes. Exit code 0 on success, 2 if
    a run cannot be read.
    """
    from .viz import load_run, write_report

    try:
        views = [load_run(r, dv=dv) for r in runs]
    except (FileNotFoundError, ValueError) as error:
        click.echo(f"aim: {error}", err=True)
        click.get_current_context().exit(2)
    folder = out if out is not None else Path("aim-figures") / _default_name(runs)
    try:
        paths = write_report(
            views, folder, sample=sample, overwrite=force, allow_mismatch=allow_mismatch
        )
    except FileExistsError as error:
        click.echo(f"aim: {error.filename or error} already exists. Use --force to replace it.",
                   err=True)  # fmt: skip
        click.get_current_context().exit(2)
    except ValueError as error:
        click.echo(f"aim: {error}", err=True)
        click.get_current_context().exit(2)
    for path in paths:
        click.echo(f"  wrote {path}")
    click.echo(f"Open {paths[-1]} in a browser to read the report.")


def _default_name(runs: tuple[Path, ...]) -> str:
    """One run's name, or the compared runs' names joined by -vs-.

    A comparison then never lands in the folder of its first run's own figures. Past three runs:
    the first run's name and a count.
    """
    stems = [r.resolve().stem for r in runs]
    if len(stems) <= 3:
        return "-vs-".join(stems)
    return f"{stems[0]}-vs-{len(stems) - 1}-more"
