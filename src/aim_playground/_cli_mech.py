"""``aim mech``: mechanistic experiments from a config file (registered by `aim_playground.cli`).

Thin wrapper over `aim_playground.mech.experiment`: each subcommand calls the function of the
same name and prints where the run folder is. Exit codes follow SPEC §4.4:

- 0: the run completed and every built-in sanity check passed;
- 1: the config has problems (each printed), or the run completed and a sanity check failed;
- 2: refusal or usage error: missing file, an input run that changed or does not fit, a design
  the operation is not defined for, a non-empty ``--out``, or no ``[mech]`` extra;
- 3: runtime failure after the run folder was created (the folder is sealed as ``failed``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

import click

from .mech.experiment import (
    COMMAND_FUNCTIONS,
    MechConfig,
    MechConfigError,
    MechInputError,
    MechRun,
    MechRunFailed,
    MissingExtraError,
    load_config,
)
from .provenance import redact_text

__all__ = ["mech"]

EXIT_OK, EXIT_PROBLEM, EXIT_USAGE, EXIT_RUNTIME = 0, 1, 2, 3


def _stop(code: int, message: str) -> NoReturn:
    click.echo(f"aim: {message}", err=True)
    click.get_current_context().exit(code)


def _config(path: Path) -> MechConfig:
    try:
        return load_config(path)
    except MechConfigError as error:
        click.echo(str(error))
        click.get_current_context().exit(EXIT_PROBLEM)


def _print_run(run: MechRun) -> None:
    click.echo(f"{run.command}: {run.status}. Run folder: {run.path}")
    if run.run_root:
        click.echo(f"  run root {run.run_root}")
    for name, check in sorted(run.checks.items()):
        verdict = {True: "pass", False: "FAIL", None: "no verdict"}[check.passed]
        click.echo(f"  check {name}: {verdict}. {check.summary}")
    for limit in run.known_limits:
        click.echo(f"  known limit {limit['check']}: {limit['reason']}")


def _invoke(command: str, config_path: Path, **kwargs: Any) -> None:
    config = _config(config_path)
    function: Callable[..., MechRun] = COMMAND_FUNCTIONS[command]  # type: ignore[index]
    try:
        run = function(config, **kwargs)
    except MechRunFailed as error:
        _stop(EXIT_RUNTIME, redact_text(str(error)))
    except (MechInputError, MissingExtraError, OSError) as error:
        # OSError: a non-empty --out (FileExistsError), a missing direction or model file
        _stop(EXIT_USAGE, redact_text(str(error)))
    except MechConfigError as error:
        click.echo(str(error))
        click.get_current_context().exit(EXIT_PROBLEM)
    except ValueError as error:
        _stop(EXIT_USAGE, f"refused: {redact_text(str(error))}")
    _print_run(run)
    click.get_current_context().exit(EXIT_OK if run.passed else EXIT_PROBLEM)


_CONFIG = click.argument("config", type=click.Path(exists=True, dir_okay=False, path_type=Path))
_OUT = click.option(
    "--out", type=click.Path(file_okay=False, path_type=Path),
    help="Write the run into exactly this folder (new or empty). Default: a new folder under "
    "the config's `out`, else $AIM_RUNS_DIR, else ./aim-runs.",
)  # fmt: skip
_FORCE = click.option("--force", is_flag=True, help="Write into a non-empty --out folder.")
_FROM = click.option(
    "--from", "inputs", multiple=True, type=click.Path(file_okay=False, path_type=Path),
    help="An earlier mech run folder this command reads (repeatable).",
)  # fmt: skip


@click.group()
def mech() -> None:
    """Mechanistic experiments on an open model, from a TOML config (needs [mech] to run).

    record activations, fit probes with honest baselines, steer and ablate directions, patch
    activations, transplant keys and values, and report a mechanistic card section. Every
    command writes one sealed run folder that `aim verify` checks.
    """


@mech.command()
@_CONFIG
@click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")
def validate(config: Path, as_json: bool) -> None:
    """Check a mech config and its scenario names; print what each command would run."""
    try:
        cfg = load_config(config)
    except MechConfigError as error:
        if as_json:
            click.echo(json.dumps({"valid": False, "problems": error.problems}, indent=2))
        else:
            click.echo(str(error))
        click.get_current_context().exit(EXIT_PROBLEM)
    plan = _plan(cfg)
    if as_json:
        click.echo(json.dumps({"valid": True, "name": cfg.name, "commands": plan}, indent=2))
        return
    click.echo(f"{config}: valid mech config {cfg.name!r} for {cfg.model.id} "
               f"({cfg.model.dtype} on {cfg.model.device})")  # fmt: skip
    for command, what in plan.items():
        click.echo(f"  aim mech {command}: {what}")


def _plan(cfg: MechConfig) -> dict[str, str]:
    r = cfg.record
    plan = {"record": f"{r.hook} at layers {r.layers}, positions {', '.join(r.positions)}"}
    if cfg.probe:
        plan["probe"] = ", ".join(
            f"{p.name} ({p.label}={p.positive}, {p.method})" for p in cfg.probe
        )
    parts: list[str] = []
    if cfg.steer:
        parts.append(f"steer {', '.join(cfg.steer.directions)} on {cfg.steer.span} at alphas "
                     f"{cfg.steer.alphas}, {cfg.steer.n_random} random/seed")  # fmt: skip
    if cfg.ablate:
        parts.append(f"ablate {', '.join(cfg.ablate.directions)} on {cfg.ablate.span}")
    if parts:
        plan["steer"] = "; ".join(parts)
    if cfg.patch:
        where = f" at layers {cfg.patch.layers}, positions {', '.join(cfg.patch.positions)}"
        plan["patch"] = ", ".join(p.name for p in cfg.patch.pairs) + where
    if cfg.transplant:
        plan["transplant"] = f"event block {cfg.transplant.event!r}, paths {cfg.transplant.paths}"
    return plan


@mech.command()
@_CONFIG
@_OUT
@_FORCE
def record(config: Path, out: Path | None, force: bool) -> None:
    """Record activations at the [record] layers and positions, and the clean readouts."""
    _invoke("record", config, out=out, force=force, argv=[str(config)])


@mech.command()
@_CONFIG
@_FROM
@_OUT
@_FORCE
def probe(config: Path, inputs: Sequence[Path], out: Path | None, force: bool) -> None:
    """Fit the [[probe]] sections on a record run (--from), with control and BoW baselines."""
    _invoke("probe", config, inputs=list(inputs), out=out, force=force, argv=[str(config)])


@mech.command()
@_CONFIG
@_FROM
@_OUT
@_FORCE
def steer(config: Path, inputs: Sequence[Path], out: Path | None, force: bool) -> None:
    """Steering dose-response vs random directions ([steer]) and directional ablation ([ablate]).

    Directions from probes or mean differences need the probe or record run (--from).
    """
    _invoke("steer", config, inputs=list(inputs), out=out, force=force, argv=[str(config)])


@mech.command()
@_CONFIG
@_OUT
@_FORCE
def patch(config: Path, out: Path | None, force: bool) -> None:
    """Activation patching for the [patch] pairs: recovery by layer and position."""
    _invoke("patch", config, out=out, force=force, argv=[str(config)])


@mech.command()
@_CONFIG
@_OUT
@_FORCE
def transplant(config: Path, out: Path | None, force: bool) -> None:
    """K/V block transplant 2x2 ([transplant]): event block x post-event block."""
    _invoke("transplant", config, out=out, force=force, argv=[str(config)])


@mech.command()
@_CONFIG
@_FROM
@click.option(
    "--card", type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A behavioural harness_card.json: also write a copy with the mechanistic section.",
)  # fmt: skip
@_OUT
@_FORCE
def report(
    config: Path, inputs: Sequence[Path], card: Path | None, out: Path | None, force: bool
) -> None:
    """Build the card's mechanistic section from mech runs (--from, repeatable)."""
    _invoke("report", config, inputs=list(inputs), card=card, out=out, force=force,
            argv=[str(config)])  # fmt: skip
