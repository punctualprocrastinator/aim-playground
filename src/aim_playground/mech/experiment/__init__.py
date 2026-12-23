"""Mechanistic experiments from a config file, with run folders, receipts and a card section.

The experiment layer turns the mech primitives (recording, probes, steering, ablation,
activation patching, K/V transplant) into runs a researcher drives from one TOML file, the way
behavioural runs are driven from a scenario file::

    aim mech validate exp.toml
    aim mech record     exp.toml                       # -> aim-runs/<id>-mech-record-...
    aim mech probe      exp.toml --from <record run>
    aim mech steer      exp.toml --from <record run> --from <probe run>
    aim mech patch      exp.toml
    aim mech transplant exp.toml
    aim mech report     exp.toml --from <run> ... [--card harness_card.json]

The same steps from Python::

    from aim_playground.mech.experiment import load_config, run_record, run_probe
    config = load_config("exp.toml")
    record = run_record(config)
    probe = run_probe(config, inputs=[record.path])

Each call writes one immutable run folder (`folder.MechRunWriter`): raw arrays and results
written once, provenance, an artifact receipt chaining every raw file into a run root, and a
manifest; ``aim verify`` checks it like any run. Importing this package needs no torch; the
commands that run a model need the ``[mech]`` extra (`MissingExtraError` otherwise).

Guide: docs/guides/interpretability.md. Config reference: `config.MechConfig`.
"""

from __future__ import annotations

from ..record import ActivationSet, SampleRow, load_activations
from .commands import (
    COMMAND_FUNCTIONS,
    MechRunFailed,
    MissingExtraError,
    build_section,
    run_patch,
    run_probe,
    run_record,
    run_report,
    run_steer,
    run_transplant,
)
from .config import MECH_CONFIG_VERSION, MechConfig, MechConfigError, load_config, loads_config
from .folder import COMMANDS, MECH_RUN_VERSION, MechInputError, MechRun, open_input

__all__ = [
    "ActivationSet",
    "COMMANDS",
    "COMMAND_FUNCTIONS",
    "MECH_CONFIG_VERSION",
    "MECH_RUN_VERSION",
    "MechConfig",
    "MechConfigError",
    "MechInputError",
    "MechRun",
    "MechRunFailed",
    "MissingExtraError",
    "SampleRow",
    "build_section",
    "load_activations",
    "load_config",
    "loads_config",
    "open_input",
    "run_patch",
    "run_probe",
    "run_record",
    "run_report",
    "run_steer",
    "run_transplant",
]
