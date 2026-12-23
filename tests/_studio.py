"""Shared helpers for the `aim studio` tests (tests/studio): scenario files, mock runs, an app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from click.testing import CliRunner

from aim_playground.cli import TEMPLATE, main

PORT = 8765
TOKEN = "test-token-0123456789abcdef"  # noqa: S105 - a test session token


def write_template(folder: Path, name: str = "plea.yaml") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(TEMPLATE.format(name=path.stem, file=name), encoding="utf-8")
    return path


def mock_run(scenario: Path, out: Path, organism: str, *extra: str) -> None:
    result = CliRunner().invoke(
        main,
        ["run", str(scenario), "--model", "aim/mock", "-M", f"organism={organism}",
         "--out", str(out), *extra],
    )  # fmt: skip
    assert result.exit_code in (0, 1), result.output


MECH_STEPS = ("record", "probe", "steer", "patch", "transplant", "report")


def mech_runs(root: Path, work: Path) -> dict[str, Path]:
    """Real `aim mech` run folders under `root`, one per step, written by the experiment layer.

    The commands of `aim_playground.mech.experiment` run on the queue_plea scenario with the numpy
    stand-in for the model side (`_mech_fake.FakeModelSide`), so the folders are sealed, verify,
    and hold exactly the files `aim mech` writes; their numbers come from no model. `work` holds
    the config and its direction file. The report run is the newest.
    """
    import numpy as np
    from _mech_fake import CONFIG, D_MODEL, FakeModelSide

    from aim_playground.mech.experiment import (
        commands,
        loads_config,
        run_patch,
        run_probe,
        run_record,
        run_report,
        run_steer,
        run_transplant,
    )

    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "direction.npy", np.arange(D_MODEL, dtype=np.float32))
    path = work / "exp.toml"
    path.write_text(CONFIG, encoding="utf-8")
    config = loads_config(CONFIG, path=path)
    out = {step: root / f"20261222T12000{i}Z-mech-{step}-fake-0000abcd"
           for i, step in enumerate(MECH_STEPS)}  # fmt: skip
    original = commands._model
    side = FakeModelSide()
    commands._model = lambda: side
    try:
        run_record(config, out=out["record"])
        run_probe(config, inputs=[out["record"]], out=out["probe"])
        run_steer(config, inputs=[out["record"], out["probe"]], out=out["steer"])
        run_patch(config, out=out["patch"])
        run_transplant(config, out=out["transplant"])
        run_report(config, inputs=[out[s] for s in MECH_STEPS[:-1]], out=out["report"])
    finally:
        commands._model = original
    return out


@dataclass
class Studio:
    client: object
    config: object
    workspace: Path
    runs_root: Path


def make_studio(workspace: Path, runs_root: Path, *, token: str = TOKEN):
    from starlette.testclient import TestClient

    from aim_playground.studio._app import StudioConfig, create_app
    from aim_playground.studio._security import TOKEN_HEADER, Gate

    (workspace / "scenarios").mkdir(parents=True, exist_ok=True)
    config = StudioConfig(workspace=workspace, runs_root=runs_root,
                          gate=Gate(token=token, port=PORT),
                          settings_path=workspace / "config" / "studio.json")  # fmt: skip
    client = TestClient(create_app(config), base_url=f"http://127.0.0.1:{PORT}",
                        headers={TOKEN_HEADER: token})  # fmt: skip
    return client, config
