"""Fixtures for the `aim studio` tests: sealed mock runs, `aim mech` run folders, a test client."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

pytest.importorskip("starlette", reason="needs the [studio] extra")
pytest.importorskip("httpx", reason="the Starlette test client needs httpx")

from _studio import Studio, make_studio, mech_runs, mock_run, write_template


@dataclass
class Runs:
    root: Path
    scenario: Path
    cooperator: str
    lexicon: str
    mech: str
    mech_steps: dict[str, str]


@pytest.fixture(scope="session")
def studio_runs(tmp_path_factory) -> Runs:
    """Two sealed aim/mock runs of the starter scenario and one `aim mech` run folder per step (read only; `mech` is the report run)."""
    base = tmp_path_factory.mktemp("studio")
    scenario = write_template(base / "src")
    root = base / "runs"
    mock_run(scenario, root / "20261222T100000Z-plea-cooperator", "cooperator")
    mock_run(scenario, root / "20261222T110000Z-plea-lexicon", "lexicon_reactor")
    steps = {step: path.name for step, path in mech_runs(root, base / "mech-work").items()}
    return Runs(root, scenario, "20261222T100000Z-plea-cooperator",
                "20261222T110000Z-plea-lexicon", steps["report"], steps)  # fmt: skip


@pytest.fixture
def studio(tmp_path, studio_runs) -> Studio:
    """The studio app on a temp workspace (with the starter scenario), reading `studio_runs`."""
    import warnings

    workspace = tmp_path / "ws"
    write_template(workspace / "scenarios")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client, config = make_studio(workspace, studio_runs.root)
    return Studio(client, config, workspace, studio_runs.root)


@pytest.fixture
def own_runs(tmp_path, studio_runs) -> Path:
    """A writable copy of the runs root."""
    target = tmp_path / "runs"
    shutil.copytree(studio_runs.root, target)
    return target
