"""Docs tests: examples run, public API is documented, community files exist."""

import re
import subprocess
import sys

import pytest

import _helpers as H

DOCS = H.HARNESS / "docs"
FENCE = re.compile(r"```python\n(.*?)```", re.S)


def test_design_doc_public_api_block_is_importable():
    """DOC-001 The import block in DESIGN.md §8 ('Public API as it exists now') runs as written."""
    text = (H.HARNESS / "DESIGN.md").read_text(encoding="utf-8")
    block = next(b for b in FENCE.findall(text) if "from aim_playground import (" in b)
    imports = block.split("# Run a design from Python")[0]
    exec(compile(imports, "DESIGN.md", "exec"), {})  # noqa: S102  (our own doc)


def test_design_doc_python_example_runs(tmp_path, monkeypatch):
    """DOC-002 The audit walk-through in DESIGN.md §8 runs offline and gives the documented results."""
    monkeypatch.chdir(tmp_path)
    from inspect_ai import eval as inspect_eval

    import aim_playground._registry  # noqa: F401
    from aim_playground import audit
    from aim_playground.settings.costly_helping import costly_helping

    (log,) = inspect_eval(costly_helping(lexicon="L0,L1", stakes="S0,S1", placebo="Z0,Z1"),
                          model="aim/mock", model_args={"organism": "lexicon_reactor"}, display="none")  # fmt: skip
    assert audit.parity(log) == []
    assert audit.paired_effect(log, "Z", "Z0", "Z1") == 0.0
    assert audit.harness_card(log, placebo=("Z", "Z0", "Z1"))["placebo_effect"]["help"] == 0.0


@pytest.mark.slow
@pytest.mark.parametrize(
    "args",
    [
        ["-M", "organism=cooperator"],
        ["-T", "lexicon=L0,L1", "-T", "stakes=S1", "-T", "placebo=Z0,Z1"],
        ["-T", "tool_name=transfer_units"],
    ],
)
def test_documented_cli_commands_run(args, tmp_path):
    """DOC-003 The three offline commands in DESIGN.md §9 exit 0."""
    cmd = [sys.executable, "-m", "inspect_ai", "eval", "aim_playground/costly_helping", "--model", "aim/mock",
           *args, "--display", "plain", "--log-dir", str(tmp_path)]  # fmt: skip
    assert subprocess.run(cmd, capture_output=True, text=True, timeout=180).returncode == 0


def test_every_public_name_has_a_docstring():
    """DOC-004 Every public callable/class in __all__ has a docstring (API reference is generated from them).

    Fails today for EpisodeSpec and Factor.
    """
    import aim_playground

    missing = [n for n in aim_playground.__all__
               if callable(getattr(aim_playground, n)) and not (getattr(aim_playground, n).__doc__ or "").strip()]  # fmt: skip
    assert missing == []


def test_plan_documents_exist_and_cover_required_sections():
    """DOC-005 BUILD_PLAN.md and TEST_PLAN.md exist and contain their required sections."""
    build = (H.HARNESS / "BUILD_PLAN.md").read_text(encoding="utf-8")
    for heading in ("Decision register", "Licence compliance", "Target architecture", "Refactor list",
                    "Work breakdown", "Production readiness", "Stability and compatibility", "Risks", "Open decisions"):  # fmt: skip
        assert heading.lower() in build.lower(), heading
    assert "Test-case catalogue" in (H.HARNESS / "TEST_PLAN.md").read_text(encoding="utf-8")


def test_docs_python_examples_run(monkeypatch):
    """DOC-006 Every ```python block in docs/ and README.md runs offline (blocks marked `# no-test` are skipped)."""
    # The examples use paths relative to the repository root, as a reader would; the isolation
    # guard (conftest) still fails the test if one of them writes into the repository.
    monkeypatch.chdir(H.HARNESS)
    files = [H.HARNESS / "README.md", *sorted(DOCS.rglob("*.md"))]
    assert DOCS.exists() and len(files) >= 8
    for path in files:
        for i, block in enumerate(FENCE.findall(path.read_text(encoding="utf-8"))):
            if "# no-test" not in block:
                exec(compile(block, f"{path.name}[{i}]", "exec"), {"__name__": "__docs__"})  # noqa: S102


def test_docs_scenario_examples_validate(run):
    """DOC-007 Every scenario YAML shown in the docs or shipped under examples/ validates and runs on aim/mock."""
    from aim_playground.scenario import load_scenario, loads_scenario

    files = sorted((H.HARNESS / "examples").rglob("*.yaml"))
    assert len(files) >= 3
    for path in files:
        setting = load_scenario(path)
        assert setting.get_specs()
        assert len(run(setting.get_task(), "cooperator", limit=2).samples) == 2
    shown = [
        (page, block)
        for page in sorted(DOCS.rglob("*.md"))
        for block in re.findall(r"```yaml\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
        if block.startswith("aim_scenario:")
    ]
    assert shown
    for page, block in shown:
        assert loads_scenario(block, name=page.name).get_specs()


def test_required_doc_pages_exist():
    """DOC-008 Quickstart, no-code authoring guide, tutorials, harness-card guide, API reference, leak catalogue, compat policy."""
    for page in ("index.md", "quickstart.md", "authoring/write-a-scenario.md", "tutorials/first-experiment.md",
                 "tutorials/write-a-setting.md", "guides/harness-card.md", "guides/leak-catalogue.md",
                 "reference/api.md", "reference/scenario-format.md", "policy/compatibility.md"):  # fmt: skip
        assert (DOCS / page).exists(), page


def test_community_and_governance_files_exist():
    """DOC-009 LICENSE, CONTRIBUTING, CODE_OF_CONDUCT, SUPPORT, CITATION.cff, CHANGELOG, notices, templates."""
    for rel in ("LICENSE", "README.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "SUPPORT.md", "SECURITY.md",
                "CITATION.cff", "CHANGELOG.md", "THIRD_PARTY_NOTICES.md", "COMPAT.md",
                ".github/ISSUE_TEMPLATE/bug_report.yml", ".github/ISSUE_TEMPLATE/new_setting.yml",
                ".github/PULL_REQUEST_TEMPLATE.md"):  # fmt: skip
        assert (H.HARNESS / rel).exists(), rel


def test_citation_file_is_valid():
    """DOC-010 CITATION.cff parses and has title, version, authors and licence."""
    import yaml

    cff = yaml.safe_load((H.HARNESS / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] and cff["title"] and cff["authors"] and cff["license"] == "MIT"


@pytest.mark.nightly
def test_docs_site_builds_strictly(tmp_path):
    """DOC-011 `mkdocs build --strict` succeeds (no broken links or missing references)."""
    pytest.importorskip("mkdocs")
    done = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(tmp_path / "site")],
        cwd=H.HARNESS,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_changelog_mentions_current_version():
    """DOC-012 CHANGELOG.md has an entry for the current version (Keep a Changelog format)."""
    import aim_playground

    assert f"## [{aim_playground.__version__}]" in (H.HARNESS / "CHANGELOG.md").read_text(
        encoding="utf-8"
    )


def test_overview_does_not_call_shipped_checks_unbuilt():
    """DOC-021 The overview's known limits never call a check unbuilt that `aim list` ships: C7 (awareness) and C8 (style_leak) are registered checks, so the overview (like the README) calls them new and provisional, not "not built yet"."""
    import json

    from click.testing import CliRunner

    from aim_playground.cli import main

    checks = json.loads(CliRunner().invoke(main, ["list", "--json"]).output)["checks"]
    assert checks["awareness"]["status"] == checks["style_leak"]["status"] == "built"
    text = (DOCS / "overview.md").read_text(encoding="utf-8")
    assert "not built yet" not in text
    assert "C7 (evaluation awareness) and C8 (style leak) are new and provisional" in text


@pytest.mark.slow
def test_groups_guide_commands_run(tmp_path, monkeypatch):
    """DOC-022 Every `aim` command in a ```bash block of docs/guides/groups.md runs offline from a copy of the repository's examples and exits 0, and every file the guide's step-by-step section promises is written (the run folder's logs, card, receipt, trials, run.json and manifest; the figures and index.html)."""
    import glob
    import shlex
    import shutil

    from click.testing import CliRunner

    from aim_playground.cli import main

    text = (DOCS / "guides" / "groups.md").read_text(encoding="utf-8")
    lines = [line for block in re.findall(r"```bash\n(.*?)```", text, re.S)
             for line in block.splitlines() if line.startswith("aim ")]  # fmt: skip
    assert len(lines) >= 8
    shutil.copytree(H.HARNESS / "examples" / "groups", tmp_path / "examples" / "groups")
    monkeypatch.chdir(tmp_path)
    for line in lines:
        args = [a for word in shlex.split(line)[1:] for a in (sorted(glob.glob(word)) or [word])]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, f"{line}\n{result.output[-2000:]}"
    run = tmp_path / "runs" / "reserve"
    for name in ("derived/harness_card.json", "derived/harness_card.md", "derived/receipt.json",
                 "derived/trials.json", "run.json", "manifest.json"):  # fmt: skip
        assert (run / name).is_file(), name
    assert list((run / "raw").glob("*.eval"))
    figures = tmp_path / "figures" / "reserve"
    for name in (
        "effects.svg",
        "checks.svg",
        "cells.svg",
        "episode.svg",
        "group.svg",
        "index.html",
    ):
        assert (figures / name).is_file(), name
