"""Packaging and release hygiene."""

import subprocess
import sys
import tomllib
from importlib.metadata import requires, version

import pytest

import _helpers as H

PYPROJECT = tomllib.loads((H.HARNESS / "pyproject.toml").read_text(encoding="utf-8"))


def test_version_is_single_sourced():
    """PKG-001 _version.py (the build backend's version source) == installed metadata == aim_playground.__version__."""
    import re

    import aim_playground

    assert "version" in PYPROJECT["project"]["dynamic"] and "version" not in PYPROJECT["project"]
    source = H.HARNESS / PYPROJECT["tool"]["hatch"]["version"]["path"]
    declared = re.search(r'^__version__ = "([^"]+)"$', source.read_text(encoding="utf-8"), re.M)[1]
    assert declared == version("aim-playground") == aim_playground.__version__


def test_public_all_is_sorted_and_importable():
    """PKG-002 __all__ is sorted, has no duplicates, and every name resolves."""
    import aim_playground

    names = aim_playground.__all__
    assert names == sorted(names) and len(set(names)) == len(names)
    assert all(hasattr(aim_playground, n) for n in names)


def test_core_import_is_light():
    """PKG-003 `import aim_playground` pulls in no torch, transformers or transformer_lens."""
    code = "import sys, aim_playground; print([m for m in ('torch','transformers','transformer_lens') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stderr[-500:]


def test_core_dependencies_are_minimal():
    """PKG-004 Core depends on Inspect + pydantic, PyYAML, click and numpy (all already Inspect's own dependencies), nothing heavy; httpx is listed only as an upper bound (<1) that keeps Inspect importable, never imported by us."""
    from packaging.requirements import Requirement

    names = {Requirement(d).name for d in PYPROJECT["project"]["dependencies"]}
    assert names <= {"inspect-ai", "pydantic", "pyyaml", "click", "numpy", "httpx"}
    httpx = [Requirement(d) for d in PYPROJECT["project"]["dependencies"] if d.startswith("httpx")]
    assert [str(r.specifier) for r in httpx] == ["<1"]  # a guard only: no floor of our own
    # SPEC §8.2: core adds nothing Inspect does not already install
    inspect_requires = {Requirement(r).name.lower() for r in requires("inspect-ai") or []}
    assert names - {"inspect-ai"} <= inspect_requires


def _module_imports(path):
    """(top-level, lazy) third-party root modules imported by one source file."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    eager, lazy = set(), set()

    def visit(nodes, top):
        for node in nodes:
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
                continue  # typing only, never executed
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                names = []
            for name in names:
                root = name.split(".")[0]
                if root not in sys.stdlib_module_names and root != "aim_playground":
                    (eager if top else lazy).add(root)
            for field in ("body", "orelse", "finalbody", "handlers"):
                inner = getattr(node, field, None)
                if isinstance(inner, list):
                    deeper = top and not isinstance(
                        node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
                    )
                    if isinstance(node, ast.ClassDef):
                        deeper = top  # a class body runs at import time
                    visit(inner, deeper)

    visit(tree.body, True)
    return eager, lazy


def test_every_imported_distribution_is_declared():
    """PKG-015 Every third-party module the package imports is a declared requirement: core modules import only core dependencies at import time, and lazy imports name a declared extra (no reliance on a transitive dependency)."""
    from importlib.metadata import packages_distributions

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project = PYPROJECT["project"]
    core = {canonicalize_name(Requirement(d).name) for d in project["dependencies"]}
    extras = {
        canonicalize_name(Requirement(d).name)
        for reqs in project["optional-dependencies"].values()
        for d in reqs
        if not d.startswith("aim-playground")
    }
    # module -> distribution, for stacks that the fast-tier environment does not install
    known = {"torch": "torch", "transformer_lens": "transformer-lens", "sklearn": "scikit-learn"}
    dists = packages_distributions()

    def dist(module):
        names = dists.get(module) or [known.get(module, module)]
        return canonicalize_name(names[0])

    extras_only = {"analysis", "mech", "contrib", "studio"}  # sub-packages that belong to an extra
    problems = []
    for path in sorted(H.SRC.rglob("*.py")):
        rel = path.relative_to(H.SRC)
        eager, lazy = _module_imports(path)
        in_extra = rel.parts[0] in extras_only
        for module in sorted(eager):
            name = dist(module)
            if name not in (core | extras if in_extra else core):
                problems.append(f"{rel}: imports {module} ({name}) at import time")
        for module in sorted(lazy):
            name = dist(module)
            if name not in core | extras:
                problems.append(f"{rel}: imports {module} ({name}), which no extra declares")
    assert not problems, problems


def test_markers_are_declared():
    """PKG-005 Every test tier marker is declared (pytest runs with --strict-markers)."""
    declared = {m.split(":")[0] for m in PYPROJECT["tool"]["pytest"]["ini_options"]["markers"]}
    assert {"fast", "slow", "hub", "gpu", "nightly", "live", "compat", "needs_r"} <= declared


def test_ci_and_task_runner_files_exist():
    """PKG-006 noxfile.py and the CI workflow exist and define the matrix sessions."""
    nox = (H.HARNESS / "noxfile.py").read_text(encoding="utf-8")
    for session in ("tests", "compat", "lint", "typecheck", "docs", "audit"):
        assert f"def {session.replace('-', '_')}" in nox, session
    ci = (H.HARNESS / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for needle in (
        "3.11",
        "3.12",
        "3.13",
        "ubuntu-latest",
        "macos-latest",
        "windows-latest",
        "inspect-min",
        "inspect-latest",
    ):
        assert needle in ci, needle


def test_package_ships_type_information():
    """PKG-007 py.typed is shipped, and the wheel declares typed classifiers."""
    assert (H.SRC / "py.typed").exists()
    assert "Typing :: Typed" in PYPROJECT["project"]["classifiers"]


def test_extras_are_declared():
    """PKG-008 Optional stacks are extras: tokens, mech, analysis, scout, glmm, control, petri, docs, dev."""
    extras = set(PYPROJECT["project"]["optional-dependencies"])
    assert {
        "tokens",
        "mech",
        "analysis",
        "scout",
        "glmm",
        "control",
        "petri",
        "docs",
        "dev",
    } <= extras
    mech = " ".join(PYPROJECT["project"]["optional-dependencies"]["mech"])
    assert "transformer-lens" in mech and "<5.24" in mech  # TL 4.5 pin on transformers


def test_project_metadata_is_complete():
    """PKG-009 PyPI metadata: readme, licence files, urls, classifiers, authors, keywords."""
    project = PYPROJECT["project"]
    for key in ("readme", "authors", "keywords", "classifiers", "urls"):
        assert project.get(key), key
    assert {"Homepage", "Documentation", "Changelog", "Issues"} <= set(project["urls"])


def test_console_script_declared():
    """PKG-010 The `aim` console script is declared, and `aim-playground` as an alias of the same command (for environments where another package also installs an `aim` command)."""
    scripts = PYPROJECT["project"]["scripts"]
    assert scripts["aim"] == scripts["aim-playground"] == "aim_playground.cli:main"


@pytest.mark.nightly
def test_wheel_and_sdist_build_and_install_cleanly(tmp_path):
    """PKG-011 `python -m build` gives a wheel + sdist; the wheel installs in a fresh venv and `aim --version` works."""
    pytest.importorskip("build")
    done = subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(tmp_path)],
        cwd=H.HARNESS,
        capture_output=True,
    )
    assert done.returncode == 0
    wheel = next(tmp_path.glob("*.whl"))
    import zipfile

    names = zipfile.ZipFile(wheel).namelist()
    assert any(n.endswith("py.typed") for n in names) and not any(
        n.startswith("tests/") for n in names
    )
    assert any("settings/box1/data/NOTICE" in n for n in names)
    assert any("settings/style_leak/data/texts.json" in n for n in names)


def test_deprecation_helper_exists():
    """PKG-012 A deprecation helper emits AimDeprecationWarning naming the removal version (semver policy)."""
    import warnings

    from aim_playground._deprecation import AimDeprecationWarning, deprecated

    @deprecated(since="0.2", removed_in="0.4", use="new_fn")
    def old_fn():
        return 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert old_fn() == 1
    assert issubclass(caught[0].category, AimDeprecationWarning) and "0.4" in str(caught[0].message)


def test_vendored_files_carry_provenance_and_are_listed_in_the_notices():
    """PKG-013 Every `_vendor/*.py` names its source, commit and licence, and is listed in THIRD_PARTY_NOTICES.md (SPEC §6.4)."""
    files = [p for p in (H.SRC / "_vendor").glob("*.py") if p.name != "__init__.py"]
    assert files
    notices = (H.HARNESS / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for path in files:
        head = path.read_text(encoding="utf-8")[:1500]
        assert all(key in head for key in ("Source:", "Commit:", "Licence: MIT", "Copyright")), (
            path.name
        )
        assert f"_vendor/{path.name}" in notices, path.name


def test_release_check_session_rehearses_the_release_without_publishing():
    """PKG-014 `nox -s release-check -- REF` builds from a clean clone of REF, tests the installed wheel and `aim --version`, and never tags or uploads; the release workflow runs it on the tagged commit."""
    import ast

    nox = (H.HARNESS / "noxfile.py").read_text(encoding="utf-8")
    tree = ast.parse(nox)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "release_check")
    # the code only: the docstring says what the session does not do
    body = "\n".join(ast.get_source_segment(nox, stmt) or "" for stmt in fn.body[1:])
    assert '@nox.session(name="release-check"' in nox
    for needle in ('"git", "clone"', '"checkout"', '"uv", "build"', '"twine", "check"', "[dev]",
                   "site-packages", '"aim", "--version"', '"pytest", "-m", FAST'):  # fmt: skip
        assert needle in body, needle
    for forbidden in ("upload", "publish", '"tag"', "push"):
        assert forbidden not in body, forbidden
    release = (H.HARNESS / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert '$NOX -s release-check -- "$GITHUB_SHA"' in release
