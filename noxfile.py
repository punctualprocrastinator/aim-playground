"""Task runner for AIM Playground. `nox -l` lists sessions; CI calls the same sessions.

Needs uv (https://docs.astral.sh/uv/): every session builds its environment from the committed
`uv.lock`, so local runs and CI use the same versions. Missing Python versions are downloaded by
uv (`--download-python auto`, nox's default). Tiers and markers: pyproject.toml, TEST_PLAN.md §2.

    nox                     lint, typecheck and the fast tier on every supported Python
    nox -s tests-3.11       fast tier on one Python (CI runs one per matrix leg)
    nox -s compat           fast + compat tiers against min / locked / latest inspect-ai
    nox -s slow hub         offline-slow tier (+ fast tier with [analysis]); tokenizer tier
    nox -s mech             [mech] environment (TransformerLens 4.5, transformers<5.24), CPU
    nox -s glmm             [glmm] container (R + lme4 + pymer4; needs Docker): the needs_r tier
    nox -s docs audit build docs site and docs tests; dependency audit; build + install check
    nox -s release-check -- REF   wheel + sdist from a clean checkout of REF; fast tier on the wheel
    nox -s licences         dependency licence allow-list on the locked core and [analysis] envs

Arguments after `--` go to pytest, e.g. `nox -s tests-3.13 -- -k render`.
"""

from __future__ import annotations

import glob
import re
import shutil
from pathlib import Path

import nox

nox.options.default_venv_backend = "uv"
nox.options.sessions = ["lint", "typecheck", "tests"]
nox.options.error_on_external_run = True
nox.needs_version = ">=2025.5.1"

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "src" / "aim_playground"
PYTHONS = ["3.11", "3.12", "3.13"]
# Compatibility policy (BUILD_PLAN §6.1): the floor is the oldest inspect-ai we test, the ceiling
# is "<0.4". "locked" is whatever uv.lock pins; "latest" is the newest release (non-blocking).
INSPECT_MIN = "0.3.297"
INSPECT = {"min": f"inspect-ai=={INSPECT_MIN}", "locked": None, "latest": "inspect-ai"}

# Lint-only tools that are not in uv.lock (never project dependencies), pinned here instead.
# The one-off static audit (bandit, semgrep, vulture, deptry, mutmut): docs/dev/static-audit.md.
STATIC_TOOLS = ("import-linter==2.17", "codespell==2.4.3")

# mech modules that import torch or scikit-learn (only the mech environment has them)
MECH_TORCH = ("tl", "hooks", "_run", "steering", "patching", "capture", "kv")

FAST = "not slow and not hub and not gpu and not nightly and not live and not needs_r"
# Coverage gate on the fast tier (BUILD_PLAN §5.8). The measured baseline is in COMPAT.md.
COV_FAIL_UNDER = 85
# Per-module floors (branch coverage, fast tier, every Python). SPEC §5.3 (0.1.0): `audit`, `card`,
# `spec`, `render` and `scenario` >= 95% each; the other validity-critical modules (including the
# data-hygiene modules, SPEC §4.3.17) keep the a1 floor of 90%. Missing modules are skipped.
CRITICAL = {
    "spec.py": 95, "render.py": 95, "audit/*": 95, "card.py": 95, "scenario.py": 95,
    "cli.py": 90, "receipts.py": 90, "conformance.py": 90, "settings/box1/*": 90,
    "provenance.py": 90, "rundir.py": 90, "prereg.py": 90, "_cli_runs.py": 90, "_gitinfo.py": 90,
    "settings/monitor_reporting/*": 90, "settings/repeated_sharing/*": 90,
    "mech/record.py": 90, "mech/_stats.py": 95, "mech/probes.py": 90, "studio/*": 85,
    "_mech_card.py": 95, "_cli_mech.py": 90, "mech/experiment/*": 90,
}  # fmt: skip


def sync(session: nox.Session, *extras: str) -> None:
    """Install the locked environment (project, editable, plus extras) into the session venv."""
    args = ["uv", "sync", "--locked"]
    for extra in extras:
        args += ["--extra", extra]
    session.run_install(*args, env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location})


def constraints(session: nox.Session, project: Path = ROOT) -> str:
    """Write the versions pinned in `project`'s uv.lock (core and [dev], not the project itself)."""
    path = str(Path(session.create_tmp()) / "constraints.txt")
    session.run_install(
        "uv", "export", "--locked", "--extra", "dev", "--no-emit-project", "--no-hashes",
        "--no-header", "--no-annotate", "--format", "requirements-txt", "-o", path,
        "--project", str(project),
        silent=True,
    )  # fmt: skip
    return path


def versions(session: nox.Session) -> None:
    """Print the versions under test, so CI logs keep them next to the results."""
    session.run(
        "python", "-c",
        "import sys, inspect_ai, aim_playground; "
        "print('python', sys.version.split()[0], '| inspect-ai', inspect_ai.__version__,"
        " '| aim-playground', aim_playground.__version__)",
    )  # fmt: skip


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Fast tier: offline, mock actors only, in parallel, with the coverage gates."""
    sync(session, "dev", "studio", "openai", "anthropic")  # request-shape tests, no network
    versions(session)
    cov_env = {"COVERAGE_FILE": str(ROOT / ".coverage")}
    session.run(
        # thread: a test stuck in blocking IO (macOS runners) is still stopped, with every
        # thread's stack printed; --durations names the slowest tests in the CI log.
        "pytest", "-m", FAST, "-n", "auto", "--timeout=120", "--timeout-method=thread",
        "--durations=25", "--cov=aim_playground", "--cov-report=term-missing:skip-covered",
        "--cov-report=xml",
        f"--cov-fail-under={COV_FAIL_UNDER}",
        *session.posargs,
        env=cov_env,
    )  # fmt: skip
    if session.posargs:
        return  # a filtered run says nothing about per-module coverage
    for pattern, floor in CRITICAL.items():
        if glob.glob(str(PACKAGE / pattern)):
            session.run(
                "coverage", "report", f"--include=*/aim_playground/{pattern}",
                f"--fail-under={floor}",
                env=cov_env,
            )  # fmt: skip


@nox.session(python=["3.11", "3.13"])
@nox.parametrize("inspect", list(INSPECT), ids=[f"inspect-{k}" for k in INSPECT])
def compat(session: nox.Session, inspect: str) -> None:
    """Fast tier + compat canaries against the min, locked and latest inspect-ai."""
    sync(session, "dev", "openai", "anthropic")
    target = INSPECT[inspect]
    if target:
        session.install("--upgrade", target)
    versions(session)
    session.run(
        "pytest", "-m", f"({FAST}) or compat", "-n", "auto", "--timeout=120", *session.posargs
    )  # fmt: skip


@nox.session(python="3.13")
def slow(session: nox.Session) -> None:
    """Offline but slow: CLI subprocess runs, simulations, full Box 1 reference data.

    With `[analysis]` installed, so it also runs the fast-tier tests that skip without it
    (ANA-*, the Box 1 statistics INT-B1-005, a compat canary): the `tests` sessions install
    `[dev]` only, and no other required job would run them.
    """
    sync(session, "dev", "analysis", "studio", "openai", "anthropic")
    versions(session)
    session.run(
        "pytest", "-m", f"(slow and not gpu and not live and not needs_r) or ({FAST})",
        "-n", "auto", "--timeout=1800", *session.posargs,
    )  # fmt: skip


@nox.session(python="3.13")
def hub(session: nox.Session) -> None:
    """Tokenizer tier: needs Hugging Face Hub access (or a warm cache). No model weights."""
    sync(session, "dev", "tokens")
    versions(session)
    session.run("pytest", "-m", "hub and not gpu", "--timeout=900", *session.posargs)


@nox.session(python="3.12")
def mech(session: nox.Session) -> None:
    """Mechanistic tier in its own environment (TL 4.5 needs transformers<5.24). CPU or CUDA.

    Downloads SmolLM2-135M-Instruct (about 270 MB) on first use. Same packages as
    `envs/mech/requirements.txt`. Coverage of the modules in `MECH_TORCH` (omitted from the fast
    tier, which has no torch) is reported here, without a gate. On a shared CPU, set
    `OMP_NUM_THREADS=1`: oversubscribed torch threads make each forward pass ~30x slower.
    """
    sync(session, "dev", "mech")
    versions(session)
    session.run(
        "python", "-c",
        "import torch, transformer_lens, transformers; "
        "print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),"
        " '| transformer-lens', transformer_lens.__version__ if hasattr(transformer_lens,"
        " '__version__') else '?', '| transformers', transformers.__version__)",
    )  # fmt: skip
    rc = Path(session.create_tmp()) / "coveragerc"  # pyproject's config without the omit list
    rc.write_text("[run]\nbranch = true\nsource = aim_playground\n", encoding="utf-8")
    session.run(
        "pytest", "-m", "gpu", "tests/mech", "tests/compat", "tests/parity", "--timeout=1800",
        "--cov=aim_playground.mech", f"--cov-config={rc}", "--cov-report=term-missing",
        *session.posargs,
    )  # fmt: skip
    # the examples in the torch / scikit-learn modules, which the docs session cannot import
    session.run(
        "pytest", "--doctest-modules", "-p", "no:cacheprovider",
        *(str(PACKAGE / "mech" / f"{name}.py") for name in MECH_TORCH),
    )  # fmt: skip


@nox.session(python=False)
def glmm(session: nox.Session) -> None:
    """[glmm] container: build envs/glmm/Dockerfile from HEAD and run the needs_r tier in it.

    Needs Docker. The build context is a `git archive` of HEAD, so only committed files go
    into the image (commit first). Arguments after `--` replace the default pytest arguments.
    """
    import tarfile

    tmp = Path(session.create_tmp())
    archive, context = tmp / "glmm-context.tar", tmp / "glmm-context"
    shutil.rmtree(context, ignore_errors=True)
    session.run("git", "-C", str(ROOT), "archive", "--format=tar", "-o", str(archive), "HEAD",
                external=True)  # fmt: skip
    with tarfile.open(archive) as tar:
        tar.extractall(context, filter="data")
    image = "aim-playground-glmm"
    session.run("docker", "build", "-f", str(context / "envs" / "glmm" / "Dockerfile"),
                "-t", image, str(context), external=True)  # fmt: skip
    tests = session.posargs or ["-m", "needs_r", "--timeout=1800", "tests"]
    session.run("docker", "run", "--rm", image, "python", "-m", "pytest", "-p",
                "no:cacheprovider", *tests, external=True)  # fmt: skip


@nox.session(python="3.13")
def nightly(session: nox.Session) -> None:
    """Scheduled: long property runs (1,000 examples), slow and nightly tiers, docs build."""
    sync(session, "dev", "analysis", "docs", "openai", "anthropic")
    versions(session)
    session.run(
        "pytest", "-m", "(nightly or slow) and not gpu and not live and not needs_r",
        "--timeout=3600", *session.posargs,
        env={"HYPOTHESIS_PROFILE": "nightly"},
    )  # fmt: skip


@nox.session(python="3.13")
def lint(session: nox.Session) -> None:
    """Ruff lint and format check (ruff pinned in uv.lock), import layering and spelling."""
    session.install("-c", constraints(session), "ruff", *STATIC_TOOLS)
    paths = ("src", "tests", "examples", "noxfile.py", ".github/scripts")
    session.run("ruff", "check", *paths)
    session.run("ruff", "format", "--check", *paths)
    # layering contracts in .importlinter (SPEC §3, §8): static, so the package is not installed
    session.run(
        "lint-imports", str(ROOT / ".importlinter"), env={"PYTHONPATH": str(ROOT / "src")}
    )  # fmt: skip
    session.run("codespell")  # the tree from the root; skips and real words: [tool.codespell]
    # no research data, logs, keys or unreviewed large files in git (docs/data-management.md)
    session.run("python", "-I", str(ROOT / ".github" / "scripts" / "check_repo_data.py"), str(ROOT))


@nox.session(python="3.13")
def typecheck(session: nox.Session) -> None:
    """Type checks: mypy --strict on the package; pyright strict on the public modules."""
    sync(session, "dev", "studio")
    session.run("mypy")  # files and strictness come from [tool.mypy]
    # `audit` is a package since 0.1; pyright takes the directory. Missing modules are skipped.
    public = ("__init__.py", "spec.py", "audit", "card.py", "scenario.py", "cli.py", "receipts.py",
              "conformance.py", "settings/box1", "mech/__init__.py", "mech/record.py",
              "mech/_stats.py", "provenance.py", "rundir.py", "prereg.py", "_cli_runs.py",
              "_gitinfo.py", "settings/monitor_reporting", "settings/repeated_sharing",
              "settings/style_leak",
              "_mech_card.py", "_cli_mech.py", "studio", "group.py", "settings/_group.py",
              "settings/group_reserve", "settings/group_monitor", "viz", "_cli_viz.py",
              *(f"mech/experiment/{p.name}" for p in sorted((PACKAGE / "mech" / "experiment")
                .glob("*.py")) if p.name != "_model.py"))  # fmt: skip
    # mech/experiment/_model.py imports torch, which only the mech environment has (like tl.py)
    session.run("pyright", *(str(PACKAGE / name) for name in public if (PACKAGE / name).exists()))


@nox.session(python="3.13")
def docs(session: nox.Session) -> None:
    """Build the docs site strictly and run the docs tests."""
    sync(session, "dev", "docs", "studio")
    site = str(Path(session.create_tmp()) / "site")
    session.run("mkdocs", "build", "--strict", "--site-dir", site, env={"NO_MKDOCS_2_WARNING": "1"})
    # mech.tl, mech.hooks and the experiment layer's model side import torch, which only the
    # mech environment has
    session.run(
        "pytest", "--doctest-modules", "src/aim_playground", "-p", "no:cacheprovider",
        *(f"--ignore=src/aim_playground/mech/{name}.py" for name in MECH_TORCH),
        "--ignore=src/aim_playground/mech/experiment/_model.py",
    )  # fmt: skip
    session.run("pytest", "tests/docs", "-m", "not live and not needs_r", *session.posargs)


@nox.session(python="3.13")
def audit(session: nox.Session) -> None:
    """Vulnerability audit of the locked default environment (core, tokens, analysis, dev)."""
    session.install("-c", constraints(session), "pip-audit")
    requirements = str(Path(session.create_tmp()) / "requirements.txt")
    session.run_install(
        "uv", "export", "--locked", "--no-emit-project", "--format", "requirements-txt",
        "--extra", "tokens", "--extra", "analysis", "--extra", "dev", "-o", requirements,
        silent=True,
    )  # fmt: skip
    # Ignored advisories: one line each, with why it does not apply and when to remove it.
    # GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940), Pillow 13.0.0: ImageMath integer divide/modulo
    # crashes on a crafted TIFF. Pillow comes only with [analysis]/[glmm] plotting libraries;
    # AIM Playground never calls ImageMath or opens untrusted images. No fixed release exists
    # yet (2026-12-22): remove this line when one does.
    ignored = ("GHSA-rr9w-vmjp-9cg9",)
    session.run(
        "pip-audit", "--strict", "--disable-pip", "--require-hashes", "-r", requirements,
        *(arg for vuln in ignored for arg in ("--ignore-vuln", vuln)),
    )  # fmt: skip


@nox.session(python="3.13")
@nox.parametrize("env", ["core", "analysis", "studio"])
def licences(session: nox.Session, env: str) -> None:
    """Licence allow-list (MIT/BSD/Apache-2.0/ISC/PSF) over a locked environment; copyleft fails."""
    sync(session, *([] if env == "core" else [env]))
    session.run("python", "-I", str(ROOT / ".github" / "scripts" / "check_licences.py"))


@nox.session(python="3.13")
def build(session: nox.Session) -> None:
    """Build sdist + wheel, check metadata, install the wheel in a clean env and smoke it."""
    dist = ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    pins = constraints(session)
    session.install("-c", pins, "twine")
    session.run_install("uv", "build", "--out-dir", str(dist), str(ROOT))
    artefacts = sorted(glob.glob(str(dist / "*")))
    session.run("twine", "check", "--strict", *artefacts)
    wheel = next(a for a in artefacts if a.endswith(".whl"))
    session.install("-c", pins, wheel)
    session.run(
        "python", "-c",
        "import aim_playground, importlib.resources as r; "
        "assert r.files('aim_playground').joinpath('py.typed').is_file(); "
        "assert 'site-packages' in aim_playground.__file__, aim_playground.__file__; "
        "print('installed', aim_playground.__version__, 'from', aim_playground.__file__)",
    )  # fmt: skip


@nox.session(name="pre-install", python="3.13")
def pre_install(session: nox.Session) -> None:
    """``pip install --pre`` of the built wheel, unpinned, then ``aim`` must start.

    `--pre` pulls the newest pre-release of every dependency; in 0.1.0a1 that was a development
    httpx without httpcore, and Inspect's import failed (CHANGELOG, known issue). This lane
    follows PyPI as it is today, so a red run can come from a new upstream pre-release.
    """
    out = Path(session.create_tmp()) / "dist"
    shutil.rmtree(out, ignore_errors=True)
    session.run_install("uv", "build", "--wheel", "--out-dir", str(out), str(ROOT))
    wheel = next(str(w) for w in out.glob("*.whl"))
    session.install("--pre", f"{wheel}[studio]")
    session.run(
        "python", "-c",
        "from importlib.metadata import version as v; "
        "print({n: v(n) for n in ('inspect-ai', 'httpx', 'pydantic', 'click', 'numpy')})",
    )  # fmt: skip
    session.run("aim", "--version")
    session.run("aim-playground", "--version")
    session.run("aim", "doctor")
    work = Path(session.create_tmp()) / "try"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    with session.chdir(work):
        session.run("aim", "new", "plea.yaml")
        session.run("aim", "validate", "plea.yaml")
        session.run("aim", "run", "plea.yaml", "--model", "aim/mock", "-M", "organism=cooperator",
                    "--epochs", "1", "--out", str(work / "run"))  # fmt: skip
        session.run("aim", "verify", str(work / "run"))


@nox.session(name="release-check", python="3.13")
def release_check(session: nox.Session) -> None:
    """Release rehearsal (SPEC §5.3, PKG-011) for one git ref: `nox -s release-check -- REF`.

    Clones the repository, checks out REF (default HEAD; committed work only), builds the sdist and
    the wheel from that clean tree (the wheel from the sdist), checks their metadata, installs the
    wheel with the locked [dev] dependencies into this session's fresh environment, runs the fast
    tier from the clone's tests against the installed wheel, and checks `aim --version`. The
    artefacts are left in `dist/`. It does not tag, upload or publish anything.
    """
    ref = session.posargs[0] if session.posargs else "HEAD"
    sha = session.run(
        "git", "-C", str(ROOT), "rev-parse", "--verify", f"{ref}^{{commit}}",
        external=True, silent=True,
    )  # fmt: skip
    sha = str(sha).strip()
    work = Path(session.create_tmp()) / "release-check"
    shutil.rmtree(work, ignore_errors=True)
    clone = work / "src"
    session.run("git", "clone", "--quiet", "--no-hardlinks", str(ROOT), str(clone), external=True)
    session.run("git", "-C", str(clone), "checkout", "--quiet", "--detach", sha, external=True)
    session.log(f"release-check of {ref} = {sha}")

    dist = ROOT / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    pins = constraints(session, clone)
    session.install("-c", pins, "twine")
    session.run_install("uv", "build", "--out-dir", str(dist), str(clone))  # sdist, then wheel
    artefacts = sorted(glob.glob(str(dist / "*")))
    session.run("twine", "check", "--strict", *artefacts)
    wheel = next(a for a in artefacts if a.endswith(".whl"))
    session.install("-c", pins, f"{wheel}[dev]")

    # The package must come from the installed wheel, never from the clone's src/ tree.
    text = (clone / "src" / "aim_playground" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"$', text, re.M)
    if match is None:
        session.error("no __version__ in src/aim_playground/_version.py")
    expected = match.group(1)
    session.run(
        "python", "-I", "-c",
        "import aim_playground as a; "
        "assert 'site-packages' in a.__file__, a.__file__; "
        f"assert a.__version__ == {expected!r}, a.__version__; "
        "print('installed', a.__version__, 'from', a.__file__)",
    )  # fmt: skip
    out = str(session.run("aim", "--version", silent=True)).strip()
    session.log(out)
    if out != f"aim {expected} (AIM Playground)":
        session.error(f"`aim --version` printed {out!r}, expected version {expected}")
    session.chdir(clone)
    session.run(
        "pytest", "-m", FAST, "-n", "auto", "--timeout=120", "-p", "no:cacheprovider",
        *session.posargs[1:],
    )  # fmt: skip
