# Compatibility

What AIM Playground supports, what CI tests, and the exceptions to our own rules. The policy
behind it is SPEC.md §9.3 and BUILD_PLAN.md §6. This file is updated in the same PR as any
change to `pyproject.toml` ranges, `uv.lock` or the CI matrix.

## Supported versions

| Thing | Supported range | Tested | Notes |
|---|---|---|---|
| Python | 3.11, 3.12, 3.13 (`requires-python = ">=3.11"`) | all three, on Linux, macOS and Windows | Floor follows Inspect (owner decision, 2026-12-14) |
| inspect-ai | `>=0.3.297,<0.4` | min **0.3.297**, locked **0.3.297** (`uv.lock`), latest (non-blocking) | min and locked are 0.3.297 (the newest release on 2026-12-14). Latest seen by CI: **0.3.298** (2026-12-23; full suite passes) |
| pydantic | `>=2.13,<3` | locked 2.14.4 | Floor from inspect-ai 0.3.297's own metadata |
| PyYAML | `>=6` | locked 6.0.4 | Arrives with Inspect |
| click | `>=8.1.3` | locked 8.5.1 | Floor from inspect-ai 0.3.297's own metadata |
| transformers (`[tokens]`) | `>=5.9,<6`, with `jinja2>=3.1` | locked 5.27.1 | Tokenizer and chat-template API only. transformers does not install jinja2, which `apply_chat_template` needs, so the extra declares it (found by `nox -s hub`). The 5.9 floor is UNVERIFIED until a CI job runs on it |
| transformer-lens (`[mech]`) | `>=4.5,<4.6`, with `transformers>=5.9,<5.24`, `torch>=2.6` | locked 4.5.0 / transformers 5.23.0 / torch 2.15.0; MECH-001…005, 012, 016 and PAR-010 pass on CPU (Python 3.12, Linux, 2026-12-14) | Own environment (SPEC §8.3, `envs/mech/`, below); `uv.lock` forks transformers for this extra |
| `[receipts]` | `cryptography>=40` | locked 51.0.1 (also in `[dev]`, so signing tests run on every OS) | Optional Ed25519 signing of run receipts; hashing and verification work without it. Floor: first release with raw-bytes Ed25519 key export (UNVERIFIED until a CI job runs on it) |
| `[analysis]` | `pandas>=2.2`, `statsmodels>=0.14.2`, `scipy>=1.13`, `scikit-learn>=1.5`, `inspect-viz>=0.4`, `specification-curve==0.4.2` (Python ≥ 3.12 only) | locked pandas 3.1.2, statsmodels 0.15.0, scipy 1.18.1, specification-curve 0.4.2 (pyfixest 0.70.1): ANA-* pass on Python 3.13, Linux (2026-12-15) | Provisional. The floors are UNVERIFIED (only the locked set was run). `specification-curve` 0.4.2 declares `requires-python >=3.12`, so `spec_curve` is unavailable on 3.11. scikit-learn and inspect-viz are not imported by `[analysis]` code yet. Known upstream issue: statsmodels 0.15.0's `TTestPower` returns NaN deep in the lower tail with scipy 1.18.1 (scipy's `nct.cdf` underflow); `power_paired` computes the power itself and is not affected |
| `[scout]`, `[control]`, `[petri]` | exact pins: inspect-scout 0.7.1, control-arena 20.1.1, inspect-petri 3.2.0 (Python ≥ 3.12) | not yet exercised | Adapters in `contrib`, outside semver |
| `[glmm]` | `pymer4>=0.9.3,<0.10`, `rpy2>=3.5`, `polars>=1`, `pyarrow>=14`, `bambi>=0.15` | container only (below) | Needs R; outside the promise |

`uv.lock` (committed) pins the development and CI environment. A release states the Inspect
version it was tested against in its CHANGELOG entry.

## Core dependencies and their licences (DEPEND, SPEC §6.1)

| Package | Licence | Checked in |
|---|---|---|
| inspect-ai | MIT | wheel metadata (`License :: OSI Approved :: MIT License`) |
| pydantic | MIT | `pydantic-2.14.4.dist-info/licenses/LICENSE` |
| PyYAML | MIT | `pyyaml-6.0.4.dist-info/licenses/LICENSE` |
| click | BSD-3-Clause | `click-8.5.1.dist-info/licenses/LICENSE.txt` |

## The glmm container (`[glmm]`, `envs/glmm/`)

`aim_playground.analysis.mixed` needs R, lme4 and the R packages pymer4 imports at start-up (lmerTest, emmeans,
broom, broom.mixed, parameters, performance, insight, report, tibble, boot). pymer4's PyPI wheel declares no
dependencies (its supported install is conda), so the container is built with micromamba from
`envs/glmm/environment.yml`, then installs the package with `[analysis]` and the test tools from the checkout.

```bash
nox -s glmm               # docker build from a git archive of HEAD, then pytest -m needs_r inside (ANA-012)
```

What was verified, and what was not (2026-12-15):

- **Verified without Docker**, on Ubuntu 24.04 packages: R 4.3.3, lme4 1.1-35.1, the R packages above from Ubuntu
  (`report` is not packaged there and CRAN was unreachable, so a local empty stand-in package satisfied pymer4's
  import; `glmer` does not call it), pymer4 0.9.3, rpy2 3.5.17, polars 2.2.0, Python 3.12. ANA-012 passes there,
  and `envs/glmm/record_fixture.py` recorded `tests/data/glmm/ana012_lme4.json`, which ANA-028 replays in the fast
  tier. rpy2 3.6 refuses R 4.3 (`R_getVar` is missing), hence `r-base>=4.4` in the container.
- **Unverified**: the image itself (the `mambaorg/micromamba:2.0.5` base tag, the conda-forge and `ejolly` channel
  resolution, R 4.4+ with current lme4) has not been built here: no Docker daemon was available. The first run of
  the `glmm` CI job (schedule or manual dispatch) is its first build; pin the base image digest and record the
  resolved versions here after it passes.

## The mech environment (`[mech]`, `envs/mech/`)

TransformerLens 4.5 needs `transformers<5.24`, the default environment resolves 5.27, so `[mech]` lives in its own
virtual environment on Python 3.12. `envs/mech/requirements.txt` is exported from `uv.lock`
(`uv export --locked --extra mech --no-emit-project`) with hashes; `nox -s mech` builds the same set.

```bash
uv venv --python 3.12 .venv-mech
uv pip install --python .venv-mech -r envs/mech/requirements.txt
uv pip install --python .venv-mech --no-deps -e ".[mech]"      # the package itself, from this checkout
uv pip install --python .venv-mech pytest pytest-timeout          # to run the mech tests
.venv-mech/bin/python -m pytest -m gpu tests/mech tests/parity    # Windows: .venv-mech\Scripts\python
# or, equivalently, from uv.lock with the dev tools: nox -s mech
```

- PyPI's Linux `torch==2.15.0` wheel is built for CUDA 13.2 (`+cu132`, about 3 GB with the NVIDIA libraries) and
  needs an NVIDIA driver new enough for CUDA 13; check `nvidia-smi`. On an older driver, install a torch build for
  your CUDA from the PyTorch index after the requirements (UNVERIFIED which builds exist for 2.15.0).
- PyPI's Windows and macOS torch wheels are CPU-only. For CUDA on Windows use WSL2 (Ubuntu) with the Linux steps, or
  install torch from the PyTorch CUDA index after the requirements (the hashed file then no longer describes the
  environment; record the torch build with the results).
- The canary (MECH-001) checks every name in `aim_playground.mech.HOOK_NAMES` on a booted bridge; it is re-run on
  every TransformerLens upgrade. `mech.tl.boot` runs the same check and refuses a model whose hooks differ.
- Models used by the tests: `HuggingFaceTB/SmolLM2-135M-Instruct` (ungated, about 270 MB, CPU is enough). GPU runs
  for the target models are in `docs/dev/gpu-day.md`.

## Exceptions to "public Inspect exports only"

Each exception has a canary test and a task that removes it.

One. The earlier one (`inspect_ai.model._providers.mockllm.MockLLM` in `mock.py`, canary COMPAT-008)
was removed by T108, which ported `mockllm` onto the public `ModelAPI` (SPEC §6.3 row 5).

| Where | Private import | Canary | Removed by |
|---|---|---|---|
| `hooks.py` (`registered_hooks`, for the send record and the card's identity) | `inspect_ai.hooks._hooks.get_all_hooks`: Inspect has no public way to list registered hooks | COMPAT-017 | an upstream public accessor (to be requested); no task yet |

## Platforms

Linux, macOS and Windows are in the CI matrix and are supported platforms (owner, 2026-12-14;
SPEC §9.5). Whether Inspect itself is fully supported on Windows is UNVERIFIED until the first full
matrix run. If a failure is caused by Inspect on one OS, the affected test gets a per-OS strict
xfail that links the upstream issue, the limit is listed here, and the OS stays in the matrix.

| OS | Status |
|---|---|
| Linux | all local nox sessions green on 2026-12-14: `tests` on 3.11, 3.12, 3.13; `compat` (min, locked, latest) on 3.11 and 3.13; `lint`, `typecheck`, `docs`, `audit`, `build`, `slow`, `hub`, `nightly`. The `mech` tests (MECH-001…005, 012, 016, PAR-010) pass on CPU in the locked mech environment (2026-12-14); GPU not yet run |
| macOS | in the matrix; no CI run recorded yet |
| Windows | in the matrix; no CI run recorded yet. Text I/O names `encoding="utf-8"` everywhere (ruff PLW1514) and `.gitattributes` forces LF, the two usual causes of Windows-only failures |

## Test coverage

Branch coverage of the fast tier (`nox -s tests`), measured with pytest-cov on every Python. Gates (SPEC §5.3):
85% total; 95% each for `spec`, `render`, `audit/`, `card` and `scenario`; 90% each for `cli`, `receipts`,
`conformance` and `settings/box1/`. On CPython 3.11, coverage's line tracer loses the rest of any frame that has
called `inspect_ai.eval()` (3.12+ use `sys.monitoring` and are not affected), so audit code that runs evals does no
work after its first eval in the same frame (commits 73291ed, 2b23d1a).

| Date | Commit stage | Total | `spec.py` | `render.py` | `audit.py` | Statements / branches |
|---|---|---|---|---|---|---|
| 2026-12-14 | T102 baseline | 97.6% | 100% | 100% | 92% | 458 / 76 |
| 2026-12-14 | T103 (spec v0.2) | 96.5% | 95% | 100% | 92% | 584 / 110 |
| 2026-12-14 | Stage 1 (T101–T118) + CI audit tests | 90.1% | 95% | 97% | 97% (`audit/`) | 3347 / 852 |
| 2026-12-14 | 0.1.0 readiness (Stage 2, `rel-H`), 3.11 / 3.13 | 92% / 92% | 99% | 100% | 99% (`audit/`); `card` 100%, `scenario` 98% / 97% | 6298 / 1772 |

The baseline is high because the skeleton is small and already tested end to end; it will fall as unbuilt
features land with their own tests, and the gates above are the floor.

## Tooling notes

- Docs are built with MkDocs 1.6 + Material for MkDocs 9.x (`[docs]`, `mkdocs<2`). Material announces end of
  life on 2027-05-05 and names Zensical as its successor; the docs toolchain is revisited before `1.0`.
- CI runs nox from `uvx` at a pinned version; every session installs from `uv.lock` (`uv sync --locked`).

## Maintenance review

Quarterly (BUILD_PLAN §5.1): re-read the last release and last push of every dependency above and
record it here. First review due March 2027.
