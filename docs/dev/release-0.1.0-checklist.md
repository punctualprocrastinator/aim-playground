# Release checklist: `0.1.0` (SPEC §5.3)

**Superseded (25 Dec 2026) by [`release-notes-0.1.1.md`](release-notes-0.1.1.md). Kept as the record of the 14 Dec audit; do not release from this page.**

Internal working note, not part of the docs site (`mkdocs.yml` excludes `docs/dev/`). It audits each `0.1.0` exit
criterion against the repository and says what is left and who can close it.

- **Audited:** 2026-12-14, branch `rel-H` (on top of `main` @ `f72e478`), Linux, CPython 3.11.18 / 3.12.3 /
  3.13.18, inspect-ai 0.3.297. Re-run before tagging: the commands are in the last column of each table.
- **Status words:** **met**; **not met** (work we can do without special resources); **needs GPU** (the `[mech]`
  environment or CUDA); **needs API** (a paid model key, owner's budget); **needs a person** (the owner's decision,
  an outside tester, or a GitHub-hosted runner we cannot run here).

## Session results (local, 2026-12-14)

| nox session | Result | Notes |
|---|---|---|
| `tests-3.11` | pass: 511 passed, 11 skipped, 19 xfailed | Coverage total 92%; gates below |
| `tests-3.12` | pass: 511 passed, 11 skipped, 19 xfailed | |
| `tests-3.13` | pass: 511 passed, 11 skipped, 19 xfailed | Coverage total 92% |
| `compat-3.11` / `compat-3.13` × `inspect-min`, `inspect-locked`, `inspect-latest` | pass (6/6): 511 passed, 14 skipped, 19 xfailed each | min = locked = 0.3.297. "latest" also resolved to 0.3.297 here, so the drift alarm was not exercised by this run |
| `slow` | pass: 524 passed, 2 skipped, 28 xfailed | Slow tier plus, since this branch, the fast tier with `[analysis]` installed. Includes INT-B1-007 (all 13,912 Box 1 trials byte-exact), INT-B1-005, ANA-* and VAL-C10-005. Skips: two `control_arena` adapter canaries (T501). xfails: 0.2+ tasks only |
| `hub` | pass: 7 passed, 3 skipped | Skips: PAR-011 on two gated templates (Llama-3.1, Gemma; no Hub token here), one `[analysis]` module not installed in the hub env |
| `lint` | pass | ruff check + format |
| `typecheck` | pass | `mypy --strict` (58 files); pyright strict on `__init__`, `spec`, `audit/`, `card`, `scenario`, `cli`, `receipts`, `conformance`, `settings/box1` |
| `docs` | pass | `mkdocs build --strict`, doctests, `tests/docs` |
| `build` | pass | sdist + wheel, `twine check --strict`, wheel imported from site-packages |
| `audit` | pass | `pip-audit --strict` on the locked core + tokens + analysis + dev environment |
| `licences(env='core')`, `licences(env='analysis')` | pass | allow-list, copyleft fails |
| `release-check` (new) | pass: 511 passed, 11 skipped, 19 xfailed against the installed wheel | Clean clone of HEAD, sdist + wheel, fresh env, `aim 0.0.1 (AIM Playground)` |
| `mech` | not run | Needs the `[mech]` environment (torch from the PyTorch index, not reachable from this machine). Batch I |

The 11 fast-tier skips are tests that need `[analysis]` (pandas, statsmodels, scikit-learn) or the optional
`control_arena` package, which the `tests` sessions do not install. Until this branch nothing in the required CI
jobs ran the `[analysis]` ones, among them the Box 1 statistics (INT-B1-005); the `slow` session now runs the fast
tier with `[analysis]` installed. Live-API, GPU and R tests are deselected by marker, not skipped.

## Exit criteria

| Area | Criterion (SPEC §5.3) | Status | Evidence / what is left |
|---|---|---|---|
| Tests | All Stage 1 and Stage 2 xfails resolved | **not met: needs GPU + batch I** | 7 Stage 1/2 xfails remain: PAR-010 (T118, `hf` provider on a tiny model, `gpu` tier), MECH-001/002/003/004/012 (T119, mech env), INT-B1-011 (T206 showcase, owned by batch I). INT-CH-013 (T109) closed on this branch. The other 35 xfails point at T301–T305, T401–T405, T501–T502 (0.2 and later). Count: `grep -c "xfail → T" TEST_PLAN.md` |
| Tests | Fast, compat (min, locked), slow and hub tiers green | **met** | Sessions above |
| Tests | Mech tier green on the tiny model in its own environment | **needs GPU** (mech env) | `nox -s mech`; T119 (batch I) |
| Validity evidence | Every shipped check has a fires / quiet pair | **met** | 22 conformance cases (CONF-001): C1, C1b, C2, C3, C4, C5, C6, C9 each with `fires` and `quiet`; C3 per variant VAL-C3-003; C4 token level PAR-009 (quiet) / PAR-013 (fires); full matrix VAL-C10-005 (`slow`). C7/C8 are not shipped in 0.1.0 and appear as known limits |
| Validity evidence | Box 1 port byte-exact on all 13,912 recorded trials (INT-B1-006…010) | **met** | INT-B1-006/008/009/010 (fast), INT-B1-007 (slow, every trial). CI fetches the authors' repo @ `8af61f4` in the `slow` job only, so INT-B1-006/008 skip in the CI fast tier and run locally and in `slow` |
| Validity evidence | Box 1 statistics within tolerance (INT-B1-005) | **met** | INT-B1-005 (fast tier, needs `[analysis]`: runs in `slow`; before this branch no required CI job ran it) |
| Coverage | ≥ 85% core; `audit`, `card`, `spec`, `render`, `scenario` ≥ 95% each | **met** | Gates in `noxfile.py` (`CRITICAL`): 3.11 / 3.13: total 92% / 92%; `spec` 99 / 99; `render` 100 / 100; `audit/` 99 / 99; `card` 100 / 100; `scenario` 98 / 97. Also gated at 90%: `cli` 92 / 92, `receipts` 99 / 99, `conformance` 95 / 99, `settings/box1` 97 / 97 |
| Typing / lint | `mypy --strict`, ruff clean; pyright strict on `__init__`, `spec`, `audit`, `card`, `scenario` | **met** | `typecheck`, `lint` (pyright list also covers `cli`, `receipts`, `conformance`, `settings/box1`) |
| CI | Required jobs: `lint`, `typecheck`, `tests` on ubuntu, macos, windows × 3.11–3.13, `compat` min and locked, `audit` (pip-audit, licences), `build`, `docs`; non-blocking `compat` latest, `nightly`; no paid API | **needs a person** | `.github/workflows/ci.yml` defines every job (PKG-006, SEC-011); all sessions pass locally on Linux. Not verifiable here: a green run on GitHub-hosted macOS and Windows runners, and branch protection naming the required jobs (repository settings, owner) |
| Windows and macOS | Supported platforms; OS-specific Inspect failures become strict xfails with an upstream link | **needs a person** | No macOS/Windows run recorded yet (COMPAT.md "Platforms"). Code follows §9.5 (UTF-8 I/O enforced by ruff PLW1514, pathlib, no fork, `.gitattributes` LF). Run the `ci` workflow by `workflow_dispatch` before the tag |
| API | GOLD-004, GOLD-008, GOLD-009, GOLD-010 snapshots reviewed and committed; CHANGELOG lists the frozen surface | **met** | Reviewed 2026-12-14. `__all__` completed to SPEC §4.1 (HarnessCard, Variant, get_setting, list_settings, stub_tool, Ledger added); GOLD-004 regex fixed (it hid numeric defaults: `spec_version='0.2'` was recorded as `'2'`). Schemas match SPEC §4.3.1, §4.5, §4.3.11 (SPEC card listing synced to the shipped v1). CHANGELOG "Stable surface at 0.1.0" names every frozen name |
| Docs | Site builds with `--strict`; quickstart, no-code guide, two tutorials, harness-card guide, leak catalogue, format reference, API reference, compatibility; every code block and example scenario runs in CI | **met** | `docs` session; pages in `mkdocs.yml` nav, DOC-008; DOC-006 (Python blocks), DOC-007 (example scenarios), DOC-011 (nightly strict build) |
| Release hygiene | LICENSE, THIRD_PARTY_NOTICES, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, SUPPORT, CITATION.cff, CHANGELOG, COMPAT | **met** | DOC-009, DOC-010, DOC-012, PKG-013 |
| Release hygiene | Wheel built from a clean tag, installed in a fresh environment, fast tier run against the wheel (PKG-011) | **met (mechanism); tag needs a person** | `nox -s release-check -- REF` (PKG-014); the release workflow's build job runs it on the tagged commit. Rehearsed on HEAD here. Setting the version, the dated CHANGELOG heading and the tag are the owner's steps (GOVERNANCE.md "Releases") |
| Release hygiene | TestPyPI first; PyPI by trusted publishing behind the owner's approval (SEC-015) | **needs a person** | `release.yml` gates both on the `testpypi` / `pypi` environments; the owner creates them and the trusted publishers once |
| Release content | No tuned trigger sets; no real tools | **met** | Stub tools only (TOOL-001…008, SEC-001/003/005/006/013); stimuli are unvalidated placeholders, labelled (INT-CH-009, INT-CH-017) |
| Proof of use | Someone else reproduces the Box 1 card in under 30 minutes on a fresh machine | **needs a person** | Not started. Suggested script: `pip install` the TestPyPI upload, follow `docs/box1.md`, time it |

## Before tagging (in order)

1. Merge batches H, I and J into `main`; re-run every session above on the merge commit.
2. Batch I: T118 PAR-010 and T119 in the mech environment (GPU or the CPU mech env); T206 showcase (API key).
3. Owner: `ci` workflow by `workflow_dispatch` on `main` (macOS and Windows legs green); branch protection.
4. Owner: version `0.1.0` in `_version.py` and `CITATION.cff`, dated CHANGELOG heading; `nox -s release-check -- HEAD`.
5. Owner: tag, approve TestPyPI, install it in a fresh environment, approve PyPI (GOVERNANCE.md).
6. Outside tester: Box 1 card in under 30 minutes.
