# Security review before the public release

Date: 2026-12-14. Base: `main` at `c755c6f`. Branch: `review-sec`. Fixes: commit `3599991`.

## Scope

The whole repository as it will be published and as the maintainer runs it (paid API keys, local GPU models):

- untrusted inputs: scenario YAML, preregistration and conformance case files, TOML run configs and price files
  (`examples/aimrun.py`), Inspect `.eval` logs read back by `aim card`, `aim verify` and analysis, receipts,
  manifests and `run.json`;
- secrets in logs, receipts, `run.json`, the run index, harness cards, `summary.md` and error messages;
- file writes (atomicity, overwrite, symbolic links, writes outside `--out`), `.git` reading (`_gitinfo.py`),
  subprocess use;
- the cost cap of `aim run`, `examples/aimrun.py` and the demo notebook;
- CI and supply chain (`.github/workflows`, Dependabot, `uv.lock`, the notebook's install cell); docs that tell
  users what to do with keys and caps.

## Method

Read every module on those paths, then tried each suspected issue as a concrete exploit against a mock run
(`aim run ... --model aim/mock`) or the Python API. Each confirmed issue got a regression test that fails on
`c755c6f` and passes after the fix (SEC-017 to SEC-022, `tests/security/test_security.py`).

## Findings

| # | Severity | Location | Issue | How confirmed | Status |
|---|---|---|---|---|---|
| S1 | Medium | `_gitinfo.head_commit`, `worktree_dirty` | A crafted `.git` next to the scenario file (or in the cwd) made provenance read any file: `HEAD` = `ref: ../../credentials` (or any non-hex text) went into `run.json` and `receipt.json` as the "commit", unredacted. Index entries with `..` were read and hashed outside the tree. | `aim run` on a scenario in a folder with that `HEAD`: the file's text appeared in both files | Fixed (SEC-017): commit must be 40/64 hex, ref must lie under `refs/` with no `..`, unsafe index paths skipped |
| S2 | Medium | `provenance.redact`, `redact_text`; `RunSession.fail`; CLI errors; `examples/aimrun.py` | Docs promise keys never reach `run.json`, receipts or the index, but `-M base_url=https://user:pass@host`, `-M auth=...`, `-M access_key=...`, `?key=` in URLs and the error text of a failed run were written in clear (Inspect's own `.eval` redaction caught them; ours did not). `summary.md` copied provider errors verbatim. | `aim run ... -M base_url=https://alice:pw@... -M auth=...`: secrets in `run.json` and `receipt.json` (3 places each); a failing run's error with `?key=` in `run.json` and `index.jsonl` | Fixed (SEC-018): URL userinfo and credential parameters, Inspect's credential-suffix names, redacted error text everywhere it is written or printed |
| S3 | Medium | `receipts.verify_receipt(public_key=...)` | Fail-open: with a public key given, an **unsigned** receipt passed. A forger edits the log, recomputes the receipt without a signature, and the check against the owner's key says `passed`. Also passed unchecked when `cryptography` is absent. | Edited a mock log, `make_receipt` without key, `verify_receipt(..., public_key=pub).passed == True` | Fixed (SEC-019): a named key requires a signature that verifies here |
| S4 | Low | `rundir.verify_run` | `run.json` `logs.base` was joined unchecked: an absolute or `../` path made `aim verify` check the receipt against a log outside the folder (not covered by the manifest) and print "intact; the receipt matches the raw log". | Moved the log out of the folder, edited `run.json` and the manifest: verdict intact | Fixed (SEC-020): base log must resolve inside the run folder, else a `run` problem |
| S5 | Low | `cli._plan_runs` (`aim run --cost-limit`) | The per-sample cap was `cap / (runs x base episodes x epochs)`; a setting whose null-setting or variant runs have more episodes than the base (a plugin setting can) gets more samples, each with the full share, so the run can spend past `--cost-limit`. Built-in settings and scenario files were not affected in the unsafe direction (Box 1 over-counted: 1152 planned, 768 run). | Setting with a larger null setting: planned samples < real samples, `cap/planned x real > cap` | Fixed (SEC-021): samples counted per run (as `examples/aimrun.py` already does) |
| S6 | Low | `rundir.append_jsonl`, `RunSession.start`/`finish` | `index.jsonl` (in `--out`'s parent, e.g. `/tmp`) was appended through a planted symlink; in a `--force` folder a dangling `derived/receipt.json` or `raw/prereg.*` link was written through. | Symlinked `index.jsonl` to a victim file: the run appended to it | Fixed (SEC-022): no append through a link (`O_NOFOLLOW`), receipt and prereg copy via the atomic no-overwrite writer |
| S7 | Info | `aim verify` | "Intact" only means the folder agrees with itself: whoever rewrites every file can rewrite the manifest and recompute or re-sign the receipt with their own key; the command takes no key or published head. | By construction | Documented in `docs/data-management.md` (Checking a run); see H1 |

Checked and not vulnerable: scenario loading (`compose` with `SafeLoader`, tag allow-list, alias-expansion cap,
1 MB cap, no include keys, placeholders are not a template engine), preregistration (`safe_load`), case and frozen
counterpart files (JSON + pydantic), no pickle / `eval` / subprocess / network in the core (SEC-001/002), tokenizer
loading without `trust_remote_code`, Inspect logs are read, never extracted; Inspect redacts model args and
`base_url` in `.eval` files; `--cost-limit` fails closed when Inspect has no prices; atomic no-overwrite writes;
workflows: no `pull_request_target`, actions pinned to SHAs, read-only default token, release by OIDC behind two
environment approvals with a fail-closed gate.

## Hardening suggestions (not changed)

- H1 `aim verify --public-key FILE --head HEX`, so the CLI can check against a trust anchor (S7).
- H2 (done at merge) CI: `persist-credentials: false` on every `actions/checkout` in `ci.yml` and `release.yml` (the read-only token
  otherwise sits in `.git/config` while nox runs third-party code).
- H3 `release.yml`: pass `needs.gate.outputs.version` to the smoke step through `env:` instead of `${{ }}` in `run:`
  (the value is gated by `_version.py`, so not exploitable today).
- H4 (done at merge) `ci.yml` `slow`: check out the Box 1 data by its full 40-character SHA, not `8af61f4`.
- H5 Notebook: install a pinned tag or commit, not `git+https://...` at `main`; `COST_LIMIT_USD` applies to each of
  its two `run_all` calls (up to twice the figure in total) and the sample counts are hard-coded upper bounds that a
  user editing the scenario can exceed; compute them, and state the total.
- H6 Provenance and `run.json` record absolute paths (`harness_git.root`, `project_git.root`, `lockfile`,
  `config.target`, log paths outside the folder) that carry user names into published receipts; `argv` already
  strips them.
- H7 `load_scenario` / `aim validate` read the whole file before the 1 MB check; check the size first.
- H8 `aim card` prints strings from untrusted logs to the terminal; strip control characters.
- H9 Redaction is by name and by known key formats; a key under an unusual name or in a bare format (e.g. a 32-char
  provider key in free text) still passes. Docs now say so: keep keys in environment variables.
- H10 `receipts.write_receipt` (public API) and `examples/aimrun.py` writes use plain `write_text`; the atomic writer
  would make them link-safe and no-overwrite like the run folder.
- H11 `examples/aimrun.check_manifest` resolves `logs.sha256` names without confining them to `--out` (read-only).
- H12 Inspect's per-sample cap is checked after each call, so a run can overshoot by up to one call per sample
  (documented in `aimrun.py`; worth one line in `docs/reference/cli.md`).

## Residual risks

- Anyone who can edit a run folder can make it self-consistent; only a published run root or a signature checked
  against a known key detects that (S7, H1).
- Secret redaction is best effort (H9); Inspect's own redaction is the main guard for `.eval` logs.
- The cost cap relies on Inspect's per-sample enforcement and on correct prices (`--model-cost-config`); provider
  account limits remain the second guard (docs/dev/gpu-day.md).
- Plugin settings, organisms and checks are code loaded from installed packages and run with full rights.
