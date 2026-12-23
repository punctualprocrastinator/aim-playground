# Data and research hygiene audit (T213, 2026-12-14)

AIM Playground produces research data that other people will publish from. This audit lists every
place the code writes, reads, merges or analyses data, records what happened **before** T213 (at
`main` f72e478, line numbers from that commit) against a hygiene checklist, and names the fix. The
fixes are in `rundir.py`, `provenance.py`, `prereg.py`, `_cli_runs.py`, `_gitinfo.py`,
`receipts.py` and `analysis/_frame.py`; the user-facing rules are in
[data management](../data-management.md) and [research hygiene](../research-hygiene.md).

Status: **ok** (already good), **gap** (fixed by T213 unless marked *deferred*), **n.a.**

## Checklist

| # | Item |
|---|---|
| D1 | One immutable run folder per run, collision-free run id, no overwrite, atomic writes |
| D2 | Raw outputs separate from derived ones; raw is write-once; analysis never mutates raw |
| D3 | Manifest (sha256 + size of every file), `verify`, `aim verify` |
| D4 | Complete provenance: git commit + dirty, versions + lockfile/dependency hash, Python/OS, seeds, model id + returned id, resolved config, spec version, UTC start/end, reproducing command |
| D5 | Mock/dry runs marked; no mixing of mock with real or of spec/scenario versions without an override |
| D6 | Resume/retry idempotent: deterministic trial ids, nothing duplicated or dropped |
| D7 | Outputs outside the source tree by default; `.gitignore`; repository data check; tests write only to tmp |
| D8 | Secrets never in logs, receipts, exports; sensitive transcripts documented |
| D9 | Per-trial identity hash and record (integrity) hash chained into a run root |
| R1 | Preregistration hashed in before trials; confirmatory without one warns; deviations append-only |
| R2 | Every run labelled confirmatory or exploratory (exploratory by default) |
| R3 | No silent optional stopping: planned N recorded, early stops recorded with a reason |
| R4 | Exclusions and failures explicit; reports give planned / run / failed / excluded |
| R5 | Seeds fixed and recorded; mock determinism check |
| R6 | Append-only run index (lab notebook) listing every run, failed and aborted ones too |

## Findings

| Where (f72e478) | What happens | Item | Status | Fix |
|---|---|---|---|---|
| `cli.py:802` | `aim run` default folder `./aim-runs/<name>-<YYYYmmdd-HHMMSS>` (local time, second resolution): two runs in the same second share a folder | D1 | gap | `rundir.new_run_id`: UTC time + name + 32 random bits; `RunDir.create` makes the folder exclusively |
| `cli.py:803` | `folder.mkdir(exist_ok=True)`: `--out` into an existing run silently mixes a second run's logs with the first | D1 | gap | `RunDir.at`: refuses a non-empty folder (unless `--force`) and always refuses a folder that holds a run |
| `cli.py:802` | default `./aim-runs` relative to the cwd: from a checkout, data lands in the source tree | D7 | gap | `rundir.default_root`: `$AIM_RUNS_DIR`, else `./aim-runs`, refused inside the harness source tree |
| `cli.py:889-892` | card and receipt written with `write_text`: not atomic, overwrite silently, next to the logs | D1, D2 | gap | `atomic_write_*` (temp, fsync, rename, no overwrite) into `derived/`; logs in `raw/` |
| `cli.py:884-893` | no manifest; nothing detects a changed card or a swapped log file | D3 | gap | `write_manifest` seals the folder; `verify_run` / `aim verify RUN` |
| `cli.py:995` | `aim card --out` overwrites any file | D1 | gap | atomic, refuses an existing file unless `--force` (DATA-018) |
| `cli.py:365` | `aim new` refuses an existing file unless `--force` | D1 | ok | (not atomic; a template file, not data) |
| `cli.py` `run` | no record of git state, dependencies, OS, command line or UTC start/end; the card holds versions and model only | D4 | gap | `provenance.Provenance` in `run.json` and the receipt |
| `audit/_runner.py:187` | card seeds read only `model_generate_config.seed`; `eval(seed=...)` lands in `plan.config` so seeds were always `[]` | R5 | gap | `_seeds` reads both; `aim run --seed` (default 0) passes a seed to every generation |
| `cli.py` `run` | no seed option; mock randomness seeded only through `-M seed=` | R5 | gap | `--seed`; DATA-008 checks two mock runs give identical canonical records and run root |
| `receipts.py:249-281` | chain over a *content* hash (scores, output, metadata), no identity of the trial, no hash of the trajectory (messages) | D9 | gap | entries gain `trial_id` and `record_sha256`; receipt gains `run_root`, `prereg_sha256`, `provenance` (additive, version stays `"1"`) |
| `receipts.py:567` | `write_receipt` overwrites | D1 | ok within a run folder (fresh `derived/`); kept for API compatibility |
| `receipts.py` `verify_receipt` | locates edited/removed/inserted/reordered samples by seq | D9 | ok | now also by trial id, and edits to messages are caught by the record hash |
| `audit/_runs.py:83-88` | `run_all`/`run_case` default to a fresh `mkdtemp` log dir | D7 | ok | |
| `audit/_runs.py:103` | Inspect writes `.eval` files itself (its own atomic writer) | D1 | ok | the manifest covers them afterwards |
| `audit/_runner.py:416` | `run_all` passes the log dir through; logs of every variant in one folder | D2 | ok | `aim run` points it at `raw/` |
| `audit/_emit.py:109-112` | `emit_cases` writes case folders with `exist_ok=True` and overwrites `case.json`/`spec.json` | D1 | gap, *deferred* | authoring tool for `conformance/cases/` (reviewed in a PR); no-overwrite would change its API. Listed for 0.2 |
| `conformance.py:393-405` | `run_case` logs to a temp dir by default | D7 | ok | |
| `analysis/_frame.py:85-93` | `to_frame` reads logs only (never writes) | D2 | ok | |
| `analysis/_frame.py:80-89` | `to_frame` stacks any logs: mock with real, different spec or setting versions | D5 | gap | `provenance.check_mixable`; `to_frame(..., allow_mixed=False)` raises `MixedRunsError` |
| `analysis/_frame.py:116-145` | rows carry run id, spec hash, versions; nothing ties a row to its exact trajectory | D9 | gap | trailing columns `trial_id`, `record_sha256` |
| `analysis/_frame.py:56` | errored samples are kept with the error text | R4 | ok | |
| `analysis/_box1.py`, `_paired.py` | read the authors' CSVs and frames; write nothing | D2 | ok | Box 1 outputs unchanged (byte-exact tests untouched) |
| `export.py` | `export_tokens` / `TokenExport.to_json` return values; write no files | D1 | n.a. | |
| `card.py:84,362` | identity has `seeds`, `git_revision` (from `direct_url.json`, None for editable installs) | D4 | partial | full provenance lives in `run.json` and the receipt; card format unchanged |
| `scenario.py` | loads YAML with `safe_load`; writes nothing | D8 | ok | |
| `mock.py` | `aim/mock` is recorded as the model name in every log | D5 | ok | plus `kind: mock` in `run.json`, the receipt and the index |
| `cli.py` `run --dry-run` | prints the plan, writes nothing | D5 | ok | the label is `dry` in `provenance.run_kind`; nothing is recorded because nothing ran |
| `cli.py` `run` | model args (`-M api_key=...`) would reach any record written from them | D8 | gap | `provenance.redact` / `redact_text` on model args, config and command lines (DATA-010) |
| Inspect logs | Inspect does not store API keys; SEC-004 checks env secrets never reach a log | D8 | ok | |
| transcripts | model output may contain sensitive text | D8 | gap (docs) | documented in data-management.md "Sensitive content" |
| `cli.py` `run` | resume: Inspect's `eval_retry` keeps sample ids and epochs, but nothing checked planned vs. run trials | D6 | gap | `planned_trial_ids` before the run, `account_trials` after: missing and duplicated trials are listed; DATA-007 |
| `cli.py` `run` | no preregistration, no confirmatory/exploratory label, no deviation log | R1, R2 | gap | `--prereg`, `--mode`, `--deviation`; `prereg.py` |
| `cli.py` `run --limit` | `--limit` silently runs fewer episodes than the design | R3 | gap | early stop recorded with its reason; a preregistered N needs `--deviation` |
| `cli.py` `run` | no trial accounting | R4 | gap | `derived/trials.json`, counts in `run.json`, printed by `aim run` and `aim verify` |
| (none) | no run index | R6 | gap | `<root>/index.jsonl`, append-only: started, completed, failed, aborted |
| `.gitignore` | ignores `logs/`, `exports/`, `*.eval` | D7 | partial | adds `aim-runs/`, `runs/`, `*.jsonl`, receipts, arrays, keys |
| repository | no check that data is not committed (`tests/golden/logs/*.eval` deliberately tracked) | D7 | gap | `.github/scripts/check_repo_data.py` in `nox -s lint`; DATA-014 |
| tests | tests use `tmp_path` by convention; nothing stopped a test writing into the checkout (e.g. `aim run` without `--out`) | D7 | gap | autouse fixture: temp cwd, `AIM_RUNS_DIR` and `INSPECT_LOG_DIR` in temp dirs, repository snapshot before/after each test (DATA-015) |
| `tests/golden/logs/` | old logs pinned by SHA-256 in `manifest.json`, never edited | D3 | ok | unchanged |

## Gap summary

| Item | Before | After |
|---|---|---|
| D1 run folder, ids, atomic writes | gap | fixed (`emit_cases` deferred) |
| D2 raw / derived | gap | fixed |
| D3 manifest + verify | gap | fixed |
| D4 provenance | partial | fixed (signing deferred) |
| D5 mock/real, version mixing | gap | fixed |
| D6 idempotent resume | gap | fixed (detection; no `aim run --resume` command yet) |
| D7 isolation | partial | fixed |
| D8 secrets, sensitive content | partial | fixed |
| D9 trial identity, record hash, run root | gap | fixed (external signing and timestamping deferred: T506) |
| R1–R6 research hygiene | gap | fixed |

## Deferred

- Signing run roots and preregistration hashes (sigstore, minisign) and external timestamps
  (OpenTimestamps): T506, DATA-017 (`notbuilt`). Ed25519 signing of receipts exists already
  (`[receipts]` extra) and now covers the run root and the preregistration hash.
- `aim run --resume RUN`: today a resumed run is detected trial by trial (DATA-007), but the
  command that resumes a partial run folder in place is not built.
- `audit.emit_cases` overwrite protection (above).
- Exclusions decided after the run: `prereg.account_trials(exclusions=...)` records them with
  reasons, but `aim` has no command for it yet; analysts call it from Python.
