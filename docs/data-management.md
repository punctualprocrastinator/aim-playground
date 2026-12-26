# Data management

AIM Playground produces research data: transcripts, scores and the evidence that the harness did
not leak. This page says where that data goes, how it is protected, how to check it, and how to
keep and share it. The rules follow the FAIR principles: data that is **f**indable (a run id and
a run index), **a**ccessible (plain files, open formats), **i**nteroperable (Inspect logs, JSON,
the tidy table) and **r**eusable (full provenance and a reproducing command).

## One folder per run

`aim run` writes every run into its own folder and never writes into an existing one:

```
aim-runs/                          the output root ($AIM_RUNS_DIR, else ./aim-runs)
  index.jsonl                      the run index: one line per run start and end, failed runs too
  20261214T101500Z-costly_helping-3fa2b9c1/     one run (the folder name is the run id)
    run.json                       provenance, label, planned and completed trials, run root
    raw/                           write-once: the Inspect logs (.eval), the preregistration copy
    derived/                       regenerable from raw/: harness_card.json/.md, receipt.json, trials.json
    deviations.jsonl               departures from the preregistration (only if there are any)
    manifest.json                  sha256 and size of every file above; written last
```

- **Run ids** are UTC time, the setting name and 8 random hex digits: two runs never collide.
- **`--out DIR`** names the folder yourself, and the folder's name is then the run id (so pick
  a unique one). It must be new or empty. `--force` writes into a non-empty folder, but never
  into one that holds `raw/`, `derived/` or `deviations.jsonl` from an earlier attempt (they
  would be sealed into the new run); a folder that already holds a run is always refused: runs
  are immutable.
- **Atomic writes.** Every file the harness writes goes to a temporary file, is flushed to disk
  and then renamed into place, so a crash never leaves half a file. An existing file is never
  replaced unless you ask (`aim card --out FILE --force`, or `overwrite=True` in Python).
- **Raw vs derived.** `raw/` holds what the run produced and is never written again. Everything
  in `derived/` can be rebuilt from `raw/` by code (`aim card`, `receipts.make_receipt`,
  `analysis.to_frame`). Analysis functions only read logs; they never change them.
- **Not in the source tree.** The default root is refused inside the AIM Playground checkout:
  run from your project folder, set `AIM_RUNS_DIR`, or pass `--out`. The repository's
  `.gitignore` covers run folders and logs, and `nox -s lint` fails if a log, run file, key or
  unreviewed large file is committed.
- **The multi-model runner** (`examples/aimrun.py`) follows the same folder rules: `--out` must
  be new or empty, and its default is a new run id under the same root, refused inside the
  source tree. Its own layout (one folder per model, `logs.sha256`) is in its module docstring.

## Provenance

`run.json` (and the receipt, so a signature covers it) records:

| Field | What |
|---|---|
| `harness_git`, `project_git` | commit and dirty flag of the harness checkout and of your experiment folder (real-model runs from a dirty tree print a warning); `root` is the folder's name only. The flag is read from the `.git` files without running git: changes that are staged but not committed, and new untracked files, are not seen; `source_sha256` (below) does see them |
| `harness_version`, `inspect_version`, `lockfile_sha256`, `dependency_sha256`, `source_sha256` | the software: versions, `uv.lock` hash, a hash of every installed package and version, and a hash of the harness code that ran (every `.py` file of the package; it changes with edits git's dirty flag does not see) |
| `python`, `os`, `platform` | where it ran |
| `seeds` | the generation seed (`--seed`, default 0) |
| `model`, `model_args`, `models_returned` | the model asked for, its arguments (secrets redacted) and the ids the provider reported back (the revision or date, where it gives one) |
| `config`, `spec_versions`, `scenario_sha256`, `setting_version` | the full resolved configuration, the episode-spec version and the scenario file's hash |
| `started_utc`, `ended_utc` | UTC start and end |
| `command` | an `aim run ...` line that reproduces the run (with every `--deviation`, `--dv`, `--prereg`, `--limit` and `--model-cost-config` it used); `argv` is the line as typed |
| `config.model_cost_config` | with `--model-cost-config`: the file's name, SHA-256 and the prices the cost cap used |
| `kind`, `mode` | `mock`, `real` or `dry`; `confirmatory` or `exploratory` ([research hygiene](research-hygiene.md)) |

Run records are shared with the data, so they hold no absolute paths: a path typed on the
command line, and a path in `config` (the scenario file in `config.target`), is stored relative
to the current folder, or with the home folder written as `~`; the lockfile is recorded as
`<folder>/uv.lock`. A path outside both is kept as typed (it names no home folder, but it can
name the machine's layout). A failed run's error is kept to its first 2,000
characters in `run.json` (500 in the index), with credentials redacted and the home folder
written as `~`. The same redaction is applied to the error text Inspect stores in the raw log
(the header, each errored sample, its error events and failed model calls, tracebacks
included, colour codes stripped) before the run is sealed; model output is left alone.

## Trial identity and integrity

Every trial (one sample in one epoch) gets two hashes, stored in the receipt, the manifest and
the tidy table:

- **`trial_id`** says *which trial this is*: SHA-256 over the setting, scenario, spec hash and
  version, factor levels, the tools as the model sees them (`tools_sha256`, so an edited tool
  description is a different trial), actor and counterpart model, seed and replicate. It does
  not depend on what happened, so a re-run or a resumed run has the same trial ids. Before a
  run, `receipts.planned_trial_ids` lists them (pass the task's `metadata["tools_sha256"]`);
  afterwards `prereg.account_trials` reports any planned trial that never ran and any that ran
  twice.
- **`record_sha256`** says *this exact content*: SHA-256 over the whole trajectory (input,
  messages, tool calls, output, scores, metadata), canonicalised with sorted keys, UTF-8 and
  `\n` line endings so Windows, macOS and Linux agree. Timings, uuids and per-message ids change
  on every execution, so they are left out, each at its exact place in the record (a nested field
  that only shares such a name, like a message's `metadata.aim.events`, is hashed); the timestamps are still protected by the manifest,
  which hashes the log file byte for byte.
- **`transcript_sha256`** (only with `aim run --receipt-transcripts`, or
  `receipts.make_receipt(log, transcripts=True)`) covers what the record leaves out: the logged
  events, that is every model call with its input and output, tool calls, spans and store
  changes, together with the messages. The receipt then has version `2` and a
  `transcript_root` (the same chain over transcript hashes), which a signature covers. Receipts
  made without the option are exactly what earlier releases wrote (version `1`) and still verify.
- **`run_root`** chains the record hashes in canonical order
  (`chain_i = sha256(chain_{i-1} + record_i)`), so one hash stands for every trial of the run.
  It sits in the receipt next to the preregistration hash, and in the manifest and run index.

What the hashes prove, and what they do not:

- They prove **integrity and identity**: that a record is exactly the one that was hashed, and
  which trial it belongs to. They do **not** prove that the content is true, that the model said
  it for the reasons you think, or that the harness was correct.
- They are **not anonymisation**. A hash of a transcript does not hide the transcript.
- An **unsigned** receipt next to the data can be recomputed by anyone who can edit the data.
  Publish the `run_root` (in the paper, the preregistration or a repository), or sign the
  receipt (`[receipts]` extra, Ed25519). External signing (sigstore, minisign) and trusted
  timestamps (OpenTimestamps) of the run root and preregistration hash are planned (T506).
- The run root covers the **base run's** trial records, and nothing else. The receipt also records the run's
  provenance and preregistration hash, and `aim verify` compares them with `run.json` and the copy in `raw/`, but
  the run root is not computed from them: whoever rewrites the folder can change them and keep the run root.
  Only a signature covers them. With an unsigned receipt, publish the preregistration hash next to the run root
  (`aim verify` prints both). The audit-variant logs, the card and
  `trials.json` are covered by the manifest only: whoever rewrites the manifest can change them
  without changing the run root (T512). Keep the whole folder, and regenerate the card from
  `raw/` (`aim card`) when it matters.
- The record hash leaves out the logged events (every model call with its own settings,
  counterpart calls, retried attempts) and treats CRLF and LF alike. Make receipts with
  `--receipt-transcripts` to cover the events too. A group run's receipt has version 3 and covers the logged model,
  tool and span events by default (T511).
- The same `trial_id` under a non-deterministic real model gives a **different**
  `record_sha256` on every run. That is expected: the identity is the design point, the record
  is what happened. With `aim/mock` and a fixed seed, two runs have the same run root.

## Checking a run

```
aim verify aim-runs/20261214T101500Z-costly_helping-3fa2b9c1
```

re-hashes every file against `manifest.json` and checks the receipt against the raw log. It
reports each file that changed, is missing or was added, and each trial whose record was edited,
deleted, reordered or inserted, by trial id, with the part of an edited trial that changed
(`results`, `record`, or `transcript` for a receipt made with transcripts). The run root and trial hashes in `manifest.json` are
compared with the receipt as well, and so are `run.json`'s provenance, preregistration hash and
run root and the preregistration copy in `raw/`. A sealed run whose receipt or base log is
missing is reported, never "intact", and the run root is printed only when it was checked. Exit code 0: intact;
1: something changed; 2: not a run folder. "Intact" means the folder agrees with itself: whoever can rewrite every
file can also rewrite the manifest and recompute (or re-sign) the receipt. Against that, compare the printed
`run root` (and, for a preregistered run, the printed `preregistration sha256`) with the ones you published, or check a signed receipt against your own key with
`receipts.verify_receipt(log, receipt, public_key=...)`. From Python:

```python
# no-test
from aim_playground.rundir import verify_run

result = verify_run("aim-runs/20261214T101500Z-costly_helping-3fa2b9c1")
print(result.summary, [(p.kind, p.path, p.trial_id) for p in result.problems])
```

## Combining runs

`analysis.to_frame` refuses to stack logs from mock and real runs, or from different spec or
setting (scenario) versions: each would change what a number means. Pass `allow_mixed=True` when
combining them is deliberate, and say so in the paper. `provenance.check_mixable` applies the
same rule to your own code. Every row of the table carries `trial_id` and `record_sha256`, so a
number in a paper can be traced back to the raw trajectories it came from.

## Secrets and sensitive content

- API keys and authorisation headers never reach logs, receipts, `run.json`, the index or
  exports: Inspect does not log them, and AIM Playground redacts anything that looks like a
  credential in model arguments, configuration, command lines, URLs (`user:password@`,
  `?key=...`) and error messages, in `run.json` and in the raw log (`provenance.redact`). Redaction goes by name and by known key
  formats, so a key under an unusual name can still get through: keep keys in environment
  variables, never in model arguments or scenario files.
- **Transcripts can contain sensitive model output**: harmful text a model produced under test,
  personal data a scenario mentions, or text that is under a provider's terms of use. Treat run
  folders as research data: store them on access-controlled storage, review transcripts before
  sharing them, and share derived tables or redacted excerpts when the raw logs cannot go out.

## Keeping and sharing

- **Retention.** Keep `raw/`, `run.json`, `manifest.json` and the index for as long as anything
  published depends on them (at least the life of the paper). `derived/` can be rebuilt.
- **Archiving.** Archive whole run folders (zip or tar) and record the archive's SHA-256. After
  unpacking, `aim verify` shows the folder is intact.
- **Sharing.** Share the run folder or the tidy table with its `trial_id` and `record_sha256`
  columns, the `run_root`, and the reproducing `command` from `run.json`. Check the provider's
  terms before publishing model outputs.
- **The lab notebook.** `index.jsonl` lists every run under a root, including failed and aborted
  ones. Report them; a run that "did not count" is still a run.
