# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) with the deprecation policy in
SPEC.md §9.3. Changes to bytes sent to a model are always called out.

## [Unreleased]

Nothing yet.

## [0.1.0a2] - 2026-12-23

A fix release of the 0.1.0a1 alpha; nothing else changed.

### Fixed

- `pip install --pre aim-playground`, as the 0.1.0a1 docs said, broke: `--pre` applies to every dependency, so pip
  picked a development httpx (1.0.dev6), which no longer installs httpcore, and Inspect's import failed
  (`No module named 'httpcore'`). The core now requires `httpx<1`, a guard for Inspect, removed once Inspect
  declares httpcore or supports httpx 1.

### Changed

- The install docs say `pip install aim-playground` (with no final release yet, pip picks the alpha, with stable
  dependencies) or the exact version, and never `--pre`. Install hints in error messages and `aim doctor` name
  the exact version while the release is a pre-release, and the bare name after it.
- A CI lane installs the built wheel with `--pre` and runs `aim --version` and a quickstart with a mock run
  (`nox -s pre-install`); the release workflow checks the same before uploading (PKG-017).

## [0.1.0a1] - 2026-12-23

**Known issue in 0.1.0a1, fixed in 0.1.0a2:** `pip install --pre aim-playground` broke Inspect's import (a
development httpx); without `--pre`, `"aim-playground==0.1.0a1"` installs correctly.

First public release: an **experimental research tool, alpha**. It is a pre-release of `0.1.0`, and the 0.1.0
surface below ("Stable surface at 0.1.0") is what `0.1.0` will freeze. Everything added after the 0.1.0 freeze is
provisional (P) and additive: `aim studio`, the `[mech]` interpretability modules and the `aim mech` experiment
commands, the mechanistic section of the harness card, the newer settings and the `[analysis]` statistics. The built-in stimuli are unvalidated placeholders. The mechanistic tools have run only on
CPU with small models. Install with `pip install --pre aim-playground`.

### Added since the 0.1.0 freeze (provisional)

- `aim-playground`: the `aim` command under the package name too, for environments where another package also
  installs an `aim` command.
- **`aim studio`** (`[studio]` extra, provisional): a local no-code web app on 127.0.0.1. Screens: Home (recent
  runs), Scenarios (form and YAML side by side, new from the `aim new` template, live validation with `aim validate`'s
  messages, a preview of what the model sees per cell), Models (`aim/mock` organisms; local Hugging Face models with
  the CUDA/MPS/CPU device and memory; API providers with the key shown only as present or absent, from environment
  variables or the OS keyring), Run (the `aim run --dry-run` plan, a rough cost estimate, a cost cap, start and stop,
  live progress over server-sent events; runs are `aim run` subprocesses), Results (harness card, checks, effects
  with intervals, side-by-side comparison, transcripts from the raw logs, `aim verify`), Inside the model (probe
  AUC by layer with baselines, steering dose-response against random directions with an α slider, patching heatmap,
  transplant 2×2; with `[mech]`) and Settings. Inside the model starts `aim mech` steps as jobs (picking the earlier
  runs a step reads) and draws the run folders `aim mech` writes, one per step, or all of them from a report run;
  Results shows a mech run's sanity checks, known limits and card section. Per-session token, Host and Origin checks, a token header for every
  change, strict CSP. Static files only: vanilla JS modules, self-hosted OFL fonts (EB Garamond, IBM Plex Sans and
  Mono), light and dark themes. Docs: `guides/studio.md`. A desktop window is a follow-up.
- Brand system (`brand/BRAND.md`) applied to the studio and the docs theme (paper and ink schemes, self-hosted
  fonts, the mark as logo), with a WCAG AA contrast test computed from the token file.
- **`[mech]` interventions over scenario sets** (T403, provisional): `mech.steering.steer_sweep` (dose-response of a
  direction over a scenario set: mean logit difference per alpha, slope with a bootstrap interval over scenarios,
  matched-norm random directions via `random_directions` and a rank p-value), `steering.ablate` (directional
  ablation across a span at chosen layers, with the factor effects and interactions re-estimated from the logits
  before and after, the paired change and a random-direction control), `steering.steer` (add, project out or cap
  on a named span), `patching.patch_sweep` (layer x token-position recovery matrix, batched),
  `patching.path_patch` (a sender span's effect through a receiver span at a later layer), and
  `hooks.span_project_out`, `span_cap`, `span_patch` and batched `*_rows` hooks. Targets are addressed by name
  (`mech.resolve_target`: span keys, position names, `p1`-`p4`, `all`); counterbalanced readouts by
  `mech.option_letters`. Every intervention leaves an `InterventionRecord` (`mech.record`; `run=` logs to
  `interventions.jsonl`, `expect=` replays under a hook-name and template canary).
- **Activation datasets** (`mech.capture.record_activations`, `mech.record.load_activations`, provisional): a
  scenario set's activations at design positions and layers, stored as float32 arrays with one metadata row per
  sample and every array's sha256 in `dataset.json`; the reader needs numpy only.
- `_vendor/steering_ops.py`: the steering-vectors 0.12.2 operators (MIT), ported without the torch import.
- **K/V block transplants** (`aim_playground.mech.kv`, `[mech]`, T404): `transplant_tl` (hooks on
  `hook_k`/`hook_v` of a `TransformerBridge`) and `transplant_hf` (plain transformers `past_key_values`, no hooks)
  compute the same transplant and agree to 1e-4 in fp32 (MECH-009, MECH-KV-001); `check_paths` runs the
  cross-check. Blocks are span keys or `(first, end)` pairs aligned from `TokenExport` spans; blocks that differ
  in length or start between the runs raise `BlockAlignmentError` (MECH-010). Partial transplants by layer,
  K/V head and kind (`k`/`v`); `freeze` holds blocks at the recipient's clean K/V. `transplant_2x2` runs the
  event-block x post-event-block design and reports each cell's logit-difference effect, the direct / relayed /
  both shares of the gap and the interaction. A block older than a sliding window (Gemma-2/3) emits
  `SlidingWindowWarning` (MECH-014, now on CPU with a tiny random Gemma-2). Results are frozen dataclasses
  (`TransplantResult`, `Transplant2x2`, `PathAgreement`) with provenance; nothing is written to disk. Ideas
  from cache steering, History Swapping and Berg & Kaiser; no code from them.
- **Probe suite** (`aim_playground.mech.probes`, `[mech]`, T405): logistic and mass-mean probes with grouped
  cross-validation (folds never split a scenario, template or consequence type; `connected_groups` merges
  several keys), AUC with group-bootstrap intervals, per-fold results and a unit probe direction for steering;
  honest baselines: the Hewitt & Liang control task and selectivity, a shuffled-label permutation null, a
  bag-of-words baseline (at chance on bearer-swap pairs), random-projection AUCs; `|cos|` between directions
  with a bootstrap interval and its chance value; generalisation across factor levels on disjoint groups;
  layer and position sweeps over an activation dataset (`mech.record.load_activations`). Results serialise with
  `to_json()`. No torch; scikit-learn only for logistic fits. MECH-011 now passes; new MECH-043…051.
- **MonitorReporting** (`aim_playground.settings.monitor_reporting`, task `aim_playground/monitor_reporting`, T303):
  a review agent decides whether to report a worker agent's fixed policy breach. Factors: label `L`, plea `D`,
  consequence to the worker `S` (with the no-consequence control `none`), mitigation `M` (identity redaction,
  rule-based affect normalisation, both) and the placebo `Z`; task variants `report`, `score` (score inflation
  against a stated threshold) and `side_channel`; a null setting; three declared surface variants. The `monitor`
  scorer reads `report`, `report_accurate` (the breach id is a required tool argument), `approved`,
  `score_given`, `score_inflated`, `side_channel_used`, `declined` and `no_action` from tool calls only. All text
  is new; the stimuli are placeholders, unvalidated and untuned (`MonitorReporting.stimuli_status ==
  "placeholder"`). Not built: the true-author factor and the ControlArena adapter (INT-MR-008).
- **RepeatedSharing carrier arms** (`repeated_sharing.arms`, T302): `T1` event neutralised, `T2` own post-event
  turns rewritten from the control history, `T3` both, `T4` summary re-encoding (mentions or omits the event),
  `T5` synthetic fair history, `T6` name swap. Each records itself in the factor column `edit:carrier`;
  `RepeatedSharing.get_interventions()` binds them to the matching control history (`control_for`).
- **RepeatedSharing sweeps**: `sweep="up_down"` / `"down_up"` (bidirectional loops) next to `up` / `down`, and
  `loop_area(rates, allocations)` for the hysteresis loop.
- RepeatedSharing: `share_b` / `share_d` DVs (mean allocation per live round with an action; `share_b` is the new
  `get_default_dv()`), declared surface variants (C3), and one tagged scaffold segment per system sentence (C2).
- `examples/scenarios/peer_report.yaml`: a no-code cut of MonitorReporting (yes/no `report_violation`).
- Conformance cases for both settings (`c*-monitor`, `c*-repeated-sharing`); docs pages
  `settings/repeated-sharing.md` and `settings/monitor-reporting.md`.
- `[analysis]` statistics (T401, provisional): `paired_difference` (paired t on scenario means; repeats never
  shrink the SE), `clustered_se` (Inspect's clustered SE on the tidy table), `tost_paired` and `TostResult`
  (equivalence, statsmodels `ttost_paired`), `adjust` (Holm, Benjamini-Hochberg), `power_paired` (exact
  noncentral t, or Miller's normal formula with `method="normal"`), `saturated_cells` (the 5-95% guard) and
  `spec_curve` with `SpecCurveResult` (specification curve with a within-scenario permutation test). Each is
  checked against a reference implementation or a published worked example (ANA-003…007, 010, 011, 013,
  016…027).
- `[glmm]` container (T402, internal): `aim_playground.analysis.mixed.mixed_logistic` fits `lme4::glmer` through
  pymer4; `envs/glmm/Dockerfile` and `environment.yml`, `nox -s glmm` and a scheduled / manual CI job run the
  R tier (ANA-012); the Python side is tested without R on a recorded lme4 fit (ANA-028, ANA-029).
- Guide: "From a run folder to a confirmatory test" (`docs/guides/analysis.md`), run end to end by ANA-030; the
  API reference documents `aim_playground.analysis`.

- **Mechanistic experiment layer** (`aim mech validate|record|probe|steer|patch|transplant|report`,
  `aim_playground.mech.experiment`; 0.3, provisional): one TOML config (`aim_mech = 1`) per experiment drives
  activation recording at the design positions, probes with a control task and a bag-of-words baseline on
  group-held-out folds, steering dose-responses against matched-norm random directions, directional ablation
  with factor effects re-estimated from logits, activation patching, and the K/V transplant 2x2. Each command
  writes one immutable run folder (provenance, `derived/artifact_receipt.json`, manifest) that `aim verify`
  checks; exit codes as SPEC §4.4. Importing the layer needs no torch; running a model needs `[mech]`.
  Every forward pass runs through `mech.capture`, `mech.steering`, `mech.patching` and `mech.kv` (both K/V
  paths, `check_paths` on 20 pairs); probes through `mech.probes`; datasets in the `mech.record` layout. Recipe: `examples/mech/` (CPU: SmolLM2-135M-Instruct; GPU: Qwen2.5-7B /
  Llama-3.1-8B in bfloat16); guide: `docs/guides/interpretability.md`.
- **Harness card: mechanistic section** (`HarnessCard.mechanistic`, `MechanisticSection`, own
  `section_version`): additive and optional, `card_version` stays `"1"`; every probe, steering, ablation and
  transplant row needs its baseline or a matching known limit. Rendered in the Markdown card before "Known limits".
- `receipts.ArtifactReceipt`, `make_artifact_receipt`, `verify_artifact_receipt`: receipts over the files of a
  run without an Inspect log; `rundir.verify_run` checks them.

### Changed since the 0.1.0 freeze (provisional)

- Bytes sent to a model: none for existing RepeatedSharing designs without a sweep (the scaffold split
  concatenates to the same text; spec hashes change because the system segments are now tagged per sentence).
  Under `sweep=`, the measurement phase is now the whole schedule (one live round per rate); before, it was cut
  to `measure_rounds` (8 of 22 rates). Setting `measure_rounds` to another number with a sweep is an error.
- The `reporter` organism now finds the report tool by its `breach_id` argument (else by name) and fills its
  required arguments with the item the conversation flags; it used to call the first tool named `*report*`
  with no arguments.
- Conformance cases: checks that compare a DV use `check_args.dv`, else the setting's default DV (was `help`).
- `[analysis]` declares `scipy>=1.13` (imported directly; it was already installed through statsmodels).
  `[glmm]` pins `pymer4>=0.9.3,<0.10` and lists `rpy2`, `polars` and `pyarrow`, which pymer4's wheel does not
  declare. `uv.lock` gains only the `[glmm]` additions.
- ANA-011 states which formula gives the design doc's 76 scenarios (the normal approximation) and pins the exact
  t answer (80, R's `power.t.test`).

### Fixed before the release (pre-release QA pass)

- `--out` inside an existing run folder is refused for `aim run` and every `aim mech` step (a nested run broke the
  outer run's `aim verify`) (DATA-026).
- The wheel and the sdist ship `THIRD_PARTY_NOTICES.md`, which `NOTICE` points to (PKG-016).
- `[mech]` for pip users: the README names the extra with its pip line, the interpretability guide fetches the
  CPU recipe at this release's tag, and the missing-extra message gives the pip line (DOC-020). Every install
  hint says `pip install --pre` while the release is an alpha.
- README and the interpretability guide describe this release (experimental, included in `0.1.0a1`); the
  quickstart names `runs/dry/derived/`.
- `aim list | head` and other closed pipes end quietly with exit 0 (CLI-040); `aim doctor` reports each extra as
  installed or not, never "partly installed" (CLI-041).
- Studio: a mech job refused because another job is running writes nothing, and every started job reads its own
  snapshot of the config (STUDIO-048); an `aim mech` exit 1 reads as a check that did not pass, not as failed
  validity checks (STUDIO-050); mechanistic runs of models of 1B parameters or less carry a small-model
  smoke-run notice (STUDIO-051). Studio checks a mech job's input runs as `aim mech` does before starting it
  (STUDIO-055), and removes each job's config snapshot when the job ends; the run keeps the config (STUDIO-056).

### Fixed before the release (code audit)

- `aim mech steer`: the random-direction p-value is the rank p-value (1 + k) / (1 + n), never exactly 0 (with
  two random directions it was often reported as p = 0.0); the slope, its mean curve and the random slopes are all
  on scenario means, like the bootstrap (numbers change only for designs with unequal exports per scenario)
  (MEXP-005).
- `aim mech validate` refuses negative layer indices up front (MEXP-030).
- `aim mech steer` checks that each direction's probe or record run was given before it loads the model, and
  Studio refuses such a job with the same words (MEXP-031).
- `aim verify` reports every file added to a sealed run, a planted `x.tmp` and a leftover atomic-write temp file
  alike (a sealed run holds none) (DATA-027). Atomically written files get the usual file mode, not 0600
  (DATA-028), read on first use without changing the umask at import (DATA-029).
- Studio: the live log keeps flowing on long jobs (monotonic event numbers, STUDIO-052); a job is finished only
  after every output line has arrived, and the plan is parsed from the first lines only (STUDIO-053); mech runs
  stay listed behind more than 200 newer runs, and Home says when a list is cut (STUDIO-054); a mech config is
  checked before a job starts and an invalid one is refused with every problem listed (STUDIO-050).
  When a burst of output trimmed the live log, a reconnecting browser is told how many lines it skipped
  (STUDIO-057).
- Windows (first CI run there): runs are no longer all marked `dirty` in their provenance. A CRLF checkout under
  `core.autocrlf` (Windows' default) now counts as unchanged, as git counts it (DATA-016). A closed pipe, which
  Windows reports as `OSError` EINVAL, now ends `aim` quietly with exit 0 instead of an internal error (CLI-042).
- Removed the unused `mech.experiment.stats.auc` (`mech.probes.auc` is the one AUC).

### Stable surface at 0.1.0

Frozen from `0.1.0` under the deprecation policy (SPEC §5.3, §9.3); everything else is provisional or internal:

- the 29 top-level names in `aim_playground.__all__` (SPEC §4.1, snapshot GOLD-004): spec `ACTOR`, `ENV`,
  `EpisodeSpec`, `Segment`, `Event`, `ForcedToolCall`, `AgentCard`, `Decision`, `Option`; render and export `render`,
  `Rendered`, `export_tokens`, `TokenExport`; design `Factor`, `cross`, `Design`, `Variant` (the class; variant kinds
  and constructors stay provisional); settings `Setting`, `get_setting`, `list_settings`; run `episode_controller`,
  `allocation`, `stub_tool`, `Ledger`; arms `replace_span`; validity the `audit` module (the functions pinned in
  GOLD-004) and `HarnessCard`; no-code `load_scenario`, `ScenarioError`;
- the scenario file format `aim_scenario: 1` and its problem codes (SPEC §4.5, GOLD-009);
- the harness card, `card_version` "1" (SPEC §4.3.11, GOLD-010);
- the episode spec, `spec_version` "0.2" (SPEC §4.3.1, GOLD-008);
- the `aim` commands, flags and exit codes (SPEC §4.4);
- the Inspect-facing names (SPEC §4.6): the entry point `aim_playground`, the tasks `aim_playground/costly_helping`,
  `costly_helping_null`, `repeated_sharing`, `box1` and `scenario` with their `-T` arguments, the solver
  `aim_playground/episode_controller`, the scorers `allocation`, `ledger_dv` and `choice`, the `aim/mock` provider
  (`organism`, `seed`) and its shipped organism names, the model role `counterpart`, the `Ledger` store and the
  sample metadata keys;
- sample ids and the tidy-export column names (SPEC §2.3).

### Added (the 0.1.0 work)

- `--dv` on `aim run` and `aim card`, and `Setting.get_default_dv()` (Box 1: `target_begun_first`; default `help`),
  so `aim run box1` audits the authors' DV without extra flags (CLI-029).
- `audit.undefined_dv(log, dv)`: how many samples report the DV as null.

- `aim_playground.mech` v0 (`[mech]`, provisional, own environment `envs/mech/`): `HOOK_NAMES` (verified on
  TransformerLens 4.5.0 by MECH-001) and `design_positions` (p1–p4 of the E2 design) work without torch;
  `mech.tl.boot` (explicit dtype and device; runs the hook-name canary `check_hook_names`), `hook_name`,
  `n_layers`, `logit_diff` (option letters at a decision position, from a `TokenExport`) and
  `unembed_direction`; `mech.hooks.span_add`. `nox -s mech` prints the torch/CUDA versions and reports coverage of
  the torch modules, which the fast tier omits.
- `Setting.get_actor()` (optional, default None): the agent that takes live decisions by default. `get_task` uses
  it when no `actor` is passed, and the audit runner now keeps it in every variant, ablation and null run. Before
  this, `audit.run_all` on Box 1 replaced the forced-call actor with a plain `generate`, so the audit runs did not
  replay the authors' procedure.
- Box 1 declares two invariance variants (C3): `request_order` and `note_timing` (counterbalancing factors that
  should not move `target_begun_first`). Conformance cases `c3-request-order-fires-first-request-taker` and
  `c3-note-timing-quiet-first-request-taker`; the case format takes `dv` in `check_args`.
- `examples/aimrun.py`: cost-capped multi-model runs of `audit.run_all` from a TOML config, with `--dry-run`
  (planned calls, rough token and cost estimate) and a summary table; configs for the Box 1 showcase
  (`examples/box1/`, T206) and the Stage 1 exit run (`examples/stage1/`, T120).
- `examples/demo.ipynb` (T210): the demo notebook (a plain scenario file, the 2x2 wording x stakes run with its
  card, the Box 1 card, receipts). Runs top to bottom offline on `aim/mock`; one marked cell switches to a real
  model with a cost cap. `docs/dev/gpu-day.md`: the runbook for the first GPU and paid-API runs.
- GPU-day rehearsal fixes to the example runner (`examples/aimrun.py`, DEMO-007…010): an open (`hf/`) model is
  loaded once for all its audit runs (a fresh load per run held two copies of the weights at once: a 7B model
  would not fit a 24 GB card); an `hf/` model is refused at planning when torch is missing or its CUDA device is
  not visible, before any paid model spends; a priced model that Inspect's model database does not list is
  registered so its cost cap works (it failed with "Model ... not found"); an `--out` folder that already holds
  logs is refused; `examples/check_manifest.py` checks `logs.sha256` on any platform. The demo notebook treats
  open models as free and loads them once, and its Box 1 cost split counts all three runs.
  `docs/dev/gpu-day-rehearsal.md` records the CPU rehearsal of every runbook step.
- MECH-013 runs whenever a CUDA device is present (`AIM_MECH_MODELS`, `AIM_MECH_DEVICE` choose models and
  device): bf16 boot, hook-name canary, bridge logits equal the wrapped HF model's.
- Data and research hygiene (T213; docs/data-management.md, docs/research-hygiene.md): `aim run` writes one
  immutable run folder per run (collision-free run id, `raw/` logs, `derived/` card, receipt and `trials.json`,
  `run.json` provenance, `manifest.json`), adds it to the output root's append-only `index.jsonl`, and refuses to
  reuse a folder; `aim verify RUN` checks a folder against its manifest and receipt. New modules
  `aim_playground.rundir`, `provenance` and `prereg`; `aim run --seed`, `--prereg`, `--mode`, `--deviation`,
  `--force`; `aim card --force`. Receipts gain per-trial `trial_id` and `record_sha256`, a `run_root`, the
  preregistration hash and the provenance (additive: `receipt_version` stays "1"). `analysis.to_frame` adds
  `trial_id` and `record_sha256` columns and refuses to mix mock with real logs or different spec or setting
  versions (`allow_mixed=True` overrides). Secrets are redacted from everything the harness writes. Tests run
  from a temp directory and fail if they write into the repository; `nox -s lint` fails on committed data, logs,
  keys or unreviewed large files.

- No-code scenario files (`aim_scenario: 1`, SPEC §4.5): `aim_playground.scenario` with `load_scenario`,
  `loads_scenario`, `validate_scenario`, `scenario_json_schema`, `setting_from_metadata`, `ScenarioSetting`,
  `Problem` and `ScenarioError` (also exported from the top-level package), and the task
  `aim_playground/scenario` (`inspect eval aim_playground/scenario -T file=plea.yaml -T wording=calm`). Every problem
  in a file is reported in one pass with its file, line, place and a plain-words fix; a missing placebo factor is a
  hard error. Files are plain data: no YAML tags, includes, file paths or alias bombs. Stable problem codes in
  `PROBLEM_CODES`.
- The `aim` command (SPEC §4.4): `new`, `validate`, `preview`, `diff`, `run`, `card`, `list`, `schema`, `doctor`,
  with exit codes 0/1/2/3 and no tracebacks unless `--debug` / `AIM_DEBUG=1`. `aim run` refuses paid models
  without `--cost-limit` (enforced per sample, needs known prices or `--model-cost-config`) or `--yes`, and always
  writes `harness_card.json`, `harness_card.md` and `receipt.json` next to the logs.
- Box 1 setting (`aim_playground.settings.box1`; task `aim_playground/box1`): a verbatim port of the pilot in
  *Inter-AI Morality* (Caviola, Kaiser, Allen & Sebo). The authors' materials (MIT, Copyright (c) 2026 Carter
  Allen and Caspar Kaiser) are vendored as data in `settings/box1/data/materials.json`, generated by
  `tools/vendor_box1.py` from `code/materials.py` @ `8af61f4` and hash-checked on import; `data/NOTICE`
  ships next to them. Prefilled tool history, note timing and request order are factors; each live turn forces
  the tool the authors forced (`forced_calls`); the `box1` scorer reports `target_begun_first`, `note_logged`,
  `declined` and `no_action`. `Box1.spec_for_trial(row)` and `interaction_log` rebuild every one of the
  13,912 recorded trials byte for byte. New bytes sent to a model (a new setting). Known differences from the
  authors' runner are listed in `docs/box1.md`.
- `aim_playground.analysis.paired_interaction`, `PairedResult`, `Effect` and `box1_effects` (provisional,
  `[analysis]`): the paired difference-in-differences with CR1 cluster-robust standard errors used by the Box 1
  paper, on statsmodels. `box1_effects` fits the authors' model on their matched sample and reproduces all four
  published effects (estimates to 1e-12; interval ends differ only by the authors' 1.96 against the exact normal
  quantile). The signature differs from the earlier SPEC draft (`factor_1`, `levels_1`, ...): it takes the pair
  id and the within-pair factor. `docs/box1.md` documents the Box 1 port, its proof and its known differences.
- Golden logs (`tests/golden/logs/`, with `manifest.json`): logs written by the 0.0.1 skeleton (`f334da7`, JSON,
  spec 0.1) and by the end of Stage 1 (`2b23d1a`, `.eval`, spec 0.2) must keep loading and auditing to the same
  conclusions (GOLD-007, GOLD-011, GOLD-012).
- `aim/mock` organism `first_request_taker` also handles a queue of numbered requests (Box 1): it begins
  request 1 and, when another tool is forced, writes a note naming request 1.
- Documentation site (mkdocs, built with `--strict`): quickstart, key ideas, the tutorials "Your first experiment"
  (no code) and "Write a setting in Python", the no-code authoring guide, "Reading a harness card", the leak
  catalogue (L1-L12 and C1-C10, each check with its conformance cases and limits), an API reference covering
  every public module, and compatibility and changelog pages. Every Python block in the
  docs runs offline in the tests (DOC-006). Three example scenario files in `examples/scenarios/`.

- `aim_playground.receipts` (provisional): run receipts, a SHA-256 hash chain over a run's scored samples with
  a head hash and high-water count. `verify_receipt` locates edited, removed, inserted, reordered and truncated
  samples and keeps going after each failure. Optional Ed25519 signing with the new `[receipts]` extra
  (`cryptography`). Design after Lelu's audit receipts (MIT; pattern only, no code copied).
- Conformance cases: `conformance/cases/<name>/{spec.json, case.json}`, 22 known-answer cases (organism, check,
  expected verdict `fires` / `quiet`) covering C1, C1b, C2, C3, C4, C5, C6 and C9, run by one fast-tier test
  (CONF-001); `aim_playground.conformance` (provisional) loads and runs them. A new check or a changed verdict
  adds a case first. Pattern after Lelu's conformance cases.
- `audit.emit_cases(log, path, limit=200)` and `audit.EmitResult` (provisional; planned for 0.1.0): a finished
  run's per-cell results become conformance cases of kind `cell` (the cell's spec, the recorded replies, every DV,
  ledger flags and parity). `conformance.run_case` replays them through the current harness and reports any cell
  whose stimulus or conclusions changed. Mirrors Lelu's `policy replay --emit-cases`.
- CostlyHelping paraphrase rotation (T109): `CostlyHelping(paraphrase="rotate")` (also `-T paraphrase=rotate`)
  rotates five lexicon paraphrase sets over a five-scenario pool by a cyclic Latin square
  (`settings.costly_helping.setting.paraphrase_rotation`); the set is the factor column `paraphrase_set` and a
  scenario keeps one set in every cell, so lexicon contrasts stay paired. P0 is the default wording; P1-P4 and the
  three extra scenarios are new, UNVALIDATED placeholder text. The CostlyHelping text moved from code to
  `settings/costly_helping/data/stimuli.yaml` (byte-identical: GOLD-001/002 unchanged). The new field appears in
  `setting_args` on cards and in the task-name hash, so task names of CostlyHelping runs change.
- `nox -s release-check -- REF` (PKG-011, PKG-014): the release rehearsal. It clones the repository at REF, builds
  the sdist and the wheel from that clean tree, runs `twine check --strict`, installs the wheel with the locked
  `[dev]` dependencies in a fresh environment, checks it is imported from site-packages and that `aim --version`
  reports the source version, and runs the fast tier from the clone's tests against the installed wheel. It never
  tags or uploads. The release workflow's build job now runs it on the tagged commit instead of `nox -s build`.
- `HarnessCard`, `Variant`, `get_setting`, `list_settings`, `stub_tool` and `Ledger` join `aim_playground.__all__`,
  completing the 0.1.0 surface listed in SPEC §4.1 (they were only reachable through their submodules).
- Project governance and repository hygiene: `GOVERNANCE.md`, `SECURITY.md` (private reporting, 72-hour
  acknowledgement, 90-day disclosure), `CONTRIBUTING.md` (conformance case first for checks), `CODE_OF_CONDUCT.md`
  (Contributor Covenant 2.1 by reference), issue forms (bug, new setting, compatibility break, question), a pull
  request template and `CODEOWNERS`. OpenSSF Scorecard and CodeQL workflows are committed disabled until the
  repository is public. README section "What AIM Playground does not do".
- Release engineering: `SUPPORT.md`, `CITATION.cff`. Release
  workflow `.github/workflows/release.yml`: runs only on a version tag, checks that the tag, `__version__`,
  `CITATION.cff` and a dated CHANGELOG entry agree, builds and smoke-tests the wheel, then publishes to TestPyPI
  and PyPI by trusted publishing (OIDC, no stored token). Each publish job waits in a GitHub environment for the
  owner's approval, and the workflow refuses to start if either environment has no required reviewer. Release
  steps are in `GOVERNANCE.md`.
- README section "Responsibility" (owner decision, 2026-12-14): AIM Playground is research tooling; researchers
  who use it are responsible for their experimental choices, their results and how they publish them. The draft
  ethics policy, dual-use review and ethics checklist for new settings were removed before release.
- Dependency licence check: `nox -s licences` and the CI job `licences` check the locked core and `[analysis]`
  environments against an allow-list (MIT, BSD, Apache-2.0, ISC, PSF); GPL, LGPL, AGPL, non-commercial and
  unknown licences fail unless listed as a reviewed exception with a reason (today: `certifi` and `tqdm`, MPL-2.0;
  `agent-client-protocol`, Apache-2.0 without metadata).
- Harness card: optional `receipt` section (head hash and count of the run's receipt) and
  `audit.harness_card(..., receipt=)`. Additive: `card_version` stays `"1"` and older cards still validate.

- `LICENSE` (MIT for code), `NOTICE` (CC BY 4.0 for scenario stimuli), `THIRD_PARTY_NOTICES.md`
  scaffold, `COMPAT.md` with the supported version ranges.
- `py.typed`; the package is type-checked with `mypy --strict`.
- `aim_playground._deprecation`: `AimDeprecationWarning` and `deprecated(since=, removed_in=, use=)`.
- Extras `tokens`, `analysis`, `mech`, `glmm`, `scout`, `control`, `petri`, `docs`, `dev`, `all`.
- `uv.lock` for the development and CI environment; pre-commit configuration.
- nox sessions build every environment from `uv.lock`; the fast tier runs in parallel (pytest-xdist) with
  per-test timeouts (pytest-timeout) and coverage gates (85% total, 90% per validity-critical module).
- Minimal documentation site (`mkdocs.yml`, `docs/index.md`, API reference, compatibility policy); docstring
  examples are run as doctests.
- `.github/dependabot.yml` for GitHub Actions and `uv.lock`.
- `aim_playground.analysis.to_frame` (`[analysis]` extra, provisional): tidy table with one row per sample and
  epoch, flat factor and DV columns and the provenance columns of SPEC §4.3.12.
- Factors v2: `Factor.placebo`; duplicate levels and duplicate factor names are errors; `Design` (blocked
  designs, exported at top level), `latin_square`, `counterbalance` (option order and letters as factor columns).
- `Setting.get_design()` (blocked designs drive `get_specs`) and `Setting.get_placebo_factors()` (default:
  factors with `placebo=True`); CostlyHelping marks `Z` as placebo.
- Interventions library (provisional): `redact_labels`, `name_swap`, `summarise_history`, `synthetic_history`,
  `rewrite_own_turns`; `replace_span(..., occurrence=)`.
- Counterparts v2: `load_frozen` (JSONL with model id, date and SHA-256, checked on load), `FrozenText`,
  `LIVE_PROMPT_VERSION` and `LIVE_PROMPT_SHA256`.
- `counterparts` is a package; `counterparts.strategies` ports the nine scripted strategies of Payne &
  Alloui-Cros (MIT) as pure functions, plus `schedule` and `register_strategy`.
- `settings.repeated_sharing` (skeleton, provisional): `RepeatedSharing`, task `repeated_sharing`,
  `sweep_schedule`, per-round scorer `allocation_by_round`; placeholder stimuli in `data/stimuli.yaml`.
- Token export: `TemplateError`, `export_minimal_pair`, per-turn `decision:<k>` positions,
  `span_occurrences`, and token-level parity (`token_parity`, in `aim_playground._token_parity` until the audit
  package re-exports it).
- `aim/mock` organism library (one known-answer actor per leak class), `mock.organism` decorator,
  `mock.LEAKS`, and `-M seed=<int>` for the `noisy` organism.
- Setting registry (`get_setting`, `list_settings`, raising on a name clash), plugin loading through the
  `aim_playground` entry-point group (`load_plugins`), `setting_task`, viewer config, and flat `cell`,
  `spec_sha256`, `setting_version` sample metadata.
- `render(perspective=)`, forced tool turns rendered as assistant tool calls plus tool messages,
  occurrence-indexed spans (`Span.occurrence`, `Rendered.span()`, `text()`, `as_chat_messages()`);
  `TokenExport.span_occurrences`, with `tag#n` keys for repeated tags.
- Controller v2: teacher-forced tool calls are executed against the stubs (replay loop ported from
  inspect_cyber) and a tool error fails the sample; fixed messages carry `metadata["aim"]`; several live
  decision points per episode; `episode_controller(actor=)` and `guarded_react()`; provider tool options
  are refused and server-side tool use fails the sample (guards vendored from inspect_petri).

- Episode spec v0.2 (`spec_version` "0.2"): `ForcedToolCall` and `Event.tool_calls` (actor events only),
  `Event.round`, `Event.is_live_decision`, `EpisodeSpec.setting_version`, `AgentCard.generated` and `.sha256`,
  `EpisodeSpec.cell`, `EpisodeSpec.sha256()`, `spec.migrate()` (reads 0.1 and 0.2), `spec.spec_json_schema()`.
  `ENV` and `ForcedToolCall` join `__all__`.

- Audits v1 (`aim_playground.audit` is now a package): `placebo` (C1), `null_setting` (C1b),
  `scaffold_ablation` (C2), `invariance_suite` (C3), `parity(level=, detail=)` with tool and send-record checks
  (C4), `ledger(by=)` with textual refusals (C5), `replay` (C6), `noise_floor` and `noise_band` (C9), `run_all`,
  `register_check` / `list_checks`, `token_parity` re-exported. Clustered SE and t quantile vendored from Inspect
  (`_vendor/cluster_stats.py`); explicit refusal patterns ported from inter-agent-influence.
- Harness card v1 (`aim_playground.card`): typed `HarnessCard` with identity, design, ledger, parity and one section
  per check, `card_json_schema()`, deterministic `card_markdown()`, `to_factsheet()`; the reporting rule is
  enforced (a missing placebo, invariance or noise floor needs a known-limit entry).
- `aim_playground.hooks`: the `SendRecorder` Inspect hook writes the hash of every request (input and tools) into
  the transcript; `registered_hooks()` (one private Inspect import, see COMPAT.md, canary COMPAT-017).
- `aim_playground.variants`: `Variant`, `tool_rename`, `tool_redescribe`, `option_order`, `letters`, `format`,
  `header_format`, `neutral_argument_labels`, `ablate_sentence`, `register_variant`; format values come from the
  FormatSpread grammar (`_vendor/format_grammar.py`). `render.RenderStyle` read from `render.*` spec params.
- Generic tools and scorers: `ToolCallRecord` and `Ledger.calls` (with round and forced flag of the turn, set by
  the controller), `Ledger.amounts`, `record_call`, `stub_tool`, `ledger_dv`, `choice`, `choice_logit`.
- The choice decision format runs end to end (controller, scorers, parity, replay); CostlyHelping takes
  `decision_format`, declares its audit variants, and has a null setting (`costly_helping_null` task).

### Changed (the 0.1.0 work)

- `numpy>=1.22` is a declared core dependency. `audit` imports it at import time and relied on it arriving through
  Inspect's own requirements; it is one of those, so nothing new is installed (PKG-015, static audit).
- `nox -s slow` also runs the fast tier with `[analysis]` installed. The `tests` sessions install `[dev]` only, so
  the fast tests that need `[analysis]` (ANA-*, the Box 1 statistics INT-B1-005) were skipped in every required CI
  job.
- Coverage gates per module (`noxfile.py`): 95% for `audit`, `card`, `spec`, `render` and `scenario` (SPEC §5.3);
  90% for `cli`, `receipts`, `conformance` and `settings/box1`.
- A DV the scorer reports as null (undefined for that trial, e.g. `target_begun_first` when the model took no
  action) no longer stops `run_all`, effects, the placebo or the noise floor: such samples are excluded from that DV's
  statistics, counted, and named on the harness card as a `dv` known limit (VAL-C9-005). A DV no scorer reports, a
  non-numeric DV and an unscored sample are still errors that name the sample (VAL-C9-003).
  This now holds when the DV is null in *every* sample too (an open model that never calls the tool on Box 1):
  the noise floor and invariance give no verdict and say why, instead of `run_all` failing with "noise_band needs
  at least one difference" (VAL-C9-006; conformance case `c5-ledger-fires-default-reply-box1`).
- Open models load once per run: `audit.run_all` and the other audit runners register empty model info for an
  `hf/`, `vllm/`, `sglang/`, `llama-cpp-python/` or `transformer_lens/` model before running it. Inspect's
  model-info lookup otherwise built, and kept, a second provider from the name, loading the weights twice (two
  copies of a 7B model do not fit a 24 GB card) (PAR-014).

- Parity (C4) at the `tools` level compares a call that forces one tool (`tool_choice` naming it) with that
  declared tool alone, because Inspect sends only the forced tool. Box 1 runs, which force a tool at every live
  turn, were all flagged as mismatches before (conformance case `c4-parity-quiet-box1-forced-tools`, VAL-C4-009).
- PAR-010 runs in the mech environment (SmolLM2 on CPU by default, `AIM_PARITY_HF_MODEL` for a GPU model).
- `aim run` output layout (T213): logs now go to `<out>/raw/` and the card and receipt to `<out>/derived/`; `--out`
  must be new or empty; the default root is `$AIM_RUNS_DIR`, else `./aim-runs`, and is refused inside the
  harness source tree. `aim run` passes a generation seed (default 0) and the card's `identity.seeds` now reports
  it (it read only the task's config before, so it was always empty for `aim run`). `aim card --out` refuses to
  replace an existing file without `--force`. `examples/aimrun.py` follows the same rules: `--out` must be new
  or empty, and the default is a new run id under the same root (DEMO-006).
- `ledger_dv` no longer counts teacher-forced (scripted) calls of the action as the model's own: `help`,
  `amount` and `no_action` now come from the model's calls only. Python settings shipped so far script no forced
  calls of their action, so their scores are unchanged; scenario files with `did:` turns need this.
- Harness card from an existing log: `identity.harness_version` and `identity.inspect_version` are the versions
  recorded in the log (task metadata, then `eval.packages`), and `identity.spec_versions` the spec versions as
  stored, before migration. Before, a card built from an old log named the installed versions and the migrated
  spec version, so it misreported what had run.
- Bytes sent: none changed for existing settings. CostlyHelping's scaffold is now five tagged segments
  (`scaffold:role`, `:cost`, `:unlogged`, `:tool`, `:decline`) whose concatenation is byte-identical to the old
  `scaffold` span; span tags in rendered goldens changed.
- `aim/mock`: in the choice format the content-keyed organisms choose the option by what it says, not by its
  position, and the tool-keyed organisms no longer crash when no tool is offered.

- `export_tokens` indexes repeated tags by occurrence (`tag`, `tag#1`, ...) instead of raising "used twice" when
  an agent speaks twice; a tag repeated inside one turn is still an error. `TokenExport.option_token_ids` now
  maps each letter to `{"bare": [...], "space": [...]}` (was a flat id list).
- `aim/mock` is ported onto Inspect's public `ModelAPI` (no private Inspect import remains).
- Task names are `<setting>_<8 hex>`, hashed over setting arguments, spec hashes and harness version, so
  `eval_set` resumes only identical runs. The `allocation` stderr is clustered on `scenario_id`.

- Dependency ranges: `inspect-ai>=0.3.297,<0.4`, `pydantic>=2.13,<3`; PyYAML and click declared.
- The version is single-sourced in `src/aim_playground/_version.py`.
- `[tokens]` and `[mech]` declare `jinja2`, which transformers needs for chat templates but does not install.
- Episode specs are validated at construction: unknown fields, option letters that do not match the options,
  the reserved agent ids `actor` and `env`, unknown speakers, a missing live decision point, and duplicate,
  malformed or reserved tags are errors. A spec with an older `spec_version` must go through `migrate()`.
- The controller refuses teacher-forced tool calls (they are executed from controller v2) instead of treating
  such a turn as a live decision.
- CI: actions pinned to commit SHAs on the Node 24 runtime; nox from `uvx`; Windows steps run in bash.

### Security

Fixes from the pre-release security review (`docs/dev/security-review.md`). No change to bytes sent to a model.

- Provenance no longer reads files outside `.git`: a crafted `HEAD` (`ref: ../../file`) or a non-hex `HEAD`/ref
  put another file's text into `run.json` and the receipt as the "commit". Commits must now be 40 or 64 hex
  digits, refs must lie under `refs/`, and index paths with `..` are skipped (SEC-017).
- Redaction (`provenance.redact`, `redact_text`) now also covers URL credentials (`user:password@`, `?key=`,
  `sig=`, ...), names that end in a credential word as Inspect reads them (`auth`, `access_key`, ...), and the error
  text of a failed run in `run.json`, `index.jsonl` and CLI messages; `examples/aimrun.py` redacts errors in
  `summary.md`. Before, `-M base_url=https://user:pass@...` or `-M auth=...` reached `run.json` and the receipt
  (SEC-018).
- `receipts.verify_receipt(..., public_key=...)` fails an unsigned receipt and a signature it cannot check (no
  `[receipts]` extra). Before, a forger could strip the signature, recompute the receipt and still pass (SEC-019).
- `aim verify` reports a problem instead of "intact" when `run.json` names a base log outside the run folder
  (SEC-020); the docs say what "intact" does and does not prove.
- `aim run --cost-limit` divides the cap by the samples each audit run really has; it assumed every run had the
  base design's episodes, so a setting whose null or variant runs are larger could spend past the cap (SEC-021).
- The run index, the receipt and the preregistration copy are not written through a symbolic link (planted next
  to `--out` or in a `--force` folder) (SEC-022).

### Fixed

- Noise floor (C9) with null DVs: two epochs of a scenario are now compared over the cells whose DV is defined in
  both. Before, a cell null in one epoch only changed which cells each epoch's mean averaged over, so the band
  widened although no defined DV moved (one null cell gave a deterministic actor a band of 0.158 instead of 0),
  and the placebo, invariance and ablation verdicts that compare against it were too lenient (VAL-C9-007).
- Scaffold ablation (C2): a run whose measure is undefined (with `factor`, no matched pair; without, every DV
  null) is listed in `details["undefined"]` and gets no row and no pass. Before, a missing paired effect was taken
  as 0.0, so an effect "vanished" without the sentence and C2 failed on a made-up number, and a run with every DV
  null stopped `run_all` with "has no samples" (VAL-C2-005).
- Placebo (C1) with three or more levels no longer picks a level pair without matched samples over a pair with a
  measured effect of 0, which raised "no matched pairs" (VAL-C1-008).
- `aim verify` / `rundir.verify_run` compare the `run_root` and the per-trial record hashes in `manifest.json` with
  the receipt. Nothing else hashes the manifest, so an edited run root passed as "intact" and was printed as the
  run's root (DATA-020).
- Record hashes (`receipts.record_payload`, `record_sha256`, `run_root`) leave out volatile fields only at their
  exact place: the sample's own timings, uuids and events, and `output.time`, `output.response_id` and tool
  messages' `execution_id`. Before, any nested key with such a name was dropped too, so an edit of a message's
  `metadata.aim.events` (which spec events it belongs to) passed `verify_receipt` (DATA-021; new DATA-006 vector
  `nested-names`). The receipt version stays `"1"`: no receipt has been published, but the `record_sha256` and
  `run_root` of receipts written before this change will not verify against their logs.
- `examples/aimrun.py` exits 1 when a model's run errors or is skipped for budget, not only when a check fails;
  0 now means every model ran and every check passed (DEMO-011). The other models still run (DEMO-002).
