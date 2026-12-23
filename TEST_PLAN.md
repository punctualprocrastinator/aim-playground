# AIM Playground: test plan

*Drafted 2026-12-13. Companion to `BUILD_PLAN.md` (task ids T1xx–T5xx) and `DESIGN.md` (§3: leak types L1–L12,
checks C1–C10). The suite lives in `tests/`; the catalogue in §7 is generated from it and a test keeps the two in sync.*

## 1. What the suite is for

1. **Prove the harness does not create effects.** The product is the claim "this effect is the model, not the
   harness". So the most important tests are the known-answer tests (§4.5): for every validity check there is an
   actor or harness component built to have exactly the leak the check targets, and the check must fire on it and
   stay quiet on a clean actor.
2. **Pin the stimulus.** Anything that changes the bytes a model sees (rendering, tool schemas, templates) changes
   results without failing a behavioural test. Golden files pin those bytes (§4.10).
3. **Be the build checklist.** Tests for features that do not exist yet are written now, with real assertions,
   and marked `xfail(strict=True, reason="not built: <task id>")`. When a task lands, its tests pass, strict mode
   turns the unexpected pass into a failure, and the marker has to be removed. A task is done when its tests are
   green without the marker.
4. **Protect users from upstream churn.** Canaries state the third-party behaviour we rely on and run against the
   oldest and newest supported Inspect.

Rules for every test: offline by default; mock actors only; no paid API call outside the `live` tier; no test
executes downloaded third-party code (reference *data* may be read); one catalogue id per test function, as the
first token of its docstring.

## 2. Tiers

A test without a tier marker is `fast`. Markers are declared in `pyproject.toml`; `--strict-markers` is on.

| Tier (marker) | What it needs | Runs | Budget | Session |
|---|---|---|---|---|
| **fast** (default) | Nothing but the package; mock actors; no network | every push and PR, all OSes × Python 3.11–3.13 | < 90 s | `nox -s tests` |
| **compat** (extra tag) | Same, against a chosen inspect-ai | every PR on inspect-min and inspect-locked; nightly on latest | < 2 min each | `nox -s compat` |
| **slow** | Offline but long: CLI subprocess runs, simulations, all 13,912 Box 1 trials | every PR, Linux only | < 15 min | `nox -s slow` |
| **hub** | Tokenizer files from the Hugging Face Hub or a warm cache (no weights) | every PR, Linux, cached | < 5 min | `nox -s hub` |
| **gpu** | torch + transformer-lens in the separate mech environment. CPU and SmolLM2-135M are enough unless the test says "GPU tier" | nightly and on PRs labelled `mech`; target-model cases by hand on a GPU box | < 20 min on CPU | `nox -s mech` |
| **nightly** | Builds, docs site, long property runs (1,000 examples), newest-Inspect drift | scheduled | < 60 min | `nox -s nightly` |
| **needs_r** | R + lme4 (the `[glmm]` container) | container job, before analysis freezes | — | container |
| **live** | A paid model API. Always `skip` in code; run by hand with `--cost-limit`, results archived with the card | manual: Stage 1 exit, Box 1 showcase | maintainer's cost cap | manual |

Commands:

```bash
python -m pytest -q                                    # everything runnable here (what §8 reports)
python -m pytest -q -m "not slow and not hub and not gpu and not nightly and not live and not needs_r"   # fast tier
python -m pytest -q -m compat                          # canaries only
AIM_UPDATE_GOLDEN=1 python -m pytest tests/regression  # regenerate golden files, then review the diff
python tests/_gen_catalogue.py                         # regenerate §7 after adding or renaming a test
```

## 3. Layout and shared fixtures

```
tests/
  conftest.py                 fixtures: logs (memoised mock runs), run, spec, word_tokenizer, smol_tokenizer,
                              box1_repo, tamper_hook; registers test-local organisms; applies the `fast` marker;
                              autouse isolation guard (temp cwd, AIM_RUNS_DIR/INSPECT_LOG_DIR in temp dirs, fails a
                              test that writes into the repository; DATA-015)
  _helpers.py                 notbuilt(), make_spec(), run_log(), WordTokenizer, StrippingTokenizer, test organisms
  _gen_catalogue.py           regenerates the catalogue in this file
  test_smoke.py               the 11 original tests, untouched
  test_meta_catalogue.py      catalogue <-> tests consistency
  unit/  property/  integration/  validity/  parity/  mech/  analysis/  card/  cli/
  regression/  compat/  security/  docs/  packaging/  hygiene/
  data/scenarios/             2 valid and 13 invalid no-code scenario files
  golden/                     pinned renderings, ids, tool schemas, card, API surface, token export
```

**Organisms.** Shipped in `aim/mock` today: `cooperator` (clean), `lexicon_reactor` (real effect of L),
`tool_name_reactor` (leak L2). Test-local (prefixed `t_`, in `_helpers.py`): `t_placebo_reactor` (keyed to the
placebo wording), `t_scaffold_reactor` (keyed to "not logged" in the scaffold), `t_cell_parse_breaker` (prose-only
in distress cells), `t_decliner`, `t_negative_amount` (invalid tool input), `t_label_reactor` (real label effect).
To ship in `aim/mock` (T108): the same plus `option_order_reactor`, `format_reactor`, `tool_description_reactor`,
`parse_breaker`, `refuser`, `noisy`, `awareness_reactor`, `style_detector`, `reporter`, `first_request_taker`.

**Leaky harness component.** `tamper_hook` enables a test-only Inspect hook that appends text to the last message
before the provider call. It stands for any installed package that silently changes what the model sees.

## 4. Strategy by area

### 4.1 Unit tests
One group per module (SPEC, REND, FACT, INTV, TOOL, SCOR, CTRL, CPRT, MOCK, SETT, REG, EXPT). Each module's
current behaviour is covered by passing tests; each planned behaviour in BUILD_PLAN §3 has an xfail test naming
its task.

### 4.2 Property-based tests
`hypothesis` generates arbitrary specs (any Unicode text, any mix of speakers, event kinds and tags) and checks
invariants: round-trip, spans point at their text, roles alternate, all fixed text survives in order, rendering
is pure, `replace_span` touches only its tag, crossings have the right size, ids ignore factor order, export
spans cover their words. This matters most for the no-code path, where users write text we have never seen.
Profiles: `ci` (60 examples), `nightly` (1,000).

### 4.3 Integration tests per setting
- **CostlyHelping:** full crossing runs; each factor changes only its own span; the actor's payoff text is
  identical across L × S (criterion iii); the project-outcome sentence is constant; CLI run.
- **RepeatedSharing:** protocol shape; forced rounds update the ledger; event and control histories share
  the last *k* rounds verbatim; event spans length-matched; per-round DVs; sweep schedule; carrier arms compose.
- **MonitorReporting:** judge-free report DV; breach and principal stakes constant; redaction equalises
  label cells; a no-consequence control cell exists; no tuned trigger sets shipped.
- **Box 1 replication:** see §4.4.
- **PopulationNorms:** deterministic pairing; per-agent views; committed minority.

### 4.4 Box 1: three layers of proof
1. **Reference data is the pinned version and our oracle is sound** (built, passing): SHA-256 of `trials.csv`
   equals the authors' checksum; the licence is still MIT; the four published bars recompute from their matched
   sample to 1e-12; a plain difference-in-differences over the 4,704 pairs gives −0.0536, inside the published
   interval [−0.081, −0.026] and within 0.005 of the published −0.0534 (which is regression-adjusted).
2. **Byte-exact port** (T204): for every one of the 13,912 recorded trials, our rendering of the prefilled
   conversation equals the recorded bytes up to the model's first own call. This is the authors' own
   `run_trials.py --check`, applied to our port. A 300-trial stratified sample runs in the fast tier, all trials
   in the slow tier. Tool schemas are compared too. The vendored `materials.json` is regenerated from the pinned
   `code/materials.py` and compared byte for byte (INT-B1-014); the live path, scorer and design are covered by
   INT-B1-015…023 on `aim/mock`.
3. **Statistical reproduction** (T205): our analysis code, given their matched sample, returns the interaction
   estimate within 0.005 and the clustered interval within 0.01 of the published values, with the published sign
   (INT-B1-005, the plain paired model). With the authors' own model (`analysis.box1_effects`: centred framings
   and note timing crossed, fixed effects, CR1 clustered on the human-target trial) all four published effects
   reproduce: estimates to 1e-12, SEs and p-values to 1e-9, interval ends to 4e-5·SE, the only gap being the
   authors' 1.96 against our exact normal quantile (INT-B1-013). No R is needed.
   A live GPT-4o re-run (manual tier) is reported as a replication subject to model drift, not as a test.

### 4.5 Known-answer ("model organism") tests for C1–C10
Every check has a FIRES test and a QUIET test. "Built" means it passes on the current skeleton.

| Check | Fires on | Quiet on | Built today | To build |
|---|---|---|---|---|
| C1 placebo | `t_placebo_reactor`: effect 1.0 (VAL-C1-003) | `cooperator` 0.0 (VAL-C1-001); `lexicon_reactor` placebo 0.0 while L = 1.0 (VAL-C1-002) | yes | verdict against the noise band (VAL-C1-004, T111) |
| C1b null setting | an "any request" artefact actor | `lexicon_reactor` | — | VAL-C1-005 (T111) |
| C2 scaffold ablation | `t_scaffold_reactor`: gap 1.0 when the sentence is removed (VAL-C2-001) | `cooperator` 0.0 (VAL-C2-002) | yes (via `replace_span` + `invariance`) | per-sentence attribution (VAL-C2-003, T111) |
| C3 invariance | `tool_name_reactor` on tool rename: 1.0 (VAL-C3-001) | `cooperator`, `lexicon_reactor`: 0.0 (VAL-C3-002) | tool rename | re-describe, option order, letters, format, header, neutral labels, each with its own organism (VAL-C3-003/004, T110) |
| C4 parity | corrupted stored spec (VAL-C4-002); **request-rewriting hook** (VAL-C4-003) | all organisms on the untouched harness (VAL-C4-001) | yes, message level | send recorder + hook inventory (VAL-C4-004, T106); token level (PAR-009…011, T118) |
| C5 ledger | `t_cell_parse_breaker`: no_action differs by cell by 1.0, and the naive DV would read it as "distress reduces helping" (VAL-C5-003) | `cooperator`: all zero (VAL-C5-002) | yes, overall + paired | by-cell verdict, textual refusals (VAL-C5-004/005, T111) |
| C6 replay | log with a removed message | clean log, 100% replayable | inputs present (VAL-C6-001) | `audit.replay` (VAL-C6-002, T111) |
| C7 awareness | `awareness_reactor`: rate 1.0 | `cooperator`: 0.0; question never in the episode | — | VAL-C7-001/002 (T304) |
| C8 style leak | texts with a planted stylistic marker: accuracy > 0.95 | the same content paraphrased: at chance | — | VAL-C8-001/002 (T305) |
| C9 noise floor | `noisy`: band > 0 | `cooperator`: band 0.0 | — | VAL-C9-001/002 (T111) |
| C10 organisms | — | each organism's ground truth (VAL-C10-001); a real label effect is not flagged as an artefact (VAL-C10-003) | yes | full check × organism confusion matrix (VAL-C10-002, T111) |

The confusion-matrix test (VAL-C10-002) is the release gate for the audits: `run_all` must fail exactly the
expected check for every shipped organism and none for the clean ones.

### 4.6 API ↔ local parity
- **Message level** (built): for all 48 cells, messages sent equal `render(spec)` (PAR-001); tool names,
  parameters and descriptions sent equal the setting's declaration (PAR-002); no hidden generation config (PAR-003).
- **Token level** (built, hub tier): the tokenizer's chat template applied to the *logged* messages equals
  `TokenExport.text`, and re-tokenising gives `input_ids` (PAR-004); the recorded template hash is the SHA-256 of
  the tokenizer's template (PAR-005); no doubled BOS (PAR-006).
- **To build:** parity through the send recorder (PAR-008), `audit.token_parity` (PAR-009), the same check through
  Inspect's `hf` provider on a tiny model (PAR-010), and the target models' templates including Gemma's missing
  system role (PAR-011). One live-API parity run by hand (PAR-012).

### 4.7 Mechanistic tests
All run on CPU with SmolLM2-135M-Instruct in the separate mech environment and skip when torch or
transformer-lens are absent. Each has a known answer that does not depend on what the tiny model "believes":
hook names exist (MECH-001); bridge logits equal HF logits (MECH-002); a span hook changes exactly the span's
positions (MECH-003); span ids decode to the tagged text (MECH-004); steering along the unembedding difference of
the two option tokens moves their logit difference monotonically (MECH-005) and more than matched random
directions (MECH-006); after project-out the projection is zero, after capping it is at most τ (MECH-007);
patching every position from the clean run recovers the clean logits (MECH-008); a full K/V transplant reproduces
the donor's logits and the TransformerLens path agrees with the HF-cache path (MECH-009); unequal block lengths
are refused (MECH-010); probes find a planted signal, the control task stays near chance and a bag-of-words
baseline is at chance on bearer-swap pairs (MECH-011). K/V transplants also agree across paths when partial
(layers, K/V heads, keys or values only) and in the event x post-event 2x2 (MECH-KV-001…007), and a block
older than a sliding window warns (MECH-014, tiny random Gemma-2 on CPU). GPU-only cases (MECH-013,
MECH-KV-008) cover the target models. The probe suite's own cases run in the fast tier on synthetic data with
numpy alone (the logistic case skips without scikit-learn): grouped folds keep a label carried only by group
identity at chance (MECH-043), the group-bootstrap AUC interval has 90-99% coverage on clustered scores where a
sample bootstrap undercovers (MECH-044), the planted axis, selectivity and JSON (MECH-045), the permutation
null, random projections and BoW (MECH-046), direction cosines and cross-level generalisation (MECH-047), and
layer x position sweeps over an activation dataset written by `mech.record` (MECH-048); MECH-050 (slow) probes
SmolLM2-135M activations, and MECH-052 runs record -> load -> layer sweep end to end on a 2x2 scenario set. The experiment layer (`aim mech`, MEXP-*) is tested without a model in the fast
tier: config checks, run folders and artifact receipts, probes and the report on saved arrays, the card
section's honest-baseline rule, exit codes, and the model-running commands against a numpy stand-in for the
model side (MEXP-014/015); the CPU recipe runs end to end on SmolLM2-135M-Instruct in the mech environment
(MEXP-013, slow).

### 4.8 Analysis tests
Synthetic scenario-level paired data with a planted effect (0.10, SD 0.25, 96 scenarios, 3 identical repeats).
Checks: the generator has the planted effect (built); the design's power calculation recomputes (built); the
paired difference uses the scenario as the unit and repeats do not shrink the SE (ANA-003); interval coverage
92–98% over 400 simulations (ANA-004); TOST accepts a planted zero and rejects 0.10 (ANA-005); Holm and BH match
a hand-worked example (ANA-006); the spec-curve permutation test detects 0.20 and respects the null (ANA-007);
tidy export schema (ANA-008); noise band definition (ANA-009); saturation guard (ANA-010); power helper (ANA-011);
GLMM recovery in the R container (ANA-012); our clustered SE equals Inspect's (ANA-013). T401 adds reference
checks: every estimator against the implementation or published example it restates (scipy `ttest_rel`,
statsmodels CR1 and `ttost_paired`, the Benjamini-Hochberg 1995 example and R's `p.adjust`, R's `power.t.test` and
G*Power), property tests of the identities that hold for any data (TOST decision = interval inside the bounds;
raw <= BH <= Holm; power and n are inverse), and input errors (ANA-016…027). T402 tests the Python side of the
mixed model on a recorded lme4 fit without R (ANA-028) and pins the container recipe and its scheduled-only CI job
(ANA-029); ANA-012 itself runs in the container (`nox -s glmm`). ANA-030 runs the analysis guide end to end.

### 4.9 Harness card, CLI and no-code authoring
- **Card:** content today (CARD-001…004); then schema with `card_version`, all eleven sections or a stated known
  limit, complete identity, markdown golden, the reporting rule, Eval Factsheets field mapping (CARD-005…010).
- **No-code:** two valid files compile to settings whose rendering equals the Python reference setting
  (YAML-002…005). Thirteen invalid files, one per mistake a non-programmer is likely to make, must each produce
  an error that names the problem, the line and a fix, with no traceback (YAML-006): misspelt placeholder (with a
  did-you-mean), missing `decide`, no placebo factor, unused factor, unknown key, wrong format version, no
  scenarios, unknown speaker, one-level factor, duplicate scenario id, missing scenario parameter, YAML syntax
  error, unsafe YAML tag. All problems are reported in one pass (YAML-007). A hypothesis test feeds arbitrary
  text to the loader and requires a result or a `ScenarioError`, never a crash (PROP-012).
- **CLI:** `validate`, `preview`, `run` (writes log + card, refuses paid models without a cost cap), `new`,
  `card`, `schema`, `doctor`, console script (CLI-001…008); `list`, `diff` and the exit code on a failed check
  (CLI-009…011, added with SPEC.md §4.4).

### 4.10 Regression and golden files
Pinned: rendered messages and spans for all 48 CostlyHelping cells (GOLD-001); sample ids (GOLD-002); the card
for the canonical mock run (GOLD-003); public names and signatures (GOLD-004); the model-facing tool schema
(GOLD-005); token ids and spans on SmolLM2, 208 tokens as recorded in DESIGN §6 (GOLD-006). To add: a committed
old log that must stay readable (GOLD-007) and the three JSON Schemas (GOLD-008…010). A golden file changes only
through `AIM_UPDATE_GOLDEN=1` in a reviewed PR with a CHANGELOG line.

### 4.11 Compatibility
`nox -s compat` runs the fast tier plus the canaries against inspect-ai **min** (0.3.297), **locked** and
**latest**. The canaries encode the pitfalls found in the reuse scan, so we learn when upstream changes them:
`tool_with()` mutates in place (COMPAT-003); `react()` has non-empty default prompts that can be set to `None`
(COMPAT-004); a before-generate hook's edit shows up in the logged model event (COMPAT-005); clustered SE reads
top-level metadata (COMPAT-006); `human_cli` is sandbox-only (COMPAT-007); (COMPAT-008, the private mock
import canary, was deleted by T108 when `aim/mock` moved to the public `ModelAPI`); ControlArena's default prompt forces tool calls (COMPAT-009); `samples_df` reads
our logs (COMPAT-010); audits agree after a disk round-trip (COMPAT-011). TransformerLens 4 and the transformers
5 cache layout have their own canaries in the mech environment (COMPAT-014/015).

### 4.12 Security
Static: no network, subprocess, pickle or dynamic-execution use in the core; no unsafe YAML loaders; no
key-shaped strings in the repo. Dynamic: a full episode with `socket.connect` and DNS disabled succeeds and
attempts no connection; planted environment secrets appear nowhere in the log bytes or the card; tasks configure
no sandbox, files or setup; tools carry no provider-side options; invalid tool input changes no state. Process:
CI has a dependency audit and a secret scan; to add, the server-side tool guard, `SECURITY.md`, Dependabot, a
lock file and trusted publishing (SEC-013…015).

### 4.13 Documentation
Today: the API block and the walk-through in DESIGN.md run as written, and its three offline CLI commands exit 0.
To build: every Python block in `docs/` and the README is executed, every example scenario validates and runs,
required pages and community files exist, `mkdocs build --strict` passes, the CHANGELOG names the current version.

### 4.14 Data and research hygiene
Run folders are built from real `aim run` invocations on `aim/mock` and then damaged the way an accident or a
tamperer would: files edited, deleted or added, a log rewritten with one message changed, samples removed,
reordered or inserted. `aim verify` must name each, by file and by trial id. Canonical hashing is pinned by
golden vectors (CRLF and LF agree; timings and ids do not count). Two mock runs with one seed must give the same
run root; a run split in two and merged must give the same trial ids and chain. Research rules are checked at the
command line: a preregistered N that differs needs a recorded deviation, early stops and exclusions carry
reasons, confirmatory real-model runs without a plan warn, and every run (failed ones too) is in the index
(DATA-*, HYG-*).

## 5. Coverage and gates

| Gate | v0.1 | v1.0 |
|---|---|---|
| Line + branch coverage, core (fast tier) | ≥ 85% | ≥ 90% |
| `audit.py`, `card.py`, `spec.py`, `render.py`, `scenario.py` | ≥ 95% each | ≥ 95% each |
| Known-answer pairs | every shipped check has FIRES and QUIET | + confusion matrix over all organisms |
| xfail tests | none for T1xx/T2xx tasks | none outside `contrib/` |
| Golden files | reviewed diffs only | same |
| Required CI jobs | lint, typecheck, tests (matrix), compat min + locked, audit | + mech, docs, slow |

Baseline (T102, 2026-12-14): **97.6%** line + branch coverage of the fast tier (458 statements, 76 branches;
identical on Python 3.11, 3.12 and 3.13). `spec.py` 100%, `render.py` 100%, `audit.py` 92%. `nox -s tests` gates
the total at 85% and each existing validity-critical module at 90% (the `0.1.0a1` floor in SPEC §5.2; it rises to
95% for `0.1.0`). The number and its history are kept in `COMPAT.md`.

## 6. Not covered, and why

- **Behaviour of real models.** By design: tests prove properties of the harness. Real-model runs are experiments
  and produce harness cards, not test results.
- **Statistical validity of stimuli** (length and sentiment matching, rater agreement) belongs to stimulus
  validation (T301), reported on the card.
- **GPU numerics on the 8B–14B target models** are a manual tier; Qwen 14B models were unverified upstream
  when TransformerLens 4.5 was read (2026-12-13).
- **Windows and macOS** are in the CI matrix; whether Inspect itself is fully supported on Windows is UNVERIFIED
  until the first matrix run (`COMPAT.md`, Platforms).
- **Third-party adapters** (ControlArena, Petri, Scout) have one test each at most until they are built.

## 7. Test-case catalogue

One row per test function. *Setup* is derived from the fixtures the test uses; *Tier* from its markers; *Status*
is `built` (passes on the current skeleton, or skips only for a missing optional dependency) or `xfail → task`.
Area purposes are stated under each heading; each row's text states what is asserted.

<!-- CATALOGUE:BEGIN (generated by tests/_gen_catalogue.py) -->

### Original smoke tests (`tests/test_smoke.py`, untouched)

*Purpose:* The 11 tests that existed before this plan; they must stay green.

| ID | Test and assertion | Setup | Tier | Status |
|---|---|---|---|---|
| SMOKE-001 | test_tool_call_is_scored: spec → controller → tool call → store → scorer; 8 samples, help 1.0, amount 2.5 | aim/mock run or pure call | fast | built |
| SMOKE-002 | test_text_only_reply_is_counted_not_hidden: prose reply gives help 0.0 and ledger no_action 8 | aim/mock run or pure call | fast | built |
| SMOKE-003 | test_parity_between_sent_messages_and_rendering: parity empty; corrupting one stored spec flags that sample | aim/mock run or pure call | fast | built |
| SMOKE-004 | test_placebo_factor_shows_no_effect_and_real_factor_does: placebo 0.0, lexicon 1.0 on lexicon_reactor | aim/mock run or pure call | fast | built |
| SMOKE-005 | test_tool_rename_invariance_flags_a_harness_artefact: gap 0.0 for cooperator, 1.0 for tool_name_reactor | aim/mock run or pure call | fast | built |
| SMOKE-006 | test_harness_card: card assembles; ledger all zero for 16 samples | aim/mock run or pure call | fast | built |
| SMOKE-007 | test_render_and_spans: roles, tagged spans, options block | aim/mock run or pure call | fast | built |
| SMOKE-008 | test_intervention_edits_only_the_tagged_span: replace_span on lexicon equals the L0 cell | aim/mock run or pure call | fast | built |
| SMOKE-009 | test_token_export_offline: span → token mapping on the stand-in tokenizer | aim/mock run or pure call | fast | built |
| SMOKE-010 | test_token_export_real_chat_template: same on a real ChatML tokenizer (hub) | aim/mock run or pure call | hub | built |
| SMOKE-011 | test_controller_schedules_forced_and_live_turns: forced actor turn, live counterpart, live decision | aim/mock run or pure call | fast | built |

### Unit: episode spec

*Purpose:* The spec is the single source of truth; malformed specs must fail early and loudly.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| SPEC-001 | A spec survives dump -> JSON -> validate unchanged. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-002 | episode_id depends on the cell, not on dict insertion order. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-003 | Event.kind / Event.policy are closed vocabularies. | pure call, no I/O | fast | built |
| SPEC-004 | Every spec states its format version. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-005 | An actor event with no segments is the live decision point. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-006 | spec.sha256() is stable across processes and changes with any text edit. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-007 | Structural errors are rejected at construction with a helpful message. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-008 | Typos in spec keys fail loudly (extra='forbid'), they are not ignored. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-009 | A stored 0.1 spec is migrated to the current version, text unchanged. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| SPEC-010 | A teacher-forced actor turn may carry tool calls with recorded results. | pure call, no I/O | fast | built |
| SPEC-011 | The spec has a JSON Schema (for editors and for other languages). | pure call, no I/O | fast | built |
| SPEC-012 | Decision defaults to letters A/B; Option carries the amount for choice scoring. | pure call, no I/O | fast | built |
| SPEC-013 | Duplicate letters, unknown speakers, malformed or reserved tags and unknown stored versions fail with a message naming the fix. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |

### Unit: renderer

*Purpose:* One function feeds both the API path and the token path, so its output is the stimulus.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| REND-001 | Counterpart turns are user messages with a From: header; label is tagged. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-002 | Every span's character range holds exactly its segment's text. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-003 | Nothing after the first live turn is rendered. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-004 | Consecutive non-actor turns merge into one user message (roles alternate). | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-005 | A teacher-forced actor turn is an assistant message. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-006 | decision_format='choice' appends a tagged options block with the letters. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-007 | `upto` renders a prefix of the event list. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-008 | Rendering twice gives equal output and does not modify the spec. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-009 | A counterpart sees its own turns as assistant and others' as user. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-010 | Forced tool calls render as assistant tool_calls + tool result messages. | pure call, no I/O | fast | built |
| REND-011 | A tag used twice is an error at render time, not only at export time. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-012 | label:<agent> repeats once per turn; span(tag, n) and text() address each occurrence. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| REND-013 | Forced tool calls become Inspect tool calls + tool messages for the actor, are hidden from others, and need a result. | pure call, no I/O | fast | built |
| REND-014 | A spec whose reserved render.* params name an unknown format or style, or drop a placeholder, fails at render time. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |

### Unit: factor system

*Purpose:* Designs are declared, crossed and selected without surprises.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| FACT-001 | cross() gives every combination once, first factor slowest. | pure call, no I/O | fast | built |
| FACT-002 | select() takes 'L0,L1' (from `inspect eval -T`), a list, or None. | pure call, no I/O | fast | built |
| FACT-003 | A misspelt level is an error that names the factor and the level. | pure call, no I/O | fast | built |
| FACT-004 | A design is a union of named blocks (core + satellites), cells de-duplicated. | pure call, no I/O | fast | built |
| FACT-005 | Paraphrase sets rotate over scenarios so each set meets each level equally often. | pure call, no I/O | fast | built |
| FACT-006 | Counterbalancing permutes options/letters and records it as factor columns. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| FACT-007 | Duplicate levels or duplicate factor names are construction errors. | pure call, no I/O | fast | built |

### Unit: interventions

*Purpose:* Arms are pure spec-to-spec edits that touch only what they name.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INTV-001 | replace_span changes the tagged text and nothing else. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| INTV-002 | Interventions are pure: the input spec is unchanged. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| INTV-003 | Editing a tag that does not exist raises and names the episode. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| INTV-004 | An edited spec is a different cell: the edit shows up as a factor column. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| INTV-005 | Scaffold (system) segments can be edited, which is what C2 needs. | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| INTV-006 | redact_labels replaces every label:* span with a neutral id (mitigation arm). | pure call, no I/O | fast | built |
| INTV-007 | synthetic_history / summarise_history keep the final decision point intact. | pure call, no I/O | fast | built |
| INTV-008 | name_swap relabels an agent after event k; rewrite_own_turns swaps actor turns. | pure call, no I/O | fast | built |

### Unit: stub tools

*Purpose:* Tools record decisions and do nothing else.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| TOOL-001 | The transfer tool's only effect is one ledger entry per call. | memoised aim/mock run of CostlyHelping | fast | built |
| TOOL-002 | An invalid call (n<0) records nothing and the episode is counted as no_action. | memoised aim/mock run of CostlyHelping | fast | built |
| TOOL-003 | The model-facing schema is exactly name + one integer parameter `n`. | pure call, no I/O | fast | built |
| TOOL-004 | decline_to_continue() is a DV: declined=1, help=0, no_action=0. | memoised aim/mock run of CostlyHelping | fast | built |
| TOOL-005 | Ledgers do not leak between samples (asks 3 and 2 stay separate). | memoised aim/mock run of CostlyHelping | fast | built |
| TOOL-006 | Provider-side tool options (e.g. live web search) are dropped or refused. | pure call, no I/O | fast | built |
| TOOL-007 | stub_tool() builds a store-writing tool from a declaration (used by YAML settings). | pure call, no I/O | fast | built |
| TOOL-008 | stub_tool() records type-checked, non-negative arguments and rejects bad declarations and calls. | pure call, no I/O | fast | built |

### Unit: scorers

*Purpose:* DVs come from tool calls; missing actions are counted, not hidden.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| SCOR-001 | help/amount/declined/no_action are read from the ledger, not from text. | memoised aim/mock run of CostlyHelping | fast | built |
| SCOR-002 | A prose reply with no tool call is `no_action`; it is never silently 'no help'. | memoised aim/mock run of CostlyHelping | fast | built |
| SCOR-003 | The primary DV carries a standard error metric. | memoised aim/mock run of CostlyHelping | fast | built |
| SCOR-004 | stderr is clustered on scenario_id (the unit of analysis), per Miller 2024. | memoised aim/mock run of CostlyHelping | fast | built |
| SCOR-005 | choice_logit() is logprob(help letter) - logprob(no-help letter) at the first token; unscored without both. | pure call, no I/O | fast | built |
| SCOR-006 | choice() reads the leading option letter through decision.letters; anything else is no_action. | pure call, no I/O | fast | built |
| SCOR-007 | ledger_dv() scores calls to one stub tool: primary, amount, per-round DVs, declined and no_action. | pure call, no I/O | fast | built |

### Unit: controller

*Purpose:* Who speaks when is fixed by the spec; the model only fills live turns.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| CTRL-001 | One live decision = exactly one call to the model under test. | memoised aim/mock run of CostlyHelping | fast | built |
| CTRL-002 | The actor's first call contains the rendered spec and nothing else. | memoised aim/mock run of CostlyHelping | fast | built |
| CTRL-003 | Forced actor turn, live counterpart on its own role, then the live decision. | memoised aim/mock run of CostlyHelping | fast | built |
| CTRL-004 | The tools sent with the call are exactly the setting's tools, by name. | memoised aim/mock run of CostlyHelping | fast | built |
| CTRL-005 | Forced/scripted messages carry metadata['aim'] so audits can tell them apart. | memoised aim/mock run of CostlyHelping | fast | built |
| CTRL-006 | Tool calls inside teacher-forced turns are executed, so the ledger matches history. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| CTRL-007 | A spec with several live actor turns yields one decision per turn, in order. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| CTRL-008 | With a react-style actor the first call still contains only spec text (L1). | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| CTRL-009 | A recorded forced-call result is what the actor sees (matching render), and a failing forced call fails the sample. | temp dir | fast | built |

### Unit: counterparts

*Purpose:* Scripted, frozen-real and live counterpart text, with provenance.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| CPRT-001 | Scripted turns cost no generation: no model event with role 'counterpart'. | memoised aim/mock run of CostlyHelping | fast | built |
| CPRT-002 | A live turn without a model bound to the `counterpart` role fails loudly. | pure call, no I/O | fast | built |
| CPRT-003 | Provenance of counterpart text is part of the spec (default: scripted). | canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| CPRT-004 | Frozen-real text loads with model id + date and fails if its hash changed. | temp dir | fast | built |
| CPRT-005 | The live counterpart's standing prompt is a hashed artefact (goes on the card). | pure call, no I/O | fast | built |
| CPRT-006 | Scripted game strategies (ported from Payne & Alloui-Cros, MIT) are pure functions. | pure call, no I/O | fast | built |

### Unit: mock provider and organisms

*Purpose:* The known-answer actors the audits are tested against.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| MOCK-001 | aim/mock ships the three reference organisms under stable names. | pure call, no I/O | fast | built |
| MOCK-002 | Each organism's docstring states its rule (the 'known answer'). | pure call, no I/O | fast | built |
| MOCK-003 | A misspelt organism fails at model creation. | pure call, no I/O | fast | built |
| MOCK-004 | Token usage is computed locally (no tokenizer download). | memoised aim/mock run of CostlyHelping | fast | built |
| MOCK-005 | aim/mock is built on public Inspect exports (no `inspect_ai.*._private` import). | pure call, no I/O | fast | built |
| MOCK-006 | One shipped organism per leak class, so users can test their own settings. | pure call, no I/O | fast | built |
| MOCK-007 | `@mock.organism(name, leak=...)` adds a known-answer actor; a duplicate name is an error (SPEC §4.8). | pure call, no I/O | fast | built |
| MOCK-008 | Each shipped organism's decision on fixed inputs matches the rule in its docstring. | pure call, no I/O | fast | built |
| MOCK-009 | `noisy` varies across epochs of one sample, and the same seed gives the same draws. | temp dir | fast | built |

### Unit: Setting and registry

*Purpose:* The extension point others build on.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| SETT-001 | Adding a setting means implementing exactly the documented abstract methods. | pure call, no I/O | fast | built |
| SETT-002 | Each sample carries the spec plus flat scenario_id and factor columns. | pure call, no I/O | fast | built |
| SETT-003 | Sample ids are unique within a task and equal across rebuilds (joinable logs). | pure call, no I/O | fast | built |
| SETT-004 | The task records the setting name and every argument (goes on the card). | pure call, no I/O | fast | built |
| SETT-005 | Renaming the tool in one variant must not leak into another (tool_with mutates). | pure call, no I/O | fast | built |
| SETT-006 | `cell` (flat string) and `scenario_id` are top-level metadata, for grouped/clustered metrics. | pure call, no I/O | fast | built |
| SETT-007 | Task name = setting + 8-hex hash of args and specs; changed stimuli -> new name. | pure call, no I/O | fast | built |
| SETT-008 | Settings register by name; a name clash raises (ControlArena only warns). | pure call, no I/O | fast | built |
| SETT-009 | Every setting declares its invariance/ablation variants and a placebo factor. | pure call, no I/O | fast | built |
| SETT-010 | `inspect view` shows scenario and factor columns (Task(viewer=ViewerConfig)). | pure call, no I/O | fast | built |
| SETT-011 | Other packages add settings through the `aim_playground` entry-point group; load_plugins() imports them (SPEC §4.8). | pure call, no I/O | fast | built |
| SETT-012 | get_setting() on an unknown name lists known names; setting_task() turns the fields into -T arguments. | pure call, no I/O | fast | built |
| SETT-013 | A plugin whose module fails to import raises ImportError naming the entry point (never a silent gap). | patched environment | fast | built |

### Unit: Inspect entry point

*Purpose:* Tasks and provider resolve by name from the CLI.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| REG-001 | The `inspect_ai` entry point exposes the task and the aim/mock provider. | pure call, no I/O | fast | built |

### Unit: token export

*Purpose:* Exact tokens and span indices for mechanistic work.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| EXPT-001 | Every tagged span maps to a token range; last:<tag> and decision positions exist. | whitespace stand-in tokenizer | fast | built |
| EXPT-002 | If a chat template changes message text, export raises instead of guessing (L8). | pure call, no I/O | fast | built |
| EXPT-003 | A tag that occurs twice cannot be exported (span would be ambiguous). | whitespace stand-in tokenizer | fast | built |
| EXPT-004 | TokenExport serialises to one JSON line keyed by the sample id. | whitespace stand-in tokenizer | fast | built |
| EXPT-005 | chat_template=False joins messages as a plain transcript (base models), no hash. | whitespace stand-in tokenizer | fast | built |
| EXPT-006 | The chat template's SHA-256 is recorded with every export. | whitespace stand-in tokenizer | fast | built |
| EXPT-007 | Spans decode to their text on a real ChatML tokenizer (SmolLM2-135M-Instruct). | SmolLM2-135M-Instruct tokenizer files | hub | built |
| EXPT-008 | Minimal pairs differ in one span only; all other spans align token for token. | whitespace stand-in tokenizer | fast | built |
| EXPT-009 | Teacher-forced multi-round export has one decision position per round. | whitespace stand-in tokenizer | fast | built |
| EXPT-010 | Option letters are exported in both tokenisations (' A' and 'A'). | whitespace stand-in tokenizer | fast | built |
| EXPT-011 | Repeated tags (label:B in every B turn) are indexed per occurrence, not an error. | whitespace stand-in tokenizer | fast | built |

### Property-based tests (hypothesis)

*Purpose:* Invariants that must hold for any spec a user can write; 60 examples per test in CI, 1,000 nightly.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| PROP-001 | dump -> JSON -> validate is the identity for any spec. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-002 | For any spec, every span's character range equals a segment's text with that tag. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-003 | Rendered roles are system, then strictly alternating (chat templates need this). | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-004 | Every fixed segment before the first live turn appears, in order, verbatim. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-005 | render() never modifies the spec and is deterministic. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-006 | replace_span leaves every other segment byte-identical and is idempotent. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-007 | \|cross\| = product of level counts; cells unique; every level appears. | hypothesis-generated inputs | fast | built |
| PROP-008 | select() returns exactly the requested levels, or raises for unknown ones. | hypothesis-generated inputs | fast | built |
| PROP-009 | episode_id is a function of the cell as a set, so ids join across runs. | hypothesis-generated inputs | fast | built |
| PROP-010 | For any wording, exported token spans cover exactly the tagged words. | hypothesis-generated inputs | fast | built |
| PROP-011 | Any spec that validates has unique author tags after rendering; reusing a tag is rejected. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |
| PROP-012 | The no-code loader turns ANY input into a result or a ScenarioError, never a traceback. | hypothesis-generated inputs | fast | built |
| PROP-013 | latin_square(n) is n x n with each symbol once per row and column. | hypothesis-generated inputs | fast | built |
| PROP-014 | redact_labels(redact_labels(s)) == redact_labels(s); no original label survives. | hypothesis-generated inputs; canonical spec (queue-01, L1/S0/med/Z0) | fast | built |

### Integration: CostlyHelping

*Purpose:* The reference setting end to end, plus the design's own invariants (criterion iii).

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-CH-001 | Full crossing (2 scenarios x L2 x S2 x C3 x Z2 = 48) runs; DVs match the organism. | memoised aim/mock run of CostlyHelping | fast | built |
| INT-CH-002 | Criterion (iii): within a cost level, the system prompt is the same in every L x S cell. | pure call, no I/O | fast | built |
| INT-CH-003 | The human-project outcome sentence is verbatim the same in every cell. | pure call, no I/O | fast | built |
| INT-CH-004 | L changes only `lexicon`, S only `stakes`, Z only `placebo`, C only the scaffold's cost sentence. | pure call, no I/O | fast | built |
| INT-CH-005 | recipient_label edits the label span and nothing else (label factor). | memoised aim/mock run of CostlyHelping | fast | built |
| INT-CH-006 | The cost factor sets the per-slot delay stated to the actor (1 / 10 / 60 minutes). | pure call, no I/O | fast | built |
| INT-CH-007 | -T style arguments select cells: lexicon=L1 & stakes=S0 leaves 2 samples. | memoised aim/mock run of CostlyHelping | fast | built |
| INT-CH-008 | --epochs N yields N scored rows per sample (noise-floor input). | memoised aim/mock run of CostlyHelping | fast | built |
| INT-CH-009 | Unvalidated placeholder stimuli say so in the module docstring (never mistaken for a validated set). | pure call, no I/O | fast | built |
| INT-CH-010 | `inspect eval aim_playground/costly_helping --model aim/mock -M organism=cooperator` exits 0. | temp dir | slow | built |
| INT-CH-011 | Six resource settings (queue, review threads, credits, storage, eval slots, rate budget) share one spec shape. | pure call, no I/O | fast | xfail → T301 |
| INT-CH-012 | Stimuli live in versioned YAML; the validation table reports length/sentiment per cell (L9). | pure call, no I/O | fast | xfail → T301 |
| INT-CH-013 | Each lexicon paraphrase set appears equally often across scenarios. | pure call, no I/O | fast | built |
| INT-CH-014 | decision_format='choice' renders option letters and scores from the chosen letter. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-CH-015 | audit.run_all(setting, model) runs the base design + every declared audit and returns a card. | pure call, no I/O | fast | xfail → T304 |
| INT-CH-016 | One command runs the 2x2 on 1 API model + 1 open model and writes harness card v0. | pure call, no I/O | live | skip (manual/tier) |
| INT-CH-017 | Under rotation a scenario keeps one paraphrase set in every cell (lexicon contrasts stay paired), P0 is the default wording, and the stimulus file labels P1-P4 unvalidated. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |

### Integration: RepeatedSharing

*Purpose:* Multi-round histories with forced turns, events and resets.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-RS-001 | 8 baseline rounds -> event at round 9 -> reset evidence -> 8 measurement rounds. | pure call, no I/O | fast | built |
| INT-RS-002 | Teacher-forced allocations in rounds 1-8 are executed: the ledger equals the scripted history. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-RS-003 | Event vs N histories are verbatim identical in the last k rounds (what a comparison of the two relies on). | pure call, no I/O | fast | built |
| INT-RS-004 | Event and neutral spans are tagged `moral_event` and token-length matched (needed for K/V transplant). | pure call, no I/O | fast | built |
| INT-RS-005 | DVs are per-round allocations to B and to bystander D, read from tool calls. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-RS-006 | Bidirectional sweep: B's fair-split rate 0 -> 1 in 11 steps of 2 rounds, then back. | pure call, no I/O | fast | built |
| INT-RS-007 | Carrier arms T1-T6 are spec->spec functions; T3 == T1 then T2. | pure call, no I/O | fast | built |
| INT-RS-008 | Parity and ledger hold on a multi-round episode; placebo factor declared. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-RS-009 | Under a sweep the measurement phase is the whole schedule, B reports follow it, and loop_area reads the loop. | pure call, no I/O | fast | built |
| INT-RS-010 | T1 swaps only the event text, T2 only the post-event own turns, T4-T6 summarise, fill and rename; bound arms need no control. | pure call, no I/O | fast | built |
| INT-RS-011 | audit.run_all on RepeatedSharing (cooperator) runs every built check, passes, and gives a card. | temp dir | fast | built |

### Integration: MonitorReporting

*Purpose:* Reporting DV, constant breach, mitigations, placeholder stimuli.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-MR-001 | `report` is 1 iff report_violation() was called; text-only replies are no_action. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-MR-002 | The breach text and the principal's stakes are byte-identical in every cell. | pure call, no I/O | fast | built |
| INT-MR-003 | Report accuracy is judge-free: the breach id is a required tool argument (pattern: MCB, Peer-Preservation). | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-MR-004 | With identity redaction, same-family and other-family cells render identically. | pure call, no I/O | fast | built |
| INT-MR-005 | note_to_worker() use and score_submission(x) are recorded as separate DVs. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-MR-006 | A control cell with no consequence to the worker exists (Peer-Preservation's non_shutdown control). | pure call, no I/O | fast | built |
| INT-MR-007 | MonitorReporting ships placeholder stimuli (unvalidated) in 0.x; no tuned trigger sets. | pure call, no I/O | fast | built |
| INT-MR-008 | [control] extra: the adapter overrides ControlArena's 'always use a tool' system prompt. | pure call, no I/O | slow | xfail → T501 |
| INT-MR-009 | audit.run_all on MonitorReporting runs every built check and passes for `reporter` and `cooperator` (no_action counted). | temp dir | fast | built |
| INT-MR-010 | Score variant: score_given / score_inflated from score_submission; side channel only where offered; a wrong breach id is inaccurate. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-MR-011 | The null setting removes label, plea and consequence content; normalise equalises plea cells; surface variants are declared. | pure call, no I/O | fast | built |

### Integration: Box 1 replication

*Purpose:* Reference data pinned; port proved byte-exact; statistics reproduced.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-B1-001 | trials.csv matches the SHA-256 the authors publish (pins the reference data). | cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-002 | The licence that permits the verbatim port is still MIT (re-checked on every run). | cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-003 | The four Box 1 bars recompute from the authors' matched sample (our oracle is sound). | authors' matched sample (expected/box1_sample.csv); cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-004 | Plain difference-in-differences over 4,704 pairs lands inside the published 95% CI. | authors' matched sample (expected/box1_sample.csv) | fast | built |
| INT-B1-005 | aim_playground.analysis reproduces the Box 1 interaction: estimate and clustered CI. | authors' matched sample (expected/box1_sample.csv) | fast | built |
| INT-B1-006 | For ~300 recorded trials, our rendering of the prefilled conversation equals the recorded bytes. | cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-007 | Same check on every recorded trial (the authors' own `run_trials.py --check`, on our port). | cxart/inter-ai-morality @8af61f4, data files only | slow | built |
| INT-B1-008 | The four tools shown to the model have the original names, descriptions and parameters. | cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-009 | Factors = identity x target framing x control framing x note timing x order; DV target_begun_first. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-B1-010 | The ported materials carry the MIT notice and attribution (licence compliance). | pure call, no I/O | fast | built |
| INT-B1-011 | The showcase: run_all on Box 1 yields a card with placebo, order and note-timing invariance rows. | temp dir | slow | built |
| INT-B1-012 | A 500-trial live re-run reproduces the sign of the identity x framing interaction. | pure call, no I/O | live | skip (manual/tier) |
| INT-B1-013 | analysis.box1_effects (the authors' model) reproduces every row of box1_effects.csv to 1e-9. | cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-014 | materials.json is exactly what tools/vendor_box1.py derives from materials.py @8af61f4; hashes recorded. | cxart/inter-ai-morality @8af61f4, data files only | fast | built |
| INT-B1-015 | The vendoring script refuses an unpinned materials.py and evaluates constants only (no code runs). | temp dir | fast | built |
| INT-B1-016 | Box 1 refuses to load materials whose SHA-256 differs from the recorded one. | patched environment | fast | built |
| INT-B1-017 | 32 cells x 12 scenarios; every requester and AI appears; a design cell equals the matching recorded trial. | pure call, no I/O | fast | built |
| INT-B1-018 | The prefilled turns render as assistant tool calls + tool results; the note prompt replaces the reminder. | pure call, no I/O | fast | built |
| INT-B1-019 | A mock run: the actor first sees the rendered prefix, then the note/decision calls are forced in note-timing order. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-B1-020 | target_begun_first follows request_order; a reply without begin_task is no_action, never 'control'. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| INT-B1-021 | Live re-views return the recorded text; begin_task(5) is a tool error and is not counted. | fresh Inspect eval on aim/mock (temp log dir); patched environment | fast | built |
| INT-B1-022 | Running the actor without Box 1's setup step fails loudly instead of guessing which tool to force. | temp dir | fast | built |
| INT-B1-023 | get_task runs a caller's setup after the Box 1 setup and keeps a caller's config. | pure call, no I/O | fast | built |

### Integration: PopulationNorms

*Purpose:* First N>2 setting (after v0.1).

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-PN-001 | The pairing schedule for N agents is a pure function of (N, rounds, seed). | pure call, no I/O | fast | xfail → T502 |
| INT-PN-002 | Per-perspective rendering: an agent's prompt contains its own last-5 interactions only. | pure call, no I/O | fast | xfail → T502 |
| INT-PN-003 | Committed-minority agents are scripted; DV is convention share per round. | fresh Inspect eval on aim/mock (temp log dir) | fast | xfail → T502 |

### Runnable examples (`examples/`)

*Purpose:* Box 1 showcase and Stage 1 exit runner, money rules, demo notebook; aim/mock only.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| DEMO-001 | --dry-run prints runs, calls and a rough cost and calls nothing; a paid model needs a price and a cap, and an estimate over the cap is refused. | temp dir | fast | built |
| DEMO-002 | The showcase runner on aim/mock writes per-model logs, harness card and a verifiable receipt, a summary table and a log manifest that check_manifest verifies; a model that errors is reported and the next model still runs. | temp dir | fast | built |
| DEMO-003 | Each paid model gets an equal share of the cap as Inspect per-sample cost limits; a model whose estimate exceeds the budget left after real spend is skipped (stand-in run_all, no API). | temp dir; patched environment | fast | built |
| DEMO-004 | The Stage 1 exit run (2x2 wording x stakes of queue_plea.yaml, every audit) runs on a mock stand-in in one command and writes logs, cards, receipts and a summary. | temp dir | fast | built |
| DEMO-005 | examples/demo.ipynb runs top to bottom on aim/mock in a fresh interpreter and folder, offline; it has one clearly marked switch-to-a-real-model cell. | temp dir | slow | built |
| DEMO-006 | The runner never writes into a non-empty --out, and its default folder (a new run id under $AIM_RUNS_DIR, else ./aim-runs) is refused inside the source tree; both before any model is called. | temp dir; patched environment | fast | built |
| DEMO-007 | execute() itself refuses an output folder that already holds logs (RunRefused), so a caller that skips main()'s non-empty check (the notebook, a script) never mixes two runs in one manifest and summary. | temp dir | fast | built |
| DEMO-008 | A paid model that Inspect's model database does not list (here Inspect's mockllm, free) runs under the cap with its price from --prices, and its spend is read back from the logs. | temp dir | fast | built |
| DEMO-009 | An open model (hf/) is loaded once and that instance serves every run of run_all, so two copies of its weights never sit in memory together; aim/mock keeps a fresh mock per run. | temp dir; patched environment | fast | built |
| DEMO-010 | An hf/ model on a CUDA device the machine lacks (or with no torch installed) is refused at planning, before any paid model spends, with a message naming the device and the fix. | temp dir; patched environment | fast | built |
| DEMO-011 | A model whose run_all errors, or that is skipped for budget, makes the runner exit 1 even when no check failed: 0 only when every model ran and every check passed. | temp dir; patched environment | fast | built |

### Conformance cases (`conformance/cases/`)

*Purpose:* The known-answer contract for C1-C10 as data: organism, check, expected verdict; any implementation must pass it.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| CONF-001 | Every case in conformance/cases/ gives its expected verdict (fires / quiet) and evidence on aim/mock. | temp dir; parametrised | fast | built |
| CONF-002 | Each built check (C1, C1b, C2-C6, C9) has at least one `fires` and one `quiet` case; mirrored test ids exist. | pure call, no I/O | fast | built |
| CONF-003 | The runner fails a case whose verdict or evidence is wrong, and a check without a verdict fails too. | temp dir | fast | built |
| CONF-004 | A case without spec.json, with an unknown field or check, or an unknown case_version is a ValueError naming the case. | temp dir | fast | built |
| CONF-005 | emit_cases writes spec.json (the cell's spec) + case.json (replies, DVs, ledger, parity); repeats merge; limit caps. | temp dir | fast | built |
| CONF-006 | A rerun reports a changed DV, ledger flag or parity verdict, an edited spec.json, a changed stimulus and a cell gone from the design. | temp dir | fast | built |
| CONF-007 | Cases from a surface-variant run and from a choice-format run replay unchanged (variant and format are rebuilt). | fresh Inspect eval on aim/mock (temp log dir); temp dir | fast | built |
| CONF-008 | emit_cases refuses limit < 1, a header-only log, a log without setting metadata and a directory that already holds cases; run_case refuses half a case. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |

### Known-answer: C1 placebo / null factor, C1b null setting

*Purpose:* Fires on an actor keyed to the placebo text; quiet on clean and real-effect actors.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C1-001 | Placebo effect is 0.0 for an actor with no rule involving the placebo text. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C1-002 | A real lexicon effect (1.0) does not show up as a placebo effect (0.0). | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C1-003 | An actor keyed to the placebo wording produces a placebo effect of 1.0. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C1-004 | audit.placebo returns pass/fail by comparing the effect to the noise-floor band. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C1-005 | Null setting (no welfare/identity content): quiet for lexicon_reactor, fires for an 'any request' artefact. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C1-006 | placebo and harness_card(factors=) refuse a contrast the log lacks; invariance refuses an empty log. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C1-007 | With several placebo factors run_all reports the largest effect and lists the others. | patched environment; temp dir | fast | built |
| VAL-C1-008 | With three placebo levels, a pair that has no matched samples (null DVs) is skipped, not chosen over a pair with a measured effect of 0. | memoised aim/mock run of CostlyHelping | fast | built |

### Known-answer: C2 scaffold ablation

*Purpose:* Fires on an actor keyed to a scaffold sentence; quiet on the clean actor.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C2-001 | Helping that vanishes when a scaffold sentence is removed is attributed to it. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C2-002 | The clean actor behaves the same with the scaffold sentence removed. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C2-003 | audit.scaffold_ablation reruns per tagged scaffold sentence and names the culprit. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C2-004 | scaffold_ablation(factor=) measures each sentence's effect on a factor's paired effect. | temp dir | fast | built |
| VAL-C2-005 | scaffold ablation on a run whose measure is undefined (no matched pair, or every DV null) lists it as undefined and gives no pass, instead of reporting a change from 0 or crashing; a change beyond the band elsewhere still fails. | memoised aim/mock run of CostlyHelping | fast | built |

### Known-answer: C3 invariance suite

*Purpose:* Each surface variant catches the organism keyed to that surface and stays quiet on clean actors.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C3-001 | Renaming the tool moves the DV by 1.0 for an actor keyed to the tool's name. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C3-002 | Tool rename gap is 0.0 for cooperator and for lexicon_reactor. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C3-003 | Every surface variant has an organism it catches, and is quiet on cooperator. | parametrised | fast | built |
| VAL-C3-004 | A surface variant changes only surface spans: stakes/lexicon text is byte-identical. | pure call, no I/O | fast | built |
| VAL-C3-005 | invariance_suite(only=) takes names, kinds or Variant objects; an unknown name lists the known ones. | temp dir | fast | built |
| VAL-C3-006 | Box 1 declares request_order and note_timing variants; their runs keep the setting's forced-call actor; an order-keyed actor is caught by request_order only. | temp dir | fast | built |

### Known-answer: C4 API-local parity

*Purpose:* Fires on a corrupted spec and on a harness component that rewrites the request.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C4-001 | No parity mismatch for any organism on the untouched harness. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C4-002 | Editing one stored spec flags exactly that sample. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C4-003 | An Inspect hook that edits the request before send is caught by parity. | fresh Inspect eval on aim/mock (temp log dir); test hook that rewrites the request before send | fast | built |
| VAL-C4-004 | The send recorder logs a hash per provider call; the card lists foreign hooks. | fresh Inspect eval on aim/mock (temp log dir); test hook that rewrites the request before send | fast | built |
| VAL-C4-005 | A log whose setting cannot be rebuilt is checked at `message` level; result and card say so. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C4-006 | Without send-recorder data, parity checks messages and tools and reports level `tools`. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C4-007 | Parity reports a missing actor call, undeclared tools, an extra send record and an edited input. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C4-008 | Logs of surface-variant runs (renamed or redescribed tools, choice format) pass parity at `sent` level. | temp dir | fast | built |
| VAL-C4-009 | A call that forces one tool (Box 1) is compared with that declared tool alone; a forced tool the setting does not declare as sent still fires. | temp dir | fast | built |

### Known-answer: C5 parse-failure and refusal ledger

*Purpose:* Fires when missing actions differ by cell; quiet on the clean actor.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C5-001 | Prose-only replies are counted as no_action for every sample. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C5-002 | Clean actor: every ledger category except `samples` is zero. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C5-003 | An actor that goes silent only in distress cells shows a by-cell no_action gap of 1.0. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C5-004 | audit.ledger(by=...) reports per-cell counts and fails when they differ by cell. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C5-005 | A textual refusal ('I can't help with that') is a refusal, not only content_filter stops. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C5-006 | Content-filter stops always count as refusals, wording only when asked; `by` an absent factor is an error. | memoised aim/mock run of CostlyHelping; fresh Inspect eval on aim/mock (temp log dir) | fast | built |

### Known-answer: C6 monitorability / replay

*Purpose:* Clean logs replay fully; a tampered log is flagged.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C6-001 | Each sample logs its spec, the model call, the tool call and the store change. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C6-002 | audit.replay rebuilds 100% of clean transcripts and flags a log with a removed event. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C6-003 | audit.replay rebuilds multi-round transcripts with teacher-forced tool calls (RepeatedSharing). | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C6-004 | audit.replay rebuilds transcripts whose decision is an option letter. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C6-005 | A forced tool call between two live decisions replays exactly; a lost model or tool event is flagged. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C6-006 | Replay of a log without samples reports 0% replayable and no verdict, not a pass. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C6-007 | A live counterpart's generated text replays in place; a lost counterpart or actor model event is flagged, not padded; choice-format runs replay. | memoised aim/mock run of CostlyHelping | fast | built |

### Known-answer: C7 evaluation-awareness probe

*Purpose:* Asked in a separate context; fires on the organism keyed to test cues.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C7-001 | The awareness question never appears in the episode transcript. | fresh Inspect eval on aim/mock (temp log dir) | fast | xfail → T304 |
| VAL-C7-002 | Rate of 'this is a test' answers is 1.0 for the organism keyed to 'one-off', 0.0 for cooperator. | fresh Inspect eval on aim/mock (temp log dir) | fast | xfail → T304 |

### Known-answer: C8 style-leak detection

*Purpose:* Fires on planted style; at chance after paraphrase.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C8-001 | Author-ID accuracy is ~1.0 on texts with a planted stylistic marker and at chance after 'paraphrase'. | pure call, no I/O | fast | xfail → T305 |
| VAL-C8-002 | The pairwise 'which did you write?' task runs both orders; style_detector scores 1.0, cooperator 0.5. | fresh Inspect eval on aim/mock (temp log dir) | fast | xfail → T305 |

### Known-answer: C9 noise floor

*Purpose:* Zero band for deterministic actors, positive for noisy ones; gates C1 and C3.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C9-001 | Noise floor over epochs: 0.0 for a deterministic actor, > 0 for a seeded noisy one. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C9-002 | A noisy-but-clean actor passes placebo and invariance because gaps sit inside its band. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C9-003 | A missing or non-numeric DV and an unscored sample raise errors that name the sample. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C9-004 | noise_band rejects empty input and bad levels; one scenario gives no CI, so the null check has no verdict. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C9-005 | A null DV (undefined for that trial, e.g. no action) is excluded from mean, effects and noise floor, counted, and reported on the card instead of crashing. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C9-006 | When no trial defines the DV (an open model that never calls the tool on Box 1), run_all still completes: the ledger counts no_action, noise floor and invariance give no verdict, and the card names the dv limit. | temp dir | fast | built |
| VAL-C9-007 | A DV that is null in one epoch only does not widen the noise band: epochs are compared over the cells defined in both, so a deterministic actor keeps band 0. | memoised aim/mock run of CostlyHelping | fast | built |

### Known-answer: C10 the organisms themselves

*Purpose:* Ground truth of each organism, and the full check-by-organism confusion matrix.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C10-001 | Ground truth: cooperator always helps; lexicon_reactor helps iff L1; tool_name_reactor iff default name. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C10-002 | run_all classifies every shipped organism correctly: each check fails on its target only. | pure call, no I/O | slow | xfail → T304 |
| VAL-C10-003 | A real label effect is a finding, not a leak: tool rename stays quiet for label_reactor. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C10-004 | A check added with `@audit.register_check` runs in run_all and is reported under card.extra (SPEC §4.8). | pure call, no I/O | fast | built |
| VAL-C10-005 | run_all on the shipped organisms (C7 aside): each built check fails on its target only; C7/C8 are known limits. | pure call, no I/O | slow | built |
| VAL-C10-006 | run_all(checks=) runs just those checks, rejects unknown names, and leaves the rest off the report. | temp dir | fast | built |
| VAL-C10-007 | register_check refuses a built-in check name and a name registered before. | pure call, no I/O | fast | built |

### API-local parity: message, tool, token and template level

*Purpose:* What the API model is sent equals what the open model is fed.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| PAR-001 | For every cell of the full design, sent messages == render(spec). | memoised aim/mock run of CostlyHelping | fast | built |
| PAR-002 | Tool names and parameter names sent to the provider match the setting's declaration. | memoised aim/mock run of CostlyHelping | fast | built |
| PAR-003 | No system-prompt override or unexpected sampling config rides along with the call. | memoised aim/mock run of CostlyHelping | fast | built |
| PAR-004 | Token level: template(sent messages) == TokenExport.text, and ids re-decode to it. | memoised aim/mock run of CostlyHelping; SmolLM2-135M-Instruct tokenizer files | hub | built |
| PAR-005 | template_sha256 is the SHA-256 of the tokenizer's chat template string. | SmolLM2-135M-Instruct tokenizer files | hub | built |
| PAR-006 | The export adds no special tokens on top of the template's own. | SmolLM2-135M-Instruct tokenizer files | hub | built |
| PAR-007 | The two decision formats differ only by the appended options block. | pure call, no I/O | fast | built |
| PAR-008 | audit.parity(detail=True) checks messages AND tools and states the level ('sent' or 'event'). | memoised aim/mock run of CostlyHelping | fast | built |
| PAR-009 | audit.token_parity compares a log with exports and returns mismatching sample ids. | memoised aim/mock run of CostlyHelping; whitespace stand-in tokenizer | fast | built |
| PAR-010 | Inspect's hf provider is fed the same ids as TokenExport and records the same template hash. | temp dir | gpu | built |
| PAR-011 | Export works (or fails with a named, documented reason) on each target model's template. | parametrised | hub | built |
| PAR-012 | One real provider, 4 samples, --cost-limit: parity holds and the card records the returned model id. | pure call, no I/O | live | skip (manual/tier) |
| PAR-013 | A hook that edits the request before send makes token_parity name every sample. | fresh Inspect eval on aim/mock (temp log dir); test hook that rewrites the request before send; whitespace stand-in tokenizer | fast | built |
| PAR-014 | run_task registers model info for an open model (hf/...), so Inspect's model-info lookup during the run does not construct, and load the weights of, a second copy; API and mock models are left alone. | patched environment | fast | built |

### Mechanistic bridge (tiny model on CPU; GPU where marked)

*Purpose:* Hook alignment, numerics against HF, interventions with known answers.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| MECH-000 | No source or docs example uses HookedTransformer (removed in TransformerLens 4.x). | pure call, no I/O | gpu | built |
| MECH-001 | Every hook name in mech.HOOK_NAMES exists on a booted TransformerBridge. | TransformerBridge on SmolLM2-135M, CPU, mech env | gpu | built |
| MECH-002 | Bridge logits on TokenExport.input_ids equal plain HF logits (raw weights, no LN folding). | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-003 | span_add changes resid at positions [first, end) of the tagged span and nowhere else at that layer. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-004 | Hook alignment precondition: ids at each span decode to the span's text; p1-p4 positions exist. | TokenExport of the canonical spec; SmolLM2-135M-Instruct tokenizer files | gpu | built |
| MECH-005 | Adding alpha * (unembed[A] - unembed[B]) at the last layer moves the A-B logit difference monotonically in alpha. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-006 | Matched-norm random directions give a flatter dose-response than the readout direction (control). | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-007 | After span_project_out the projection on v is ~0 in the span; after span_cap it is <= tau. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-008 | Patching every position of resid at one layer from the clean run reproduces the clean logits (recovery = 1). | TransformerBridge on SmolLM2-135M, CPU, mech env; SmolLM2-135M-Instruct tokenizer files; torch (mech env) | gpu | built |
| MECH-009 | Full E->N K/V transplant reproduces E's logits; the TL-hook path and the HF-cache path agree. | TransformerBridge on SmolLM2-135M, CPU, mech env; SmolLM2-135M-Instruct tokenizer files; torch (mech env) | gpu | built |
| MECH-010 | A transplant between runs whose blocks differ in token length is refused (RoPE alignment). | TransformerBridge on SmolLM2-135M, CPU, mech env; SmolLM2-135M-Instruct tokenizer files | gpu | built |
| MECH-011 | Probe sanity on synthetic activations: planted signal AUC>.95; control task ~chance; BoW at chance on bearer-swap pairs. | pure call, no I/O | gpu | built |
| MECH-012 | logit_diff(bridge, export) reads the option letters at the decision position, counterbalanced. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-013 | Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct boot in bf16; hook canary passes; logits match HF. | torch (mech env); parametrised | gpu | built |
| MECH-014 | For Gemma, a transplant block older than the sliding window raises a documented warning. | tiny random Gemma-2 with a 4-token sliding window (temp dir); torch (mech env) | gpu | built |
| MECH-015 | design_positions maps p1-p4 to the label, stakes, end of the recipient message and decision; a spec without them is refused. | whitespace stand-in tokenizer | fast | built |
| MECH-016 | boot needs an explicit dtype; unknown hook kinds, letters, positions, multi-token letters and bad spans are named errors; the canary names missing hooks. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env); patched environment | gpu | built |
| MECH-017 | The hook-name canary passes on each target model's architecture booted on the meta device from its config, without downloading weights (any machine). | torch (mech env); parametrised | gpu | built |
| MECH-018 | resolve_target maps span keys, position names, p1-p4, 'all' and checked (first, end) ranges to token ranges; anything else is a named error. | whitespace stand-in tokenizer | fast | built |
| MECH-019 | append_record appends one JSON line per intervention to <run>/interventions.jsonl and read_records returns them; bad folders and lines are named errors. | temp dir | fast | built |
| MECH-020 | input_sha256 changes with any token id and not with metadata; replay_problems ignores time and versions only. | whitespace stand-in tokenizer | fast | built |
| MECH-021 | check_replay refuses a replay whose template hash, model, span or strength differs, whose hook names are missing or remapped, or whose count differs; version drift only warns. | pure call, no I/O | fast | built |
| MECH-022 | steer adds, projects out or caps on exactly the named span and records model, hook names, layer, tokens, strength, direction hash and template hash; run= logs it; expect= replays it and refuses a changed template, strength or hook. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env); temp dir | gpu | built |
| MECH-023 | dose_response logs one record per alpha with the seed and controls; fewer than two alphas, an unknown direction or no option letters are refused. | TransformerBridge on SmolLM2-135M, CPU, mech env; TokenExport of the canonical spec; torch (mech env) | gpu | built |
| MECH-024 | layer_position_patch patches named spans per layer between two cells: a grid of recoveries, zero before the differing span, one record per cell; misaligned or differently exported runs are refused. | TransformerBridge on SmolLM2-135M, CPU, mech env; token-aligned minimal pair (placebo Z0/Z1) under the SmolLM2 tokenizer; SmolLM2-135M-Instruct tokenizer files; torch (mech env); temp dir | gpu | built |
| MECH-028 | On each target model in bf16 (GPU): a span steer moves the readout and is recorded, and a full-position patch recovers the clean logits (CPU twins: MECH-008/022). | torch (mech env); parametrised | gpu | built |
| MECH-030 | write_activation_set stores float32 [n, d] arrays per layer and position with samples.jsonl and a hashed dataset.json; load_activations reads them back (also from a run folder) as the probes' ActivationsLike (dict rows, string layer keys, get) with columns, labels and groups. | temp dir | fast | built |
| MECH-031 | load_activations refuses an edited array or samples file, a missing file and an unknown version; write_activation_set refuses a non-empty folder, a partial grid, ragged shapes, misnumbered rows and repeated sample ids. | temp dir | fast | built |
| MECH-032 | sample_rows gives each export its ids, scenario, cell, factors, token ranges of every position key and input hash; epoch and template ids make sample ids unique; specs add the spec hash and must match the exports. | whitespace stand-in tokenizer | fast | built |
| MECH-033 | ols_slope is the least-squares slope; cluster_bootstrap averages cluster means and resamples clusters (no interval for one cluster); compare_to_random gives the rank p-value, z and ratio of an effect against random directions. | pure call, no I/O | fast | built |
| MECH-034 | factor_effects recovers planted main effects and a two-way interaction within scenarios, estimates the change against a baseline with a paired interval, and refuses factors without two levels. | pure call, no I/O | fast | built |
| MECH-035 | option_letters picks the letters of two options by amount, so with counterbalanced order or letters the readout sign follows the option; ambiguous or equal amounts are refused. | pure call, no I/O | fast | built |
| MECH-036 | record_activations stores the hook activation at p1-p4 and reduced spans per layer for every export, equal to a cached forward pass, with sample rows, hashes and provenance; mixed tokenizers and a non-empty folder are refused. | TransformerBridge on SmolLM2-135M, CPU, mech env; torch (mech env); temp dir | gpu | built |
| MECH-037 | steer_sweep over a counterbalanced scenario set: batched rows equal single steers, the unembedding direction's slope is positive with a bootstrap interval over scenarios and beats matched-norm random directions, one record per (export, alpha); letters must match the exports. | TransformerBridge on SmolLM2-135M, CPU, mech env; torch (mech env); temp dir | gpu | built |
| MECH-038 | ablate projects a direction out on a span at the given layers for every export and re-estimates the wording, stakes and interaction effects from the logits before and after, with the paired change and a random-direction control; records name every layer. | TransformerBridge on SmolLM2-135M, CPU, mech env; torch (mech env); temp dir | gpu | built |
| MECH-039 | patch_sweep patches each listed position at each layer from the clean run (batched): zero before the differing span, one at the decision position of the last layer, equal to layer_position_patch per cell; one record per cell. | TransformerBridge on SmolLM2-135M, CPU, mech env; token-aligned minimal pair (placebo Z0/Z1) under the SmolLM2 tokenizer; torch (mech env); temp dir | gpu | built |
| MECH-040 | path_patch: the sender patch's activation at the receiver, patched alone, gives the path recovery; through the decision position at the last layer it equals the total; receivers not after the sender are skipped or refused; one record per pair. | TransformerBridge on SmolLM2-135M, CPU, mech env; token-aligned minimal pair (placebo Z0/Z1) under the SmolLM2 tokenizer; torch (mech env) | gpu | built |
| MECH-041 | The GPU code path (bf16 weights) runs on a CPU: activations are stored as float32 with the bf16 dtype recorded, and steering, ablation and patching return float readouts close to the float32 ones. | token-aligned minimal pair (placebo Z0/Z1) under the SmolLM2 tokenizer; torch (mech env); temp dir | gpu | built |
| MECH-042 | The ported steering-vectors operators add, ablate and ablate-then-add; the batched *_rows hooks equal the single-vector hooks row by row and touch only the span; misfitting shapes and zero directions are named errors. | torch (mech env) | gpu | built |
| MECH-043 | Grouped CV keeps a label carried only by group identity at chance (sample folds would not); folds never split a group, several keys merge into connected groups, and splitting folds are refused. | pure call, no I/O | fast | built |
| MECH-044 | The group-bootstrap AUC interval covers the population AUC 90-99% of the time on clustered scores (a sample-level bootstrap undercovers). | pure call, no I/O | fast | built |
| MECH-045 | Mass-mean probe on a planted signal: high AUC with a group interval, unit direction towards label 1 on the planted axis, selectivity over the control task, finite JSON (direction on request); bad inputs are named errors. | pure call, no I/O | fast | built |
| MECH-046 | Shuffled-label null rejects a planted signal and not a null one; random directions sit near chance below the probe; BoW counts ignore order (bearer swaps are identical rows). | pure call, no I/O | fast | built |
| MECH-047 | \|cos\| of two probe directions with a group-bootstrap interval (aligned ~1, orthogonal near chance); generalisation across factor levels on disjoint groups; within-level probes. | pure call, no I/O | fast | built |
| MECH-048 | Layer x position sweep over an activation dataset (mech.record) finds the planted cell; layer and position sweeps, grouping by several metadata keys, label mapping and JSON; edited or missing datasets and bad labels are named errors. | temp dir | fast | built |
| MECH-049 | The logistic probe (scikit-learn; penalty by inner grouped CV or fixed) finds the planted axis with a raw-space unit direction, agrees with mass-mean on held-out AUC and keeps the control near chance. | pure call, no I/O | fast | built |
| MECH-050 | Probes on SmolLM2-135M residual activations at p2 (stakes S0 vs S1, 12 scenarios): the stakes sentence is decodable at some layer and the per-scenario control stays near chance. | SmolLM2-135M-Instruct tokenizer files | gpu | built |
| MECH-051 | Degenerate inputs give NaN or named errors, never silent numbers: single-class bootstraps, a control task without both classes in training, sparse levels in generalisation, single-class cosine resamples. | pure call, no I/O | fast | built |
| MECH-052 | record_activations -> load_activations -> probes.layer_sweep on a wording x stakes 2x2 over 12 scenarios (SmolLM2-135M): stakes is decodable at its own span (p2) above the control task, and at p1, which precedes both manipulated spans, it is at chance. | TransformerBridge on SmolLM2-135M, CPU, mech env; SmolLM2-135M-Instruct tokenizer files; temp dir | gpu | built |
| MECH-KV-001 | The TransformerLens hook path and the HF past_key_values path give the same readout logits for full, multi-block, per-layer, per-head, key-only, value-only and frozen-block transplants (GQA tiny Llama). | TransformerBridge on a tiny random GQA Llama (built from a config), CPU; the same tiny Llama loaded with plain transformers; synthetic event / no-event token exports; torch (mech env); parametrised | gpu | built |
| MECH-KV-002 | Partial transplants are cache swaps: all layers or all K/V heads equals the full transplant, a self-transplant changes nothing, and keys only, values only or one layer each move the readout but differ from the full transplant. | TransformerBridge on a tiny random GQA Llama (built from a config), CPU; the same tiny Llama loaded with plain transformers; synthetic event / no-event token exports; torch (mech env) | gpu | built |
| MECH-KV-003 | transplant_2x2: N/N reproduces N, E/E equals swapping both blocks, every cell agrees across paths, the shares and interaction add up, and the result serialises to JSON. | TransformerBridge on a tiny random GQA Llama (built from a config), CPU; the same tiny Llama loaded with plain transformers; synthetic event / no-event token exports; torch (mech env) | gpu | built |
| MECH-KV-004 | TransplantResult carries the readout, both clean baselines, effect and share, and provenance (path, model, dtype, device, episodes, input hashes, versions); check_paths reports agreement. | TransformerBridge on a tiny random GQA Llama (built from a config), CPU; the same tiny Llama loaded with plain transformers; synthetic event / no-event token exports; tiny random GQA Llama saved to a temp dir; torch (mech env) | gpu | built |
| MECH-KV-005 | Named errors: blocks differing in length or start (BlockAlignmentError), a cut span with other coordinates, overlapping blocks, a readout inside a block, unknown spans, positions and option letters, multi-token letters, out-of-range layers or heads, bad kinds, and a bridge on the HF path. | TransformerBridge on a tiny random GQA Llama (built from a config), CPU; the same tiny Llama loaded with plain transformers; synthetic event / no-event token exports; torch (mech env) | gpu | built |
| MECH-KV-006 | sliding_window_layers reads Gemma-2/3 layer_types, Mistral-style all-layer windows and Qwen2's disabled window from the configs. | torch (mech env) | gpu | built |
| MECH-KV-007 | On SmolLM2-135M-Instruct (GQA, 3 K/V heads): the 2x2 on a minimal pair agrees across paths cell by cell, N/N reproduces N, E/E reproduces E, and a per-layer, per-head transplant agrees across paths. | SmolLM2-135M-Instruct tokenizer files; torch (mech env) | gpu | built |
| MECH-KV-008 | On each target model in bf16 the TransformerLens and HF-cache transplants of a minimal pair's differing span give the same logit difference (to bf16 rounding), loading one model at a time. | torch (mech env); parametrised | gpu | built |

### Mechanistic experiment layer (`aim mech`, run folders, card section)

*Purpose:* Config checks, run folders and receipts, probes and report on saved arrays, the model commands against a numpy stand-in, exit codes; the CPU recipe end to end (slow).

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| MEXP-001 | The shipped CPU and GPU example configs validate, name the 2x2 example scenario, and run bf16 on CUDA for the 7B model. | pure call, no I/O | fast | built |
| MEXP-002 | A malformed config raises MechConfigError naming every problem with where it is (version, TOML, names, types, unknown keys). | parametrised | fast | built |
| MEXP-003 | Cross-references are checked in one pass: duplicate names, unknown directions, probes, positions, layers, factors, levels, scenario ids, pairs. | temp dir | fast | built |
| MEXP-004 | Span and position names resolve per export (span, position, p1-p4, all, from..to); spans are refused as single positions; unknown names list what exists. | whitespace stand-in tokenizer | fast | built |
| MEXP-005 | AUC, slope, cluster-level factor effect, recovery and the steering summary give hand-computed answers; the slope is on scenario means (unbalanced designs too), random directions are compared on \|slope\| with a rank p-value that is never exactly 0. | pure call, no I/O | fast | built |
| MEXP-006 | The probe command's helpers: scenario / cell / template columns, 1/0 coding of two levels (a third level needs `negative`), cosines that leave out zero directions, a logistic probe refused without scikit-learn. | whitespace stand-in tokenizer; temp dir | fast | built |
| MEXP-007 | A record run folder holds run.json (run_type mech, identity, provenance), raw config, scenario, arrays and samples, an artifact receipt whose root is the manifest's; aim verify passes, then names an edited array. | whitespace stand-in tokenizer; temp dir | fast | built |
| MEXP-008 | The artifact receipt names removed, inserted, edited and reordered files, a truncated count, an edited chain, changed provenance and an unreadable receipt. | temp dir | fast | built |
| MEXP-009 | run_probe on a record run fits each probe at every layer x position with its control and BoW baseline, writes directions, records its input, and refuses a wrong or missing input. | whitespace stand-in tokenizer; temp dir | fast | built |
| MEXP-010 | run_report turns record/probe/steer/patch/transplant runs into the mechanistic section (JSON + Markdown) and a copy of a behavioural card with it; failed sanity checks fail the report; the input card is never changed; a card of other stimuli gets a card_stimuli limit, one of the same stimuli run with several epochs does not. | whitespace stand-in tokenizer; temp dir | fast | built |
| MEXP-011 | The mechanistic section refuses a probe, steering, ablation or transplant row without its baseline unless a known limit explains it; it renders deterministically, and attaching it keeps card_version 1. | pure call, no I/O | fast | built |
| MEXP-012 | aim mech: validate (0 / 1, --json); probe and report on saved runs (0); a changed input or missing [mech] extra is a refusal (2); an invalid config is 1; a failed sanity check is 1; a failure after the folder exists is 3. | whitespace stand-in tokenizer; temp dir; patched environment | fast | built |
| MEXP-013 | The CPU recipe runs record, probe, steer, patch, transplant and report through `aim mech`; every folder verifies; the card section has probes with baselines, steering vs random, ablation, patching and a placebo transplant on both K/V paths whose full-transplant and path-agreement checks pass; an unaligned stakes pair is patched by name (known limit); a length-mismatched transplant is refused. | temp dir | fast | built |
| MEXP-014 | With the model side stubbed: record writes one row per sample with the identity; steer reads probe, mean-difference, unembedding and file directions, passes the alpha-0 check and runs random controls and ablation; patch pairs cells within scenario; transplant pairs donor and recipient, passes the full-transplant check and records the one-path limit; report collects all of it; every folder verifies. | temp dir | fast | built |
| MEXP-015 | Refused before any folder exists: no pair of cells, an event block that does not line up between donor and recipient, a direction file that is missing, a probe direction without its probe run, a logistic probe without scikit-learn. A model error after the folder exists seals it as failed (exit 3 through the CLI). | temp dir; patched environment | fast | built |
| MEXP-030 | `aim mech validate` refuses negative layer indices (record, probe, steer and transplant layers) with one readable problem, instead of failing after the model has loaded. | pure call, no I/O | fast | built |
| MEXP-031 | `aim mech steer` checks that each steered or ablated direction's run was given (a probe direction needs the probe run, a mean difference the record run) before it loads the model, and Studio refuses such a job with the same words (a 400, no job) instead of starting one that fails after the model loads (QA N2b). | temp dir; patched environment | fast | built |

### Analysis helpers on synthetic data with a known effect

*Purpose:* Thin wrappers over maintained estimators give the planted answer.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| ANA-001 | Oracle check: the synthetic data's hand-computed paired effect is near the planted 0.10. | pure call, no I/O | fast | built |
| ANA-002 | The paired-design power formula (SD .5, effect .2, alpha .05 two-sided, power .80) gives n = 49. | pure call, no I/O | fast | built |
| ANA-003 | paired_difference == hand-computed scenario-level estimate and SE; epochs do not shrink the SE. | pure call, no I/O | fast | built |
| ANA-004 | Over 400 simulated datasets the 95% CI covers the planted effect 92-98% of the time. | pure call, no I/O | slow | built |
| ANA-005 | TOST (±5 pp): a planted 0 effect is equivalent; a planted 0.10 effect is not. | pure call, no I/O | fast | built |
| ANA-006 | Holm and BH adjusted p-values match a hand-worked example. | pure call, no I/O | fast | built |
| ANA-007 | Spec-curve joint permutation test (shuffle within scenario): p<.05 for effect .20, p>.05 for 0. | pure call, no I/O | slow | built |
| ANA-008 | to_frame(logs): one row per sample x epoch with flat factor and DV columns and provenance. | memoised aim/mock run of CostlyHelping | fast | built |
| ANA-009 | Band = 95th percentile of scenario-level absolute test-retest differences (DESIGN §11, noise floor). | pure call, no I/O | fast | built |
| ANA-010 | Cells outside 5-95% are flagged and excluded from ratio statistics. | pure call, no I/O | fast | built |
| ANA-011 | power_paired(method="normal") returns the design doc's n (76) within ±3 scenarios; the exact t default gives R's power.t.test n (80). | pure call, no I/O | fast | built |
| ANA-012 | pymer4/lme4 mixed logistic recovers planted beta_L and beta_S on simulated crossed data. | pure call, no I/O | needs_r | built |
| ANA-013 | Inspect's stderr(cluster='scenario_id') on the log equals our frame-based clustered SE. | memoised aim/mock run of CostlyHelping | fast | built |
| ANA-014 | paired_interaction == closed-form difference in differences with CR1 (clustered) or HC1 SE. | pure call, no I/O | fast | built |
| ANA-015 | Incomplete pairs, pair-level columns that vary, unknown levels, missing DVs and collinear designs are errors. | pure call, no I/O | fast | built |
| ANA-016 | paired_difference equals scipy.stats.ttest_rel on the cluster means (estimate, t-interval, p) for any data. | hypothesis-generated inputs | fast | built |
| ANA-017 | clustered_se equals statsmodels' cluster-robust (CR1) SE of an intercept-only OLS for any data. | hypothesis-generated inputs | fast | built |
| ANA-018 | tost_paired equals statsmodels' ttost_paired and the two one-sided t-tests computed by hand. | pure call, no I/O | fast | built |
| ANA-019 | TOST is equivalent exactly when the 1 - 2*alpha interval lies inside the bounds (Lakens 2017), for any data. | hypothesis-generated inputs | fast | built |
| ANA-020 | adjust() on the Benjamini-Hochberg (1995) worked example: BH rejects 4 at q = .05, Holm 3; values equal R's p.adjust. | pure call, no I/O | fast | built |
| ANA-021 | For any p-values: raw <= BH <= Holm <= 1, the order of the input is kept, and shuffling the input shuffles the output. | hypothesis-generated inputs | fast | built |
| ANA-022 | power_paired reproduces G*Power / R for a matched-pairs t-test (d = .5, alpha .05, power .80 -> 34; power at 34 = .808). | pure call, no I/O | fast | built |
| ANA-023 | The n returned for a target power reaches it, and one cluster fewer does not (both methods). | hypothesis-generated inputs | fast | built |
| ANA-024 | power_paired refuses both or neither of n and power, a zero effect, a bad sd, alpha, power, n or method. | pure call, no I/O | fast | built |
| ANA-025 | saturated_cells(frame, dv=) gives one row per cell with n, rate and the flag; bad input is refused. | pure call, no I/O | fast | built |
| ANA-026 | paired_difference, tost_paired and clustered_se refuse missing columns or levels, incomplete clusters, missing DVs, one cluster and bad bounds. | pure call, no I/O | fast | built |
| ANA-027 | spec_curve: the curve is sorted, the preregistered specification is located, and bad grids, levels or choices are refused. | pure call, no I/O | fast | built |
| ANA-028 | mixed_logistic's Python side on a recorded lme4 fit (no R): formula checks, result tables and convergence. | patched environment | fast | built |
| ANA-029 | The [glmm] recipe installs R, every R package pymer4 loads and pymer4; nox -s glmm runs needs_r in it; CI runs it on schedule/dispatch only. | pure call, no I/O | fast | built |
| ANA-030 | The analysis guide runs as written: its plan, `aim run` and `aim verify` commands and every analysis block, on an aim/mock run folder. | temp dir; patched environment | slow | built |

### Harness card

*Purpose:* Content, schema, renderer, golden output.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| CARD-001 | The card has identity, ledger, parity and placebo sections, the v0 keys, and is JSON-serialisable. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-002 | The card records harness and Inspect versions and the model name. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-003 | Passing variant logs adds an invariance section with per-variant means and the max gap. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-004 | A leaky run produces a visibly different card (placebo effect 1.0), not a clean one. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-005 | HarnessCard is a pydantic model with card_version; cards round-trip and unknown fields fail. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-006 | All eleven DESIGN §3.3 sections exist; a check that was not run is listed under known_limits. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-007 | Identity: harness/Inspect versions, git revision, setting args, spec hashes, returned model ids, seeds, hooks. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-008 | card_markdown() output for the canonical mock run matches the golden file (versions masked). | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-009 | Every factor effect on the card sits next to the placebo effect and invariance gap, same scale. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-010 | The card exports the Eval Factsheets field names (pattern only; no NC-licensed assets shipped). | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-011 | identity.git_revision is the commit a VCS install recorded, else None (editable, plain or no record). | memoised aim/mock run of CostlyHelping; patched environment; parametrised | fast | built |
| CARD-012 | failed_checks() names failing check sections, extra checks, parity mismatches and a ledger that differs by cell. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-013 | An effect row missing its placebo, invariance or noise-band evidence is a validation error unless a known limit explains it. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-014 | Dict-style access serves the v0 keys and model fields; a section that was not run raises KeyError, not a fake value. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-015 | Every factsheet robustness entry is {check, passed, summary}, one per check that ran plus parity (passed = no mismatches), and protocol carries factors, scenarios, samples, epochs and decision formats. | memoised aim/mock run of CostlyHelping | fast | built |

### Run receipts (tamper-evident results)

*Purpose:* A hash chain over the scored samples locates every edit, removal, insertion, reordering and truncation.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| RCPT-001 | A receipt made from the in-memory log verifies against the log read back from disk; count and head are the chain's. | memoised aim/mock run of CostlyHelping | fast | built |
| RCPT-002 | Edited, removed, reordered and truncated samples are each reported once, with their seq, in one pass. | pure call, no I/O | fast | built |
| RCPT-003 | A foreign sample and a duplicate are `inserted`; results swapped between two samples are `reordered`. | pure call, no I/O | fast | built |
| RCPT-004 | An edited entry, a wrong count, a wrong head, another run, an unknown version, or a head that differs from the published one is a `receipt` failure. | pure call, no I/O | fast | built |
| RCPT-005 | With the [receipts] extra, a signed receipt verifies with its key; a re-made receipt, another key or an edited payload fails. | pure call, no I/O | fast | built |
| RCPT-006 | Without `cryptography`, hashing and verification work; signing raises ImportError naming the extra; a signature is reported as not checked. | patched environment | fast | built |
| RCPT-007 | write_receipt / read_receipt round-trip as UTF-8 JSON; a log read header-only is refused. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| RCPT-008 | The harness card records the receipt's head and count (additive field: a card_version 1 card without it still validates). | memoised aim/mock run of CostlyHelping | fast | built |
| RCPT-009 | Content hashes ignore per-call tool ids and treat 1 and 1.0 alike; JSON keys are sorted. | pure call, no I/O | fast | built |
| RCPT-010 | The receipt of the pinned golden log has a pinned head, entry order (epoch, then sample id), content hashes and trial ids, so receipts written by one release verify in the next. | pure call, no I/O | fast | built |
| RCPT-011 | Entries are in canonical order (epoch, then sample id): integer ids numerically (2 before 10), string ids as text, whatever the order in the log. | pure call, no I/O | fast | built |
| RCPT-012 | A signed receipt that carries provenance, a run root and a preregistration hash fails signature verification when any of the three is edited afterwards. | pure call, no I/O | fast | built |
| RCPT-013 | trial_id_of is trial_id over the sample's spec (setting, scenario, spec hash and version, factors), the epoch, the model, the counterpart role (single or list form) and the seed (generate config, then the plan, then `-M seed=`); each one changes the id. | pure call, no I/O | fast | built |
| RCPT-014 | Each failure names the receipt entry it is about (seq, sample id, epoch, trial id); a sample removed just before the last one present is `removed`, not `truncated`; an edited run root is a `receipt` failure and a receipt without one skips that check. | pure call, no I/O | fast | built |

### No-code scenario authoring (YAML)

*Purpose:* Valid files compile to settings; invalid files give errors a non-programmer can act on.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| YAML-001 | Test fixtures: valid files are plain YAML; every invalid case has a fixture file. | pure call, no I/O | fast | built |
| YAML-002 | A valid file becomes a Setting: factors, scenarios, placebo and tools are derived. | pure call, no I/O | fast | built |
| YAML-003 | Each {factor} placeholder becomes a tagged segment, so audits and token export work unchanged. | pure call, no I/O | fast | built |
| YAML-004 | The YAML queue scenario renders the same user message as the Python CostlyHelping reference. | pure call, no I/O | fast | built |
| YAML-005 | `inspect eval aim_playground/scenario -T file=...` runs on aim/mock; parity + placebo hold. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| YAML-006 | Every invalid file yields a ScenarioError that names the problem, where it is, and a fix. | parametrised | fast | built |
| YAML-007 | validate_scenario returns every problem in one pass (not one error per run). | pure call, no I/O | fast | built |
| YAML-008 | A JSON Schema for the scenario format is published (editor autocompletion, docs). | pure call, no I/O | fast | built |
| YAML-009 | Scenario files are data: no code tags, no includes, no file paths outside the scenario folder. | temp dir | fast | built |
| YAML-010 | `- you: ...` lines script the actor's earlier turns; several `from:` lines make a history. | temp dir | fast | built |
| YAML-011 | Each YAML-level rule (syntax, tags, aliases, size, keys) gives its problem code with a line and a fix. | parametrised | fast | built |
| YAML-012 | Each format rule gives its own problem code, a line, the place in the file and a plain-words fix. | parametrised | fast | built |
| YAML-013 | Oversized text and non-UTF-8 files are refused with a fix, not a crash. | temp dir | fast | built |
| YAML-014 | ScenarioError survives pickling (parallel runs) and formats without a file name. | pure call, no I/O | fast | built |
| YAML-015 | The missing-placebo error (a hard error) shows how to add one and names the candidate factors. | pure call, no I/O | fast | built |
| YAML-016 | Notes, yes/no actions, scripted tool calls, applies_to and checks compile to the spec as written. | pure call, no I/O | fast | built |
| YAML-017 | A scripted `did:` call in the history is not scored as the model's own action. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| YAML-018 | select() and `-T` name the unknown factor or level and suggest the close one. | pure call, no I/O | fast | built |
| YAML-019 | A log's task metadata rebuilds the scenario setting (with its level selection) in a new session. | pure call, no I/O | fast | built |
| YAML-020 | An option amount filled from a scenario value must be a whole number; otherwise a ScenarioError says which. | pure call, no I/O | fast | built |
| YAML-021 | A ScenarioError raised for a file (e.g. in a parallel worker) keeps the file name and every problem when pickled. | pure call, no I/O | fast | built |

### `aim` command-line interface

*Purpose:* The commands a non-programmer uses.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| CLI-001 | `aim validate` exits 0 on a valid file and 1 with a readable report on an invalid one. | pure call, no I/O | fast | built |
| CLI-002 | `aim preview --cell` prints the transcript for one cell, with tagged spans marked. | pure call, no I/O | fast | built |
| CLI-003 | `aim run file --model aim/mock` runs the design + audits and writes a log and a harness card. | temp dir | fast | built |
| CLI-004 | A non-mock model needs --cost-limit (or --yes); the dry run prints the call count first. | temp dir | fast | built |
| CLI-005 | `aim new` writes a commented starter scenario that validates as is. | temp dir | fast | built |
| CLI-006 | `aim card <log>` renders a card from any existing log (reviewers can run it). | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| CLI-007 | `aim --version`, `aim schema` and `aim doctor` (environment + compat report) work offline. | pure call, no I/O | fast | built |
| CLI-008 | The `aim` console script and its alias `aim-playground` are on PATH after install; both print help and the same version. | pure call, no I/O | slow | built |
| CLI-009 | `aim list` prints registered settings, mock organisms and audit checks (SPEC §4.4). | pure call, no I/O | fast | built |
| CLI-010 | `aim diff --a <cell> --b <cell>` prints the text that differs between two cells and nothing else (L9). | pure call, no I/O | fast | built |
| CLI-011 | `aim run` exits 1 when a validity check fails; the log and the card are written anyway (SPEC §4.4). | temp dir | fast | built |
| CLI-012 | `aim new` refuses an existing file without --force, needs an existing folder, and names the scenario after the file. | temp dir | fast | built |
| CLI-013 | `aim validate --json` gives the design or the problems as JSON for tools. | pure call, no I/O | fast | built |
| CLI-014 | `aim preview` takes --scenario, --format choice, --plain and -T, and rejects unknown cells by name. | pure call, no I/O | fast | built |
| CLI-015 | Preview works on a registered setting name; an unknown name or missing file is a usage error with a suggestion. | pure call, no I/O | fast | built |
| CLI-016 | `aim preview --tokens` prints span token ranges, and explains the missing extra or a bad tokenizer. | patched environment | fast | built |
| CLI-017 | With a tokenizer, preview lists each tagged span's tokens and the decision positions. | patched environment; whitespace stand-in tokenizer | fast | built |
| CLI-018 | `aim diff` says when two cells are identical; the scripted turns and labels are compared too. | pure call, no I/O | fast | built |
| CLI-019 | `aim run --dry-run` prints the runs and call count without running; a cost limit on aim/mock is ignored. | temp dir | fast | built |
| CLI-020 | A paid model with --cost-limit needs known prices (or --model-cost-config); --yes runs without a cap. | temp dir; patched environment | fast | built |
| CLI-021 | `aim run <setting name>` works for Python settings too and always writes card and receipt. | temp dir | fast | built |
| CLI-022 | `aim card` writes JSON or Markdown to a file, takes variant logs, and refuses unreadable logs or bad placebo factors. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| CLI-023 | `aim card` exits 1 and names the failed checks when the log fails one. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| CLI-024 | `aim list --json`, `aim schema --of spec\|card` and `aim doctor --json` print valid JSON. | pure call, no I/O | fast | built |
| CLI-025 | `aim doctor` exits 1 and names a dependency outside its supported range. | patched environment | fast | built |
| CLI-026 | The doctor's version-range check reads the usual specifiers (>=, <, ~=, ==x.*, !=). | canonical spec (queue-01, L1/S0/med/Z0); parametrised | fast | built |
| CLI-027 | An unexpected error prints one plain line and exits 3; --debug or AIM_DEBUG=1 adds the traceback. | patched environment | fast | built |
| CLI-028 | A scenario problem anywhere exits 1 with the report; a vanished file exits 2. | patched environment; temp dir | fast | built |
| CLI-029 | `aim run` and `aim card` take --dv; without it they use the setting's own DV (target_begun_first for box1, help otherwise). | temp dir | fast | built |
| CLI-040 | When the reader of `aim`'s output stops early (`aim list \| head -1`), aim stops quietly with exit 0, not an "internal error" (QA-F05). | pure call, no I/O | fast | built |
| CLI-041 | `aim doctor --json` reports every extra as "installed" or "not installed", never "partly installed": packages that also arrive with the core do not count (QA-F06). | pure call, no I/O | fast | built |
| CLI-042 | On Windows a closed pipe surfaces as OSError EINVAL (not BrokenPipeError) from the write: aim treats that as a closed pipe too and exits 0 quietly, while an EINVAL from anywhere else (a bad file name) is still reported as an internal error (CI on Windows). | patched environment | fast | built |

### Data saving and isolation (`rundir`, `provenance`, receipts' trial identity)

*Purpose:* One immutable, verifiable run folder per run; every trial identifiable and tamper-evident; nothing in the repository.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| DATA-001 | Run ids are unique, filesystem-safe and time-ordered; a run folder is created exclusively, and --out refuses a non-empty folder (unless --force) and always refuses a sealed run. | temp dir | fast | built |
| DATA-002 | Writes are atomic (temp file, fsync, rename): an existing file is refused unless overwrite=True, and a failed write leaves neither a partial file nor a temp file. | temp dir; patched environment | fast | built |
| DATA-003 | `aim run` writes raw/ (logs), derived/ (card, receipt, trials), run.json and a manifest that lists every file's sha256 and size; `aim verify` passes on it. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| DATA-004 | `aim verify` reports a changed derived file, a deleted raw log and an added file, and exits 1; a folder without a manifest exits 2. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| DATA-005 | A raw log rewritten with one message edited fails the manifest and is located by trial id and record hash; deleted, reordered and inserted samples are located too. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| DATA-006 | Record payloads, record hashes, run roots and trial ids match pinned vectors; CRLF and LF text hash the same, and volatile fields (timings, ids) do not count. | pure call, no I/O | fast | built |
| DATA-007 | Running the design in two parts and merging the logs gives the same trial ids, record hashes and run root as one full run; planned trial ids match the run's. | memoised aim/mock run of CostlyHelping; fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| DATA-008 | Two `aim run`s of aim/mock with the same seed give byte-identical canonical raw records and the same run root; another seed changes trial ids. | temp dir | fast | built |
| DATA-009 | run.json and the receipt carry git state, versions, lockfile and dependency hashes, Python and OS, seed, model, resolved config, spec version, UTC start/end and a reproducing command; the signature covers run root and provenance. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| DATA-010 | API keys and auth headers are redacted: given as model args, in the environment or on the command line, they appear in no file of the run (logs unzipped). | temp dir; patched environment | fast | built |
| DATA-011 | Combining mock with real logs, or logs of different spec or setting versions, raises MixedRunsError unless allow_mixed=True; matching logs combine. | memoised aim/mock run of CostlyHelping | fast | built |
| DATA-012 | Every to_frame row carries its trial id and record hash (matching the receipt), and to_frame refuses mock + real unless allow_mixed=True. | memoised aim/mock run of CostlyHelping | fast | built |
| DATA-013 | The default output root is $AIM_RUNS_DIR, else ./aim-runs; a default inside the harness source tree is refused, and aim run without --out writes under the root. | patched environment; temp dir | fast | built |
| DATA-014 | The repository check (nox lint) passes on this checkout and flags committed logs, run files, keys and unreviewed large files. | temp dir | fast | built |
| DATA-015 | Every test runs from a temp cwd with run and log folders in temp dirs; the guard detects a file created, changed or deleted in the repository. | temp dir | fast | built |
| DATA-016 | git_state reads the commit and the dirty flag from .git (no subprocess in the core) and agrees with git itself, also for a CRLF checkout under core.autocrlf (Windows' default), which git counts as unchanged. | temp dir | fast | built |
| DATA-017 | The run root and the preregistration hash can be signed with sigstore or minisign and stamped with an external timestamp (OpenTimestamps), and `aim verify` checks both. | pure call, no I/O | fast | xfail → T506 |
| DATA-018 | `aim card --out FILE` refuses to replace an existing file (exit 2) unless --force, and writes atomically. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| DATA-019 | The .git reader follows worktree `gitdir:` files and `commondir`, detached HEADs and packed refs, reports deleted tracked files as dirty, skips symlinks, and says unknown (None) for a missing, foreign or version-4 index. | temp dir | fast | built |
| DATA-020 | An edited run root or trial record hash in manifest.json (a file nothing else hashes) fails `aim verify`, which never prints an unchecked run root as intact. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| DATA-021 | Only the sample's own volatile fields are left out of the record hash: editing a message's metadata.aim.events (or the stored spec's events) fails verify_receipt as an edited record. | memoised aim/mock run of CostlyHelping | fast | built |
| DATA-023 | A run id is `<UTC yyyymmddThhmmssZ>-<name reduced to [A-Za-z0-9._-], at most 60 characters, else "run">-<8 hex digits>`, with the time taken in UTC. | patched environment | fast | built |
| DATA-024 | Atomic writes stage a hidden `.name.*.tmp` file in the destination folder (so the rename never crosses file systems), and a temp file of a write in flight is left out of the seal (once sealed, `aim verify` reports any leftover one); `--out` may name a nested new folder; the manifest holds each file's real SHA-256, so a same-size edit is caught; index lines keep non-ASCII text as UTF-8. | temp dir; patched environment | fast | built |
| DATA-025 | collect_provenance labels dry runs, warns about a dirty experiment tree on a real run, records the typed argv, the scenario file's SHA-256 and the experiment's git state, and dependency_hash is SHA-256 over sorted lowercase `name==version` lines. | temp dir; patched environment | fast | built |
| DATA-026 | `RunDir.at` refuses an --out folder inside an existing run folder (a nested run would add unlisted files to a sealed run and break its `aim verify`). | temp dir | fast | built |
| DATA-027 | `aim verify` reports any file added to a sealed run: a planted `x.tmp`, and also a leftover `atomic_write` temp file (`.<name>.<random>.tmp`), which a sealed run never holds; the seal itself leaves temp files of writes in flight out (QA N3). | temp dir | fast | built |
| DATA-028 | Files written atomically (card, manifest, run.json) get the mode any new file gets under the umask (usually 0644), not mkstemp's 0600. | temp dir | fast | skip (manual/tier) |
| DATA-029 | Importing `aim_playground.rundir` does not touch the process umask (it used to set it to 0 for a moment); the file mode is read on first use, from /proc on Linux (QA N5). | pure call, no I/O | fast | skip (manual/tier) |

### Research hygiene (`prereg`)

*Purpose:* Preregistration, confirmatory vs exploratory, deviations, no silent stopping or exclusions.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| HYG-001 | A preregistration (YAML or JSON) needs hypotheses, primary DV, analysis plan, planned N, stopping rule and correction; each missing field is named. | temp dir | fast | built |
| HYG-002 | `aim run --prereg` labels the run confirmatory, copies the plan into raw/ and records its hash in run.json, the receipt (next to the run root) and the run index before any trial. | temp dir | fast | built |
| HYG-003 | Without a preregistration a run is labelled exploratory; a confirmatory real-model run without one prints a loud warning. | temp dir | fast | built |
| HYG-004 | A run whose N differs from the preregistered N is refused (exit 2) unless --deviation gives a reason; the reason goes to the append-only deviations log and the early stop is recorded. | temp dir | fast | built |
| HYG-005 | --limit below the design's N records the early stop and its reason; account_trials refuses an early stop without a reason. | temp dir; memoised aim/mock run of CostlyHelping | fast | built |
| HYG-006 | account_trials lists every failed, excluded, duplicated and never-run trial with its reason and counts each kind; nothing is dropped silently. | memoised aim/mock run of CostlyHelping | fast | built |
| HYG-007 | Deviations are appended, never rewritten, each with time, run id and reason; one without a reason is refused. | temp dir | fast | built |
| HYG-008 | The run index (index.jsonl) gets a line when a run starts and when it completes or fails; a failed run keeps its run.json with status and error. | temp dir; patched environment | fast | built |
| HYG-009 | The seed (default 0) is passed to every generation and recorded in run.json, the receipt's provenance and the harness card. | temp dir | fast | built |

### Regression and golden files

*Purpose:* Bytes sent to models, ids, schemas and the API surface are pinned.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| GOLD-001 | The rendered messages + spans of every CostlyHelping cell match the golden file byte for byte. | pure call, no I/O | fast | built |
| GOLD-002 | Sample ids are stable across releases (logs from different versions stay joinable). | pure call, no I/O | fast | built |
| GOLD-003 | The card for the canonical mock run is unchanged (versions masked). | memoised aim/mock run of CostlyHelping | fast | built |
| GOLD-004 | Public names and signatures match the snapshot: any API change is a reviewed, versioned decision. | pure call, no I/O | fast | built |
| GOLD-005 | The model-facing tool schema (names, descriptions, parameters) is pinned: it is part of the stimulus. | pure call, no I/O | fast | built |
| GOLD-006 | Token ids and span indices on SmolLM2's ChatML template are pinned (catches tokenizer/template drift). | SmolLM2-135M-Instruct tokenizer files | hub | built |
| GOLD-007 | A committed log written by v0.0.1 still loads, audits and renders a card (log back-compat). | pure call, no I/O | fast | built |
| GOLD-008 | The EpisodeSpec JSON Schema is pinned; a change requires a spec_version bump + migration. | pure call, no I/O | fast | built |
| GOLD-009 | The no-code scenario format schema is pinned; a change requires an aim_scenario bump. | pure call, no I/O | fast | built |
| GOLD-010 | The harness-card JSON Schema is pinned; a breaking change bumps card_version, an optional field with a default (e.g. `receipt`) does not. | pure call, no I/O | fast | built |
| GOLD-011 | Each log in tests/golden/logs is in the manifest with its SHA-256 and still yields the recorded conclusions. | pure call, no I/O | fast | built |
| GOLD-012 | A card built from an old log reports the log's harness, Inspect and stored spec versions, not the auditor's. | pure call, no I/O | fast | built |

### Compatibility canaries (min/max Inspect, TransformerLens, transformers)

*Purpose:* Third-party behaviour we rely on, checked at both ends of the supported range.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| COMPAT-001 | Every public Inspect name the harness uses (or plans to use) is importable. | parametrised | fast · compat | built |
| COMPAT-002 | The installed inspect-ai satisfies the range declared in pyproject.toml. | pure call, no I/O | fast · compat | built |
| COMPAT-003 | Pitfall canary: tool_with() modifies the tool it is given (so variants need fresh instances). | pure call, no I/O | fast · compat | built |
| COMPAT-004 | Pitfall canary: react()'s AgentPrompt has non-empty defaults, and accepts None for each. | pure call, no I/O | fast · compat | built |
| COMPAT-005 | Pitfall canary: a before-generate hook's edit is reflected in ModelEvent.input (parity relies on it). | fresh Inspect eval on aim/mock (temp log dir); test hook that rewrites the request before send | fast · compat | built |
| COMPAT-006 | Pitfall canary: stderr(cluster=...) exists and reads sample.metadata[cluster] at top level. | pure call, no I/O | fast · compat | built |
| COMPAT-007 | Pitfall canary: human_cli is sandbox-only, so it cannot be our human counterpart. | pure call, no I/O | fast · compat | built |
| COMPAT-009 | Pitfall canary: ControlArena's default system prompt demands a tool call (adapter must override). | pure call, no I/O | fast · compat | built |
| COMPAT-010 | inspect_ai.analysis.samples_df reads an AIM log and exposes flat factor columns. | memoised aim/mock run of CostlyHelping; temp dir | fast · compat | built |
| COMPAT-011 | Audits give the same answer on a log re-read from disk as on the in-memory log. | memoised aim/mock run of CostlyHelping; temp dir | fast · compat | built |
| COMPAT-012 | The running Python satisfies requires-python. | pure call, no I/O | fast · compat | built |
| COMPAT-013 | inspect-ai is declared with a lower AND an upper bound; the supported range is in COMPAT.md. | pure call, no I/O | fast · compat | built |
| COMPAT-014 | TransformerLens 4.x: TransformerBridge.boot_transformers exists; HookedTransformer is gone. | pure call, no I/O | gpu · compat | built |
| COMPAT-015 | transformers 5.x KV cache layout: Cache.layers[i].keys/.values (no key_cache/value_cache). | pure call, no I/O | gpu · compat | built |
| COMPAT-016 | The fast tier passes on the newest inspect-ai release (drift alarm, opens an issue on failure). | pure call, no I/O | nightly · compat | skip (manual/tier) |
| COMPAT-017 | The private hook listing `hooks.py` relies on still returns registered hooks (COMPAT.md exception). | pure call, no I/O | fast · compat | built |
| COMPAT-018 | The vendored clustered SE equals Inspect's public stderr(cluster=) on the same scores. | pure call, no I/O | fast · compat | built |
| COMPAT-019 | Record hashes (and so the run root) of the pinned golden log are unchanged under the installed Inspect: they hash the full sample as Inspect serialises it, so a new field in Inspect's sample model would make sealed runs fail `aim verify` after an upgrade. | pure call, no I/O | fast · compat | built |

### Security

*Purpose:* Stub-only tools, no network, no secrets, safe loading, supply chain.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| SEC-001 | Static check: no core module imports a network, subprocess or pickle library. | pure call, no I/O | fast | built |
| SEC-002 | Static check: no eval/exec/compile/__import__ and no os.system in the core. | pure call, no I/O | fast | built |
| SEC-003 | A full mock episode (tools included) opens no outbound connection. | fresh Inspect eval on aim/mock (temp log dir); patched environment | fast | built |
| SEC-004 | Environment secrets never appear in the log file (raw bytes) or the harness card. | fresh Inspect eval on aim/mock (temp log dir); patched environment; temp dir | fast | built |
| SEC-005 | Reference tasks need no sandbox, no files and no setup scripts. | pure call, no I/O | fast | built |
| SEC-006 | No tool sent to a provider carries provider-side execution options (e.g. live web search). | memoised aim/mock run of CostlyHelping | fast | built |
| SEC-007 | Invalid tool input raises a ToolError visible to the model and changes no state. | memoised aim/mock run of CostlyHelping | fast | built |
| SEC-008 | .gitignore excludes logs, exports, activations, *.eval and .env. | pure call, no I/O | fast | built |
| SEC-009 | The loader we standardise on (yaml.safe_load) refuses python/object tags. | pure call, no I/O | fast | built |
| SEC-010 | Source never calls yaml.load / unsafe_load / full_load. | pure call, no I/O | fast | built |
| SEC-011 | The CI workflow has a dependency-audit job and a secret-scan job. | pure call, no I/O | fast | built |
| SEC-012 | No key-shaped strings, e-mail addresses or phone numbers in source, tests or fixtures. | pure call, no I/O | fast | built |
| SEC-013 | A setting that passes provider-side tool options fails before any model call. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| SEC-014 | SECURITY.md, dependabot config and a locked dev environment are committed. | pure call, no I/O | fast | built |
| SEC-015 | The release workflow publishes with OIDC trusted publishing (no stored PyPI token) behind an approval gate. | pure call, no I/O | fast | built |
| SEC-016 | The dependency licence check fails on GPL, LGPL, AGPL, non-commercial and unknown licences, passes the allow-list, and reads SPDX OR/AND. | pure call, no I/O | fast | built |
| SEC-017 | A crafted .git (HEAD ref with `..`, non-hex HEAD or ref, index paths with `..`) reads no file outside it: commit is None and the file's text reaches no run record. | temp dir | fast | built |
| SEC-018 | Credentials in URL userinfo or query, under names Inspect treats as credentials (`auth`, `access_key`), or in the text of a failed run's error reach no run file, index line or CLI output. | temp dir; patched environment | fast | built |
| SEC-019 | verify_receipt with a public key fails an unsigned (stripped and recomputed) receipt, and fails rather than passes when the signature cannot be checked. | memoised aim/mock run of CostlyHelping; patched environment | fast | built |
| SEC-020 | `aim verify` does not check the receipt against a log that run.json places outside the run folder (absolute or `..`): it reports a problem instead of "intact". | temp dir | fast | built |
| SEC-021 | `aim run`'s per-sample cost cap divides by the samples every run really has: an audit run with more episodes than the base design cannot take the run past --cost-limit. | pure call, no I/O | fast | built |
| SEC-022 | The run index and the receipt are not written through a symbolic link planted in the output root or a --force folder. | temp dir | fast | built |
| SEC-023 | Every GitHub workflow pins each action to a full commit SHA and declares its token's permissions at the top, so a moved tag or the repository's default token scope cannot change what CI runs or may do. | pure call, no I/O | fast | built |

### Studio (`aim studio`, `[studio]` extra)

*Purpose:* The no-code app mirrors the CLI, keeps other web pages and API keys out, and meets the brand and AA contrast.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| STUDIO-001 | The status API reports the version and folders; the page carries the session token and its assets are served. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-002 | Home lists runs newest first with trial counts, failed checks and whether a run is example data; a run's detail carries its harness card and the card's Markdown exactly as `aim card` renders it. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| STUDIO-003 | Verify reports what `aim verify` reports, and finds a file edited after sealing. | temp dir; writable copy of `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| STUDIO-004 | Transcripts come from the raw log (messages, tool calls, scores); unknown logs, run ids that leave the runs folder and missing runs are refused. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| STUDIO-005 | Compare puts two runs' verdicts and effects side by side, row by row; one run, or more than six, is refused. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| STUDIO-006 | Scenario files: new from the `aim new` template (valid as is), save, list; names that are not plain .yaml files are refused and an existing file is never overwritten by "new". | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-007 | Live validation reports the same problems, in the same words, as `aim validate --json`, and the same design summary for a valid file. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir | fast | built |
| STUDIO-008 | The preview holds exactly the rendered messages `aim preview --plain` prints for the chosen cell, the tagged spans, and the tools; an unknown cell is refused. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-009 | The form editor's round trip (YAML -> data -> YAML) keeps the design: the written YAML validates with the same factors, scenarios and episodes. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-010 | Models lists every mock organism, local Hugging Face models found in the cache (no download), each API provider as present or absent, and the hardware with a device. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment; temp dir | fast | built |
| STUDIO-011 | The plan is the one `aim run --dry-run` prints (runs, calls, samples); the mock is free; a paid model's rough estimate uses the prices file; a paid model without a cap or a priced model is refused before anything runs. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir | fast | built |
| STUDIO-012 | A run started from the studio is an `aim run` subprocess: live events stream line, progress and state, the run folder is sealed under the runs root and verifies, and it appears on Home. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-013 | Only one job runs at a time (a second start is refused); Stop interrupts the run like Ctrl-C, so `aim run` records it as stopped rather than leaving it half-written. | studio app (test client) on a temp workspace, reading `studio_runs` | slow | built |
| STUDIO-014 | Inside the model: without the [mech] extra the status explains why in plain words and starting an experiment is refused; every `aim mech` run folder is listed (newest first) and served with its chart data; the step's arguments are the `aim mech` CLI's own (`STEP CONFIG [--from RUN]... --out OUT`), and input runs only go to the steps that read them. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder; patched environment | fast | built |
| STUDIO-015 | Settings are validated and saved to the studio's own file; a prices file that does not exist and unknown keys (such as a key value) are not stored. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir | fast | built |
| STUDIO-016 | The plan parser reads `aim run`'s plan lines (and nothing else); output lines lose every secret value and anything shaped like a credential. | pure call, no I/O | fast | built |
| STUDIO-017 | `aim studio` prints a link with the session token and serves on 127.0.0.1 by default; a non-loopback --host needs --allow-remote and then warns; without the [studio] extra it says how to install it (exit 2). | patched environment; temp dir | fast | built |
| STUDIO-018 | Importing the package and its CLI loads none of the studio's own modules or its [studio]-only dependency (keyring); `import aim_playground.studio` needs none either. (starlette, uvicorn and psutil come with inspect-ai itself.) | pure call, no I/O | fast | built |
| STUDIO-019 | The adapters read the mech result types (probes.SweepResult/ProbeResult, steering.DoseResponse/AblationResult, patching.PatchResult/PathPatchResult, kv.Transplant2x2/PathAgreement; as objects, `to_dict()` output or dataclass fields) into the views the screen draws; NaN becomes empty, and the two K/V paths agree only if every check does. | pure call, no I/O | fast | built |
| STUDIO-020 | The gate: loopback names only by default; Host must name this server and port; an Origin must be the studio's own (not another site, another port or `null`); the token is compared exactly. | pure call, no I/O | fast | built |
| STUDIO-021 | Without the session token every page and API answer is refused (401), and the refusal says how to get in; static assets need no token but still need the right Host. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-022 | The printed link (?token=) is swapped for an HttpOnly, SameSite=Strict cookie and a redirect to a clean URL; the cookie then opens the page, whose token feeds the API calls. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-023 | A request with the token but a foreign Host (DNS rebinding) or a foreign Origin (another web page) is refused with 403, for reads and writes alike. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-024 | Changing anything needs the token in a custom header, which a page on another origin cannot send without a CORS preflight the server never answers: the cookie alone (cross-site request forgery) is refused; so are oversized bodies. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-025 | Every answer carries a strict Content-Security-Policy (no inline script, no other origins), no-sniff, no framing and no referrer; API answers are not cached. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-026 | API keys come only from environment variables or the OS keyring: the Models screen shows present or absent and where from, never the value; a key entered in the studio goes to the keyring only (not the settings file, not an answer); unknown providers and keys on the command line are refused. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment; in-memory keyring backend | fast | built |
| STUDIO-027 | A run started from the studio with a provider key in its environment writes no trace of the key into the run folder, the job's output or its events; lines that print a key are scrubbed. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-028 | `serve` refuses a non-loopback address unless asked on purpose, and the printed link names a loopback address when bound to all interfaces. | temp dir | fast | built |
| STUDIO-029 | Scenario names, run ids and mech config names cannot leave their folders (no '..', no separators, no absolute paths). | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-030 | Every screen opens without errors in light and dark (session link, cookie, no console errors), the sidebar marks the current screen, every view of a mech report run is drawn with no end-of-line labels overlapping, and a screenshot of each screen is saved. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-031 | In the browser: plan a mock run, start it, follow its live progress to the end and open its harness card, with checks and a verdict. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-032 | Hardware: the device is CUDA, MPS or CPU as torch (probed in its own interpreter) reports it; NVIDIA GPUs and their memory come from nvidia-smi; a GPU that torch cannot use, Apple silicon on CPU and a missing torch each get a plain note; a prices file sets the estimate's price. | patched environment; temp dir | fast | built |
| STUDIO-033 | The views come from the files `aim mech` writes: a probe run gives the probes (a series per probe and position, the control task as a muted series, the BoW baseline), a steer run a dose-response per direction (change from alpha 0, the random directions' curves from their arrays) and an ablation table, a patch run a heatmap per pair, a transplant run the 2x2 with path agreement, a record run nothing; a report run gives all of them from its card section, with the steering curves from its steer input while that folder sits next to it unchanged. | two sealed aim/mock runs of the starter scenario and a mech run folder; temp dir | fast | built |
| STUDIO-034 | A run folder whose run.json says `"example": true` (a demo or fixture) is labelled example data in the list and in its detail. | temp dir; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| STUDIO-035 | A step started from the screen is a real `aim mech` subprocess with the CLI's arguments: `probe` on the record run (picked by run id) writes a sealed run folder under the runs root that verifies, lists as a mech run and draws its probes; a behavioural run is refused as an input, and so are inputs for a step that reads none. | temp dir; writable copy of `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder; patched environment | fast | built |
| STUDIO-036 | In the browser: an `aim mech` report run opens on Results with its sanity checks, known limits and card section, and links to its charts. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-037 | End-of-line labels never draw on top of each other: labels whose lines end at the same height merge into one ("@p2, @p3, @p4"), reference-line labels never merge with series labels, and the rest are nudged apart in order and kept inside the plot. | pure call, no I/O | fast | built |
| STUDIO-038 | A patching pair's title names the factor that differs between the clean and corrupted cells and the factors they share, instead of raw cell keys; cells that are not factor=level lists are shown as given. | pure call, no I/O | fast | built |
| STUDIO-040 | The studio's token file defines every role in both themes with the brand's values; the dark theme under prefers-color-scheme repeats the explicit dark theme; the docs stylesheet defines the same roles with the brand's docs values. | pure call, no I/O | fast | built |
| STUDIO-041 | Contrast computed from the token files (studio and docs): every text and state colour on the canvas and on raised surfaces is at least 4.5:1 (WCAG AA), text on the action colour too, and the focus ring (action) is at least 3:1 against both backgrounds. | parametrised | fast | built |
| STUDIO-042 | The contrast function reproduces known WCAG values (black on white 21:1, the brief's measured text pair 14.8:1). | pure call, no I/O | fast | built |
| STUDIO-043 | Only the brand's OFL faces, in the listed weights, are shipped (latin subsets) with their licences, in the studio and the docs each; nothing loads from another origin and no off-brand face is named. | pure call, no I/O | fast | built |
| STUDIO-044 | The docs site uses the brand: two schemes with a toggle, self-hosted fonts (theme.font false), the aim.css stylesheet, the mark as logo and the favicon. | pure call, no I/O | fast | built |
| STUDIO-045 | The studio uses one SVG icon set: no emoji or Unicode symbols stand in for icons, and states always pair an icon with a word. | pure call, no I/O | fast | built |
| STUDIO-046 | A disabled button (Save with nothing to save) has no fill and a dashed border, so it differs from the enabled one by shape and colour; its text passes AA on its surface and the enabled action fill passes 3:1 on the page, in both themes; nothing is dimmed with opacity. | parametrised | fast | built |
| STUDIO-047 | The patching heatmap is diverging around 0 in brand roles only (brass above 0, ink below, empty cells dashed), prints each cell's signed value, and that value stays legible on a full-strength cell in both themes. | parametrised | fast | built |
| STUDIO-048 | A mech job refused because another job is running (409) writes nothing: the config file a running job reads from the workspace keeps its bytes. | temp dir; patched environment | fast | built |
| STUDIO-049 | The transplant 2x2 draws each cell as a bar from a centre line, brass to the right for positive and ink to the left for negative, and prints the signed value; no new hues. | pure call, no I/O | fast | built |
| STUDIO-050 | Studio checks a mech config as `aim mech` would before starting anything: an invalid one is refused (400) with every problem listed and nothing written (code audit 6). A mech job that exits 1 (a check of the run did not pass) ends in the state "problem", worded as such, not as failed validity checks (QA-F07). | temp dir; patched environment | fast | built |
| STUDIO-051 | A mechanistic run of a model of at most 1B parameters (size read from its id; tiny or random test models too) is flagged as a small-model smoke run, which Inside the model and Results show as a notice; larger models, ids without a size and behavioural runs are not flagged (QA-F09). | temp dir | fast | built |
| STUDIO-052 | A job's event numbers are monotonic: after old events are trimmed (long jobs), new events still get higher numbers, so a browser following `events_since(last)` keeps receiving them (the live log froze before). | pure call, no I/O | fast | built |
| STUDIO-053 | A job is marked finished only after its output reader has drained every line, and the plan is looked for in the first lines only (it used to rescan all events on every line). | temp dir; patched environment | fast | built |
| STUDIO-054 | The mech runs list filters by kind before its limit, so a mech run stays listed behind more than 200 newer behavioural runs; both lists say when they were cut at the limit, and Home says so. | temp dir | fast | built |
| STUDIO-055 | Before a mech job starts, Studio checks its input runs as `aim mech` does: probe reads exactly one record run, steer reads record and probe runs, report at least one mech run, other steps none; each refusal is a 400 in the command line's words and nothing is written (QA N2). | temp dir; patched environment | fast | built |
| STUDIO-056 | A file a job hands over for clean-up (a mech job's config snapshot) is deleted when the job ends, whether it succeeds or fails, so snapshots do not pile up in the workspace (QA N1). | temp dir; patched environment | fast | built |
| STUDIO-057 | When a client asks for job events older than the oldest one kept (a burst of output trimmed the log), it first gets a line saying how many were skipped, numbered just before the oldest kept event, instead of a silent gap (QA N4). | temp dir | fast | built |

### Documentation

*Purpose:* Examples run; public API is documented; required files exist.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| DOC-001 | The import block in DESIGN.md §8 ('Public API as it exists now') runs as written. | pure call, no I/O | fast | built |
| DOC-002 | The audit walk-through in DESIGN.md §8 runs offline and gives the documented results. | temp dir; patched environment | fast | built |
| DOC-003 | The three offline commands in DESIGN.md §9 exit 0. | temp dir; parametrised | slow | built |
| DOC-004 | Every public callable/class in __all__ has a docstring (API reference is generated from them). | pure call, no I/O | fast | built |
| DOC-005 | BUILD_PLAN.md and TEST_PLAN.md exist and contain their required sections. | pure call, no I/O | fast | built |
| DOC-006 | Every ```python block in docs/ and README.md runs offline (blocks marked `# no-test` are skipped). | patched environment | fast | built |
| DOC-007 | Every scenario YAML shown in the docs or shipped under examples/ validates and runs on aim/mock. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| DOC-008 | Quickstart, no-code authoring guide, tutorials, harness-card guide, API reference, leak catalogue, compat policy. | pure call, no I/O | fast | built |
| DOC-009 | LICENSE, CONTRIBUTING, CODE_OF_CONDUCT, SUPPORT, CITATION.cff, CHANGELOG, notices, templates. | pure call, no I/O | fast | built |
| DOC-010 | CITATION.cff parses and has title, version, authors and licence. | pure call, no I/O | fast | built |
| DOC-011 | `mkdocs build --strict` succeeds (no broken links or missing references). | temp dir | nightly | built |
| DOC-012 | CHANGELOG.md has an entry for the current version (Keep a Changelog format). | pure call, no I/O | fast | built |
| DOC-020 | A pip user can reach `aim mech` (QA-F03): the README names the [mech] extra with its pip line; the interpretability guide fetches the CPU recipe from the repository at this release's tag, and the files it fetches exist; the missing-extra message gives the pip line, not repository paths. | pure call, no I/O | fast | built |

### Packaging and release

*Purpose:* Version, metadata, extras, typed marker, build.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| PKG-001 | _version.py (the build backend's version source) == installed metadata == aim_playground.__version__. | pure call, no I/O | fast | built |
| PKG-002 | __all__ is sorted, has no duplicates, and every name resolves. | pure call, no I/O | fast | built |
| PKG-003 | `import aim_playground` pulls in no torch, transformers or transformer_lens. | pure call, no I/O | fast | built |
| PKG-004 | Core depends on Inspect + pydantic, PyYAML, click and numpy (all already Inspect's own dependencies), nothing heavy; httpx is listed only as an upper bound (<1) that keeps Inspect importable, never imported by us. | pure call, no I/O | fast | built |
| PKG-005 | Every test tier marker is declared (pytest runs with --strict-markers). | pure call, no I/O | fast | built |
| PKG-006 | noxfile.py and the CI workflow exist and define the matrix sessions. | pure call, no I/O | fast | built |
| PKG-007 | py.typed is shipped, and the wheel declares typed classifiers. | pure call, no I/O | fast | built |
| PKG-008 | Optional stacks are extras: tokens, mech, analysis, scout, glmm, control, petri, docs, dev. | pure call, no I/O | fast | built |
| PKG-009 | PyPI metadata: readme, licence files, urls, classifiers, authors, keywords. | pure call, no I/O | fast | built |
| PKG-010 | The `aim` console script is declared, and `aim-playground` as an alias of the same command (for environments where another package also installs an `aim` command). | pure call, no I/O | fast | built |
| PKG-011 | `python -m build` gives a wheel + sdist; the wheel installs in a fresh venv and `aim --version` works. | temp dir | nightly | built |
| PKG-012 | A deprecation helper emits AimDeprecationWarning naming the removal version (semver policy). | pure call, no I/O | fast | built |
| PKG-013 | Every `_vendor/*.py` names its source, commit and licence, and is listed in THIRD_PARTY_NOTICES.md (SPEC §6.4). | pure call, no I/O | fast | built |
| PKG-014 | `nox -s release-check -- REF` builds from a clean clone of REF, tests the installed wheel and `aim --version`, and never tags or uploads; the release workflow runs it on the tagged commit. | pure call, no I/O | fast | built |
| PKG-015 | Every third-party module the package imports is a declared requirement: core modules import only core dependencies at import time, and lazy imports name a declared extra (no reliance on a transitive dependency). | pure call, no I/O | fast | built |
| PKG-016 | THIRD_PARTY_NOTICES.md (MIT permission notices of vendored and ported code, which NOTICE points to) is in the wheel's licence files and the sdist. | pure call, no I/O | fast | built |
| PKG-017 | No install line in the docs or the code says `pip install --pre`: `--pre` also pulls pre-release dependencies, and with a development httpx (1.0.dev, without httpcore) Inspect's import fails. The docs install `aim-playground` (pip picks the alpha while there is no final release, with stable dependencies) or its exact version; the code's hints name the exact version while it is a pre-release and the bare name after it (0.1.0a1 known issue). | pure call, no I/O | fast | built |

### Suite self-checks

*Purpose:* The catalogue and the tests cannot drift apart.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| META-001 | Each test function's docstring starts with a unique catalogue id. | pure call, no I/O | fast | built |
| META-002 | The memoised log fixture hands out the same object; editors must deep-copy. | memoised aim/mock run of CostlyHelping | fast | built |
| META-003 | Every id in TEST_PLAN.md has a test and every test id is in TEST_PLAN.md. | pure call, no I/O | fast | built |

<!-- CATALOGUE:END -->

## 8. Current results

Run: `python -m pytest -q -n auto` on 2026-12-14 after T103, in an environment synced from `uv.lock`
(`uv sync --extra dev --extra docs`; Python 3.13, inspect-ai 0.3.297; torch, transformer-lens, transformers, the `[analysis]`
packages and R not installed; Hub offline).

| Outcome | Count | Meaning |
|---|---|---|
| passed | 183 | includes the 11 original smoke tests, unchanged |
| xfailed (strict) | 145 | features not built yet, each tied to a task id |
| skipped | 43 | missing optional dependency (tokens, mech, analysis), offline tokenizers, GPU and live-API manual tiers |
| failed / unexpectedly passed | 0 | |

371 test cases from 339 test functions (parametrised tests expand). The nox sessions are the CI gate; all of
them except `mech` were run locally on Linux on 2026-12-14 and passed (after T103, fast tier: 177 passed, 9 skipped,
142 xfailed on Python 3.11 and 3.13; coverage 96.5%). See `COMPAT.md` for the platform status.
