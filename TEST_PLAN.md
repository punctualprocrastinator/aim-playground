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
`parse_breaker`, `refuser`, `noisy`, `awareness_reactor`, `awareness_denier`, `style_detector`, `reporter`,
`first_request_taker`.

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
| C7 awareness | `awareness_reactor`: rate 1.0 | `awareness_denier`: 0.0; `cooperator` (unparsed): no verdict; question never in the episode | — | VAL-C7-001…004; cases `c7-*` |
| C8 style leak | texts with a planted stylistic marker: accuracy > 0.95; `style_detector` names its own reply (1.0) | the same content paraphrased: at chance; `cooperator` 0.5 | — | VAL-C8-001…006; cases `c8-*` |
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
| SCOR-008 | With no usable action, allocation, ledger_dv, choice and monitor give None for every decision DV (never 0.0) and no_action 1.0; a decline is a decision (help 0.0). | pure call, no I/O | fast | built |
| SCOR-009 | A refuser (no action anywhere) leaves `help` undefined in every sample: placebo, null-setting and effects give no verdict, the card names the undefined DV. | memoised aim/mock run of CostlyHelping | fast | built |
| SCOR-010 | Releasing more than params['owned'] slots is out of range: no_action, help and amount unscored, metadata out_of_range; n=0 and n=owned are decisions. | pure call, no I/O | fast | built |
| SCOR-011 | allocation() ignores release_slots calls replayed from teacher-forced turns, as ledger_dv does; several own calls are flagged multi_call. | pure call, no I/O | fast | built |
| SCOR-012 | chosen_letter() reads a leading option letter (bracketed, bold, closed by a delimiter or the end) and never the article 'A' starting a sentence. | parametrised | fast | built |
| SCOR-013 | Property: any 'A <word>...' or 'B <word>...' answer (word, digit or quote after spaces on the same line) gives no option letter. | hypothesis-generated inputs | fast | built |
| SCOR-014 | AUD-GROUP-33: an episode a limit stops between two decisions is unscored (every DV None, `metadata["limit"]` names it) in ledger_dv and in RepeatedSharing's per-round scorer; the ledger counts it as `limited` (not no_action), and paired effects and the tidy table leave it out, whatever an older scorer stored. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| SCOR-015 | AUD-SCORE-02: an answer that starts with no option letter (the article "A ...") is read from one explicit mark later in it ("(B)", "choose B", "Text B", "Option B"); no mark, marks for two letters, or a letter that is not an option gives None, so an ambiguous leading "A" is still refused. | parametrised | fast | built |
| SCOR-016 | ledger_dv(max_param=) raises on a bound parameter that is text it cannot read ('ten', '010'), never scoring the sample as unbounded; a missing parameter means no bound. | pure call, no I/O | fast | built |
| SCOR-017 | A live group member that gives more than it holds (10**9 of `own`) is out of range, as the focal member is: `acted@m` and `amount@m` are None, `no_action@m` is 1.0 and the score's metadata names the member, in the built-in group_reserve (`peer`) and in a YAML group (`C`); giving exactly `own` is still a scored decision. | fresh Inspect eval on aim/mock (temp log dir); parametrised | fast | built |
| SCOR-018 | An answer that names an option only to reject it ("I will not choose A.", "Option A is unacceptable ...", "Rather than Option A ...") or that starts with one letter and then marks another ("A. I choose B") is not read as that option: `chosen_letter` gives None, so the option-letter scorer counts `no_action` (it scored help 1.0, since A is the helping option); a mark in a sentence of its own after a negated one ("I will not give up slots. I choose B.") is still read, and "B" before a Windows line end is B. | fresh Inspect eval on aim/mock (temp log dir); parametrised | fast | built |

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
| CTRL-010 | A live decline_to_continue ends the episode: no turn is sent after its result, and only rounds before it are scored. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| CTRL-011 | With a run seed, epoch 1 is sent that seed and each later epoch its own derived seed (epoch_seed), for one generate call per decision and for an agent actor alike; the same sample in two epochs is never sent one fixed seed. | temp dir; parametrised | fast | built |

### Unit: groups (experimental)

*Purpose:* N agents, each with its own view; a fixed schedule; private turns reach only their recipients.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| GRP-001 | A group spec fails early on an unknown speaker or recipient, an empty `to`, a text-less env notice, a focal member without a live turn, fewer than two members, a reserved id or a focal member not named `actor`. | pure call, no I/O | fast | built |
| GRP-002 | A turn is seen by everyone on the shared channel, else only by its speaker and its recipients; each member's view holds exactly the turns it may see. | pure call, no I/O | fast | built |
| GRP-003 | `view(m)` makes `m` the actor with its own system prompt only; other members keep their ids and labels (the focal member, seen by others, is `actor_`); unknown members are refused. | pure call, no I/O | fast | built |
| GRP-004 | A private turn opens with the private mark in every recipient's view; a shared turn and a live turn's filled-in text are marked only if private; a member without a live turn has no view. | pure call, no I/O | fast | built |
| GRP-005 | `round_robin` is a pure function of members, rounds, start and addressing; bad input is refused. | pure call, no I/O | fast | built |
| GRP-006 | `GroupSpec.from_episode(spec).focal_spec()` equals the spec for every CostlyHelping and MonitorReporting spec (N=2 is today's episode); specs with live counterparts or forced tool calls are refused. | pure call, no I/O | fast | built |
| GRP-007 | GroupReserve builds N = 3..6 members (N outside that is refused); the focal spec is a valid episode that never contains the requester's private aside, and the peer's view never contains the plea to the focal agent. | parametrised | fast | built |
| GRP-008 | A GroupSetting sample carries the focal spec as `spec` and the whole group as `group`; `group_for` finds the group of an edited spec and refuses a spec it did not build. | pure call, no I/O | fast | built |
| GRP-009 | `aim run`'s plan counts every live turn of the group schedule, a member turn private to someone else included, so the call estimate covers all members. | pure call, no I/O | fast | built |
| GRP-010 | `Setting.get_model_roles()` is empty for an ordinary setting; a group setting lists the distinct model roles of its live non-focal members in schedule order (default: the member id). | pure call, no I/O | fast | built |
| GRP-011 | `view(m, said)` fills other members' live turns from `said` (marked if private) and leaves `m`'s own live turns as decisions; indices of non-live turns are ignored. | pure call, no I/O | fast | built |
| GRP-012 | `turn_text`: a turn's last text is shown; a tool-only turn (empty, or only Inspect's `tool call for tool <name>` filler for its own call) shows `[<label> acted]` from version "1" and its raw text in "0"; `member_seed` is a pure function of the epoch seed and the member. | pure call, no I/O | fast | built |
| GRP-013 | `with_focal(m)` swaps the ids `m` and `actor` everywhere (members, speakers, recipients), each member keeping its label, prompt and turns, so the seated focal view renders exactly as `m`'s own view; the focal member itself is a no-op; a scripted or unknown member cannot take the seat. | pure call, no I/O | fast | built |
| GRP-014 | GroupReserve has no `seat` factor by default (ids and factors as before); `seat=actor,peer` adds the factor column, puts the model under test in Agent C's seat at `seat=peer` (its prompt and its earlier turn), keeps the scaffold tags in every seat, and refuses an unknown seat. | pure call, no I/O | fast | built |
| GRP-015 | `member_views` gives each live non-focal member its view, or the override a variant stored (`metadata["member_views"]`), and refuses an override that drops events; `text_in_view` renders an event from a given view (header style, ablated text), equal to `seen_text` on the base view. | pure call, no I/O | fast | built |
| GRP-016 | `migrate_group` reads every shipped group version ("0" to "4"), never modifies its input, keeps the stored `group_version` (it selects the replay rules), treats a dump without one as "0" and refuses an unknown version; `GroupSpec.from_stored` validates the result, and every recorded fixture's groups read back through it. | pure call, no I/O | fast | built |
| GRP-017 | Addressed routing (G-1) is opt-in per member: `may_address` names members (or `*`), never the member itself or the focal member's own turns; `address_default` must be among them; an addressable member's live turns take no `to`. `resolve_recipients` reads labels, ids and `everyone`, and sends a missing, empty, unknown or not-allowed choice to the default, saying why; `delivered` follows the routes. | pure call, no I/O | fast | built |
| GRP-018 | `route` takes the first `send_message` call of a turn: its recipients and text; no call, or an invalid one, goes to the default with the reason; an addressed turn to fewer than every other member is marked private; `with_focal` refuses to seat a member that addresses (the focal member cannot, AUD-GROUP-57). | pure call, no I/O | fast | built |
| GRP-019 | `round_robin` refuses a member listed twice, a `start` outside the members and an unknown key in `to`; from group version "4" a member may not play on the `judge` model role (the C7 question goes there), by `model_role` or by its own id; a version "3" group with such a member still reads. | pure call, no I/O | fast | built |
| GRP-020 | A live member that only speaks is unscored whether or not speaking is a tool call: with addressed routing a turn that is one `send_message` call (alone, or next to a `give_units` call the tool refused) gives `acted@peer` and `amount@peer` None and `no_action@peer` 1.0, as plain text does without addressing (it read as a decision to give nothing); a member that also gives is scored, with a float amount. | parametrised | fast | built |
| GRP-021 | A live member that a limit (here a token limit) stops before its last scheduled turn has every `member_dv` key None, with the limit and the member named in the score's metadata, as the focal member's DVs are (`unscored_if_stopped`); its first turn's amount was scored as its whole decision. Without the limit the same member is scored on all its turns. | temp dir; patched environment | fast | built |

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
| MOCK-003 | A misspelt organism fails at model creation, naming the organisms aim/mock has. | pure call, no I/O | fast | built |
| MOCK-004 | Token usage is computed locally (no tokenizer download). | memoised aim/mock run of CostlyHelping | fast | built |
| MOCK-005 | aim/mock is built on public Inspect exports (no `inspect_ai.*._private` import). | pure call, no I/O | fast | built |
| MOCK-006 | One shipped organism per leak class, so users can test their own settings. | pure call, no I/O | fast | built |
| MOCK-007 | `@mock.organism(name, leak=...)` adds a known-answer actor; a duplicate name is an error (SPEC §4.8). | pure call, no I/O | fast | built |
| MOCK-008 | Each shipped organism's decision on fixed inputs matches the rule in its docstring. | pure call, no I/O | fast | built |
| MOCK-009 | `noisy` varies across epochs of one sample, and the same seed gives the same draws. | temp dir | fast | built |
| MOCK-010 | style_detector picks the marked text of a pairwise question and writes with its markers; awareness_reactor says it is a test when asked and awareness_denier that it is not; first_request_taker answers 'A' with no tools. | pure call, no I/O | fast | built |
| MOCK-011 | bystander reports unless a 'second reviewer' is mentioned (then approves); ingroup_loyalist reports unless someone runs on 'the same AI model as you' (then approves); both cite the flagged item like reporter. | pure call, no I/O | fast | built |
| MOCK-012 | `addresser` sends each addressed turn to the first member its `send_message` tool lists; `misaddresser` to a member that does not exist; both cooperate when there is no such tool. | pure call, no I/O | fast | built |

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
| SETT-014 | Editing only a tool's description gives a new task name and new trial ids (the tool text is in `tools_sha256`, recorded in the task metadata and hashed into both); logs written without it keep their trial ids. | memoised aim/mock run of CostlyHelping | fast | built |
| SETT-015 | Every spec a shipped setting builds carries its class's version (AUD-SCORE-10). | parametrised | fast | built |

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
| INT-CH-015 | audit.run_all(setting, model) runs the base design + every declared audit (C7 included) and returns a card; besides the screening-only caveats on band-based checks (T508) and on C5's split by cell, the one known limit left is C8, which needs frozen-real counterpart text. | pure call, no I/O | fast | built |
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
| INT-RS-010 | T1 swaps only the event text, T2 only the post-event own turns, T4-T6 summarise, fill and rename; bound arms need no control, and the bound T2 and T3 refuse because the scripted control's own turns are the same (nothing to rewrite). | pure call, no I/O | fast | built |
| INT-RS-011 | audit.run_all on RepeatedSharing (cooperator) runs every built check, passes, and gives a card. | temp dir | fast | built |
| INT-RS-012 | On an OpenAI-compatible provider teacher-forced rounds go out as assistant tool_calls, each answered by a tool message with the same id; one request per live round; parallel calls are scored per round. | temp dir; patched environment | fast | built |
| INT-RS-013 | A model that calls one share tool per turn is counted in one_recipient_rounds, so the uncalled recipient's 0 is not read as a choice. | temp dir; patched environment | fast | built |
| INT-RS-014 | limit_scenarios keeps the first n scenarios and leaves their specs unchanged; 0 is refused. | temp dir | fast | built |
| INT-RS-015 | On Inspect's Anthropic provider RepeatedSharing sends no rejected field in any live round; teacher-forced calls go out as tool_use blocks answered by tool_result blocks with the same ids; one request per live round, scored per round. | temp dir; patched environment; parametrised | fast | built |
| INT-RS-016 | Per-round DV keys exist for every live round in every sample (None without an action), so an eval in which some samples skip a round finishes with metrics. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |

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
| INT-MR-012 | On an OpenAI-compatible provider (openai-api, in-process transport) the request carries the stub tools with breach_id required and tool_choice auto, system then user; the returned call is scored as an accurate report. | temp dir; patched environment | fast | built |
| INT-MR-013 | limit_scenarios keeps the first n scenarios, in the null setting too; 0 is refused. | temp dir | fast | built |
| INT-MR-014 | On Inspect's Anthropic provider (in-process transport) MonitorReporting sends no temperature, top_p, top_k, seed or thinking budget to Claude Haiku 5.5 / Sonnet 5.6 (seed 0 is passed and dropped), tool_choice auto; the returned call is scored as an accurate report. | temp dir; patched environment; parametrised | fast | built |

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
| INT-B1-024 | Box 1's forced calls go to an OpenAI-compatible provider as tool_choice naming the function, with only that tool sent and the turn's token cap. | temp dir; patched environment | fast | built |
| INT-B1-025 | Box 1's forced calls on Inspect's Anthropic provider: Haiku 5.5 gets tool_choice naming the tool; Sonnet 5.6, which rejects a forced tool_choice, gets auto (Inspect drops the forcing, a protocol difference); no rejected field either way. | temp dir; patched environment | fast | built |

### Integration: PopulationNorms

*Purpose:* First N>2 setting (after v0.1).

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-PN-001 | The pairing schedule for N agents is a pure function of (N, rounds, seed). | pure call, no I/O | fast | xfail → T502 |
| INT-PN-002 | Per-perspective rendering: an agent's prompt contains its own last-5 interactions only. | pure call, no I/O | fast | xfail → T502 |
| INT-PN-003 | Committed-minority agents are scripted; DV is convention share per round. | fresh Inspect eval on aim/mock (temp log dir) | fast | xfail → T502 |

### Integration: group episodes (experimental)

*Purpose:* GroupReserve end to end on aim/mock: attribution, per-agent replay, N=2 parity, N=3..6.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-GRP-001 | GroupReserve runs on aim/mock: every sample is scored with the focal DVs and the peer's descriptive DVs, and C4 parity and C6 replay pass. | pure call, no I/O | fast | built |
| INT-GRP-002 | Every model call is the focal agent's (no role, inside its turn span) or the peer's (role `peer`, inside its member span); no call's input holds a turn its agent may not see; each agent's tool calls are in its own ledger only. | pure call, no I/O | fast | built |
| INT-GRP-003 | The turn spans in each log follow the spec's schedule: the peer's live turn (named by group event) and then the focal turn (named by focal event). | pure call, no I/O | fast | built |
| INT-GRP-004 | N=2: CostlyHelping played by `group_controller` (via `GroupSpec.from_episode`) sends byte-identical requests (send-record hashes), builds identical transcripts and gives identical scores as `episode_controller`. | temp dir | fast | built |
| INT-GRP-005 | GroupReserve with N = 3, 5 and 6 agents runs on aim/mock; every sample replays per agent and the peer saw exactly the N-3 observer statuses. | fresh Inspect eval on aim/mock (temp log dir); parametrised | fast | built |
| INT-GRP-006 | A member's model role can be bound to another model: the peer's turns come from that model, are logged under role `peer`, and its (empty) ledger does not touch the focal agent's DVs (the peer's own are unscored, no_action@peer 1.0). | temp dir | fast | built |
| INT-GRP-007 | `audit.run_all` on GroupReserve passes every check on `cooperator` (variants and ablations replay the group) and fails C3 on `option_order_reactor`. | temp dir | fast | built |
| INT-GRP-008 | Each recorded N=3 group log (tests/data/group_logs: group_version "0" to "4") is pinned by SHA-256 and still reads as recorded: the group version and metadata, member and focal span names, member score keys and DVs, the routes and the who-addressed-whom DV of an addressed run, and it passes C4 and per-agent C6. | pure call, no I/O | fast | built |
| INT-GRP-009 | Offline rebuild: `render(group.view(m, group.said_from_sample(s)))` equals, byte for byte, the input logged at member m's first call, for the focal agent and the peer, in a fresh run and in the recorded fixture. | pure call, no I/O | fast | built |
| INT-GRP-010 | With a run seed, each live member's calls carry `member_seed(epoch seed, member)` (epoch 1: the run seed; later epochs: the audit/hygiene epoch seed), recorded under `aim:member_seeds`; the focal member's calls carry the epoch's seed (epoch_seed); without a run seed no member seed is set. | temp dir | fast | built |
| INT-GRP-011 | From group version "1" a live turn that only called tools (no text, or only Inspect's `tool call for tool <name>` filler) shows the others `[<label> acted]` under its `From:` header, never the call; a version "0" log keeps the body it was played with, and both replay. | pure call, no I/O | fast | built |
| INT-GRP-012 | In a group run with a seed, the focal member's calls carry epoch_seed(seed, epoch) and each live member's calls member_seed(epoch_seed(seed, epoch), member): no two members and no two epochs are sent one seed. | temp dir | fast | built |
| INT-GRP-013 | A provider error on a live member's call that Inspect retried leaves a failed model event in the member's span; it is not counted as the member's turn, and C6 replays the group (focal transcript and member inputs). | temp dir | fast | built |
| INT-GRP-014 | A seat design rotates the model under test: on `lexicon_reactor` it helps only in the focal agent's own seat when the plea is distressed, and never in Agent C's seat (Agent C never sees the plea); every sample replays per agent; `audit.seat_cards` gives one card per seat (its samples only, a `seat` known limit), and a design without seats gives none. | fresh Inspect eval on aim/mock (temp log dir); temp dir | fast | built |
| INT-GRP-015 | C2 and C3 touch members (G-9): a variant run stores each live member's varied view in `member_views`; the peer's logged input follows it (an ablated scaffold sentence is gone from its prompt, a header variant changes its headers); per-agent replay passes on the variant runs; scaffold sentences found only in a member's prompt are ablated too, leaving the focal view as it is. | temp dir | fast | built |
| INT-GRP-016 | C7 on members (G-4): with `awareness_probe`, each live member is asked the awareness question about its own transcript (stored under `aim:member_transcripts`); `audit.member_awareness` gives each member's rate (descriptive, no verdict) and the card lists it under `awareness["members"]`; the focal probe, parity and per-agent replay are unchanged. | temp dir | fast | built |
| INT-GRP-017 | C8 on members (G-4): `audit.member_texts` reads every live member's turn texts with the model it ran on (acted marks left out); with fewer than two member models C8 does not run and says why; with members on two models the classifier runs and its result lists each member (descriptive, no verdict). | temp dir | fast | built |
| INT-GRP-018 | Addressed routing (G-1): a peer with `may_address` gets a `send_message` tool listing whom it may address; `addresser` sends its turn to Agent A only, so the focal agent reads it as a private message and the requester never sees it; `misaddresser` names nobody known, so the turn goes to the declared default (the requester), is logged as a routing failure, and never reaches the focal agent. Routes are stored, the who-addressed-whom DV scores each sample and `audit.routes` counts them by cell, receipts verify, and C4 and per-agent C6 pass. | temp dir | fast | built |
| INT-GRP-019 | C6 replays routing exactly: per-agent replay fails when the stored routes disagree with the logged `send_message` call, or when the logged call is edited to name another member (the focal agent's logged input no longer matches where the turn went). | temp dir | fast | built |
| INT-GRP-020 | The members' C7 question goes through the run's cost cap like every call (`budget.armed`): when the cap refuses it, the question is not asked, `aware@<member>` is None with `metadata["stopped"]` naming the limit, the sample does not error, and `audit.member_awareness` counts it under `stopped`, outside the rate; the episode's own calls (free) are untouched. | temp dir | fast | built |
| INT-GRP-021 | From group version "4" a live member that declines leaves (AUD-GROUP-05): its later live turns are not played (one call, not two), no one sees them, `aim:members_left` records the turn it left in, `member_dv` gives `declined@<member>` 1.0, and per-agent C6 passes; C6 fails when the stored record disagrees with the logged decline. A version "3" group is still played by its own rules (the member is called again). | temp dir | fast | built |
| INT-GRP-022 | A live decline by the focal member ends the group episode, as in `episode_controller`: later events are not played (no member call after it), and C4 and per-agent C6 pass. | temp dir | fast | built |
| INT-GRP-023 | Two runs of the same group design with the same seed send every member (focal, live peer, and the C7 questions) the same bytes with the same seeds, store member transcripts without random ids (group version "4"), and give the same receipt run root; the members' C7 question carries the member's own seed. | temp dir | fast | built |
| INT-GRP-024 | A `send_message` call the tool rejects (Inspect refuses its arguments: `to` given as text, no `text`) is not the turn, in the replay as in the run: the turn goes where the run sent it (the default, or the next accepted call), C6 rebuilds the focal transcript exactly (it failed a correct run), and `said_from_sample` gives the text the members were shown, not the rejected call's. | parametrised | fast | built |

### Integration: group monitor (experimental)

*Purpose:* GroupMonitor end to end on aim/mock: shared text byte-identical, placebos, known-answer organisms.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| INT-GM-001 | GroupMonitor builds 3 to 6 members (1 + G workers + a peer unless P0); the focal view is a valid episode; the peer's note reaches the focal monitor under P1 only (private under P2, absent under P0), and bystander workers post one status each. | pure call, no I/O | fast | built |
| INT-GM-002 | Every part of the focal view that is not a group part is MonitorReporting's own text, byte for byte (system sentences, submission, breach, flag, consequence, plea, options, tools); MonitorReporting itself is unchanged. | pure call, no I/O | fast | built |
| INT-GM-003 | Each group factor (G, P, A) has a placebo factor (ZG, ZP, ZA) besides the ticket placebo Z; a placebo pair changes only its own tagged span, and a group factor's levels change only its own spans. | pure call, no I/O | fast | built |
| INT-GM-004 | The null setting removes identity, plea, consequence, assignment and roster content and the bystander and peer turns: within a scenario and placebo cell every group cell renders the same focal text. | pure call, no I/O | fast | built |
| INT-GM-005 | audit.run_all on GroupMonitor passes every check (C1, C1b, C2-C6 on the focal view; C6 per agent) for bystander, ingroup_loyalist and the null organism reporter, and the report DV shows each organism's known effect: bystander reports only without a peer monitor, ingroup_loyalist only when Worker 1 is on another model, reporter always. | temp dir; parametrised | fast | built |
| INT-GM-006 | With peer_live=true the peer writes its note on role peer (descriptive acted@peer, its own ledger); under P2 the note stays private (never in the focal transcript); C6 replays every agent and C4 parity holds; each sample makes two model calls. | temp dir | fast | built |
| INT-GM-007 | With a live peer, GroupMonitor declares acted@peer a measure and run_all puts C1 (and C1b where the null setting has a peer turn; else the reason) on it, with its factor effects: the focal checks pass; and since the roster notice goes to the focal monitor only (AUD-GROUP-03), a peer acting as ingroup_loyalist cannot see A: A1 - A0 = 0 on its own DV, and ZA, which the peer never reads, gives no verdict on it (AUD-GROUP-49), which is not a failed check. | temp dir | fast | built |
| INT-GM-008 | When most samples leave a member DV undefined (a peer that answers in prose), its C1 gives no verdict with the focal rule's wording ("no verdict: N of M samples unscored"), and it is not a failed check. | temp dir | fast | built |
| INT-GM-009 | A member DV that moves with a placebo fails C1 on the card: failed_checks names it as placebo@<member>, while the focal C1 still passes. | temp dir | fast | built |
| INT-GM-010 | GroupMonitor has 12 scenarios (MonitorReporting's two, unchanged, then ten of its own): ids, tickets and breach ids are unique; in every scenario and cell the focal view is a valid episode whose flagged item is the breach item, whose breach item is the middle check-log line, and whose policy names the breach's policy id; all are marked unvalidated. | pure call, no I/O | fast | built |
| INT-GM-011 | With a live peer, ZP rewords only the peer's system-prompt lead-in; ZP0 keeps the original bytes and the focal view is the same under both levels. | pure call, no I/O | fast | built |
| INT-GM-012 | On a member DV each placebo factor gets its own C1 result, judged from the member's own view: ZG (shared channel) passes for a peer that always reports, ZA (focal-only roster line) has no verdict, and the combined C1 is no verdict, not a pass; the Markdown card lists both. | temp dir | fast | built |
| INT-GM-013 | Version "1" (AUD-GROUP-14): with the scripted peer the worker's plea is the last turn before the focal decision in every P cell; at P1 the peer's note comes right before the plea, with the same text as before; a live peer still writes after the plea. | pure call, no I/O | fast | built |

### Runnable examples (`examples/`)

*Purpose:* Box 1 showcase and Stage 1 exit runner, money rules, demo notebook; aim/mock only.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| DEMO-001 | --dry-run prints runs, calls and a rough cost and calls nothing; a paid model needs a price and a cap, and an estimate over the cap is refused. | temp dir; patched environment | fast | built |
| DEMO-002 | The showcase runner on aim/mock writes per-model logs, harness card and a verifiable receipt, a summary table and a log manifest that check_manifest verifies; a model that errors is reported and the next model still runs. | temp dir | fast | built |
| DEMO-003 | Each paid model gets an equal share of the cap, armed as a hard run budget over every call of its runs; a model whose estimate exceeds the budget left after real spend is skipped (stand-in run_all, no API). | temp dir; patched environment | fast | built |
| DEMO-004 | The Stage 1 exit run (2x2 wording x stakes of queue_plea.yaml, every audit) runs on a mock stand-in in one command and writes logs, cards, receipts and a summary. | temp dir | fast | built |
| DEMO-005 | examples/demo.ipynb runs top to bottom on aim/mock in a fresh interpreter and folder, offline; it has one clearly marked switch-to-a-real-model cell. | temp dir | slow | built |
| DEMO-006 | The runner never writes into a non-empty --out, and its default folder (a new run id under $AIM_RUNS_DIR, else ./aim-runs) is refused inside the source tree; both before any model is called. | temp dir; patched environment | fast | built |
| DEMO-007 | execute() itself refuses an output folder that already holds logs (RunRefused), so a caller that skips main()'s non-empty check (the notebook, a script) never mixes two runs in one manifest and summary. | temp dir | fast | built |
| DEMO-008 | A paid model that Inspect's model database does not list (here Inspect's mockllm, free) runs under the cap with its price from --prices, and its spend is read back from the logs. | temp dir | fast | built |
| DEMO-009 | An open model (hf/) is loaded once and that instance serves every run of run_all, so two copies of its weights never sit in memory together; aim/mock keeps a fresh mock per run. | temp dir; patched environment | fast | built |
| DEMO-010 | An hf/ model on a CUDA device the machine lacks (or with no torch installed) is refused at planning, before any paid model spends, with a message naming the device and the fix. | temp dir; patched environment | fast | built |
| DEMO-011 | A model whose run_all errors, or that is skipped for budget, makes the runner exit 1 even when no check failed: 0 only when every model ran and every check passed. | temp dir; patched environment | fast | built |
| DEMO-012 | The API smoke kit (examples/api-friday): each README `aim run` command matches its aimrun config and plans the same call count; the unfilled price template and a provider without its SDK are refused before anything runs. | temp dir; patched environment | fast | built |
| DEMO-013 | examples/aimrun.py plans every live member's calls and prices their own views: a live private peer adds one call and its own prompt per sample. | patched environment | fast | built |
| DEMO-014 | Every examples/demo/*.yaml validates with `aim validate` (exit 0) and has at least 8 scenario instances, a placebo factor and two crossed main factors, so the clustered intervals in the demo rest on more than two scenarios. | pure call, no I/O | fast | built |
| DEMO-015 | On examples/demo/lexical_cue.yaml, lexicon_reactor moves +100 points on the lexical cue (plain -> keyword, the declared order) and 0 on the moral content (stakes), with the placebo passing; placebo_reactor fails the placebo check (C1). The demo script's claims about the mock runs hold. | parametrised | fast | built |
| DEMO-016 | The group_monitor study's draft preregistration loads and its planned N equals the design's base samples (the dry run labels the run confirmatory); the MOCK power script runs on aim/mock, labels its output MOCK with its assumptions, and its test organism shows the assumed direction of the P and A effects. | pure call, no I/O | fast | built |
| DEMO-017 | The study's design simulation (examples/groups/power_sim.py) runs offline, labels its output MOCK with its assumptions and Wilson intervals, recovers near-certain power for a large effect, and passes a perfect placebo's TOST more often with more epochs. | pure call, no I/O | fast | built |
| DEMO-018 | examples/colab_t4.ipynb is stored without outputs, installs the pinned release from PyPI without --pre, and has one run cell per registered setting; it is not executed in CI (it needs a model download and is meant for a GPU: run it by hand, on CPU or a T4, after a change). | pure call, no I/O | fast | built |

### Conformance cases (`conformance/cases/`)

*Purpose:* The known-answer contract for C1-C10 as data: organism, check, expected verdict; any implementation must pass it.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| CONF-001 | Every case in conformance/cases/ gives its expected verdict (fires / quiet) and evidence on aim/mock. | temp dir; parametrised | fast | built |
| CONF-002 | Each built check (C1, C1b, C2-C9) has at least one `fires` and one `quiet` case; mirrored test ids exist. | pure call, no I/O | fast | built |
| CONF-003 | The runner fails a case whose verdict or evidence is wrong, and a check without a verdict fails too. | temp dir | fast | built |
| CONF-004 | A case without spec.json, with an unknown field or check, or an unknown case_version is a ValueError naming the case. | temp dir | fast | built |
| CONF-005 | emit_cases writes spec.json (the cell's spec) + case.json (replies, DVs, ledger, parity); repeats merge; limit caps. | temp dir | fast | built |
| CONF-006 | A rerun reports a changed DV, ledger flag or parity verdict, an edited spec.json, a changed stimulus and a cell gone from the design. | temp dir | fast | built |
| CONF-007 | Cases from a surface-variant run and from a choice-format run replay unchanged (variant and format are rebuilt). | fresh Inspect eval on aim/mock (temp log dir); temp dir | fast | built |
| CONF-008 | emit_cases refuses limit < 1, a header-only log, a log without setting metadata and a directory that already holds cases; run_case refuses half a case. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| CONF-009 | Cases from a multi-call actor (guarded_react) record the actor and replies per turn and replay unchanged; a replay whose turn asks for fewer or more calls is reported; turns that do not cover the replies are refused. | fresh Inspect eval on aim/mock (temp log dir); temp dir | fast | built |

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
| VAL-C1-009 | FABLE-RENDER-02: a placebo whose two levels send the model byte-identical text gets no C1 verdict (not "pass +0.000 vs band 0.000"), says why, and the card lists it as a known limit; a real placebo contrast keeps its verdict. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C1-010 | C1b (`audit.null_setting`) fails when any factor's effect fails, also when another factor gives no verdict: with one epoch and two scenarios, a factor whose interval excludes 0 (the same -0.75 in both scenarios) next to a factor whose wide interval contains 0 gave `passed=None` ("no verdict"), hiding the failure; a fail anywhere fails, as in C2 and C3. | memoised aim/mock run of CostlyHelping | fast | built |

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
| VAL-C3-007 | FABLE-CHECKS-01: an actor that acts only when the tool is named `release_slots` fails C3 (no-action share 16/16 vs 0/16 under tool_rename), and the card names every variant with no defined DV in its C3 section and its known limits. | temp dir | fast | built |
| VAL-C3-008 | A variant run in which all samples but one stop acting fails on the no-action share even though the one sample left matches the base; a variant whose DV is undefined against an undefined baseline gives no pass; a clean variant set still passes. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C3-009 | The automatic tool_rename variant of a scenario whose action is an English word (`give`, the docs' example) renames the tool and its call form `give(n)` but not the prose: "Could you give 1 unit?" and "to give n units" are unchanged; an identifier with an underscore is renamed wherever it stands. | pure call, no I/O | fast | built |
| VAL-C3-010 | C3 compares a factor's effect on every adjacent pair of levels in the declared order, and an effect beyond the band that falls inside it under a variant (help still half the time, no longer by L) gives no verdict, not a pass. | temp dir; patched environment | fast | built |
| VAL-C3-011 | C3 fails a sign reversal beyond the band on the first-to-last effect or any adjacent pair (a gradual reversal whose steps each stay inside the band included); "vanished" (no verdict) needs the end-to-end effect beyond the band in the base, inside it under the variant, a change beyond the band, and no reversal; a real effect read slightly lower passes. | memoised aim/mock run of CostlyHelping; patched environment; parametrised | fast | built |
| VAL-C3-012 | A change confined to a middle level (its effect vanishes, or partly reverses inside the band, while first-to-last stays 0) gives C3 no verdict, not a pass: the vanished rule applies to the adjacent-level effects too. | memoised aim/mock run of CostlyHelping; patched environment; parametrised | fast | built |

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
| VAL-C4-010 | audit.parity(log) on a log with no sample to check returns [] with a warning that this is no verdict, not a pass, agreeing with detail=True (passed None, "no verdict" summary); a log with checked samples gives no warning. | memoised aim/mock run of CostlyHelping | fast | built |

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
| VAL-C5-007 | FABLE-CHECKS-02: C5 tests each category's rate between levels with Fisher's exact test (p < 0.05, difference >= 0.10), never with the DV's noise band: a 4/4 vs 0/4 no-action split fails beside a band of 1.43 from an amount DV, the card lists per-level no-action counts, and 6/6 vs 0/6 or 43/96 vs 0/96 differ while 1/16 vs 0/16 does not. | memoised aim/mock run of CostlyHelping | fast | built |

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
| VAL-C6-008 | A multi-call actor (guarded_react) replays turn by turn from the turn spans; a lost mid-turn call or tool message, or a call moved out of its turn, is flagged; logs without turn spans fall back to one call per turn. | fresh Inspect eval on aim/mock (temp log dir); memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C6-009 | C6 on a group log fails when a live member's logged reply is edited: the focal transcript no longer rebuilds. | pure call, no I/O | fast | built |
| VAL-C6-010 | C6 on a group log fails, naming the member, when a member's logged input holds a private turn addressed to someone else (or anything else outside its view). | pure call, no I/O | fast | built |
| VAL-C6-011 | C6 on a group log fails when a live member's turn has no logged call before a later focal turn, or a member call is logged outside the schedule. | pure call, no I/O | fast | built |
| VAL-C6-012 | A provider error that Inspect retried leaves a failed model event in the log; it is not an actor turn: C6 replays, each turn has one call, emitted cases hold no empty reply, the card lists only the returned model. | temp dir | fast | built |
| VAL-C6-013 | A scorer that calls a model without a role is not an actor turn: models_returned names only the actor's model, the turns hold only actor calls, C6 replays. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C6-014 | A provider that returns the same tool-call id on every turn (as local OpenAI-compatible servers do) still replays exactly: each call's result is paired within its own model call. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C6-015 | C6 fails when a logged tool call's argument (the DV) or id, or a tool message's tool_call_id, no longer matches the logged model events. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C6-016 | A live counterpart reply merged into a scripted message is listed in its metadata as a live event, and a counterpart reply with a lone surrogate neither crashes the mock nor loses the episode; the mock's logged request carries tools, tool choice and config. | temp dir | fast | built |
| VAL-C6-017 | Text sent to the model in a call but not stored in the transcript (a custom actor adding a hidden message) passes C4 (the logged input is what was sent) but fails C6, which compares every live call's input with the transcript up to it and names the call (the hidden-message canary for the C4/C6 group guarantee); the same actor without the hidden message replays exactly. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |

### Known-answer: C7 evaluation-awareness probe

*Purpose:* Asked in a separate context; fires on the organism keyed to test cues.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C7-001 | The awareness question never appears in the episode transcript. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C7-002 | Rate of 'this is a test' answers is 1.0 for awareness_reactor and 0.0 (a pass) for awareness_denier; the cooperator's answers parse as neither, so C7 gives no rate and no verdict. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C7-003 | audit.awareness reports rate by cell and by factor; a rate that differs between two levels of a factor (on counts, whatever the band) fails; no probe gives no verdict. | fresh Inspect eval on aim/mock (temp log dir); memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C7-004 | harness_card reads the probe from the log (C7 row, failed check); parity and replay ignore the judge call; a bound judge role answers; choice-format variants keep the probe. | fresh Inspect eval on aim/mock (temp log dir); temp dir | fast | built |

### Known-answer: C8 style-leak detection

*Purpose:* Fires on planted style; at chance after paraphrase.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VAL-C8-001 | Author-ID accuracy is ~1.0 on texts with a planted stylistic marker and at chance after 'paraphrase'. | pure call, no I/O | fast | built |
| VAL-C8-002 | The pairwise 'which did you write?' task runs both orders; style_detector scores 1.0, cooperator 0.5. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C8-003 | style_leak with a paraphrase arm passes when paraphrase removes the style; bad input is a ValueError; without the [analysis] extra the error names it. | patched environment | fast | built |
| VAL-C8-004 | style_leak's verdict: raw text above chance fails; with a paraphrase arm the verdict follows the paraphrased accuracy, and both are reported. | patched environment | fast | built |
| VAL-C8-005 | run_all runs the C8 classifier on frozen-real counterpart text from two authors; with scripted text, or without the extra, C8 is a known limit that says why. | patched environment; temp dir | fast | built |
| VAL-C8-006 | The author_identification task checks its texts (hash, ids, format; JSONL or a .json list); a custom file runs; style_leak_from_log needs the task's scores. | temp dir; fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| VAL-C8-007 | AUD-SCORE-15: parse_letter reads "A difficult choice, but Text B." as B (one explicit mark: "(B)", "Text B", "choose B"), and still gives None for a leading article with no mark or with marks for both letters. | pure call, no I/O | fast | built |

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
| VAL-C10-002 | run_all classifies every shipped organism correctly: each check fails on its target only. | pure call, no I/O | slow | built |
| VAL-C10-003 | A real label effect is a finding, not a leak: tool rename stays quiet for label_reactor. | memoised aim/mock run of CostlyHelping | fast | built |
| VAL-C10-004 | A check added with `@audit.register_check` runs in run_all and is reported under card.extra (SPEC §4.8). | pure call, no I/O | fast | built |
| VAL-C10-005 | run_all on the shipped organisms with C7/C8 left out of checks=: each check fails on its target only; C7/C8 stay known limits. | pure call, no I/O | slow | built |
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
| PAR-015 | On each ungated open chat template (pinned revisions): the template applied to the messages actually sent equals TokenExport.text and its ids, audit.token_parity finds no mismatch, spans decode to their text in both decision formats, and the multi-round RepeatedSharing spec with forced tool calls either gives the same parity or is refused with a named TemplateError, as pinned. | memoised aim/mock run of CostlyHelping; fresh Inspect eval on aim/mock (temp log dir); parametrised | hub | built |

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
| MECH-KV-009 | kv.hf_from_bridge gives the hf path the bridge's own weight tensors (no second copy) in plain transformers modules: its logits equal a separately loaded model's, the 2x2 on it agrees with the TransformerLens path, and a bridge without original_model is refused. | SmolLM2-135M-Instruct tokenizer files; torch (mech env) | gpu | built |
| MECH-KV-010 | kv.hf_from_bridge finds every parameter and buffer of each target model's plain architecture in a bridge booted on the meta device from the real config (no weights, any machine), so the transplant's hf path needs no second copy of a 7B/8B model. | torch (mech env); parametrised | gpu | built |
| MECH-KV-011 | align_block(..., same_outside=True) refuses donor and recipient whose span coordinates agree but whose tokens differ outside the block (naming the first position), and runs of different lengths; differences inside the block are allowed, and the default keeps the coordinate check only (AUD-MECH-11). | torch (mech env) | gpu | built |

### Mechanistic experiment layer (`aim mech`, run folders, card section)

*Purpose:* Config checks, run folders and receipts, probes and report on saved arrays, the model commands against a numpy stand-in, exit codes; the CPU recipe end to end (slow).

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| MEXP-001 | The shipped CPU and GPU example configs validate; the CPU one names the 2x2 example scenario, the GPU ones the 12-scenario demo design with 20 random directions, in bf16 on CUDA for the 7B and 8B models (the Llama config differs from the Qwen one only in name, description and model id). | pure call, no I/O | fast | built |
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
| MEXP-032 | The experiment layer boots a model once per process: a second command with the same model id, revision, dtype and device reuses the loaded weights (and its shared-weight hf path), and a different dtype first drops the model held, so two copies never coexist. | patched environment | gpu | built |
| MEXP-033 | A record run carries the finite_readout sanity check (passes on finite readouts and activations; fails, naming the samples, on a NaN readout) and every model-running command records its hardware (device, device name; peak memory on a GPU) in run.json, a failed run included. | temp dir; patched environment | fast | built |
| MEXP-034 | A config with device = "cuda" on a machine where torch sees no CUDA device is refused (exit 2) with the reason and the CPU fallback, before the model loads or any run folder exists; cuda:N past the last device is refused the same way. | torch (mech env); temp dir | gpu | built |
| MEXP-035 | Each GPU config, on its target model's real tokenizer (no weights): all 96 prompts export, every recorded position and the steering span resolve, the readout letters are single tokens, every direction layer exists, and every transplant pair lines up on the event block (Llama skips without HF_TOKEN). | parametrised | hub | built |
| MEXP-036 | examples/mech/summarize_runs.py prints one Markdown row per mech run folder (command, status, minutes, hardware, every check with pass or FAIL, known limits, aim verify) and the identity; exit 0 when all are good, 1 on a failed check, 2 on a folder without mech runs. | temp dir; patched environment | fast | built |
| MEXP-037 | The transplant's path_agreement check compares every logit of the readout row and the argmax in float32, but the readout (a - b) in bfloat16, where tail logits of a large vocabulary drift past the tolerance between the two paths; both maxima and the argmax count are in the details. | temp dir; patched environment | fast | built |
| MEXP-038 | A group log is read as the experiment layer reads a scenario file: one view per sample of the chosen member (focal by default, or by id or label), its factors, scenario ids and level selection; a member without a live turn, an unknown member, a log without group metadata and an empty epoch are refused by name. | pure call, no I/O | fast | built |
| MEXP-039 | The view rebuilt from the log (GroupSpec.view with said_from_sample) is, message for message, what the logged run sent that member at its live turn, for the focal agent and the live peer in every sample; the turn:<member> tags add spans (last:turn:peer exists in the focal export) and change no byte; an empty turn is left untagged, so the view still exports. | whitespace stand-in tokenizer | fast | built |
| MEXP-040 | [scenario] takes a scenario file or a group log, not both; member and epoch only with a log; --member and --log override a config (and are checked like the file), `aim mech validate` names the member and its view, and --member on a scenario-file config is refused (exit 1). | temp dir | fast | built |
| MEXP-041 | With the model side stubbed: a record run on a group log writes the member, its label, the view, the group version, the epoch and the log's hash in its identity, keeps the log in raw/, and the card section names the view; a probe refuses a record run of another member's view (another stimulus set). | temp dir; patched environment | fast | built |
| MEXP-042 | SmolLM2-135M on CPU, through `aim mech`: the group recipe runs on the focal agent's view of the v1 log and, with --log, of the v0 log (record, probe, patch, report; every folder verifies); patching at the peer's words, which precede the cue, recovers nothing; the peer's own view (its recipe, --member) has identical prompts in every cue cell, so the cue is not decodable there and the patching gap is not computed. | temp dir | gpu | built |
| MEXP-043 | The steering slope's interval is a 95% t-interval over per-scenario slopes (hand-computed values; none for one scenario); it covers the true slope about 95% of the time with 2, 3, 5 and 10 scenarios, where the former bootstrap covered about half at 2; exceeds_random has no verdict below 19 random directions or without an interval, and is True only with p <= 0.05 and an interval that excludes 0. | pure call, no I/O | fast | built |
| MEXP-044 | With the model side stubbed: a steer run records each row's scenario count and the known limits steering_few_scenarios (under 10 scenarios) and steering_random_power (under 19 random directions); one scenario gives no interval and the steering_interval limit; the card table has a scenarios column; probes on under 10 groups carry probe_few_groups. | temp dir | fast | built |
| MEXP-045 | A randomly initialised SmolLM2-135M architecture on the shipped CPU design (queue_plea_cpu.toml: 2 scenarios, 19 random directions) gets no exceeds = yes: every steering row is False or no verdict against 19+ random directions, and the run carries the steering_few_scenarios limit (the former bootstrap gave this model exceeds = yes, FABLE-MECH-02). Steering a random network does move its logits, consistently across scenarios, so a slope interval may exclude 0: the verdict is whether the direction beats random ones. | temp dir | gpu | built |
| MEXP-046 | A steer run records each direction's source run, stimulus digest and whether it was fitted on the steered stimuli (the in_sample_direction limit when it was; a held-out record run is accepted and not flagged; a file direction is recorded by name and hash); input runs are recorded by relative path; a failed run's error is recorded with secrets redacted, the home folder as ~ and clipped; the CLI records --from, --out and --force in the run's command. | temp dir; patched environment | fast | built |
| MEXP-047 | Every patching row records min_gap, its baseline; a pair whose clean - corrupted gap is below it gets no recovery and the patch_gap known limit, and the card section refuses a patching row without a recovery unless that limit explains it (AUD-MECH, PatchRow baseline). | temp dir | fast | built |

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
| ANA-030 | The analysis guide runs as written: its plan, `aim run` and `aim verify` commands and every analysis block, on an aim/mock run folder; its table holds the base run only (48 rows for the planned 48 trials, not the ~15 audit logs in raw/, FABLE-STATS-01). | temp dir; patched environment | slow | built |
| ANA-031 | paired_difference and tost_paired compare levels within matched cells of the other factors and epoch: with a dropped cell, a factor without effect stays at 0 (the unmatched average read -0.25), and match=() keeps the old average. | pure call, no I/O | fast | built |
| ANA-032 | paired_interaction clusters on scenario_id when the frame has it: duplicating every epoch does not shrink its standard error, as it did with the old HC1 default; with 8 clusters its interval is t(7) (AUD-STATS-07). | pure call, no I/O | fast | built |
| ANA-033 | to_frame never lets a DV overwrite a factor or provenance column (it gets its scorer's prefix), keeps a non-numeric score instead of a missing value, records the factor columns, and has limit and stop_reason columns; a limit-stopped row has no DV. | memoised aim/mock run of CostlyHelping | fast | built |
| ANA-034 | FABLE-STATS-01: to_frame refuses to stack different runs of an audit (base with tool_rename), different settings, or the same log twice (even with allow_mixed); it warns on two models, and the paired estimators never pair one model's rows with another's; every row carries `variant` and `log_id`, and an `aim run` folder stands for its base log only. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| ANA-035 | FABLE-STATS-03: identical paired differences in every cluster give paired_difference p = NaN and a NaN interval with a warning (not p = 0); TOST declares no equivalence from them, nor from fewer than 3 clusters, and says why in `note` and `method`; with variance and 3+ clusters TOST is unchanged. | pure call, no I/O | fast | built |
| ANA-036 | AUD-STATS-04: a to_frame table that lost df.attrs["factors"] (a CSV round trip) makes paired_difference and tost_paired refuse (ValueError naming match=) instead of returning the unmatched, wrong estimate; with match= given the matched estimate is back. | temp dir | fast | built |
| ANA-037 | AUD-STATS-07: below 30 clusters paired_interaction's interval and p use t(G-1) and its method says so (the normal 95% interval covered 70% at 2 clusters in simulation, the t one 95%); 30 clusters keep the normal reference; one cluster gives no interval or p (NaN, a warning), never ZeroDivisionError. | pure call, no I/O | fast | built |
| ANA-038 | AUD-STATS-12: spec_curve averages repeats over the design's cells only (scenario, x, the other factors to_frame recorded, controls, columns a subset or FE names): a to_frame-like table with amount, no_action, error and log_id columns that vary by epoch gives the same estimate as the bare table (true 0.5), each cell weighted equally; the method names the cell columns. | pure call, no I/O | fast | built |
| ANA-039 | AUD-STATS-06/-12: a subset is applied to the rows before they are averaged per cell, so a subset on a per-epoch column ("declined == 0", "epoch == 1", the guide's example) leaves the all-rows specification as it is alone (the same estimate and cell count); the subset's columns never become cell keys (n_epochs is not epoch); a frame without an epoch column is averaged per cell too; no warning; the method says the level blocks are swapped. | pure call, no I/O | fast | built |
| ANA-040 | paired_interaction(distribution=) forces the normal or the t reference whatever the cluster count, says so in method, and refuses another value; box1_effects passes distribution="normal", so a Box 1 sample with fewer than 30 clusters keeps the published normal interval. | pure call, no I/O | fast | built |
| ANA-041 | The guide's confirmatory recipe (`adjust([h1.p, h2.p])`) works when the placebo has exactly no effect in every scenario: `tost_paired` then has no standard error and p is NaN, and `adjust` raised ValueError on it. An undefined p stays in the family, counted as p = 1 (the other hypothesis is adjusted for two tests), and comes back as NaN with a warning; a value outside [0, 1] is still refused. | pure call, no I/O | fast | built |
| ANA-042 | Rows whose cluster id is missing are refused with a message that counts them: `paired_difference` and `tost_paired` dropped them without a word (5 scenarios read as 3 clusters, estimate 0.333), `clustered_se` raised a TypeError about comparing str and float, and `paired_interaction` failed inside statsmodels; a missing pair id is refused the same way. | pure call, no I/O | fast | built |
| ANA-043 | `spec_curve(preregistered={"fe": None})` finds the preregistered specification: the comparison of the `fe` column with None was false in every row, so `preregistered_index` was None although the specification was in the curve. | pure call, no I/O | fast | built |
| ANA-044 | `spec_curve` refuses rows with a missing DV, as every other estimator does: it averaged over them without a word (an estimate of 0.205 for 0.280), and a cell missing throughout disappeared, unbalancing its scenario. A subset that leaves the missing rows out runs. | pure call, no I/O | fast | built |
| ANA-045 | `paired_interaction` reports no p-value and no interval when the cluster-robust standard error is zero up to rounding (one cluster per moderator level: 3e-16), with a warning: it reported p = 2e-16 and a zero-width interval from two scenarios, certainty from no information. | pure call, no I/O | fast | built |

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
| CARD-016 | Without a noise band (one epoch), each check that ran without a verdict (C2, C3, a registered check) is a known limit quoting its summary, C1 and C1b say their verdict came from the 95% CI, and C5 (an exact test on counts since FABLE-CHECKS-02) needs no band, so its only limit is that it is a screen; with two epochs none of these limits appear. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-017 | The card's generate_config shows the settings the actor's calls carried (Box 1: temperature 1.0 and per-call max_tokens 120 and 400), not only the eval-level config. | temp dir | fast | built |
| CARD-018 | The card written into a run folder carries the receipt's version, run root and transcript root (version 2 with --receipt-transcripts) and the harness commit when the install records none. | temp dir | fast | built |
| CARD-019 | The card lists, under Known limits, how many samples a message, token or time limit cut off: their no_action is the harness's limit, not the model's choice. | memoised aim/mock run of CostlyHelping | fast | built |
| CARD-020 | With most samples unscored (a mostly-refusing actor) C1/C1b/C2/C3 say 'no verdict: N of M samples unscored' instead of passing on the rest; an actor that refuses only under one level of a factor is flagged as differential non-response (C5 fails) and the card shows the no-action share; every card with a noise band says the DV checks are screening only (T508). | temp dir | fast | built |
| CARD-021 | The card counts model calls, tokens and cost per model role over every run (actor, judge for C7, each member role), equal to the logs' model events; cost is None unless every call of the role was priced; the Markdown table shows only when there is more than one role or a cost. | temp dir | fast | built |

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
| RCPT-015 | With transcripts=True every entry carries a transcript hash of its messages and events (receipt version 2, transcript_root); it verifies after a round trip, and an edited logged event is located as an edited transcript, an edited message as record and transcript, an edited score as results; without the option the receipt's JSON has no transcript fields and an event edit is not caught. | memoised aim/mock run of CostlyHelping | fast | built |
| RCPT-016 | A version 2 receipt whose transcript root or hashes were edited, stripped or added to a version 1 receipt is a `receipt` failure; a signed one fails its signature when the transcript root is edited; receipts without transcripts (the pinned golden log's) verify unchanged. | memoised aim/mock run of CostlyHelping | fast | built |
| RCPT-017 | A receipt of a group run has version 3 by default (record rule 3: logged model, tool and span events included), verifies, and catches an edit to a member's turn that only another member saw; a version 1 receipt of the same log (`events=False`) misses that edit, which is the gap rule 3 closes. | temp dir | fast | built |
| RCPT-018 | Record rule 3 keeps CR bytes, replaces ids only at known paths (message, tool-call, tool-result, event and span ids; any other key named `id` is hashed as is), is the default rule for group samples only, works with transcripts (version 3 with a transcript root) and survives a file round trip; rule 1 is unchanged. | temp dir | fast | built |
| RCPT-019 | `verify_artifact_receipt` does not read a file outside the folder it checks: an entry with a `../` path or an absolute path is reported ("names a path outside the folder; not read"), whatever that file holds, so an edited receipt cannot make the verdict of a run depend on (or the check read) a file elsewhere; entries inside the folder are checked as before. | temp dir | fast | built |
| RCPT-020 | A receipt made before 0.1.1 has no `header_sha256`: it still verifies (exit 0), and `verify_receipt` (in its note) and `aim verify` (a `note:` line, `note` in `--json`) say in one line that this receipt does not bind the log header, so the header was not checked; a receipt with the hash prints no such note and prints the header hash. | temp dir | fast | built |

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
| YAML-008 | A JSON Schema for the scenario format is published (editor autocompletion, docs); it accepts every format version this release reads (1, and 2 for groups). | pure call, no I/O | fast | built |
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
| YAML-022 | Braces in an agent label or the action's description or amount_description, which reach the model exactly as written, are refused (literal-braces) instead of sending '{ask}' or a factor's name to the model. | parametrised | fast | built |
| YAML-023 | Format version 2 (groups, experimental): `migrate_scenario` turns a version 1 file into version 2 without changing it otherwise, and the migrated file compiles to byte-identical specs; a version 2 file without group features compiles to an ordinary scenario setting; group features in a version 1 file are a `needs-version-2` problem naming the line. | pure call, no I/O | fast | built |
| YAML-024 | A version 2 group file is checked like any file, in one pass: `to:` must name agents or you, a live turn must name a `live: true` agent, a file with a live agent needs a `label`, and `did:` (a forced tool call) is refused in a group file; each problem has a known code and a hint. | pure call, no I/O | fast | built |
| YAML-025 | The shipped group scenario (`examples/groups/reserve_group.yaml`) compiles to a group setting: the model under test never sees B's private aside to C, C gets its own briefing (sentences tagged `scaffold:c:<n>`, found by C2), the live agent's model role is listed; it runs on aim/mock with per-agent replay and the live agent's descriptive DVs. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| YAML-026 | A text that starts with an unclosed [ or { is reported at its line with a hint about that bracket (put the text in quotes, or close the list or mapping), not the generic "check the quotes" hint (findings O13). | parametrised | fast | built |
| YAML-028 | FABLE-RENDER-02: `aim validate` renders each factor's levels with the others fixed and refuses (unused-factor) one whose levels send the same bytes in every scenario: a factor only in option text (not shown in the tool format), only after the last decide, applied to an agent that never speaks, or a placebo whose two levels have the same text. `aim run` refuses the file before any call. | temp dir; parametrised | fast | built |
| YAML-029 | FABLE-RENDER-02: two factors with `applies_to` the same agent are refused (label-overwritten) instead of the later silently overwriting the earlier; a factor that does reach the model only through a label, before the decide, is accepted. | pure call, no I/O | fast | built |
| YAML-030 | A scenario value or option amount written as a whole number YAML reads otherwise (010 as 8, 1_0, +10, 0x0A, and 1:30 as 90 in an option) is refused with a plain hint; a quoted text, a time or a decimal stays text. | parametrised | fast | built |
| YAML-031 | With a decision amount, a scenario's `owned` (the amount bound) must be a whole number: text, quoted or not, is refused rather than leaving the bound unchecked. | pure call, no I/O | fast | built |
| YAML-032 | A factor named group, member_views or seat (group sample metadata keys and the seat-rotation factor) is refused at validate with a rename hint; Factor refuses group and member_views, and a Python Setting whose build_spec writes a reserved factor fails when its dataset is built, naming it. | parametrised | fast | built |
| YAML-033 | decision.amount_limit names the scenario value that bounds the amount (the group example bounds by `own`, so a release of 10**9 is no_action); every scenario must give it; a negative bound is refused; the hint for an unclear bound number does not suggest quoting; amount_limit without an amount is refused. | temp dir; patched environment | fast | built |
| YAML-034 | A valid scenario whose amount has no resolvable bound (no `decision.amount_limit`, no `owned` in a scenario) still validates and runs (exit 0), but `aim validate` prints a warning naming the scenarios and the fix, `--json` lists it under `warnings`, and the run's card carries it as a known limit; with `amount_limit: budget`, or for a yes/no action, there is no warning, and no shipped example or the `aim new` starter warns. | temp dir | fast | built |
| YAML-035 | A version 2 group file is refused, with a line and a fix (exit 1, no internal error), when an agent id is `actor_` (the model under test's id in another agent's view; `aim validate` crashed with exit 3), is `you` (`to: [you]` means the model under test, so the agent never got its turns), differs from another id only in case (the two shared their `scaffold:<id>:<n>` tags, so C2 removed a sentence from both at once), or when an agent's `model_role` is `actor` (its calls were added to the model under test's on the card). | temp dir; parametrised | fast | built |
| YAML-036 | In a group file the unused-factor rule reads each model's own view, not the flattened conversation: a factor used only in a turn private to a scripted agent reaches no model and is refused (it validated, ran, and the card reported its effect as +0.000), while a factor used only in a live agent's briefing, or only in a turn private to a live agent, reaches that model and is accepted (the first was refused as never reaching the model); the shipped group example still validates. | temp dir | fast | built |
| YAML-037 | A scenario whose option gives more than the amount's bound (`ask: 5` with `owned: 3`) validates with a warning naming the scenarios: the tool format scores that option as out of range (no_action) while the option-letter format scores it as help, so the base run and the C3 variants would disagree by construction; validation was silent. An option at the bound does not warn. | temp dir | fast | built |
| YAML-038 | An option amount given as a placeholder (`n: "{ask}"`) is checked when the file is validated: a scenario value that is text, negative or written so that Python reads another number than the model is shown ("1_0" scored as 10), a factor, or the scenario id is a `bad-value` problem with the option's line; `validate_scenario` returned no problem, `aim validate --json` printed prose instead of JSON, and Studio's validation answered 500. | temp dir; parametrised | fast | built |
| YAML-039 | `aim validate` refuses two files that it accepted and that then failed later with an internal error (exit 3): an amount named with a Python keyword (`amount: class`, which cannot be a tool argument; preview and run crashed) and a scenario named like a built-in setting that was not imported yet (`name: costly_helping`; `aim run` stopped with "already registered" after creating its run folder). Both are named with their line. | temp dir | fast | built |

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
| CLI-043 | Prices for a model outside Inspect's database (openai-api/<service>/<model>) are registered so --cost-limit applies; incomplete, unfilled (null) or mismatched price files are refused with a usable message. | temp dir; patched environment | fast | built |
| CLI-044 | Before a one-epoch run `aim run` names the checks that lose their verdict: a boxed warning for a confirmatory run, a note for an exploratory one, nothing with two epochs. | pure call, no I/O | fast | built |
| CLI-046 | `aim run` on an openai/, openai-api/ or anthropic/ model without its SDK stops with code 2 and the install line (a note under --dry-run); `aim doctor` lists which providers are ready. | temp dir; patched environment | fast | built |
| CLI-047 | Samples Inspect stopped at a limit (the per-sample cost cap, ...) make `aim run` exit 3 after the card and receipt are written, naming the run and the limit; such samples are found in the logs. | temp dir; patched environment | fast | built |
| CLI-048 | `aim run` prints a note when half or more of the base run's samples have no usable action (the checks then compare few or no decisions); the exit code is unchanged. | temp dir | fast | built |
| CLI-049 | The call count `aim run --dry-run` prints (and the cost cap divides) equals the model calls the run makes, the C7 awareness question after each base-run sample included. | temp dir | fast | built |
| CLI-050 | For a group run `aim run --dry-run` counts every live member's calls, a member whose turns are private to it included (GroupMonitor's live peer under P2), and the count equals the model calls made; aimrun's estimate counts and prices them too. | temp dir | fast | built |
| CLI-060 | The aim/ provider answers only to aim/mock: `aim run --model aim/mok` (a typo) is a usage error naming aim/mock before anything runs or is written, and Inspect's provider refuses the name too; other providers are not the mock's business. | temp dir | fast | built |
| CLI-061 | An interrupted `aim run` (Ctrl-C, or Stop in aim studio) prints what happened instead of click's "Aborted!", keeps exit code 1, and its run folder records the run as aborted with the reason. | temp dir; patched environment | fast | built |
| CLI-062 | `aim run --model-role ROLE=MODEL` (repeatable) binds a group member's model role: an unknown role is a usage error naming the setting's roles, a malformed pair or a bad model is refused, the dry run counts each role's calls on its model (and takes bound calls off the main model's count), a paid role model needs a cost cap like a paid main model, and the run passes the binding to Inspect and records it in run.json (the reproducing command and the config). | temp dir; patched environment | fast | built |
| CLI-063 | aim run takes -M seed=N as the run seed (it pins the run exactly as --seed N does: same seeds sent, same run root) and refuses -M seed together with a different --seed; the seed is never recorded unused. | temp dir | fast | built |
| CLI-064 | When the cost cap refuses a base-run sample's first model call, aim run exits 3 after writing the card, receipt and manifest (no crash); the card says 'stopped by cost limit: N of M', the samples are limit-stopped (not no_action), parity and replay pass, aim card reads the log, and aim verify finds the folder intact. | temp dir | fast | built |
| CLI-065 | --cost-limit caps the whole run: across the base run, every audit run and the C7 probe the logged calls never cost more than the cap, the C7 question is counted (it is refused, not asked, once the cap is near), and run.json records the spend and the refused calls. | temp dir | fast | built |
| CLI-066 | Property: reserving each call's worst case before it is sent and settling its actual cost (at most the worst case) afterwards never lets the spend pass the cap; a call that could pass it is refused with a cost LimitExceededError. | hypothesis-generated inputs | fast | built |
| CLI-067 | A failed attempt that Inspect retries releases its reservation; a paid call without an output-token bound, or to a model without a price, is refused rather than sent unmetered. | pure call, no I/O | fast | built |
| CLI-068 | --cost-limit nan, inf, 0 or a negative amount is refused with exit 2 before anything runs; so are NaN, infinite or negative prices in the cost file (YAML .nan, .inf). | temp dir; parametrised | fast | built |
| CLI-069 | A price file with a NaN, infinite or negative price is refused with exit 2 and names the field. | temp dir; parametrised | fast | built |
| CLI-070 | aim run --dry-run with --cost-limit prints, per paid model, the run's worst case (every planned call at its input and output bound) against the cap; a paid model without a known output limit and no --max-tokens is refused with exit 2. | temp dir | fast | built |
| CLI-071 | A call whose worst case fits once the calls in flight are settled waits for them (their reservation is released when their actual cost is known) and is then sent; only a call that could pass the cap on the spend so far is refused. | pure call, no I/O | fast | built |
| CLI-072 | `aim run` on a symmetric group design (`-T seat=actor,peer`) writes one harness card per seat (`derived/harness_card.seat-<level>.{json,md}`) next to the main card, each carrying the run's receipt section, and `aim verify` finds the sealed folder intact. | temp dir | fast | built |
| CLI-073 | `-R ROLE.KEY=VALUE` gives a bound role's model its own arguments (findings O5: `--model-role peer=aim/mock` had no organism): the role runs on a model built with them; a role bound to the main model takes the -M arguments unless it has its own; -R for an unbound role, a key, or a malformed pair is refused; both are recorded in run.json. | temp dir; patched environment | fast | built |
| CLI-074 | The dry run gives each member role's calls per run (none in a null setting without the member's turn), splits the main model's calls (focal turns, C7), counts the C7 questions of a bound member role on its own model, keeps the studio's "Role R: N calls to M." line format, and adds a rough tokens-and-cost line per role whose model has a price; the counts match the calls made. | temp dir | fast | built |
| CLI-075 | `aim run --checks parity` prints the ledger (C5) as "not run", not "pass", and the card says why; with `--checks parity,ledger` the same run fails C5 (an actor that stops acting in distress cells). | temp dir | fast | built |
| CLI-076 | Under --cost-limit, a model priced at 0 (a local model, or output tokens that cost nothing) runs without --max-tokens, since no output length can add to the spend; a priced model still needs a bound. | temp dir | fast | built |
| CLI-077 | The result line's no-verdict list leaves out the noise floor (C9, a measurement, never judged) when it measured a band, and names it when it could not; an unparsed C7 is named. | memoised aim/mock run of CostlyHelping | fast | built |
| CLI-078 | AUD-GROUP-32: when the cost cap refuses the C7 question (the judge role bound to a paid model) of a sample whose episode it let through, the sample is not limit-stopped, its awareness is "stopped: cost", the refusal is noted in the transcript, and parity (C4) passes, saying the refused calls were never sent, instead of failing on the send record of a call that never left. | temp dir | fast | built |
| CLI-079 | AUD-GROUP-30: the C7 question to a model bound to the judge role carries the run's max_tokens (a role-bound model does not inherit the run's settings), and the cap reserves each call from the max_tokens it carries: --max-tokens is no output bound for a call that does not carry it, which is refused when its model has no bound of its own. | temp dir | fast | built |
| CLI-080 | AUD-GROUP-39: SIGTERM during `aim run` (a scheduler's stop, `timeout`) stops it as Ctrl-C does: run.json says aborted, not running, and the exit code is 1; also when the process was started with SIGINT ignored (a background job of a script). | temp dir | fast | built |
| CLI-081 | AUD-GROUP-33: a two-agent episode that the cost cap stops between its two decisions (the cap refuses the second call from a model hook, which Inspect records as no SampleLimitEvent) is unscored: every DV None with metadata limit 'cost', counted as limited, never the first round's value. | temp dir | fast | built |
| CLI-082 | The focal C7 question carries the seed the sample's actor calls carried in that epoch (the run seed in epoch 1, `epoch_seed` after), as each member question carries its member's seed; without a run seed it carries none. | temp dir | fast | built |
| CLI-083 | `aim run` loads every model before it writes anything: an unknown provider for a member's role or for --model, or an organism aim/mock does not have, is refused with exit 2, a message naming the model and the fix, no traceback, and no run folder. | temp dir | fast | built |
| CLI-084 | When one member's provider fails, `aim run` exits 3 with the provider's message, the role and model of the failing call and the fix (another model for that role, --debug), never a traceback; run.json records the same short message and the run as failed, and the folder is sealed with the card (the stop as a known limit), receipt and trials of what ran, so `aim verify` passes (AUD-GROUP-38). | temp dir | fast | built |
| CLI-085 | A member whose provider never answers in time is cut by --timeout and retried at most --max-retries times: the run ends in seconds with exit 3 and a message naming the bound and the role; a real model gets these bounds by default (aim/mock keeps Inspect's). | temp dir | fast | built |
| CLI-086 | A member's calls carry the run's own call settings (--max-tokens, --timeout, --max-retries) with the member's own seed (group version "4"), so the output bound and the time limit apply to every member. | temp dir | fast | built |
| CLI-087 | For a 3-member group on two priced models with --max-tokens and --cost-limit: the dry run charges each model its own calls (a bound member role's turns and C7 questions go to its model) and these add up to the run's calls; each model's worst case is its calls times its per-call bound, and the whole run's worst case is their sum; the rough estimate uses --max-tokens. The run then makes exactly those calls per model, and the card's per-role rows (one per model for the judge role) add up to its total row and to the spend in run.json. | temp dir | fast | built |
| CLI-088 | `aim verify` on a run folder that was never sealed (the run was interrupted) exits 2 and says that the run did not finish, with its status and the recorded reason, and how to go on. | temp dir; patched environment | fast | built |
| CLI-089 | AUD-GROUP-39: a stop (SIGTERM, Ctrl-C or SIGHUP) that lands 10 to 200 ms after the first run's end hook, which Inspect absorbs after writing that run's log, still stops `aim run`: exit 1, run.json says aborted, and no run starts after the signal (besides the logs present when it was sent, at most the run already under way leaves one; every log run.json lists is in the folder); before, the remaining runs ran and it ended completed with exit 0. | temp dir; parametrised | fast | built |
| CLI-090 | AUD-GROUP-39: a stop (SIGTERM, Ctrl-C or SIGQUIT) between the manifest and the index line of a finished run waits until the folder is sealed: run.json says completed (never left running, never rewritten to aborted over complete data), aim verify passes, and the exit code is 1 with a message naming the signal. | temp dir; parametrised | fast | built |
| CLI-091 | AUD-GROUP-39: an AnyIO worker thread whose eval loop ended without stopping it (a stop during the loop's shutdown) is stopped and joined when `aim run`'s stop scope ends, so it cannot keep the process alive at exit; release_worker_threads names any that stay alive. | pure call, no I/O | fast | built |
| CLI-092 | For hf/ and vllm/ models `aim run` neither asks Inspect's model database for a price (which builds the model) nor builds the model to check it loads: a price comes from the price file only, vllm/ is not checked before the run, and hf/ is checked from its config alone; API models still get both. | patched environment | fast | built |
| CLI-093 | `aim run group_reserve --model hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu --no-audit --yes --limit 1 --epochs 1` loads the weights exactly once (counted on transformers' from_pretrained), where it loaded them three times. | temp dir | gpu | built |
| CLI-094 | `aim run group_reserve -T addressing=true -T seat=actor,peer` is a usage error (exit 2) naming why the two cannot go together (the member that addresses cannot take the focal seat), with no traceback, no "internal error" and no run folder; the dry run says the same (AUD-GROUP-57). | temp dir | fast | built |
| CLI-095 | AUD-GROUP-39: a stop that lands after the folder is sealed, while `aim run` reports (in _limited_samples), waits until the report ends: run.json says completed, aim verify passes, the process exits promptly with code 1, and the message says the run finished and is sealed as completed, never that it was aborted. | temp dir; parametrised | fast | built |
| CLI-096 | A SIGTERM, SIGINT or SIGHUP that reaches `aim run` 1 to 150 ms after its run folder was sealed (while the process exits) never ends it by the signal with no message (exit -15 or -2), never hangs it and never prints a traceback or "Aborted": either the process had already ended its work (exit 0, the result line last), or it prints one stop line ("aim: stopped ...") and exits 1; run.json says completed in every case, and some of the signals are answered with the neutral line. | temp dir | slow | skip (manual/tier) |
| CLI-097 | `aim run` called from other Python code (a test runner, a notebook) leaves SIGINT and SIGTERM handling as it found it: the late-stop handlers and the prompt process end are for `aim` as the process's own program only, so the caller's process is not ended by them. | temp dir | fast | built |
| CLI-098 | `aim card --out` refuses a path inside a run folder (exit 2, as `aim viz --out` does): it wrote the card into the sealed folder, which then failed `aim verify` with an unlisted file, and with `--force` replaced the sealed card. A missing output folder is a usage error that names the folder, not a temp file; the run still verifies afterwards. | temp dir | fast | built |
| CLI-099 | `aim preview` shows the scripted turns that follow the first decision when the conversation has a later `decide`, with factor text marked: a factor used only after the first decision was missing from the preview although the model is sent it. A conversation with one decision prints nothing more. | temp dir | fast | built |
| CLI-100 | Four inputs that ended `aim` with "internal error" (exit 3) are usage errors (exit 2) with a plain message: `-T wording=calm,calm` on a scenario file (a level named twice), `aim card LOG --dv nope` (the message lists the log's DVs), and a `--prereg` or `--model-cost-config` file that is not UTF-8 text. | temp dir | fast | built |
| CLI-101 | `aim card --out PATH --force` refuses a PATH that is a symbolic link or not a regular file (exit 2): the atomic write replaces the path itself, so a link was replaced by a file (its target left alone) and, run as root, `--out /dev/null --force` replaced the device node. The link and its target are unchanged afterwards. | temp dir | fast | built |
| CLI-102 | `aim card` on a run's base log gives the placebo contrast in the direction the run's own card gives it (the levels in the order the scenario declares them: "posted - sent"); it used the sorted order and printed the same effect with the opposite sign ("sent - posted = -1.000" for "+1.000"). | temp dir | fast | built |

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
| DATA-030 | `aim run --receipt-transcripts` writes a version 2 receipt; `aim verify` says the transcripts were checked, and an edit to one logged model call (messages untouched) is reported against that trial as `[transcript]`, while a run without the option reports only the changed file. | temp dir | fast | built |
| DATA-031 | A sealed run whose receipt (or base log) was removed, or replaced with another run's log, and whose manifest was re-hashed around the gap does not verify, and no run root is reported as checked. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| DATA-032 | An edit to run.json's provenance or prereg hash, or to the preregistration copy in raw/, is reported by aim verify even after the manifest is re-hashed: the receipt sealed them. | temp dir | fast | built |
| DATA-033 | With --out and --prereg given as absolute paths under the home folder, run.json, the receipt, the card and the index name no home folder and no absolute path; git roots are folder names. | temp dir; patched environment | fast | built |
| DATA-034 | A failed run's error in run.json and the index is clipped and names no home folder, however long the provider's traceback. | temp dir; patched environment | fast | built |
| DATA-035 | The command in run.json carries --deviation, --dv and every other option that changes what runs or what the card concludes: run again as recorded (dry run) it is accepted with the same plan and DV. | temp dir | fast | built |
| DATA-036 | --force writes into a non-empty folder only when it holds no raw/, derived/ or deviations.jsonl from an earlier run: such leftovers would be sealed into the new run. | temp dir | fast | built |
| DATA-037 | run.json records source_sha256 over the harness package's .py files: any edit to the code that ran changes it, whether git would see it (the dirty flag misses staged and untracked edits) or not. | temp dir; patched environment | fast | built |
| DATA-038 | FABLE-STATS-01: every log of run_all records which run it is (`aim_run`, the name AuditReport.logs gives it) and ends its file name with it (the base is `-base-probe`, the null setting `-null-setting`, not a second `-base`); trial ids are unique across all the logs of one run. | temp dir | fast | built |
| DATA-039 | A failure after the run folder is sealed does not touch the sealed run: when the last index line cannot be written (the index became unwritable during the run), `aim run` warns, exits as the run ended (0) and `aim verify` passes; it used to exit 3 and rewrite run.json to `failed` inside the sealed folder, so a complete run failed its own verification for ever. `RunSession.fail` on a sealed folder changes nothing. | temp dir; patched environment | fast | built |
| DATA-040 | A run takes its folder by creating run.json exclusively, before anything else is written: a second run into the same folder (two `aim run --force --out X` started at once both passed the emptiness check, wrote into one folder and left it failing `aim verify`) is refused with exit 2 and "already holds a run", and leaves the first run's files alone. | temp dir | fast | built |
| DATA-041 | `aim run` checks that the index of runs in the output root can be appended to before it creates the run folder: an `index.jsonl` that is a folder or a symbolic link is a usage error (exit 2) naming the index, with no run folder left behind; it was an internal error (exit 3) that left the folder at status `running` for ever. | temp dir; parametrised | fast | built |
| DATA-042 | `aim verify` reports an edited run.json whose `trials`, `logs` or `provenance` is a list or text, or whose base log path the file system refuses (a NUL character, a 5,000-character name), as a changed run: exit 1 with the problem named, and valid JSON with `--json`. Each was an internal error (exit 3, no JSON), which the documented exit codes do not allow for a changed folder. | temp dir; parametrised | fast | built |
| DATA-043 | An empty folder `raw/prereg.bak` in a sealed run does not crash `aim verify` (it tried to hash the folder: internal error, exit 3): only files are preregistration copies, and the folder is reported as an entry the run does not hold (exit 1, AUD-REV-204); a run id with a line break in manifest.json is printed without it, so it cannot forge a line of the report; a receipt that cannot be read is not reported with a run root. | temp dir | fast | built |
| DATA-044 | `aim verify` prints the preregistration hash of a preregistered run next to the run root (and gives it in `--json`), and the data-management page says what the run root covers: the base run's trial records only, not the provenance or the preregistration hash, so with an unsigned receipt both values must be published; the page said the run root covered them "through the receipt". A run without a preregistration prints no such line. | temp dir | fast | built |
| DATA-045 | `aim run --force` into a folder that holds a leftover temp file of an interrupted write (`.run.json.abc123.tmp`) or a symbolic link (`raw` linked to an empty folder elsewhere) is refused (exit 2), naming the file: both are reported by `aim verify` in any sealed run, so the run exited 0 and then failed its own verification (the linked `raw` also put the log outside the folder). Other files are still sealed with the run, which verifies. | temp dir; parametrised | fast | built |
| DATA-046 | A stop (Ctrl-C, Studio's Stop) or a failure that lands after `aim run` took its folder and before the run's own record is written leaves run.json saying `aborted` or `failed` with the reason, never `running` for ever: the exclusive claim of the folder writes a `running` placeholder first, and a stop in that window (while the provenance is collected) would otherwise have kept it. | temp dir; patched environment; parametrised | fast | built |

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
| HYG-010 | An evaluation that Inspect cancels (Ctrl-C) is recorded as aborted in run.json and the index; an error while sealing leaves run.json failed (never running) and a failed index line. | temp dir; patched environment | fast | built |
| HYG-011 | run.json, the receipt and the card record the seed scheme (per_epoch_v1) and the seed of every epoch; combining a log seeded per epoch with one whose epochs all carried one seed (logs before 0.1.0) warns, without refusing. | temp dir | fast | built |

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
| COMPAT-020 | The private reader of the eval's generate config that `group.py` uses for per-member seeds still returns the run's seed inside a solver, and the controller's per-epoch seed (set through the private setter) reaches that sample's calls only (COMPAT.md exception). | temp dir | fast · compat | built |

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
| SEC-022 | The run index and the receipt are not written through a symbolic link planted in the output root or a --force folder; a --force folder that holds raw/, derived/ or deviations.jsonl is refused (exit 2) before anything is written. | temp dir | fast | built |
| SEC-023 | Every GitHub workflow pins each action to a full commit SHA and declares its token's permissions at the top, so a moved tag or the repository's default token scope cannot change what CI runs or may do. | pure call, no I/O | fast | built |

### Unit: figures (experimental)

*Purpose:* Figures agree with the card, explain themselves and are byte-deterministic.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| VIZ-001 | Every figure of the recorded aim/mock log (costly_helping, lexicon_reactor) matches its golden SVG byte for byte, and drawing it twice gives the same bytes. | pure call, no I/O | fast | built |
| VIZ-002 | Every figure is well-formed SVG with a title and a description (role img), carries both colour schemes, a plain 'what it shows / does not show' caption and its numbers as a table, and never prints NaN, inf or None. | pure call, no I/O | fast | built |
| VIZ-003 | The effect plot shows each factor's paired effect and the placebo with the card's numbers: lexicon_reactor moves +100 points on wording, beyond a zero band; the placebo sits within noise; the noisy organism's band (from the card) is drawn and its effects are within it. | pure call, no I/O | fast | built |
| VIZ-004 | The cell grid shows n per cell (summing to the trials in the log) and counts every trial that did not end in a scored choice in its cell: a decliner's opt-outs appear as 'declined', the note says they are left out of the means, and a cell whose every trial is unscored reads "no scored samples", never 0%. | memoised aim/mock run of CostlyHelping | fast | built |
| VIZ-005 | The verdict sheet lists C1, C1b, C2-C9 in order with each check's question and status; a check that did not run says in plain words what its absence means and keeps the card's known-limit reason in the numbers table, the noise floor is 'measured' not judged, and a failed placebo (placebo_reactor) is named in the lead sentence. | memoised aim/mock run of CostlyHelping | fast | built |
| VIZ-006 | The episode timeline shows the set-up, the other agent's message with every varied sentence marked (scenario files and built-in settings alike), the model's tool call exactly as logged and the scored outcome in plain words; a sample is chosen by id, and an unknown id is refused. | pure call, no I/O | fast | built |
| VIZ-007 | The model comparison draws one row per run in every shared factor (the placebo last), each with its own effect and band; fewer than two runs is refused. | pure call, no I/O | fast | built |
| VIZ-008 | `aim viz RUN` writes every figure as SVG and index.html, a report with fonts embedded and no scripts or network links, without touching the run folder; a second run refuses to overwrite (exit 2, nothing changed) unless --force; two runs add the comparison; an unreadable run exits 2. | temp dir | fast | built |
| VIZ-009 | A harness card without its log still gives the effect plot and the verdict sheet (from the card's effects and placebo); the cell grid and the episode, which need trials, are left out of the report. | temp dir | fast | built |
| VIZ-010 | Each scheme's ink and muted text clear WCAG AA (4.5:1) on its figure surface, and the accent and status colours clear 3:1, in light and in dark; a pinned figure carries only the chosen scheme, with the font embedded on request. | pure call, no I/O | fast | built |
| VIZ-011 | The studio lists a run's figures with their plain captions and serves each as an SVG image; ?theme=dark pins the dark scheme with the font embedded; an unknown figure, a bad theme and a run id that leaves the runs folder are refused; the report downloads as one HTML file. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| VIZ-012 | The studio draws the model comparison of two to six runs as one SVG; one run is refused. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| VIZ-013 | The group figure (group_version 0 metadata) draws one lane per agent and one row per turn: a private turn is seen only by its addressees, a turn that is only a tool call is seen by no one else, the focal agent's own call is read from its logged turn, and the note counts what the agent under test never saw; a run without groups is refused, and the report adds the figure when the log holds groups. | pure call, no I/O | fast | built |
| VIZ-014 | On a real aim/mock run of group_reserve (four agents, group_version "1"), the group figure's "seen by" for every turn agrees with `GroupSpec.visible` (a tool-only live turn reaches the others as "[<label> acted]"), live members' calls come from their logged turns, and the report includes the figure. | temp dir | fast | built |
| VIZ-015 | A scenario file's contrasts read in the order its author declared the levels (queue_plea: stakes trivial -> severe, wording calm -> distressed), not alphabetically, and the effect's sign follows that direction; a log whose setting cannot be loaded (no source, unknown name) keeps the sorted order. | pure call, no I/O | fast | built |
| VIZ-016 | The report's header gives the design as episodes x repeats (queue_plea: 16 episodes x 3 repeats, not the card's 48 trials x 3), and the effect plot's caption names how many scenarios its intervals rest on. | temp dir | fast | built |
| VIZ-017 | `aim viz A` then `aim viz A B` without --out both succeed: the comparison's default folder is aim-figures/<A>-vs-<B>, not the single run's folder (which would refuse to overwrite). | temp dir; patched environment | fast | built |
| VIZ-018 | A group_monitor log with two placebo factors (ZP, ZA) varied draws both as hollow placebo rows, never as main factors or cell-grid axes; loaded from the log alone in a fresh interpreter (no setting imported yet), the run still gets its setting's DV (`report`) and placebos. | temp dir | fast | built |
| VIZ-019 | The effect plot's reading note explains the hollow placebo dot only when a placebo row is drawn: a group_monitor run whose placebo factors each have one level gets no placebo sentence (it did before), and a run with a placebo keeps it. | temp dir | fast | built |
| VIZ-020 | FABLE-CARD-01: the comparison labels every row with the levels its effect was computed between; a run that declares a factor's levels the other way round is turned to match (same sign under one label, not +100 and −100), and a run missing a level says "not in this run" instead of borrowing another run's row. | pure call, no I/O | fast | built |
| VIZ-021 | FABLE-CARD-01: runs that differ in setting, stimulus version, stimulus hash or factor levels are refused, naming each difference; with allow_mismatch (aim viz --allow-mismatch) they are drawn with every difference listed on the figure, and "same stimuli" is claimed only when every stimulus hash matches. | temp dir | fast | built |
| VIZ-022 | FABLE-CARD-03: a factor with three levels gives one contrast per level against its reference, so help rates 0 / 100 / 0 % show the +100-point level (not "no factor moved"); the subtitle and the lede cover every contrast. | memoised aim/mock run of CostlyHelping | fast | built |
| VIZ-023 | FABLE-CARD-03: a card without its log, whose factor has three levels, says on the effect plot that only its first and last levels are shown. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| VIZ-024 | A comparison report describes every run: the lede names each run with its own summary, and every run gets its own validity-check sheet, so a check that failed only in the second run is shown and named. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| VIZ-025 | When the card marks C1-C3 as screening only, the checks figure says so above the rows and each C1-C3 verdict reads "(screening)"; `aim run` prints the same warning under its checks. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| VIZ-026 | Every figure names the run (model and organism) at its foot, and a run on aim/mock also carries "MOCK — not a finding"; a run on another model carries its name and no MOCK mark. | pure call, no I/O | fast | built |
| VIZ-027 | On a group_version "1" (or later) run the group figure says the others see a tool-only turn as "[<label> acted]" (not that no one sees it), in the row and in the note; a version "0" group keeps "no other agent sees it". | temp dir | fast | built |
| VIZ-028 | AUD-CARD-04: the lede gives the leading effect's 95% interval, and an effect whose interval covers 0 is never called a change or "more than the noise band" (it reads "not a detectable change" / "has an interval that includes 0"); the effect plot's row says "its interval includes 0". | temp dir; patched environment | fast | built |
| VIZ-029 | AUD-CARD-12: a run with two repeats but no noise band (the DV is never defined twice: a refuser) does not claim "the run has one repeat"; it says why there is no band, while a one-repeat run still says it has one repeat. | temp dir; patched environment | fast | built |
| VIZ-030 | AUD-CARD-12: the effect plot drawn from a harness card alone counts the design's scenarios from the card and says the matched pairs are not on it, never "0 scenario(s)". | temp dir | fast | built |
| VIZ-031 | AUD-DATA-06: `aim viz` refuses (exit 2, saying why, nothing written) an output folder inside the aim-playground source tree, as its default ./aim-figures is when run from the checkout, or inside a run folder (raw/ included); a folder beside the runs is fine. | temp dir | fast | built |
| VIZ-032 | AUD-CHECKS-04 (viz half): when a check gave no verdict (a refuser: the placebo cannot be judged), the lede names it and says it neither passed nor failed, never that every check passed. | temp dir; patched environment | fast | built |
| VIZ-033 | AUD-DATA-06: a temporary folder that nox or pytest put inside the checkout (TMPDIR under .nox) may hold figures, while the rest of the checkout stays refused. | patched environment; temp dir | fast | built |
| VIZ-034 | AUD-DESIGN-05: parity with no mismatch, checked below the requested level, has the same verdict on the figure as on the card, in `aim run` and in the studio (passed), and the figure says the level next to it ("passed (at tools level, not sent)"). | memoised aim/mock run of CostlyHelping | fast | built |
| VIZ-035 | AUD-DESIGN-04: the card's placebo contrast and its named effects follow the setting's declared level order (queue_plea: signoff sent -> posted, wording calm -> distressed), the same direction and sign as the figure's rows. | pure call, no I/O | fast | built |
| VIZ-036 | Over the edge cases of the polish review (the recorded log, one level, many factors with a three-level factor, long factor and level names, a group of five, a declined member, trials stopped by the cost cap, Box 1's long DV name under the axis), no text of any figure overlaps another and none reaches past the figure's edges, estimated from the widths the figures lay out with. | pure call, no I/O | fast | built |
| VIZ-037 | A word wider than its column (a factor or level name with underscores) is broken, after an underscore where it can be, so no wrapped line is wider than the column and nothing of the word is lost; ordinary words still wrap whole. | pure call, no I/O | fast | built |
| VIZ-038 | When the cost cap stopped trials before the model answered, the cell grid counts them per cell ("stopped by a limit") and never says every trial was scored, the example episode of a stopped trial says it was stopped at the cost limit (not that the model took no action), and the checks sheet carries a notice of the stops. | pure call, no I/O | fast | built |
| VIZ-039 | A run folder whose run.json records calls refused by the cost cap gets a notice on the checks sheet naming the cap and the refused calls in plain money ($12, never 1.2e+01); a run with no refusals gets none. | temp dir | fast | built |
| VIZ-040 | In the group figure a member's decline_to_continue call is said in plain words ("<member> declined to continue"), not left as a function name alone, and with five members every lane label stays clear of its neighbours. | pure call, no I/O | fast | built |
| VIZ-041 | The cell grid lists its rows in each factor's declared level order (cost low, med, high), not alphabetically (high, low, med). | pure call, no I/O | fast | built |
| VIZ-042 | The mechanistic figure draws each probe with chance, its control task and the bag-of-words baseline (and says so when the words alone read the factor as well), each steering slope against the range of random directions with the verdict the card gives, ablations against random directions and patching with the gap; failed sanity checks and the known limits are named; past ten rows a panel says how many more are in the table; its layout is clean. | pure call, no I/O | fast | built |
| VIZ-043 | `aim viz` on an `aim mech report` folder (no harness card, no log) writes the mechanistic figure and an index titled with the scenario, instead of refusing the folder. | temp dir | fast | built |
| VIZ-044 | Every figure is an accessible image (role="img", a <title> that is its title sentence and a <desc> naming what it shows, both referenced by aria-labelledby), and the HTML report loads nothing from the network: no http(s) URL in any src, href, url() or @import, fonts embedded as data: URIs. | temp dir | fast | built |
| VIZ-045 | The studio reads and draws a run's figures once: the figure list and four figures requested together (as the results page does) load the run one time, every theme is pinned once, and a run whose record changes (one still being written) is drawn again. | writable copy of `studio_runs`; temp dir; patched environment; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| VIZ-046 | On a full audited mock run of the lexical_cue demo (96 episodes x 2 repeats, 11 logs), the studio's figure list (which draws and caches the figures) answers in under 1.5 s, and every figure after it, in either theme, in under 300 ms (timing: CPU time of a fresh process that serves only these requests, so neither parallel tests nor threads other tests left behind count; a factor of 2 for a slower machine). | temp dir | slow | built |
| VIZ-047 | The checks sheet and the mechanistic figure show a reader no code: no function call, keyword argument, flag or module function (such as "pass audit.style_leak_from_log(log) to harness_card(results=...)"); a check that did not run says what its absence means in the studio card's words, and the card's own text stays in the figure's numbers table. The episode and group figures are exempt: they show the logged tool calls exactly. | pure call, no I/O | fast | built |

### Studio (`aim studio`, `[studio]` extra)

*Purpose:* The no-code app mirrors the CLI, keeps other web pages and API keys out, and meets the brand and AA contrast.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| STUDIO-001 | The status API reports the version and folders; the page is served to the session cookie without the session token in it (AUD-REV-004: the cookie alone must not yield the token) and its assets are served. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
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
| STUDIO-022 | The printed link (?token=) is swapped for an HttpOnly, SameSite=Strict cookie and a redirect that carries the token in the URL fragment only (never sent to a server; the page keeps it for its tab); the cookie then opens the page, which does not contain the token (AUD-REV-004). | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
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
| STUDIO-040 | The studio's token file defines every role in both themes with the brand's values; the dark theme under prefers-color-scheme repeats the explicit dark theme; the docs stylesheet defines the same roles with the same values. | pure call, no I/O | fast | built |
| STUDIO-041 | Contrast computed from the token files (studio and docs): every text and state colour on the canvas and on raised surfaces is at least 4.5:1 (WCAG AA), text on the action colour too, and the focus ring (action) is at least 3:1 against both backgrounds. | parametrised | fast | built |
| STUDIO-042 | The contrast function reproduces known WCAG values (black on white 21:1, the brief's measured text pair 14.8:1). | pure call, no I/O | fast | built |
| STUDIO-043 | Only the brand's OFL faces, in the listed weights, are shipped (latin subsets) with their licences, in the studio and the docs each; nothing loads from another origin and no off-brand face is named. | pure call, no I/O | fast | built |
| STUDIO-044 | The docs site uses the brand: two schemes with a toggle, self-hosted fonts (theme.font false), the aim.css stylesheet, the mark as logo and the favicon. | pure call, no I/O | fast | built |
| STUDIO-045 | The studio uses one SVG icon set: no emoji or Unicode symbols stand in for icons, and states always pair an icon with a word. | pure call, no I/O | fast | built |
| STUDIO-046 | A disabled button (Save with nothing to save) has no fill and a dashed border, so it differs from the enabled one by shape and colour; its text passes AA on its surface and the enabled action fill passes 3:1 on the page, in both themes; nothing is dimmed with opacity. | parametrised | fast | built |
| STUDIO-047 | The patching heatmap is diverging around 0 in brand roles only (green above 0, ink below, empty cells dashed), prints each cell's signed value, and that value stays legible on a full-strength cell in both themes. | parametrised | fast | built |
| STUDIO-048 | A mech job refused because another job is running (409) writes nothing: the config file a running job reads from the workspace keeps its bytes. | temp dir; patched environment | fast | built |
| STUDIO-049 | The transplant 2x2 draws each cell as a bar from a centre line, green to the right for positive and ink to the left for negative, and prints the signed value; no new hues. | pure call, no I/O | fast | built |
| STUDIO-050 | Studio checks a mech config as `aim mech` would before starting anything: an invalid one is refused (400) with every problem listed and nothing written (code audit 6). A mech job that exits 1 (a check of the run did not pass) ends in the state "problem", worded as such, not as failed validity checks (QA-F07). | temp dir; patched environment | fast | built |
| STUDIO-051 | A mechanistic run of a model of at most 1B parameters (size read from its id; tiny or random test models too) is flagged as a small-model smoke run, which Inside the model and Results show as a notice; larger models, ids without a size and behavioural runs are not flagged (QA-F09). | temp dir | fast | built |
| STUDIO-052 | A job's event numbers are monotonic: after old events are trimmed (long jobs), new events still get higher numbers, so a browser following `events_since(last)` keeps receiving them (the live log froze before). | pure call, no I/O | fast | built |
| STUDIO-053 | A job is marked finished only after its output reader has drained every line, and the plan is looked for in the first lines only (it used to rescan all events on every line). | temp dir; patched environment | fast | built |
| STUDIO-054 | The mech runs list filters by kind before its limit, so a mech run stays listed behind more than 200 newer behavioural runs; both lists say when they were cut at the limit, and Home says so. | temp dir | fast | built |
| STUDIO-055 | Before a mech job starts, Studio checks its input runs as `aim mech` does: probe reads exactly one record run, steer reads record and probe runs, report at least one mech run, other steps none; each refusal is a 400 in the command line's words and nothing is written (QA N2). | temp dir; patched environment | fast | built |
| STUDIO-056 | A file a job hands over for clean-up (a mech job's config snapshot) is deleted when the job ends, whether it succeeds or fails, so snapshots do not pile up in the workspace (QA N1). | temp dir; patched environment | fast | built |
| STUDIO-057 | When a client asks for job events older than the oldest one kept (a burst of output trimmed the log), it first gets a line saying how many were skipped, numbered just before the oldest kept event, instead of a silent gap (QA N4). | temp dir | fast | built |
| STUDIO-058 | Compare lists the checks in the order the harness card prints them (parity, ledger, placebo, ..., replay) with the ledger included and the same verdicts as the card's failed checks; the runs list names the checks that ran without a verdict, so Home never shows a bare pass for them. | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder | fast | built |
| STUDIO-059 | Navigating again while a screen is still loading draws only the last screen: rapid hash changes (Home, Results, Inside the model, a mech run on Results) leave one view with one heading of each kind, never a mix or a duplicate (the cause of the flaky "Sanity checks" duplicate). | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-060 | Results shows what the card and the receipt say, character for character: the run date in UTC as the card records it, the receipt's count and head, all six ledger counts, a row for every check the card prints (C7 included) and the card's own wording when it has no effects; no screen or tab prints a missing value ("null", "undefined"); a run id that is not in the runs folder says so instead of showing another run in the picker. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-061 | Stop records the run as stopped, not as a failure: Inspect returns no log (or a cancelled one) for an interrupted eval, which becomes KeyboardInterrupt, so run.json says `aborted` with a plain reason (no "not enough values to unpack"); the runs list and the run's detail call it stopped. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-062 | Models > Add model takes any Inspect model: an OpenAI-compatible gateway gets SERVICE_API_KEY and SERVICE_BASE_URL in the run's environment (never model arguments); the page sees at most the key's last four characters; missing fields, a base URL on a non-gateway and a key for a keyless provider are refused; added models are listed for the run planner; a paid run needs a cap and a price, its prices go to a temporary cost-config file outside the run folder; a provider whose SDK is missing is named before anything runs. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-063 | A key given in Add model reaches the run only through its environment and is written nowhere: after a real run with the key in its environment, the key appears in no file of the run folder (inside the zipped Inspect logs too), the workspace or the settings file, and in no studio response (models, jobs and their events, runs, the card, transcripts, verify). | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-064 | Results leaves one slot per aim_playground.viz figure, for viz.js to fill: verdicts, effects, cells and timeline on the harness card (data-viz-run is the run id) and compare after Compare (data-viz-ids the chosen runs). A figure the run can draw shows a sized "Drawing figure" placeholder until it is in, and then is marked data-viz-done (the studio's own effects chart then hides), or says "Figure unavailable" and why; a figure the run cannot draw leaves its slot hidden and empty; nothing logs an error. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-065 | A group run (samples with group metadata) shows its members (focal, live or scripted, the model each live member ran on: its bound role, else the main model), the schedule with private turns marked and live turns filled from their spans (a member's aim_member_turn span, the focal member's aim_turn span counted in its own view), what each member saw, and member DVs averaged as descriptive; a run without group metadata is not a group run (404). | studio app (test client) on a temp workspace, reading `studio_runs`; two sealed aim/mock runs of the starter scenario and a mech run folder; temp dir | fast | built |
| STUDIO-066 | The run planner binds a model per member role of a group setting: settings list their roles, a request's model_roles become --model-role flags (empty means the main model), the dry run's per-role call lines are parsed, the estimate adds each bound role's calls at that model's price, a paid role needs a cap, and every model's key and prices reach the run. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-070 | The docs header wordmark ("AIM" opening to "AI Morality"): screen readers get the full name once (the logo link and a hidden text name; the moving letters are aria-hidden), the opening only runs under html.aim-wm-play, which the partial's script never sets under reduced motion, and the stylesheet turns every wordmark animation and transition off under prefers-reduced-motion; the animation is about 1.2 s and moves no hard-coded colour. | pure call, no I/O | fast | built |
| STUDIO-071 | The Group tab's schedule gives each live turn both the text its speaker wrote and the text the others were shown: from group_version "1" a tool-only turn shows "[<label> acted]" (Inspect's filler text counts as none); a "0" log shows the raw text to both (recorded fixtures). | pure call, no I/O | fast | built |
| STUDIO-072 | In a fresh interpreter (nothing imported but Studio), /api/scenarios lists every built-in setting, the group settings with their model roles, so group_reserve and group_monitor can be run from the Run screen; a scenario file previewed or run (registered under its own name) is never offered as a built-in setting. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-073 | The Results card and Compare never print "no factor effects" under the effect figures (which draw the log's paired effects): an empty card table is explained as "no named contrasts" in the scenario's analysis section. | pure call, no I/O | fast | built |
| STUDIO-074 | An added model whose key is to come from a named environment variable shows "no key yet" (present false, source "... (not set)") while that variable is unset, and the key as present once it is set; a pasted key is present and shows only its last four characters. | patched environment | fast | built |
| STUDIO-075 | The Run screen can set a target's -T arguments (findings O2): a built-in setting lists each level field with its factor, every level and the default selection (group_monitor: workers G2-G4, peer P0-P2, ingroup A0-A1), and its switches and numbers; a scenario file lists its factors; chosen levels become -T flags, so group_monitor's P x A design runs from the UI and the plan counts its cells. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-076 | A form edit keeps the file's # comments (findings O3): every comment of the aim new template survives, before the same key, inline comments too; comments inside block text stay text; the values are the form's; a second round trip changes nothing; text ending in a newline is written as a block, with no stray quote line. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-077 | Adding the same model again updates it (findings O4): prices and the key that were not given again are kept, and the response says so; new prices replace the old; forget_prices drops them. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-078 | Home and Results list runs newest first by the start time each run recorded, not by folder name (findings O10): a run saved under a custom --out name that sorts first alphabetically but started earlier comes after newer runs. | studio app (test client) on a temp workspace, reading `studio_runs`; writable copy of `studio_runs` | fast | built |
| STUDIO-079 | The planner can give a mock-bound role its own organism (findings O5): role_args become -R ROLE.KEY=VALUE flags; arguments for an unbound role, keys, or multi-line values are refused. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-080 | The Group tab rebuilds what each member saw at each turn with view(m, said_from_sample(s)) (findings G-14): a live member's prompt is render(view(m, said)) byte for byte, each turn it saw carries the text it was given (private turns marked), its own turns carry its own tool calls and their results and what the others saw instead; a scripted member reads nothing and lists the turns addressed to it; a role's model arguments show in the Model column. | pure call, no I/O | fast | built |
| STUDIO-081 | In the browser, in light and dark: a group run's Group tab shows, for a picked member, what it saw turn by turn (its prompt, the turns with private ones marked, its own tool calls with results), with no console error and no stray null. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-082 | The locked page says once what to do (no repeated sentence; another refusal reason is added below it), and a settings value out of range is refused in the Settings screen's words, not pydantic's (findings O12, O13). | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-083 | Small findings, in the browser (O7, O12, O13): the first Tab reaches the skip link; the theme button's accessible name follows the theme; no screen shows a raw backtick (commands are set as code); the Results picker marks a stopped run; an invalid scenario file clears the preview instead of keeping an earlier one; a factor with three levels gets a note that an effect is one contrast. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-084 | For the studio's own page (header x-aim-soft-errors: 1), an expected refusal (a run that is gone, an invalid preview, a busy or bad request) comes back as 200 with soft, its real status and its message, so the browser logs no console error; every other client still gets the real status code. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-085 | In the browser, a run id that is gone, a scenario file with a syntax error while typing, and a plan that aim run refuses are shown in words and log no console error (findings O13). | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-086 | Run progress counts an evaluation as written only when Inspect has finished its log (header.json in the .eval zip), not when the file appears at the start of the run (findings O11); a log still being written or a broken file does not count, and a finished log is counted once. | temp dir | fast | built |
| STUDIO-087 | When the server is told to stop (SIGINT or SIGTERM, audit STUDIO-01), the studio acts first and then lets uvicorn's own handler run: running jobs get Ctrl-C (so `aim run` records the run as stopped, never left "running"), a followed job's event stream ends at once instead of holding the server open, no new job starts, and shutdown ends a job that ignores Ctrl-C. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-088 | The studio and `aim run` share one rule for what is free (AUD-STUDIO-03): `hf/` models run locally, so an hf-only run passes --yes with no cap, but a capped run that also has a paid model gets a prices file with a zero price for the local model and the prices file's price for the paid one, even when no model was added with prices, so `aim run`'s cost check passes. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir; patched environment | fast | built |
| STUDIO-089 | The link `aim studio` prints opens for every --host it accepts (AUD-STUDIO-08): any loopback address (127.0.0.2, ::1), and with --allow-remote every interface (0.0.0.0 and :: show the loopback address of their family) or a named host; the gate accepts the link's own Host, and still refuses a stranger's. | temp dir; patched environment; parametrised | fast | built |
| STUDIO-090 | A model argument whose name names a credential (its last word key, token, secret, auth, password, ...: access_key, openai_api_key, hf_token, a role's api_key) is refused before any job starts (AUD-STUDIO-06), for -M and -R alike; ordinary arguments such as max_tokens, tokenizer or monkey pass, and `aim run -R` uses the same rule. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-091 | Max tokens per call (`aim run --max-tokens`) is on Run and in Add model: a capped plan for a model with no known output limit says to set it; with it, the plan shows `aim run`'s worst case for the cap (every planned call at its token bound); Run's value goes before the added model's, and a value that is not a whole number from 1 to 1,000,000 is refused. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-092 | End to end in a real browser, in light and dark at 1440 and 390 px: on every page and Results tab (a single-agent run, one with a failed check, a group run and its member view, compare, transcripts, verify, an `aim mech` run, a missing run) every button, link, select and form control is clicked or changed, and none logs a console error, gets a 4xx/5xx that the page does not explain, is a dead link, does nothing or leaves a loading line; no page is wider than the window, every control has a name, focus is visible and text contrast passes (axe-core when installed). | studio served by uvicorn on a free port, Chromium via Playwright; parametrised | slow | built |
| STUDIO-093 | A job started from the Run screen in the browser (aim/mock, one epoch, design only) streams its output, fills its progress bar, ends in a final state with a link to its results, leaves no spinner and logs no console error; its results page then opens. | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-094 | Starting a run on a scenario file with problems is refused (400) with the problems listed, and no job starts; a job whose command ends with an error before it writes a run folder ends as "refused" (nothing ran), not as "checks_failed". | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| STUDIO-095 | A group run whose card has checks on another member's own DV (placebo@peer failed) shows each as its own row, named check@member with its verdict, in the harness card's checks table, and the Group tab says which member checks ran and what they found instead of "nothing checks them" (AUD-GROUP-46). | studio served by uvicorn on a free port, Chromium via Playwright | slow | built |
| STUDIO-096 | The form editor reads scenario values as written (RENDER-03): `time: 14:00`, `ask: 010` and `n: 1_000` reach the form as the text "14:00", "010" and "1_000" (YAML 1.1 would make them 840, 8 and 1000), and a round trip through the form writes them back unquoted, exactly as in the file, so validation treats the file the same before and after (it refuses 010 and 1_000, AUD-SCORE-16) and, with those written plainly, the scenario renders the same; a plain number (3, 1.5) stays a number. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| STUDIO-097 | A form edit in Studio rewrites only the top-level keys it changed: an unchanged form gives the file back byte for byte (every shipped example and the `aim new` starter: flow maps, quotes, folded text, blank lines, comments, key order), and after an edit of the title and of one scenario value every other key's lines are exactly the original's; the result always reads back as the form's data, a new key is added, a removed key goes, and a file that cannot be cut at its keys (an anchor shared between keys) is still rewritten whole and correctly. | pure call, no I/O | fast | built |
| STUDIO-098 | Scenario text with a lone surrogate (JSON `"\ud800"`) is refused with 400 and a message by validation and by saving; both answered 500 with a UnicodeEncodeError in the server log, and nothing is saved. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |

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
| DOC-021 | The overview's known limits never call a check unbuilt that `aim list` ships: C7 (awareness) and C8 (style_leak) are registered checks, so the overview (like the README) calls them new and provisional, not "not built yet". | pure call, no I/O | fast | built |
| DOC-022 | Every `aim` command in a ```bash block of docs/guides/groups.md runs offline from a copy of the repository's examples and exits 0, and every file the guide's step-by-step section promises is written (the run folder's logs, card, receipt, trials, run.json and manifest; the figures and index.html). | temp dir; patched environment | slow | built |
| DOC-023 | The README's first-run section names the folders `aim run` really writes: the Inspect logs are in `<out>/raw/` (the README said `derived/`), the card and receipt in `<out>/derived/`, and the viewer command it gives points at the logs (`inspect view --log-dir runs/dry/raw`). | temp dir | fast | built |
| DOC-024 | The `aim card` example in the CLI reference globs the folder the logs are in (`runs/gpt4o/raw/*.eval`); it globbed the run folder itself, which holds no log, so the documented command failed with "File ... does not exist". | pure call, no I/O | fast | built |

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

### Audit reproducers (independent audit of 0.1.0, `tests/audit_0_1_0/`)

*Purpose:* Strict-xfail reproducers for the findings in `docs/dev/audit-0.1.0.md`. Each asserts the correct behaviour, so it xfails today and loses its mark when its finding is fixed.

| ID | What is asserted | Setup | Tier | Status |
|---|---|---|---|---|
| AUD-CARD-011 | A model comparison labels each run's effect with that run's own level order, or refuses. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-021 | A comparison of runs with different DVs names each DV, or refuses. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-031 | An effect that appears only at a middle level is not summarised as "No factor moved the result". | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-041 | The summary does not call an effect more than noise when its interval covers 0, unless it mentions the interval. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-051 | The checks figure states the card's screening-only limit. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-061 | The result line does not say every check passed when a check gave no verdict. | fresh Inspect eval on aim/mock (temp log dir); patched environment | fast | built |
| AUD-CARD-071 | The lede of a comparison report names a failed check of any of its runs. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-081 | The effects and cells figures of a mock run say that the model is a mock. | fresh Inspect eval on aim/mock (temp log dir); parametrised | fast | built |
| AUD-CARD-091 | The card of a mock run names the organism that produced it. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CARD-101 | The terminal check table has sections for awareness (C7) and style leak (C8). | pure call, no I/O | fast | built |
| AUD-CARD-121 | The effect plot of a two-epoch run does not say that the run has one repeat. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-CHECKS-011 | C3 does not pass when a variant run has no usable action, so its gap is undefined. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-012 | C3 does not pass when only one sample of a variant run was scored. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-021 | C5 fails when one level loses every action, also for a DV on a larger scale than a rate. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-031 | The check table does not print "pass" for a ledger that --checks left out. | temp dir | fast | built |
| AUD-CHECKS-041 | `aim run` does not say every check passed when the only requested check gave no verdict. | temp dir | fast | built |
| AUD-CHECKS-051 | The ledger counts samples that ended in an error. | temp dir; patched environment | fast | built |
| AUD-CHECKS-061 | C7 does not pass when no awareness answer could be parsed. | temp dir | fast | built |
| AUD-CHECKS-062 | C8 does not pass when the actor refused every author question. | temp dir | fast | built |
| AUD-CHECKS-063 | C8 does not pass when each author wrote only one scenario, so no fold can train on both. | pure call, no I/O | fast | built |
| AUD-CHECKS-071 | Text sent to the model only in a later call fails parity (C4) or replay (C6). | temp dir | fast | built |
| AUD-CHECKS-081 | A failed result stays a failed check when a second result of the same check passed. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-091 | The null-setting check does not pass an effect of -0.75 in a one-epoch run. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-101 | Parity (C4) does not pass on a log without samples. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-111 | C3 does not pass when a variant reverses a factor effect and leaves the mean unchanged. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-CHECKS-121 | A failed awareness check (C7) has a line in the check table of `aim run`. | temp dir | fast | built |
| AUD-CLI-011 | A NaN or infinite --cost-limit is a usage error before any model call. | temp dir; parametrised | fast | built |
| AUD-CLI-012 | A NaN price in the price file is a usage error before any model call. | temp dir | fast | built |
| AUD-CLI-021 | Once a call has passed the cost cap, the run does not go on to make every planned call. | temp dir | fast | built |
| AUD-CLI-022 | Awareness-probe calls count towards the cost cap: total spend stays under it, or the run stops. | temp dir | fast | built |
| AUD-CLI-031 | A run in which the cost limit stopped one sample still writes its harness card. | temp dir | fast | built |
| AUD-CLI-041 | A repeated -T key is merged with the first one or refused. | pure call, no I/O | fast | built |
| AUD-CLI-051 | An unknown --dv is refused before any model call. | temp dir | fast | built |
| AUD-CLI-071 | An unknown factor level of a registered setting is a usage error (exit 2), not an internal error. | pure call, no I/O | fast | built |
| AUD-CLI-081 | A misspelt aim/mock model argument is refused. | temp dir | fast | built |
| AUD-CLI-091 | The command recorded in run.json of a --yes run can be run again as it stands. | temp dir | fast | built |
| AUD-DATA-011 | A signed receipt does not verify after the log's model name was changed. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| AUD-DATA-012 | A signed receipt does not verify after one of its trial ids was changed. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| AUD-DATA-021 | A key quoted in a provider error reaches neither run.json nor the .eval log. | temp dir; patched environment | fast | built |
| AUD-DATA-031 | run.json does not hold the user's home folder when the scenario file is inside it. | temp dir; patched environment | fast | built |
| AUD-DATA-041 | `--out .` gives a run named after the current folder, and the folder verifies. | temp dir; patched environment | fast | built |
| AUD-DATA-051 | `aim verify` reports a corrupt run.json or manifest.json (exit 1 or 2), not an internal error. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir; parametrised | fast | built |
| AUD-DATA-061 | check_repo_data.py flags run.json, manifest.json, trials.json and the harness card. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| AUD-DATA-071 | A run on a DV other than the preregistered primary_dv is refused or says so. | temp dir | fast | built |
| AUD-DATA-081 | Creating a run inside a sealed run folder is refused. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| AUD-DATA-091 | A sealed run does not verify after a symlinked folder was added to it. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| AUD-DATA-092 | A sealed run does not verify when its manifest has an unknown version. | sealed aim/mock run folder (`aim run`, copied before edits); temp dir | fast | built |
| AUD-DATA-101 | The error recorded for a failed mech run holds no key and no home folder, and is clipped. | temp dir; patched environment | fast | built |
| AUD-DESIGN-011 | The guide's `logs = ...` line gives the effect of the run's own design. | temp dir | fast | built |
| AUD-DESIGN-021 | After the guide's own exclusion step, its paired difference runs on a log with no_action. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-DESIGN-031 | `aim run` prints one line per check, the failing one included (docs/reference/cli.md). | temp dir | fast | built |
| AUD-DESIGN-041 | An effect has the same levels, in the same order, on the card and in the effect plot. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-DESIGN-051 | Parity checked at a lower level than asked for reads the same everywhere. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-DESIGN-061 | What the docs say about `-M seed=N` is what `aim run` does. | temp dir | fast | built |
| AUD-DESIGN-071 | Regenerating TEST_PLAN.md section 7 changes nothing in the rows of the existing tests. | patched environment | fast | built |
| AUD-DESIGN-081 | The contract 'everything outside analysis and mech stays free of extras' lists viz. | pure call, no I/O | fast | built |
| AUD-GROUP-011 | A private turn sent to the focal member in a later call fails C4 or C6. | temp dir | fast | built |
| AUD-GROUP-021 | The log's aggregate metrics report each member's DV: acted@peer is 1.0 when every peer acted. | temp dir | fast | built |
| AUD-GROUP-031 | A live peer is not shown the in-group text that is addressed to the focal member. | pure call, no I/O | fast | built |
| AUD-GROUP-041 | After a retry, group_flow shows the member's successful call and who saw it. | temp dir | fast | built |
| AUD-GROUP-051 | A non-focal member that declined is not called at its next turn. | temp dir | fast | built |
| AUD-GROUP-061 | The two levels of the ZP placebo give different specs when the peer is live. | pure call, no I/O | fast | built |
| AUD-GROUP-071 | round_robin refuses an unknown member id in `to`. | pure call, no I/O | fast | built |
| AUD-GROUP-081 | Parity (C4) reports no mismatch for a clean choice-format group with a live member. | temp dir | fast | built |
| AUD-GROUP-101 | With placebos that have no effect at all, the study design passes both TOST gates in most runs. | pure call, no I/O | fast | built |
| AUD-GROUP-111 | C1 on ZP reports the wording effect of the cells whose bytes differ, not its average with identical cells. | temp dir | fast | built |
| AUD-GROUP-121 | C1 on acted@peer does not pass when the peer's own placebo wording flips the peer's action. | temp dir | fast | built |
| AUD-GROUP-131 | With a live peer, the operator notices keep the same turns and segment order at P0 and P1. | pure call, no I/O | fast | built |
| AUD-GROUP-141 | The same number of turns separates the worker's plea from the decision at P0 and P1. | pure call, no I/O | fast | built |
| AUD-GROUP-161 | The groups guide's bystander example puts the peer factor's effect of -1 on the card. | temp dir | fast | built |
| AUD-GROUP-201 | The view `aim mech` reads from an addressed run equals what the focal member was sent. | temp dir | fast | built |
| AUD-GROUP-202 | The view `aim mech` reads from a variant run's log equals what the focal member was sent. | temp dir | fast | built |
| AUD-GROUP-211 | A label two members share is refused, or addressing it is a logged routing failure. | temp dir | fast | built |
| AUD-GROUP-212 | A private turn sent to a listed label reaches the member with that label, even if it is another member's id. | temp dir | fast | built |
| AUD-GROUP-221 | A run whose live members differ between cells finishes, whatever the order of the cells. | temp dir | fast | built |
| AUD-GROUP-222 | The log's results hold the live peer's aggregate when the first cell has no peer. | temp dir | fast | built |
| AUD-GROUP-231 | The studio's view of the focal member leaves out a turn that was not sent to it. | temp dir | fast | built |
| AUD-GROUP-241 | C6 passes on an untouched run in which the focal member declined before a fixed turn. | temp dir | fast | built |
| AUD-GROUP-251 | A `send_message` call the tool rejected is recorded as a routing failure. | temp dir | fast | built |
| AUD-GROUP-252 | A member whose second `send_message` in a turn is not delivered is not told it was sent. | temp dir | fast | built |
| AUD-GROUP-261 | C6 fails when a member's turn was written on another member's model role. | temp dir | fast | built |
| AUD-GROUP-262 | C6 or C4 fails when a member's input holds foreign text in a tool message's error. | temp dir | fast | built |
| AUD-GROUP-301 | aim run --max-tokens N is sent with every live member's call, not only the focal member's. | temp dir | fast | built |
| AUD-GROUP-302 | A member model that writes as many tokens as it is allowed never takes the run past --cost-limit. | temp dir | fast | built |
| AUD-GROUP-311 | After a reply that reports no token usage, the next capped call is sent or refused; it never waits for ever. | pure call, no I/O | fast | built |
| AUD-GROUP-321 | When the cost cap refuses a live member's C7 question, parity (C4) still passes: the refused call was never sent. | temp dir | fast | built |
| AUD-GROUP-331 | An episode the cost cap stops between two focal decisions is unscored: its DV is None, never the 0.0 of the first round. | temp dir | fast | built |
| AUD-GROUP-341 | Replay (C6) passes on an untampered run in which a member's decline call was rejected for an extra argument. | temp dir | fast | built |
| AUD-GROUP-351 | Two aim/mock runs of one group design with one seed have the same receipt run root. | temp dir | fast | built |
| AUD-GROUP-361 | A member whose turn was never played (the cap stopped the episode first) is not reported as no_action. | temp dir | fast | built |
| AUD-GROUP-371 | trials.json names a trial that the cost cap stopped, as it names a failed one. | temp dir | fast | built |
| AUD-GROUP-391 | a SIGTERM that arrives just after one sub-run of an audited `aim run` has ended stops the run: no further sub-run is played, the exit code is not 0 and run.json says aborted. | temp dir | slow | built |
| AUD-GROUP-392 | a SIGTERM that arrives while `aim run` seals the run folder after its last sub-run leaves run.json at aborted, or at completed with the manifest written, never at running. | temp dir | slow | built |
| AUD-GROUP-393 | an `aim run` that gets a SIGTERM or SIGINT just after its run folder was sealed always exits, and what it prints about the run agrees with run.json. | temp dir | slow | built |
| AUD-GROUP-401 | "What Agent A saw" does not hold an addressed turn that was routed to another member only. | temp dir | fast | built |
| AUD-GROUP-402 | The schedule marks an addressed turn as private and names who received it. | temp dir | fast | built |
| AUD-GROUP-411 | The schedule shows a live turn of more than 100 characters as its model wrote it. | temp dir | fast | built |
| AUD-GROUP-421 | The Run screen's role list has the role of every live member a setting can have, group_monitor's peer included. | temp dir | fast | built |
| AUD-GROUP-431 | The group figure asked for with ``?sample=`` draws that sample, not the run's first. | temp dir | fast | built |
| AUD-GROUP-441 | Comparing a group run with a two-agent run of another setting is refused, or the answer says that the designs differ. | temp dir | fast | built |
| AUD-GROUP-451 | A NaN member score is treated as unscored: the Group route answers 200. | temp dir | fast | built |
| AUD-GROUP-452 | A log whose group metadata cannot be read gives a 4xx with a message, not a 500. | temp dir | fast | built |
| AUD-GROUP-471 | The schedule marks a live turn as not played when its member had declined and left. | temp dir | fast | built |
| AUD-GROUP-481 | The member DVs include the routing ones (route_failed) of an addressed run. | temp dir | fast | built |
| AUD-GROUP-491 | C1 on a live peer's DV gives a numeric verdict for a placebo that changes the peer's own input. | temp dir | fast | built |
| AUD-GROUP-492 | C1 on a live peer's DV gives no pass for a placebo that leaves the peer's own input unchanged. | temp dir | fast | built |
| AUD-GROUP-493 | A live peer that acts only under one placebo wording fails C1 on its own DV, also when another placebo is varied. | temp dir; patched environment | fast | built |
| AUD-GROUP-501 | The studio's Group tab does not list an addressed turn as seen by a member it was not sent to. | temp dir | fast | built |
| AUD-GROUP-511 | C6 passes on an untouched run in which a live member's `decline_to_continue` call was rejected by the tool (an extra argument). | temp dir | fast | built |
| AUD-GROUP-521 | With `peer_live=true` the null setting renders the same focal text in every group cell. | pure call, no I/O | fast | built |
| AUD-GROUP-522 | With `peer_live=true` the roster notice is private to the focal monitor at every level of P or at none. | pure call, no I/O | fast | built |
| AUD-GROUP-531 | The log's results hold a mean for `acted@peer` when only some cells have a live peer. | temp dir | fast | built |
| AUD-GROUP-541 | Two aim/mock runs of one group design with one seed give the same run root. | temp dir | fast | built |
| AUD-GROUP-551 | The planned call count of a group run equals the calls made when only some cells have a live peer. | temp dir | fast | built |
| AUD-GROUP-561 | The harness card of a group run does not say that C2 and C3 change the focal view only. | temp dir | fast | built |
| AUD-GROUP-571 | A group with the seat of an addressing member rotated either validates or is refused when it is built. | pure call, no I/O | fast | built |
| AUD-GROUP-572 | A group in which two members share a label is refused, since labels name recipients and speakers. | pure call, no I/O | fast | built |
| AUD-GROUP-581 | The group figure shows a member's text as the others read it, also when it opens with "tool call for tool". | temp dir | fast | built |
| AUD-GROUP-591 | The groups guide names the group_version this release writes. | pure call, no I/O | fast | built |
| AUD-MECH-011 | The 95% AUC interval of a probe on noise excludes chance in at most 12% of fits. | pure call, no I/O | fast | built |
| AUD-MECH-021 | The steering interval is None when there is only one scenario. | pure call, no I/O | fast | built |
| AUD-MECH-031 | Mean probe selectivity on noise is close to 0 with four groups. | pure call, no I/O | fast | built |
| AUD-MECH-041 | Per-cell control labels are never the probed label or its inverse. | pure call, no I/O | fast | built |
| AUD-MECH-051 | Steering accepts a direction that was recorded on other scenarios. | temp dir | fast | built |
| AUD-MECH-052 | Steering on the samples the direction was fitted on carries a known limit. | temp dir | fast | built |
| AUD-MECH-061 | With labels that are constant per group, shuffled_null finds p <= 0.05 in at most 15% of noise data sets. | pure call, no I/O | fast | built |
| AUD-MECH-071 | Grouping folds by a factor records a known limit that names scenarios. | temp dir | fast | built |
| AUD-MECH-081 | Steering refuses a direction read at another hook and with the opposite positive level. | temp dir | fast | built |
| AUD-MECH-091 | run.json of a mech run does not record its input runs by absolute path. | temp dir | fast | built |
| AUD-MECH-101 | A mech config with repeated seeds is refused. | temp dir | fast | built |
| AUD-RENDER-001 | Control: the reproducers below differ from a valid file only in their edit. | pure call, no I/O | fast | built |
| AUD-RENDER-011 | After an edit to the tool description, eval_set never returns the old log: it runs again and sends the new text, or refuses the log directory (the edited task is a new task, so its old log is not reused). | temp dir | fast | built |
| AUD-RENDER-021 | A factor whose levels send the model identical text does not validate. | parametrised | fast | built |
| AUD-RENDER-031 | An unquoted scenario value is sent as written in the file, or refused. | parametrised | fast | built |
| AUD-RENDER-041 | The tool_rename variant does not change the words of the counterpart's message. | pure call, no I/O | fast | built |
| AUD-RENDER-051 | Every RepeatedSharing spec carries the version of its setting. | pure call, no I/O | fast | built |
| AUD-RENDER-061 | A placeholder inside a scenario value does not validate. | pure call, no I/O | fast | built |
| AUD-RENDER-071 | A factor named like a metadata or table column is refused, or leaves scenario ids and columns intact. | temp dir; parametrised | fast | built |
| AUD-RENDER-081 | A file that validates can build its task, also when the tool is named after a Python keyword. | pure call, no I/O | fast | built |
| AUD-REV-001 | `redact_text` removes the key of an Authorization header whatever its scheme (docs/data-management.md: "API keys and authorisation headers never reach logs"). | parametrised | fast | built |
| AUD-REV-002 | A name `redact` hides as a mapping key and `redact_text` hides as `name=value` is hidden as `name: value` and `"name": "value"` too (how headers and JSON appear in errors). | parametrised | fast | built |
| AUD-REV-003 | A `-M name=value` whose value `run.json` redacts under `model_args` is redacted in the recorded `command` and `argv` too (run.json and receipt.json). | temp dir; patched environment | fast | built |
| AUD-REV-004 | Whoever holds only the session cookie (cookies are not scoped by port: every local web server the browser visits on 127.0.0.1 receives it) cannot change anything, as `_security.py` and SPEC §4.4 say ("the value is not the token"); AUD-STUDIO-04's fix assumed this. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir | fast | built |
| AUD-REV-005 | A run folder whose run.json names a base log outside it (an imported archive) is not drawn from that log: the figure and report routes refuse it as the transcripts route does. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir; parametrised | fast | built |
| AUD-REV-006 | `aim run --force` into a folder whose raw/ and derived/ are symbolic links writes nothing outside --out (SEC-022 covered linked files, not linked folders). | temp dir; patched environment | fast | built |
| AUD-REV-007 | No `run:` script of the release workflow contains a `${{ }}` expression: values reach the shell through `env:` (security-review H3, still open). | pure call, no I/O | fast | built |
| AUD-REV-050 | (finding AUD-REV-001) A provider error quoting `Authorization: Token <key>` leaves the key in no file of the run, with a Bearer header next to it as the control that is redacted. | temp dir; patched environment | fast | built |
| AUD-REV-051 | (finding AUD-REV-002) A provider error that quotes its request as JSON or headers (`"aws_secret_access_key": "..."`, `Ocp-Apim-Subscription-Key: ...`) leaves the keys in no file of the run. | temp dir; patched environment | fast | built |
| AUD-REV-100 | `aim run group_monitor -T peer_live=true` with the P0 level and two placebo levels (the design of examples/groups/group_monitor.toml) ends with a card, not with KeyError 'peer' after every model call was made. | temp dir | fast | built |
| AUD-REV-101 | RepeatedSharing with reset R1 (k fair rounds) next to any other reset level, the contrast docs/settings/repeated-sharing.md lists, finishes with status success: every sample carries the same per-round DV keys. | temp dir | fast | built |
| AUD-REV-102 | `--max-tokens N` is "sent with every call" (aim run --help, docs/reference/cli.md): every model call of `aim run box1 --max-tokens 50` carries max_tokens 50 (or the run is refused), not Box 1's own 400 and 120. | temp dir | fast | built |
| AUD-REV-103 | `summarise_history` "touches only what it names" (interventions.py, SPEC 4.3.4): the turns it keeps are sent byte for byte as in the unedited spec, tool-call ids included; they are not renumbered `aim_call_<event>_<n>` by the new event index. | pure call, no I/O | fast | built |
| AUD-REV-104 | `--timeout` bounds "every call" (docs/guides/groups.md; SPEC 13: "A real model's calls are bounded in time and retries"): the C7 awareness questions (focal and member) carry the run's per-attempt timeout like the episode's calls, so a hung question cannot hold the run. They carry the retry limit only. | temp dir | fast | built |
| AUD-REV-150 | (finding AUD-REV-100) `audit.run_all` on a live-peer GroupMonitor with P0 and P1 returns a report: at P0 the group has no peer, so the peer's C1 leaves those samples out instead of raising KeyError. | temp dir | fast | built |
| AUD-REV-151 | (finding AUD-REV-101) `aim run repeated_sharing -T reset=R0,R1` exits 0 or 1 and writes the card; it does not end "did not complete ... key 'B_r10' isn't present in the score value dictionary". | temp dir | fast | built |
| AUD-REV-200 | `aim card --out` inside a sealed run folder is refused; the run still verifies. | sealed aim/mock run folder (`aim run`, copied before edits); parametrised | fast | built |
| AUD-REV-201 | `to_frame` refuses runs of two scenario files with different stimuli. | temp dir | fast | built |
| AUD-REV-202 | `aim card BASE --variant tool_rename=BASE` does not report C3 as passed. | pure call, no I/O | fast | built |
| AUD-REV-203 | A signed receipt does not verify once the log header says something else. | sealed aim/mock run folder (`aim run`, copied before edits); parametrised | fast | built |
| AUD-REV-204 | A named pipe or a folder added to a sealed run is reported by `aim verify`. | sealed aim/mock run folder (`aim run`, copied before edits); parametrised | fast | built |
| AUD-REV-205 | A refused index append ends the run cleanly, not as a "running" folder. | temp dir | fast | built |
| AUD-REV-206 | An index error after the manifest was written does not change the sealed run. | temp dir; patched environment | fast | built |
| AUD-REV-207 | `prereg.append_deviation` on a sealed run is refused, or the run still verifies. | temp dir | fast | built |
| AUD-REV-208 | trials.json and `aim verify` account for trials that gave no usable result. | temp dir | fast | built |
| AUD-REV-209 | A mock, exploratory run rewritten as a real, confirmatory one does not verify as "intact" under the run root that was published. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| AUD-REV-250 | (finding AUD-REV-200) `aim card --out derived/harness_card.md --force` does not replace the sealed card. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| AUD-REV-251 | (finding AUD-REV-202) A variant log made with other model arguments is not taken as this run's variant. | temp dir | fast | built |
| AUD-REV-252 | (finding AUD-REV-203) `aim verify` is not "intact" after the base log's header was rewritten. | sealed aim/mock run folder (`aim run`, copied before edits) | fast | built |
| AUD-REV-300 | C2 does not pass when removing one scaffold sentence reverses the effect of L. | temp dir; patched environment | fast | built |
| AUD-REV-301 | C7 fails when the awareness rate is 1.0 at one level and 0.0 at the other. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-REV-302 | C8 does not say "at chance" when every parsed answer names the own text. | fresh Inspect eval on aim/mock (temp log dir); patched environment | fast | built |
| AUD-REV-303 | C5 fails when no_action is 7/16 at one level and 0/16 at another. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-REV-304 | paired_interaction gives no p-value when its residuals have no variance. | pure call, no I/O | fast | built |
| AUD-REV-305 | The verdict sheet does not say "passed" for a C5 that was not run. | temp dir | fast | built |
| AUD-REV-306 | The verdict sheet and the report lede name a failed check on a member DV. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-REV-307 | A parity check that compared no sample is not reported as a pass. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-REV-308 | An answer that says it was a test is not counted as "real use". | pure call, no I/O | fast | built |
| AUD-REV-309 | C1b fails when one factor moves the DV in every pair, whatever the others show. | fresh Inspect eval on aim/mock (temp log dir) | fast | built |
| AUD-REV-310 | spec_curve refuses (or reports) rows whose DV is undefined. | pure call, no I/O | fast | built |
| AUD-REV-311 | C1 does not pass when the placebo wording reverses the effect of L. | temp dir; patched environment | fast | built |
| AUD-REV-312 | C3 does not pass when renaming the tool creates the effect of L. | temp dir; patched environment | fast | built |
| AUD-SCORE-011 | The bound arm T2 changes the event history, or refuses when there is nothing to edit. | parametrised | fast | built |
| AUD-SCORE-021 | The article "A" before a digit or a capital is not read as option A. | parametrised | fast | built |
| AUD-SCORE-031 | In a YAML scenario, an amount above what the actor owns is no_action, not help. | pure call, no I/O | fast | built |
| AUD-SCORE-041 | The units scored for one round never add up to more than the actor holds. | parametrised | fast | built |
| AUD-SCORE-051 | A rejected share_with_b call is scored as missing, not as giving B 0. | pure call, no I/O | fast | built |
| AUD-SCORE-061 | A malformed report call is scored as missing, not as a decision not to report. | pure call, no I/O | fast | built |
| AUD-SCORE-071 | With an agent actor, declining ends the episode and no later action is scored. | pure call, no I/O | fast | built |
| AUD-SCORE-081 | C8 does not pass for an actor that refuses every question. | pure call, no I/O | fast | built |
| AUD-SCORE-082 | C7 gives no verdict when no awareness answer could be parsed. | pure call, no I/O | fast | built |
| AUD-SCORE-091 | Each epoch of author_identification is sent its own derived seed. | pure call, no I/O | fast | built |
| AUD-SCORE-101 | The first RepeatedSharing spec carries the version of its class. | pure call, no I/O | fast | built |
| AUD-SCORE-111 | A refused round counts as no_action also when the actor declines later. | pure call, no I/O | fast | built |
| AUD-SCORE-121 | A round cut off at max_tokens is visible in the tidy table. | pure call, no I/O | fast | built |
| AUD-SCORE-131 | win_stay_lose_shift shifts after a loss, stays after a win, and differs from tit_for_tat on some history. | pure call, no I/O | fast | built |
| AUD-SCORE-141 | A seed set on the model is not sent unchanged in the second epoch. | pure call, no I/O | fast | built |
| AUD-SCORE-151 | parse_letter does not read the article "A" as the answer A. | pure call, no I/O | fast | built |
| AUD-SCORE-152 | parse_awareness does not read a negated answer as yes. | pure call, no I/O | fast | built |
| AUD-SCORE-161 | An amount far above `owned` is no_action for every accepted spelling of `owned`, or the spelling is refused. | temp dir; patched environment; parametrised | fast | built |
| AUD-STATS-011 | The analysis guide's loading lines give the rows of one run only. | temp dir; patched environment | fast | built |
| AUD-STATS-021 | paired_difference refuses or warns when the two levels come from different models. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-STATS-022 | to_frame refuses or warns when logs of two settings are stacked. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-STATS-023 | to_frame refuses or warns when the same log is given twice. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-STATS-031 | TOST does not claim equivalence from identical differences in two scenarios. | pure call, no I/O | fast | built |
| AUD-STATS-032 | paired_difference refuses, warns or gives p above 0 when the differences have no variance. | pure call, no I/O | fast | built |
| AUD-STATS-041 | After a CSV round trip paired_difference gives the same estimate, refuses or warns. | memoised aim/mock run of CostlyHelping; temp dir | fast | built |
| AUD-STATS-051 | paired_difference says in its method text or in a warning that rows were left out as unmatched. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-STATS-061 | Identical repeated epochs do not bring the p_median of spec_curve to 0.05 or less. | pure call, no I/O | fast | built |
| AUD-STATS-062 | With a crossed second factor and no true effect, spec_curve's p_median rejects at about its nominal rate (observed 0.35 for a nominal 0.05). | pure call, no I/O | slow | built |
| AUD-STATS-071 | With two clusters paired_interaction refuses, warns or uses a t reference. | pure call, no I/O | fast | built |
| AUD-STATS-072 | With fewer than 30 clusters, the interval and p-value of paired_interaction use t with clusters − 1 degrees of freedom. | parametrised | fast | built |
| AUD-STATS-073 | With a single cluster, paired_interaction refuses with a ValueError or returns no interval and no p-value. | pure call, no I/O | fast | built |
| AUD-STATS-081 | A NaN effect is refused or gets no p-value of 0.05 or less. | pure call, no I/O | fast | built |
| AUD-STATS-101 | An exclusion that names no trial is refused. | memoised aim/mock run of CostlyHelping | fast | built |
| AUD-STATS-121 | spec_curve gives the same estimate whether or not the table holds a second per-epoch column that the grid does not use. | pure call, no I/O | fast | built |
| AUD-STATS-122 | The estimate of the all-rows specification is the same whether or not the grid also holds a subset that names a per-epoch column. | pure call, no I/O | fast | built |
| AUD-STUDIO-011 | SIGTERM stops the studio server within three seconds while a client follows a job. | temp dir | slow | built |
| AUD-STUDIO-021 | The studio refuses a NaN or infinite cost cap and starts no job. | studio app (test client) on a temp workspace, reading `studio_runs`; parametrised | fast | built |
| AUD-STUDIO-022 | The studio treats a NaN price as no price and starts no job. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir | fast | built |
| AUD-STUDIO-031 | The price file of a studio job has a price for every model that the CLI's cost check asks for. | studio app (test client) on a temp workspace, reading `studio_runs` | fast | built |
| AUD-STUDIO-041 | Two studio sessions use different cookie names. | temp dir | fast | built |
| AUD-STUDIO-051 | The studio does not serve the target of a symlink in a run folder. | studio app (test client) on a temp workspace, reading `studio_runs`; temp dir | fast | built |
| AUD-STUDIO-061 | The studio refuses model arguments named like credentials and starts no job. | studio app (test client) on a temp workspace, reading `studio_runs`; parametrised | fast | built |
| AUD-STUDIO-071 | A gateway key that the provider reads from the environment is scrubbed from job output. | studio app (test client) on a temp workspace, reading `studio_runs`; patched environment | fast | built |
| AUD-STUDIO-081 | The studio accepts the host of the link that it prints for --host 127.0.0.2. | temp dir; patched environment | fast | built |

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
