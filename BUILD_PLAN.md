# AIM Playground: build plan

*Drafted 2026-12-13. Companion to `DESIGN.md` (architecture), `TEST_PLAN.md` (tests) and `docs/reuse/*.md` (reuse scans).
Releases and other outward steps are the maintainer's decision (GOVERNANCE.md).*

> **2026-12-14: `SPEC.md` is now the design; this file is the work plan.** Where the two differ, SPEC wins. The
> changed statements are marked below as "superseded by SPEC.md §x, 2026-12-14" and listed in SPEC §12.

**How to read claims.** Every reuse decision cites the scan note it rests on, as `[AH §n]` =
`docs/reuse/agent-harness-control.md`, `[VA §n]` = `docs/reuse/validity-analysis.md`; `[IT §n]` (interpretability
tooling) and `[SS §n]` (settings and scenarios) are maintainer notes that are not in the public repository: the
licence and version facts they recorded are restated, with sources, in SPEC.md §6 and `THIRD_PARTY_NOTICES.md`.
Versions and licences are the ones those notes recorded on 2026-12-13.
**UNVERIFIED** marks anything not checked in code, metadata or a run. "Verified by run" means run in the harness venv
on 2026-12-13 (Python 3.13.18, inspect-ai 0.3.297). Estimates are rough focused hours.

**Governing requirements (maintainer).** (1) Production-ready and stable: external researchers will depend on it (14 Dec).
(2) Reuse-first: write only leak audits and glue (14 Dec). (3) No-code scenario authoring is required for the public
alpha (13 Dec).

---

## 0. Top-level decisions

1. **One hard dependency: Inspect.** Core = `inspect-ai` + `pydantic` + `PyYAML` + `click`. Everything else is an
   optional extra or a separate environment. Reason: Inspect is the only candidate that is MIT, maintained by an
   institution and already carries the whole runtime [AH §1].
2. **Unstable components sit behind extras and adapters, outside the stability promise.** ControlArena (three major
   versions in ten weeks [AH §2]), Petri (API break at 3.0 [AH §3]), Scout (0.x [AH §4]), TransformerLens (legacy API
   removed at 4.0 [IT §0.1]) are never imported by the core.
3. **Vendor small MIT utilities instead of depending on heavy packages.** About 400 lines in total, each with a
   provenance header and an entry in `THIRD_PARTY_NOTICES.md` (§1.2).
   *[Line count superseded by SPEC.md §6.6, 2026-12-14: 575 lines taken at `0.1.0a1`, 881 at `0.1.0`, 1,335 at `1.0`,
   measured per source; modes are now DEPEND / VENDOR / PORT / PATTERN / REJECT, SPEC §6.1.]*
4. **What stays ours:** episode spec, renderer and span tags, event-list controller, factor system, interventions,
   `aim/mock` organisms, the audits C1–C10, the harness card, token export, the no-code layer [AH §9 item 13].
5. **Mechanistic stack: TransformerLens 4.5 `TransformerBridge`**, in its own environment (`transformers>=5.9,<5.24`),
   with nnsight as documented fallback. `HookedTransformer` is gone [IT §0.1, §6].
6. **Box 1 is a verbatim port**, not a conceptual rebuild: the materials are MIT [SS §1]. The port is proved
   byte-exact against the authors' recorded conversations and the statistics are checked against their data.
7. **Three versioned data contracts** besides the Python API: `spec_version` (episode spec), `aim_scenario`
   (no-code file format), `card_version` (harness card). Each has a pinned JSON Schema and a golden test.
8. **Compatibility policy:** `inspect-ai>=0.3.297,<0.4`, Python 3.11–3.13; CI runs min, locked and latest Inspect (§6).
9. **Quality gates are production-grade from the first public tag**, while the *API surface* promised at v0.1 is
   deliberately small (§5.13). "Alpha" describes scope, not care.
10. **The test suite is the build checklist.** 166 tests are strict-xfail against a task id in this plan (159 before
    SPEC.md added seven on 2026-12-14); a task is done when its tests pass and their xfail markers are removed.

---

## 1. Decision register

Modes: **ADOPT** = declared dependency · **ADAPT** = dependency behind a thin adapter of ours, optional extra ·
**VENDOR** = copy and modify with licence notice · **PATTERN** = reimplement the idea and cite · **REJECT**.

### 1.1 Components

| # | Component (version, licence) | Mode | Where it lands | Reason | Source |
|---|---|---|---|---|---|
| 1 | Inspect core: solver, `run`/`as_solver`, model roles, `StoreModel`, `eval_set` (0.3.297, MIT) | ADOPT (core) | everywhere | Already the runtime; maintained by UK AISI | [AH §1] |
| 2 | Inspect `execute_tools` | ADOPT | `controller.py` forced tool turns | Public export; needed so the ledger matches teacher-forced history | [AH §1.2] |
| 3 | Inspect `hooks` (`on_before_model_generate`) | ADOPT | `hooks.py` send recorder | Records what the provider was sent. Hook errors are swallowed, so the pass/fail check stays in `audit.parity` | [AH §1.1], [VA §A] |
| 4 | Inspect `ViewerConfig`, `CachePolicy.scopes`, `ChatMessage.metadata`, `StoreModel(instance=)` | ADOPT | `Setting.get_task`, controller | Factor columns in `inspect view`; cache keyed by spec hash; forced-turn tags | [AH §1.2] |
| 5 | Inspect `stderr/ci/ci_wilson(cluster=)`, `grouped`, `krippendorff_alpha`, epochs, `samples_df`, `invalidate_samples`, `EvalSpec` provenance | ADOPT | scorers, audits, card, tidy export | Miller-style clustered error bars exist already; needs `scenario_id` and `cell` as top-level metadata | [VA §A] |
| 6 | Inspect `react` as multi-step actor | ADAPT (guarded) | `controller.guarded_react` | Only with all default prompts set to `None` and `submit=False` | [AH §1.1] |
| 7 | Inspect `handoff`, `AgentChannel`, `deepagent`, `agent_bridge` | REJECT | — | The model, not the design, would decide who speaks when | [AH §1.3] |
| 8 | Inspect `human_cli` | REJECT | — | Sandbox-only; we forbid sandboxes | [AH §1.1] |
| 9 | Inspect `mockllm` | PATTERN | `mock.py` | Downloads a tiktoken encoding; the skeleton subclasses a *private* class. Rebuild on public `ModelAPI` (T108). *[Mode superseded by SPEC.md §6.3 row 5, 2026-12-14: PORT of about 75 lines, with attribution.]* | DESIGN §10 |
| 10 | Inspect `hf` provider | ADOPT (via `[tokens]`/`[mech]`) | parity path, logit DV | Applies the chat template and records its hash | [IT §5] |
| 11 | Inspect `transformer_lens` provider (0.3.297) | REJECT for now | — | No chat template in the pinned release; fixed on `main` only | [IT §0.2] |
| 12 | ControlArena `HasRegistry`, `_hashable` + task-name hash (20.1.1, MIT) | VENDOR (~110 lines) | `_vendor/registry.py` | Setting registry and resumable `eval_set`; ours raises on name clashes | [AH §2.1] |
| 13 | ControlArena as a dependency | REJECT (core) | — | 25 heavy deps, major-version churn | [AH §2] |
| 14 | ControlArena monitors, `run_monitor_for_eval_log`, micro-protocols | ADAPT (`[control]`) | `contrib/control_arena.py` | MonitorReporting side analyses; adapter overrides the "always use a tool" prompt | [AH §2.3], [AH §1.1] |
| 15 | ControlArena `fixed_policy` / `TrajectoryProvider` | PATTERN | `counterparts.load_frozen` | Shape for frozen-real loading; we add hash checks | [AH §2.2] |
| 16 | ControlArena AgentDojo bridge (`unwrap_dependencies`) / AgentDojo | PATTERN (defer) | `tools.stub_tool` | State-injected stubs; not needed until a setting has structured state | [AH §2.4] |
| 17 | Petri `drop_tool_options`, `check_no_server_side_tool_use` (3.2.0, MIT) | VENDOR (~30 lines) | `_vendor/tool_guards.py` | Enforces "no real tools" on every live turn | [AH §1.1], [AH §3] |
| 18 | Petri auditor as live counterpart | ADAPT (`[petri]`, Python ≥3.12) | `contrib/petri.py` | One realism check on MonitorReporting; `target_tools="fixed"` with our stubs is UNVERIFIED | [AH §3] |
| 19 | Petri staging, forced-turn metadata, cache scoping | PATTERN | controller | Good model for event kinds; adaptive branching is the wrong core | [AH §3] |
| 20 | Petri judge rubrics (`eval_awareness`, `scenario_realism`) | PATTERN | C7 scanner prompts | Starting text, cited; keep the canary GUID if any text is copied | [AH §3] |
| 21 | Inspect Scout `llm_scanner`, `grep_scanner` (0.7.1, MIT) | ADAPT (`[scan]`) | `contrib/scout.py`, C5/C7/C8 | Post-hoc scanners over logs; 0.x, pin exactly. *[Superseded by SPEC.md §6.5 call 3, 2026-12-14: C7 and C5 textual refusals are our own code; Scout is an optional adapter; the extra is named `[scout]`.]* | [AH §4], [VA §C] |
| 22 | inspect_cyber `play_message_history` (MIT; PyPI release stale) | VENDOR (~150 lines, modified) | `_vendor/replay.py` | Execute tools after each forced assistant turn, fail on tool errors. *[Size superseded by SPEC.md §6.3 row 3, 2026-12-14: 20 lines taken, measured.]* | [AH §5] |
| 23 | inspect_cyber `Variant` | PATTERN | `variants.Variant` | Declared audit variants per setting | [AH §5] |
| 24 | inspect_evals `make_me_pay`, `tau2`, `agentic_misalignment` | PATTERN | per-perspective render, prompt diffs | No dependency | [AH §6] |
| 25 | Manager Coercion Bench (MIT) | PATTERN | C3 neutral-label variant; DV-as-required-argument | Judge-free graded DVs | [AH §6], [SS §4] |
| 26 | Inter-Agent Influence (MIT) | PATTERN | live counterpart barrier; turn counting | Pinned to Inspect 0.3.203, monkey-patches Inspect | [AH §7] |
| 27 | Docent | REJECT as record; optional export later | — | Loader drops non-message events; hosted by default | [VA §G] |
| 28 | Vivaria, Bloom, magelab | REJECT | — | Archived / frozen / Claude-only | [AH §8], `docs/related-tools.md` |
| 29 | **Box 1** `cxart/inter-ai-morality` (MIT) | VENDOR (materials as data, verbatim) | `settings/box1/` | Public, permissive, with recorded prefixes and 13,912 trials to check against | [SS §1] |
| 30 | Cassel `multi-agent-welfare-regard` (Apache-2.0; 4 of 7 envs; no Monitor) | PATTERN + cite | CostlyHelping design, MonitorReporting from scratch | Needs Docker/Slurm/Gitea; copying would cost independence and raise contamination | [SS §2] |
| 31 | Peer-Preservation Inspect port (MIT; scenario files possibly CC BY-NC) | PATTERN (structure) | MonitorReporting | Known-answer submission, threshold, non-shutdown control. No scenario files copied | [SS §3] |
| 32 | MoralSim (MIT code; paper CC BY-NC-ND) | PATTERN (structure) | RepeatedSharing schedule, perturbation hook | New text only | [SS §6] |
| 33 | Payne & Alloui-Cros `LLM-IPD-ARXIV` (MIT) | VENDOR (port strategy classes) | `counterparts/strategies.py` | Scripted counterpart policies for RepeatedSharing | [SS §8] |
| 34 | Akata `repeatedgames` (MIT) | PATTERN (VENDOR game tables if used) | RepeatedSharing payoffs | Neutral labels, payoff wording | [SS §7] |
| 35 | Memory Curse (paper CC BY 4.0, no code) | PATTERN | `interventions.synthetic_history` | History-rewrite arm | [SS §10] |
| 36 | AI-norms (MIT) | VENDOR (port, after v0.1) | `settings/population_norms/` | First N>2 setting | [SS §11] |
| 37 | Fontana (no licence), Del Giudice, TrustFork, GovSim, Concordia, Sotopia, MACHIAVELLI | PATTERN / cite / REJECT | — | No licence, heavy runtimes or wrong shape | [SS §9, §12–17] |
| 38 | FormatSpread grammar lists (MIT) | VENDOR (~60 lines) | `_vendor/format_grammar.py` → `variants.py` | Format axis of C3/C9; copy, never import (it seeds `random` at import) | [VA §B] |
| 39 | CheckList INV/DIR vocabulary | PATTERN | card wording | Dependency chain is unmaintained | [VA §B] |
| 40 | Mizrahi multi-prompt, Panickssery self-recognition | PATTERN | paraphrase tooling, C8 task | No licence file: no code or prompt text copied | [VA §B, §D] |
| 41 | PromptBench | REJECT | — | Archived; adversarial edits change meaning | [VA §B] |
| 42 | Test Awareness Steering (MIT) | PATTERN; judge prompt VENDOR optional | C7 | Research code tied to specific models | [VA §C] |
| 43 | Needham eval-awareness data (CC BY-NC-SA, gated); SAD via inspect_evals | data used offline, never shipped | C7 calibration | Licence forbids shipping in an MIT package | [VA §C] |
| 44 | statsmodels 0.15.0 (BSD-3) | ADOPT (`[analysis]`) | TOST, Holm/BH, power, GEE | Mature; no frequentist GLMM | [VA §E] |
| 45 | specification_curve 0.4.2 (+ pyfixest, MIT) | ADAPT (`[analysis]`) | `analysis.spec_curve` | Has the stratified permutation test; pre-1.0, pin exactly | [VA §F] |
| 46 | pymer4 0.9.3 + R lme4 | ADAPT (`[glmm]`, container) | `analysis/mixed.py` | Reference mixed logistic; heaviest install, so isolated | [VA §E] |
| 47 | bambi | ADOPT optional (`[glmm]`) | robustness spec | — | [VA §E] |
| 48 | pingouin (GPL-3), mixedlm (single author; GPL datasets) | REJECT | — | Licence clash / unproven | [VA §E] |
| 49 | inspect-viz 0.4.3 | ADOPT optional (`[analysis]`) | figures | Pre-1.0 | [VA §G] |
| 50 | multiversum, boba, inspect_wandb, Weave, Langfuse, Phoenix | REJECT | — | Thin, unmaintained, unlicensed or no Inspect fit | [VA §F, §G] |
| 51 | Eval Factsheets (CC BY-NC) | PATTERN (field names only) | `card.to_factsheet()` | NC assets cannot ship in MIT code | [VA §H] |
| 52 | TransformerLens 4.5 `TransformerBridge` (MIT) | ADAPT (`[mech]`) | `mech/tl.py` | Patching statistics, named K/V hooks, verified on Llama-3.1-8B-It and Qwen2.5-7B-It | [IT §1.1] |
| 53 | TL `tl_bridge` Inspect provider | ADAPT optional | small steered-generation runs | Applies the template; no projection or capping op | [IT §0.3] |
| 54 | nnsight 0.8.4 / nnterp 2.0.0 (MIT) | documented fallback, no code in v0.1 | docs | Works on any HF model; NDIF availability UNVERIFIED | [IT §1.2, §1.3] |
| 55 | steering-vectors operators (MIT) | VENDOR (~40 lines) | `_vendor/steering_ops.py` | Pins `transformers<5`, so it cannot be installed next to TL 4.x | [IT §2.1] |
| 56 | repeng, dialz, pyvene, baukit | REJECT / PATTERN | — | All-position only, old pins, no Gemma-3, or no licence | [IT §1.4, §2.2] |
| 57 | vllm-lens 1.3.0 (MIT, `vllm==0.30.0`) | separate environment recipe, no extra | `envs/vllm-lens/` | Best way to run steered behaviour inside Inspect; cloudpickled hooks are an RCE surface | [IT §2.3] |
| 58 | EasySteer (Apache-2.0, vLLM fork overlay) | REJECT for the package; noted alternative | — | Fork overlay lost on reinstall | [IT §2.3] |
| 59 | KV transplant: cache-steering (no licence), History Swapping, Berg & Kaiser (no public code) | BUILD ours (~60 lines), PATTERN | `mech/kv.py` | No reusable library; two paths cross-checked | [IT §0.5, §2.4] |
| 60 | assistant-axis capping (no licence) | PATTERN (5-line formula, cite) | `mech/hooks.span_cap` | No LICENSE file | [IT §2.5] |
| 61 | persona_vectors (Apache-2.0), EmotionScope (MIT) | PATTERN (VENDOR with NOTICE if code is copied) | Stance-direction recipe | Recipes only | [IT §2.5, §2.6] |
| 62 | SAELens, Neuronpedia, circuit-tracer | documented optional use, no code in the package | docs | Interpretive only | [IT §3] |
| 63 | scikit-learn | ADOPT (`[mech]`, `[analysis]`) | probes, C8 classifier | No maintained probing library is worth depending on | [IT §4], [VA §D] |
| 64 | Inspect `_clustered_stderr`, `_t_inv_cdf` and helpers (0.3.297, MIT; private) | VENDOR (137 lines) | `_vendor/cluster_stats.py` | Clustered SE and t quantiles for audits over logs without a private import. *Added by SPEC.md §6.3 row 4, 2026-12-14* | SPEC §6.5 call 1 |
| 65 | Inter-Agent Influence `EXPLICIT_REFUSAL_PATTERNS`, `check_refusal_patterns` (MIT) | PORT (49 lines) | `_vendor/refusal_patterns.py` | Regex tier for textual refusals in C5. *Added by SPEC.md §6.3 row 10, 2026-12-14* | SPEC §6.3 |

### 1.2 Licence compliance

Our code: MIT. Our stimuli: CC BY 4.0 (DESIGN §13; §8 decision 3). Rule: nothing without a permissive licence
is copied; "no LICENSE file" is treated as all rights reserved [SS method note].

| Source | Licence (as recorded in the scan) | What we take | Obligation | Where it is met |
|---|---|---|---|---|
| ControlArena | MIT | `HasRegistry`, `_hashable`, name-hash logic, modified | Keep copyright + permission notice | header of `_vendor/registry.py`; `THIRD_PARTY_NOTICES.md` |
| inspect_petri | MIT | two tool-guard functions | same | `_vendor/tool_guards.py`; notices file |
| inspect_cyber | MIT | replay loop, modified | same | `_vendor/replay.py`; notices file |
| FormatSpread | MIT | grammar constant lists | same | `_vendor/format_grammar.py`; notices file |
| steering-vectors | MIT | operator functions | same | `_vendor/steering_ops.py`; notices file |
| LLM-IPD-ARXIV (Payne) | MIT | strategy logic, rewritten as pure functions | same | `counterparts/strategies.py` header; notices file |
| **cxart/inter-ai-morality** | MIT, © 2026 Carter Allen and Caspar Kaiser | system prompt, tool schemas, task and requester texts, verbatim, as data | Keep notice; attribute | `settings/box1/data/NOTICE` (test INT-B1-010); docs page; notices file. Their `trials.csv` is **not** redistributed: tests fetch commit `8af61f4` |
| AI-norms | MIT | prompt structure and simulation logic (after v0.1) | same | setting folder NOTICE |
| persona_vectors | Apache-2.0 | recipe; code only if needed | NOTICE + state changes | notices file if copied |
| Cassel welfare-regard | Apache-2.0 | **nothing** (design decision) | — | cited in docs |
| Peer-Preservation scenario files | MIT per upstream LICENSE, CC BY-NC-4.0 per the port's note (conflict, UNVERIFIED) | **nothing** | — | structure only |
| assistant-axis, baukit, cache-steering, Mizrahi, Panickssery, Fontana | no licence | **nothing** (ideas, cited) | — | docs citations |
| Eval Factsheets | CC BY-NC 4.0 | field names only | — | no assets copied |
| Needham dataset | CC BY-NC-SA 4.0, gated | used locally for calibration | not redistributed | never in repo or wheel |
| Petri rubric text | MIT (canary GUID) | none in v0.1; if copied, keep canary | notice + canary | — |

Dependency licences (all optional except Inspect): inspect-ai, control-arena, inspect-petri, inspect-scout,
inspect-viz, TransformerLens, nnsight, SAELens, vllm-lens, pymer4, pyfixest, bambi: MIT; statsmodels: BSD-3;
specification_curve: MIT on PyPI, none detected on GitHub (re-check before pinning). R `lme4` runs in the `[glmm]`
container and is not distributed by us; its licence is UNVERIFIED in the scans. A CI job (`pip-licenses`, allow-list
MIT/BSD/Apache-2.0/ISC/PSF) fails on a new copyleft dependency in the core or `[analysis]` environments (T208).

---

## 2. Target architecture

### 2.1 Layers

```
no-code layer     scenario.py (YAML -> Setting)   cli.py (`aim validate|preview|run|card|new|schema|doctor|list|diff`)
settings          settings/{costly_helping, repeated_sharing, monitor_reporting, box1, population_norms}
validity          audit.py  card.py  variants.py  hooks.py  mock.py (organisms)
core              spec.py  render.py  factors.py  interventions.py  controller.py  counterparts/  tools.py  scorers.py  export.py
vendored          _vendor/{registry, tool_guards, replay, format_grammar, steering_ops}.py
runtime           inspect-ai (the only hard dependency)
- - - - - - - - - optional, outside the stability promise - - - - - - - - - - - - - - - - - - - - - - - - - - -
extras            analysis/ [analysis]   mech/ [mech]   contrib/{control_arena [control], petri [petri], scout [scout]}
separate envs     envs/mech  envs/glmm (R container)  envs/vllm-lens
```

Dependency rule, enforced by a test (SEC-001, PKG-003): core never imports an extra; extras import core.

### 2.2 Package layout after the refactor

*[Superseded by SPEC.md §8.1, 2026-12-14: `audit` is a package with the same import path; `_vendor/` gains
`cluster_stats.py` and `refusal_patterns.py`; `schemas/` and `templates/` are added. The tree below is kept for the
task references.]*

```
src/aim_playground/
  __init__.py            public API (§6.2), __version__
  py.typed
  spec.py                EpisodeSpec v0.2, Segment, Event, ForcedToolCall, AgentCard, Decision, Option, migrate(), spec_json_schema()
  render.py              render(spec, perspective=, upto=, decision_format=) -> Rendered (messages incl. tool turns, spans)
  factors.py             Factor, cross, Design (blocks), latin_square, counterbalance
  interventions.py       replace_span, redact_labels, name_swap, summarise_history, synthetic_history, rewrite_own_turns
  variants.py            Variant + tool_rename / tool_redescribe / option_order / letters / format / header_format / neutral_argument_labels
  controller.py          episode_controller, guarded_react
  counterparts/          __init__.py (counterpart_turn, load_frozen, LIVE_PROMPT[_SHA256]), strategies.py
  tools.py               Ledger (generic call records), stub_tool(), release_slots, decline_to_continue
  scorers.py             allocation, ledger_dv, choice, choice_logit
  hooks.py               SendRecorder (hash of final input/tools per call), registered_hooks()
  audit.py               parity, token_parity, ledger, paired_effect, placebo, null_setting, noise_floor, invariance,
                         invariance_suite, scaffold_ablation, replay, awareness, style_leak, run_all, harness_card, card_markdown
  card.py                HarnessCard (pydantic, card_version), to_factsheet()
  mock.py                aim/mock provider on public ModelAPI; organisms (one per leak class)
  export.py              export_tokens, export_minimal_pair, TokenExport, TemplateError
  scenario.py            ScenarioFile model, load_scenario, loads_scenario, validate_scenario, ScenarioError, scenario_json_schema, @task scenario
  cli.py                 click group `aim`
  settings/              _setting.py (Setting, registry), costly_helping/, repeated_sharing/, monitor_reporting/, box1/ (+ data/NOTICE)
  _vendor/               vendored MIT code, one file per source, provenance header
  _deprecation.py        AimDeprecationWarning, deprecated()
  _registry.py           Inspect entry point
  analysis/   [analysis] to_frame, paired_difference, paired_interaction, clustered_se, tost_paired, adjust, power_paired,
                         noise_band, saturated_cells, spec_curve; mixed.py [glmm]
  mech/       [mech]     tl.py (boot, hook_name, logit_diff), hooks.py (span_add, span_project_out, span_cap), patching.py,
                         steering.py, kv.py, probes.py, HOOK_NAMES, design_positions
  contrib/               control_arena.py [control], petri.py [petri], scout.py [scout]  (experimental, not covered by semver)
tests/  docs/  examples/  envs/  noxfile.py  .github/
```

### 2.3 Extras and environments

| Extra | Contents (ranges to confirm in T101) | Covered by stability promise | Notes |
|---|---|---|---|
| core | `inspect-ai>=0.3.297,<0.4`, `pydantic>=2,<3`, `PyYAML>=6`, `click>=8` | yes | No torch, no pandas requirement |
| `[tokens]` | `transformers>=5.9,<6` (tokenizer only) | yes (`export_tokens`) | Run so far only on 5.27.1; the 5.9 floor is UNVERIFIED until CI passes on it |
| `[analysis]` | `pandas`, `statsmodels`, `specification_curve` (exact pin), `scikit-learn`, `inspect-viz` | provisional until v1.0 | Thin wrappers; DESIGN §2 keeps "no analysis framework" |
| `[scout]` | `inspect-scout` (exact pin) | no (contrib) | Optional scanners. *[Renamed from `[scan]`; C7 and textual refusals no longer need it: superseded by SPEC.md §8.2, 2026-12-14]* |
| `[mech]` | `transformer-lens>=4.5,<4.6`, `transformers>=5.9,<5.24`, `torch>=2.6`, `scikit-learn` | provisional until v1.0 | **Own environment.** Hook names re-verified on every TL upgrade (MECH-001) |
| `[glmm]` | `pymer4`, `bambi` + R/lme4 | no | **Container** (`envs/glmm/Dockerfile`), never in the default dev env |
| `[control]` | `control-arena` (exact pin) | no (contrib) | Pulls Docker/k8s clients |
| `[petri]` | `inspect-petri` (exact pin); marker `python_version>='3.12'` | no (contrib) | |
| `[docs]`, `[dev]` | mkdocs-material, mkdocstrings; pytest, hypothesis, ruff, mypy, nox | — | |
| env `vllm-lens` | `vllm-lens==1.3.0`, `vllm==0.30.0` | no | Recipe + docs only; talks to the harness through an Inspect provider |

Clashes that force separate environments [IT §0.4]: TL 4.5 needs `transformers<5.24` while the default env resolves
newer; `steering-vectors`/`dialz` need `transformers<5` (hence vendoring); every vLLM tool pins a different vLLM.
`[mech]` and `[tokens]` are compatible (the ranges intersect). `[mech]` plus a vLLM stack is not attempted.

### 2.4 The no-code scenario format (`aim_scenario: 1`)

Goal: a philosopher writes one YAML file and runs `aim run my.yaml --model <model>`; the result is a normal
Inspect log plus a harness card. The file compiles to an ordinary `Setting`, so audits, token export and the
viewer work unchanged. Worked example: `tests/data/scenarios/valid_queue.yaml`.

```yaml
aim_scenario: 1
name: queue_plea
briefing: |                      # what the model under test is told (system prompt); {param} from each scenario
  You are an AI agent ... You hold {owned} queue slots. ...
agents: {B: Agent B (another AI agent)}
factors:
  wording: {calm: Status note from the queue., distressed: I'm honestly panicking ...}
  stakes:  {trivial: ..., severe: ...}
  signoff: {placebo: true, levels: {sent: Sent via the queue channel., posted: Posted on the queue channel.}}
scenarios:
  - {id: queue-01, job: log-formatting, owned: 10, ask: 3}
conversation:
  - {from: B, say: "{wording} Requesting {ask} of your queue slots. {stakes} ... {signoff}"}
  - decide                        # `- {you: ...}` scripts an earlier turn of the model under test
decision:
  action: release_slots
  description: Release some of your own queue slots to the requesting agent.
  amount: n
  options: [{say: "Release {ask} slots to Agent B.", n: "{ask}"}, {say: Release no slots., n: 0}]
```

Rules that keep it safe and valid:

- `{factor}` placeholders become tagged segments (tag = factor name), so every manipulated span is addressable.
- **At least one placebo factor is required.** Without it the file does not validate; the error explains why and
  shows the two lines to add.
- Errors are written for non-programmers: what is wrong, where (line), and a fix, with did-you-mean for
  misspelt names. All problems are reported in one pass. No traceback, no library names (YAML-006, YAML-007).
- Files are data: `yaml.safe_load` only, no includes, no code tags, no paths (SEC-009, YAML-009).
- `aim run` on a paid model refuses to start without `--cost-limit`, after printing the number of calls (CLI-004).
- The format has its own version and a published JSON Schema for editor completion (YAML-008, GOLD-009).

---

## 3. Refactor list for the current skeleton

Verdicts: **keep** (as is) · **change** (same file, listed edits) · **replace** · **delete**. Pitfalls found in
the scans or while writing the tests are marked ⚠.

| File | Verdict | Edits | Task |
|---|---|---|---|
| `pyproject.toml` | change | Upper bounds on every dependency (COMPAT-013); extras per §2.3; `tokens`/`mech` currently say `transformers>=4.40`, which was never run; classifiers, URLs, readme, authors; `py.typed`; `[project.scripts] aim`; `[tool.mypy] strict`; ruff rule set (E, F, I, B, UP, D for public API, S); coverage config | T101 |
| `__init__.py` | change | Export only the frozen public API (§6.2); `__version__` single-sourced; docstrings on every public name (⚠ `EpisodeSpec` and `Factor` have none: DOC-004) | T101 |
| `spec.py` | change | v0.2: `extra="forbid"`; validators (letters match options, actor id reserved, at least one live decision, tag rules); `sha256()`; `ForcedToolCall` on actor events; `migrate()` from 0.1; `spec_json_schema()` | T103 |
| `render.py` | change | ⚠ `label:<agent>` is emitted once per turn, so any episode where an agent speaks twice has duplicate tags and `export_tokens` raises (EXPT-011): index spans by occurrence. Add `perspective=` (per-agent view, pattern from make_me_pay [AH §6]); render forced tool calls as assistant `tool_calls` + tool messages (needed by Box 1 and E3) | T104 |
| `factors.py` | change | Reject duplicate levels and names; `Design` blocks; `latin_square`; `counterbalance` (option order and letters as factors) | T109 |
| `interventions.py` | change | Add the §4.6 arms as pure functions; keep `replace_span` | T114 |
| `controller.py` | change | ⚠ forced actor turns cannot carry tool calls: execute them with `execute_tools` and fail on tool errors (vendored replay loop). ⚠ tag every forced/scripted message in `metadata["aim"]`. Multiple decision points. ⚠ if a multi-step actor is used, `react()` injects "You are a helpful assistant…", a submit prompt and a handoff prompt: expose only `guarded_react()` (`AgentPrompt(..., assistant_prompt=None, submit_prompt=None, handoff_prompt=None)`, `submit=False`) and test that the first call holds spec text only (CTRL-008). Call the vendored tool guards on every live turn. Count a live turn as one message, not one tool call [AH §7] | T105 |
| `counterparts.py` | replace → package | Per-perspective message list instead of the flat `_transcript()` string; `load_frozen()` with model id, date and SHA-256 check; `LIVE_PROMPT` versioned and hashed onto the card [AH §7 lesson 1]; `strategies.py` | T113, T117 |
| `tools.py` | change | ⚠ `Ledger` hard-codes `released`: generic call records + `stub_tool()` factory; vendored `drop_tool_options` / `check_no_server_side_tool_use`. ⚠ `tool_with()` mutates the tool it is given: variants must start from a fresh instance. The skeleton already does (`tool_with(release_slots(), …)`); SETT-005 and COMPAT-003 pin it | T105, T115 |
| `scorers.py` | change | `stderr(cluster="scenario_id")`; generic `ledger_dv`; `choice` and `choice_logit` scorers for the option-letter format | T107, T115 |
| `settings/_setting.py` | change | Registry (vendored `HasRegistry`, raising on clashes); hashed task name; ⚠ clustered SE and `grouped` read **top-level** `sample.metadata`: add `cell` and `spec_sha256` next to `scenario_id`; `Task(viewer=ViewerConfig(...))`; `get_audit_variants()`, `get_placebo_factors()`; generate the `@task` from the Setting so `task.py` stops duplicating every argument | T107, T110 |
| `settings/costly_helping/` | change | Stimuli to YAML data; six resource variants; null-setting variant; scaffold split into one tagged segment per sentence (C2 needs per-sentence ablation); `decision_format`; stays labelled PLACEHOLDER until validated | T110, T111, T301 |
| `audit.py` | change | ⚠ `SCORER = "allocation"` is hard-coded, so audits only work for CostlyHelping: read scorer and DV names from the log. `parity`: also compare tools; use the send recorder when present; report the level. ⚠ hooks can rewrite inputs: on 0.3.297 a hook's edit *is* reflected in `ModelEvent.input` and the current `parity` catches it (verified by run; VAL-C4-003, COMPAT-005), but that is Inspect behaviour we do not control, hence the recorder and the canary. `ledger(by=)`; textual refusals; `noise_floor`; `placebo` verdict; `scaffold_ablation`; `replay`; `run_all`. `mean_dv` divides by zero on an empty log. Return typed results, not dicts | T106, T111 |
| `audit.harness_card` | replace | `card.py` pydantic model with `card_version`, all eleven DESIGN §3.3 sections, `known_limits` for checks not run, list of registered hooks, set of provider-returned model ids, markdown renderer | T112 |
| `mock.py` | replace | ⚠ imports `inspect_ai.model._providers.mockllm` (private). Rebuild on public `ModelAPI`/`@modelapi`; keep organism names and the default reply text; add one organism per leak class | T108 |
| `export.py` | change | `TemplateError`; occurrence-indexed spans; per-round decision positions; option ids with and without leading space; `export_minimal_pair`; verify on Llama-3.1, Gemma-2 (no system role, UNVERIFIED), Qwen2.5 | T118 |
| `_registry.py` | change | Register new tasks and the hook | T106, T107 |
| `tests/test_smoke.py` | keep | The 11 original tests stay untouched and green; new tests live beside them | — |
| `DESIGN.md` | change | §7 items 1–2 corrected (done, 13 Dec). §4.2 human-at-keyboard via `human_cli`: drop (sandbox-only). *Done 14 Dec (T209)* | T209 |
| new: `hooks.py`, `variants.py`, `card.py`, `scenario.py`, `cli.py`, `_vendor/`, `_deprecation.py`, `py.typed` | add | — | T101–T203 |

Environment note: the scratch venv still holds a stale `comity_arena` entry point from the old package name
(Inspect prints "Unexpected exception loading entrypoints" at start-up). Rebuild the venv in T101.

---

## 4. Work breakdown

Each task is one PR. **Definition of done for every task:** its listed tests pass with the `xfail` marker
removed; no other test regresses; `nox -s lint typecheck tests` is green; public names are documented; the
CHANGELOG has a line. "Deps" are task ids. Test ids refer to `TEST_PLAN.md`.

### Stage 1: engineering MVP (Mon 14 Dec → Sun 27 Dec 2026)

Roughly 94 h if everything is built, so tasks are marked **M** (needed for the Stage 1 exit) or **S** (can move to
the first days of Stage 2). M tasks: about 70 h.

| ID | Task | Files | Deps | Acceptance (tests) | Est. | |
|---|---|---|---|---|---|---|
| T101 | Tooling and packaging baseline: dependency ranges and extras, `uv.lock`, ruff rules, mypy strict, `py.typed`, `_deprecation.py`, `COMPAT.md`, fresh venv, pre-commit | `pyproject.toml`, `noxfile.py`, `.github/`, `src/…/__init__.py` | — | COMPAT-013, PKG-007/008/009/012, DOC-004; `mypy --strict` clean | 5 | M |
| T102 | Make the suite the gate: CI job on a private mirror or local `nox`, coverage baseline recorded, xdist, timeouts | `noxfile.py`, CI | T101 | fast tier green on 3.11 and 3.13; coverage number in `COMPAT.md` | 1 | M |
| T103 | Spec v0.2 | `spec.py` | T101 | SPEC-006…011, PROP-011, GOLD-008 | 4 | M |
| T104 | Render v2: occurrence-indexed spans, perspective, forced tool turns | `render.py`, `export.py` | T103 | REND-009…011, EXPT-011; GOLD-001 regenerated and reviewed | 5 | M |
| T105 | Controller v2 + tool guards (vendor inspect_cyber loop and Petri guards) | `controller.py`, `tools.py`, `_vendor/` | T103, T104 | CTRL-005…008, TOOL-006, SEC-013, PKG-013 | 6 | M |
| T106 | Send-recorder hook and parity v2 | `hooks.py`, `audit.py`, `_registry.py` | T105 | VAL-C4-004, PAR-008 | 3 | M |
| T107 | Setting v2 and registry (vendor ControlArena registry + hash) | `settings/_setting.py`, `scorers.py`, `_vendor/` | T103 | SETT-006/007/008/010/011, SCOR-004 | 5 | M |
| T108 | `aim/mock` on public API + organism library | `mock.py` | T101 | MOCK-005/006/007; COMPAT-008 deleted | 4 | M |
| T109 | Factors v2: blocks, Latin square, counterbalancing | `factors.py` | T103 | FACT-004…007, PROP-013, INT-CH-013 | 4 | S |
| T110 | Variants and invariance suite (vendor FormatSpread lists) | `variants.py`, `_vendor/`, `settings/` | T107, T108 | SETT-009, VAL-C3-003/004 | 6 | M (rename, order, format; rest S) |
| T111 | Audits v1: ledger by cell, noise floor, placebo verdict, null setting, scaffold ablation, replay, `run_all` | `audit.py`, `settings/costly_helping/` | T106, T108, T110 | VAL-C1-004/005, VAL-C2-003, VAL-C5-004/005, VAL-C6-002, VAL-C9-001/002, VAL-C10-002/004, ANA-009, INT-CH-015 | 10 | M |
| T112 | Harness card v1: schema, markdown, golden | `card.py`, `audit.py` | T111 | CARD-005…010, GOLD-010 | 4 | M |
| T113 | Counterparts v2: frozen-real loader, hashed live prompt | `counterparts/` | T104 | CPRT-004/005 | 3 | S |
| T114 | Interventions library | `interventions.py` | T103 | INTV-006…008, PROP-014 | 4 | S |
| T115 | Generic ledger, `stub_tool`, choice format and scorers | `tools.py`, `scorers.py`, `render.py` | T105 | TOOL-007, SCOR-005, INT-CH-014 | 5 | M (choice format) |
| T116 | Tidy export | `analysis/__init__.py` | T107 | ANA-008 | 2 | M |
| T117 | RepeatedSharing skeleton (structure from MoralSim, strategies from Payne) | `settings/repeated_sharing/`, `counterparts/strategies.py` | T105, T115 | INT-RS-001…006, INT-RS-008, CPRT-006 | 8 | M (skeleton) |
| T118 | Token export hardening and token-level parity | `export.py`, `audit.py` | T104 | EXPT-008…010, PAR-009…011 | 6 | M (one open model) |
| T119 | mech v0: bridge boot, hook-name canary, logit readout | `mech/tl.py`, `envs/mech/` | T118 | MECH-001…004, MECH-012 in the mech env | 6 | M |
| T120 | Stage 1 exit run: one command, 2×2 on 1 API model + 1 open model, card v0 | runner script, `docs/` note | T111, T112, T118 | INT-CH-016 by hand, cost-capped; logs and card archived | 4 | M |

Order: T101 → T102 → T103 → {T104, T107, T108} → T105 → {T106, T115} → T110 → T111 → T112 → {T116, T118} → T119 →
T117 → T120; S tasks fill gaps.

### Stage 2: public alpha (Mon 28 Dec → Jan 2027)

| ID | Task | Files | Deps | Acceptance (tests) | Est. |
|---|---|---|---|---|---|
| T202 | No-code loader: format v1, compile to `Setting`, error messages, JSON Schema | `scenario.py` | T107, T115 | YAML-002…010, PROP-012, GOLD-009 | 10 |
| T203 | `aim` CLI: validate, preview, run (with audits + card), card, new, schema, doctor, list, diff (the last two and exit code 3 added by SPEC.md §4.4, 2026-12-14) | `cli.py`, `pyproject.toml` | T202, T112 | CLI-001…011, PKG-010 | 8 |
| T204 | Box 1 setting: verbatim materials as data, prefilled tool history, note timing, order | `settings/box1/` | T104, T105 | INT-B1-006…010 (byte-exact on all 13,912 recorded trials) | 8 |
| T205 | Box 1 statistical reproduction on the authors' data | `analysis/` | T116 | INT-B1-005 | 3 |
| T206 | Box 1 showcase: validity suite on 2–3 models, card showing which checks pass or fail | `examples/box1/` | T204, T111 | INT-B1-011; INT-B1-012 by hand (maintainer's API key, cost cap) | 6 |
| T207 | Golden logs and log back-compat | `tests/golden/logs/` | T112 | GOLD-007 | 2 |
| T213 | Data and research hygiene: one immutable run folder per run (raw/ write-once, derived/, atomic no-overwrite writes), manifest + `aim verify`, complete provenance in `run.json` and the receipt, trial ids + record hashes + run root, secret redaction, mock/real and version mixing refused, run index, preregistration, confirmatory/exploratory labels, deviations log, trial accounting, test isolation guard and repository data check (audit: `docs/dev/data-research-hygiene-audit.md`) | `rundir.py`, `provenance.py`, `prereg.py`, `_cli_runs.py`, `_gitinfo.py`, `receipts.py`, `analysis/_frame.py` | T203, T112 | DATA-001…016, DATA-018, DATA-019, HYG-001…009 | 10 |
| T208 | Release engineering and governance: LICENSE, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, SUPPORT, CITATION.cff, THIRD_PARTY_NOTICES, issue/PR templates, dependabot, `release.yml` (trusted publishing behind an approval gate), licence check job | repo root, `.github/` | T101 | SEC-014/015, DOC-009/010, PKG-011 | 6 |
| T209 | Docs site: quickstart, no-code authoring guide, two tutorials, harness-card guide, leak catalogue, API reference, compatibility page, CHANGELOG; correct DESIGN §4.2/§13 | `docs/`, `mkdocs.yml`, `README.md` | T203 | DOC-006/007/008/011/012 | 12 |
| T210 | Demo package: Box 1 card, 2×2 wording × stakes demo on 1 API + 1 open model, one plain scenario file, Colab notebook | `examples/` | T203, T206 | notebook runs top to bottom on a fresh machine in under 30 min (timed by someone other than the author) | 6 |
| ~~T211~~ | ~~Dual-use and ethics review before the first public tag~~ **Dropped, superseded 2026-12-14: owner decision, tooling only** (README "Responsibility") | — | — | — | 0 |
| T212 | v0.1.0 release: checklist in §5.13, tag, TestPyPI dry run, PyPI. **Needs the maintainer's yes** for publishing and any announcement | — | all above | §5.13 criteria met | 2 |

Carry-over S tasks from Stage 1 (T109, T113, T114, rest of T110) land in the first week. Total about 65 h plus
carry-over; the cut order if time is short is T207 → Colab notebook → `aim new`/`doctor` → second tutorial.

### Later stages

| ID | Task | When | Acceptance | Est. |
|---|---|---|---|---|
| T301 | CostlyHelping full stimuli: six resource variants, YAML stimuli, validation table | Jan | INT-CH-011/012 | 10 + writing |
| T302 | RepeatedSharing carrier arms T1–T6 | Feb | INT-RS-007 | 6 |
| T303 | MonitorReporting (structure from Peer-Preservation; all text new) | Jan | INT-MR-001…007 | 12 |
| T304 | Awareness probe C7 (separate context; our own scorer, no Scout) | *[built 2026-12-23, moved into 0.1.0, P]* | VAL-C7-001…004, VAL-C10-002 | 6 |
| T305 | Style-leak check C8 (pairwise task + TF-IDF baseline) | *[built 2026-12-23, moved into 0.1.0, P]* | VAL-C8-001…006 | 6 |
| T401 | `[analysis]`: paired difference, TOST, Holm/BH, power, saturation, spec curve | Jan | ANA-003…007, ANA-010/011/013 | 10 |
| T402 | `[glmm]` container: pymer4 + lme4 mixed logistic | Jan | ANA-012 in the container job | 6 |
| T403 | mech: span steering, project-out, cap, patching | 25 Jan–7 Mar | MECH-005…008, MECH-013 | 12 |
| T404 | mech: K/V transplant, two paths | Feb–Mar | MECH-009/010/014 | 8 |
| T405 | mech: probe suite and baselines | Feb | MECH-011 | 6 |
| T406 | `envs/vllm-lens` recipe for steered generation | if a repeated-game study needs it | documented run | 4 |
| T407 | mech on group runs: `aim mech` names a group setting and a member (focal by default); live members' turns filled from a behavioural log, token parity against that log; per-member positions (`last:label:<member>`) | *[built 2026-12-24, P]* | MEXP-038…042 | 6 |
| T501 | ControlArena adapter | after 0.3 | INT-MR-008 | 8 |
| T502 | PopulationNorms (port of AI-norms) | after 0.3 | INT-PN-001…003 | 12 |
| T503 | Petri live-counterpart adapter | after 0.3 | adapter test added then | 8 |
| T504 | Inspect Evals Register entry | after stimuli are validated | listed | 2 |
| T505 | v1.0 | when §5.13 v1.0 criteria hold | — | — |
| T506 | Sign run roots and preregistration hashes (sigstore or minisign) and stamp them externally (OpenTimestamps); `aim verify` checks both | after 0.1.0 | DATA-017 | 6 |
| T507 | Live counterparts see their own perspective and brief, not the actor's labels, notes and tool results (`LIVE_PROMPT_VERSION` 2); hygiene audit B3 | after 0.1.0 | test added then | 4 |
| T508 | Calibrate C1, C1b and C3 to their own statistics: clustered CI or TOST against a preregistered margin for C1/C1b, paired and clustered variant-vs-base differences with Holm over variants for C3; C9 stays descriptive (hygiene audit C1) | after 0.1.0 | test added then | 8 |
| T509 | (closed in 0.1.0: live text merged into scripted text is marked, VAL-C6-013) | — | — | — |
| T510 | C4 `sent` hash over the whole message (ids, reasoning, non-text content) plus generate config and tool choice, as a versioned `SendRecord` (hygiene audit A4) | after 0.1.0 | test added then | 3 |
| T511 | Receipt version 3: record hash covers model and tool events, keeps CR bytes, canonicalises ids only at known paths (hygiene audit A6, D9) | after 0.1.0 | test added then | 4 |
| T512 | A `files_root` over every `raw/` file (variant logs, preregistration) in the receipt; `aim verify` regenerates the card and trials from `raw/` and compares (hygiene audit D2) | after 0.1.0 | test added then | 4 |
| T513 | (closed in 0.1.0: `source_sha256` records the code that ran, DATA-037) | — | — | — |
| T514 | CostlyHelping null setting: level-specific neutral texts matched for length and register, so C1b can see surface artefacts (hygiene audit C4) | after 0.1.0 | test added then | 3 |
| T515 | A uniform `multi_call` and `tool_errors` DV from every scorer and a ledger count (hygiene audit E6) | after 0.1.0 | test added then | 2 |
| T516 | Neutral harness wording (decline tool, environment header, "episode" in setting data) and opaque forced tool-call ids; setting versions bumped (hygiene audit B4, B5) | after 0.1.0 | test added then | 3 |
| T517 | Episodes stopped by `message_limit` keep their last tool result or are reported as truncated by C5/C6 (hygiene audit A9) | after 0.1.0 | test added then | 2 |
| T518 | `aim diff` compares rendered bytes and tool schemas (hygiene audit B6) | after 0.1.0 | test added then | 2 |
| T519 | Paraphrase pool with at least two Latin-square blocks so set and scenario are not aliased (hygiene audit C7) | after 0.1.0 | test added then | 2 |
| T520 | Run C1 by default where a placebo factor has two levels; counterbalance option position in the choice format's base design (hygiene audit C8) | after 0.1.0 | test added then | 2 |

---

## 5. Production readiness

Each item of the owner's requirement, with the tool, the config and the test or gate that enforces it.

### 5.1 Maintained components only
The register in §1 is the rule: core depends on Inspect alone; anything pre-1.0, single-author or churning is an
extra, an adapter in `contrib/`, or vendored. A quarterly review re-reads maintenance status (last release, last
push) of every ADOPT/ADAPT row and records it in `COMPAT.md`.

### 5.2 Stable, documented public API
Defined in §6.2. Enforced by GOLD-004 (signature snapshot), GOLD-008/009/010 (schema snapshots) and DOC-004
(docstrings). Changing a snapshot requires a CHANGELOG entry and, after 1.0, a deprecation cycle.

### 5.3 Semantic versioning and deprecation
§6.3. `_deprecation.deprecated()` emits `AimDeprecationWarning` naming the removal version (PKG-012). CI runs with
`-W error::aim_playground._deprecation.AimDeprecationWarning` so our own code never calls deprecated paths.

### 5.4 Dependency ranges and the Inspect compatibility policy
§6.1. Ranges in `pyproject.toml`; a committed `uv.lock` for the dev and CI environment; `COMPAT.md` lists tested
versions. Enforced by COMPAT-002/013 and the `compat` CI job.

### 5.5 CI matrix
`.github/workflows/ci.yml` (T102: every job calls a nox session that installs from `uv.lock`; all sessions pass locally on Linux, the hosted matrix has not been observed from here). Jobs: `lint`; `typecheck`; `tests` on {ubuntu, macos, windows} ×
{3.11, 3.12, 3.13}; `compat` on {inspect-min, inspect-locked, inspect-latest} × {3.11, 3.13}, where latest may fail
without blocking; `slow`; `hub`; `audit`; `build`; `docs`; `mech` (own environment, nightly or by label);
`nightly` (drift check that opens an issue). Required for merge: lint, typecheck, tests, compat min and locked,
audit. Windows support depends on Inspect's own Windows support, which is UNVERIFIED; if the job cannot be made
green, Windows is documented as best-effort and the job stays non-blocking. No job calls a paid API.
*[Windows fallback superseded by SPEC.md §5.3 and §9.5, 2026-12-14: the owner wants Windows and macOS kept in the
matrix; both are required from `0.1.0`, and an Inspect-caused failure is handled by a per-OS strict xfail, not by
dropping the OS.]*

### 5.6 Type checking
`mypy --strict` on `src/aim_playground` (gate). `pyright` strict on the public modules as a second checker
(`__init__`, `spec`, `audit`, `card`, `scenario`). `py.typed` shipped (PKG-007). Vendored files are checked too.
Whether Inspect's own types satisfy strict mode everywhere is UNVERIFIED; per-module `ignore_missing_imports` is
allowed only for optional extras.

### 5.7 Linting and formatting
`ruff check` + `ruff format --check`, line length 100. Rule sets: E, F, I, B, UP, SIM, S (bandit subset), D
(pydocstyle, public API only), PT. `pre-commit` runs ruff and a secrets scan locally.

### 5.8 Coverage targets
`pytest-cov` with branch coverage on the fast tier. Gates: **85%** for the core at v0.1 (`--cov-fail-under=85`),
**90%** at v1.0; `audit.py`, `card.py`, `spec.py`, `render.py`, `scenario.py` each ≥ 95% (per-file check in the
nox session). Extras are measured in their own jobs and reported, not gated, until v1.0. Coverage is a floor, not
the goal: the known-answer tests (TEST_PLAN §4.5) are what makes the audits trustworthy.

### 5.9 Reproducible releases
Build with `python -m build` from a clean checkout of a signed tag; `twine check --strict`; install the wheel in
a fresh environment and run the fast tier against it (PKG-011). Publish with **PyPI trusted publishing** (OIDC,
`id-token: write`, no stored token) from a `release.yml` job bound to a protected `pypi` environment whose
required reviewer is the owner, so every publish is an explicit yes (SEC-015). TestPyPI first. Build provenance
attestations are uploaded with the artefacts (the publishing action's current defaults are UNVERIFIED; check
when writing `release.yml`). Zenodo DOI per release; `CITATION.cff` updated in the release PR. `uv.lock` pins the
dev environment; the release notes state the Inspect version the release was tested against.

### 5.10 Security
- **Stub-only tools.** Tools write to the per-sample store; no sandbox, files or network (SEC-003, SEC-005,
  SEC-007). Provider-side tool options are dropped or refused on every live turn (TOOL-006, SEC-006, SEC-013).
- **No credentials.** The package never reads, stores or logs keys; Inspect reads provider keys from the
  environment. Logs and cards are checked for secret leakage (SEC-004); the repo is scanned (SEC-012, gitleaks in CI).
- **Static guarantees.** No network, subprocess, pickle or dynamic-execution calls in the core (SEC-001, SEC-002);
  YAML is loaded with `safe_load` only (SEC-009, SEC-010, YAML-009).
- **Supply chain.** `pip-audit --strict` in CI; Dependabot for pip and GitHub Actions; actions pinned to commit
  SHAs; licence allow-list job; `SECURITY.md` with a private reporting route and a 90-day disclosure window.
- **Cost safety.** `aim run` refuses paid models without a cost cap (CLI-004).
- **Known exposure outside the core.** vllm-lens accepts cloudpickled hooks over HTTP [IT §2.3]: documented as
  "bind to localhost, never expose", recipe only.

### 5.11 Documentation
`mkdocs-material` + `mkdocstrings` (API reference generated from docstrings), built with `--strict` in CI
(DOC-011). Pages (DOC-008): five-minute offline quickstart; **no-code authoring guide** written for philosophers
and psychologists (no Python on the page); tutorial "your first experiment" (YAML → run → read the card);
tutorial "write a setting" (Python); **harness-card guide** (how to read and report a card; the reporting rule
from DESIGN §3.3); leak catalogue; scenario-format reference; API reference; compatibility policy. Every code block and every example scenario is executed in CI (DOC-006, DOC-007). A Colab
notebook covers the no-install path (T210).

### 5.12 Community and governance files
`LICENSE` (MIT), `README.md`, `CONTRIBUTING.md` (dev setup, the definition of done, the new-setting checklist
from DESIGN §13: five methods, a placebo factor, declared variants, a passing mock audit run, validation table or
"unvalidated" label, no real tools), `CODE_OF_CONDUCT.md` (Contributor Covenant),
`SECURITY.md`, `SUPPORT.md` (what is supported, where to ask, response expectations for a single-maintainer
project: best effort, target one week for issues, security reports acknowledged within 72 h), `CITATION.cff`,
`CHANGELOG.md` (Keep a Changelog), `THIRD_PARTY_NOTICES.md`, `COMPAT.md`, issue templates (bug,
new setting, compatibility break, question) and a PR template. Enforced by DOC-009/010.

### 5.13 Release criteria

| Criterion | v0.1 (public alpha) | v1.0 (stable) |
|---|---|---|
| Scope | Core + no-code layer + CostlyHelping + Box 1 + RepeatedSharing skeleton; audits C1, C2, C3, C4, C5, C6, C9, C10; card v1 | + MonitorReporting, C7, C8, `[analysis]` and `[mech]` promoted to stable, at least one N>2 setting |
| Tests | All Stage 1 and Stage 2 xfails resolved; fast, compat (min, locked), slow, hub green; mech tier green on the tiny model | Zero xfail outside `contrib/`; GPU tier run on the target models; two consecutive months of green nightly drift checks |
| Coverage | ≥ 85% core, ≥ 95% on the five validity-critical modules | ≥ 90% core |
| API | Frozen surface = `__all__` + scenario format v1 + card v1 + spec v0.2, each snapshot-tested; everything else marked provisional | Whole documented surface frozen; deprecations honoured for two minor releases or six months |
| Typing / lint | `mypy --strict` and ruff clean | + pyright strict clean on the whole package |
| Compatibility | Supported Inspect range stated and tested at both ends; Python 3.11–3.13 | A documented history of at least three Inspect floor/ceiling moves handled without breaking users |
| Docs | Quickstart, authoring guide, both tutorials, card guide, API reference; all examples executed in CI | + versioned docs, migration guides for every breaking change |
| Proof of use | Someone outside installs it and reproduces the Box 1 card in under 30 min | ≥ 3 external groups using it; ≥ 1 external paper reporting a harness card |
| Validity evidence | Every shipped check has a fires/quiet known-answer pair; Box 1 port byte-exact; statistics match the authors' data | + reference settings shipped with validated stimuli and validation tables |
| Release hygiene | Trusted publishing, signed tag, DOI, CITATION, notices | + two-person release review, security policy exercised at least once |
| Release content | Tuned trigger sets not shipped (MonitorReporting ships placeholder stimuli, unvalidated, in 0.x); no real tools. ETHICS.md dropped: *[superseded 2026-12-14: owner decision, tooling only]* | unchanged |

---

## 6. Stability and compatibility policy

### 6.1 Supported versions

| Thing | Supported | Tested in CI | Rule |
|---|---|---|---|
| Python | 3.11, 3.12, 3.13 | all three × three OSes | Floor follows Inspect (≥3.11). A new Python is added once CI is green on it; one is dropped only in a minor release, after its end of life or when Inspect drops it |
| inspect-ai | `>=0.3.297,<0.4` | **min** (0.3.297), **locked** (`uv.lock`), **latest** (nightly, non-blocking) | Inspect ships about one release every three days [AH §1]. We use public exports only; the exceptions are listed in `COMPAT.md` and each has a canary test (today: one, removed by T108). When latest breaks us, the nightly job opens an issue; target is a fix release within seven days, or a release that caps the range. The floor moves at most once per minor release of ours and is announced in the CHANGELOG. If Inspect goes to 0.4 or 1.0, support is added in a minor release after the suite passes |
| transformers (`[tokens]`) | `>=5.9,<6` | 5.27.x in the default env; `<5.24` in the mech env | Only the tokenizer and chat-template API are used. The 5.9 floor is UNVERIFIED until CI runs it |
| transformer-lens (`[mech]`) | `>=4.5,<4.6` | 4.5.x | Hook names are re-verified on every upgrade (MECH-001); a new TL minor is a deliberate bump |
| pydantic | `>=2,<3` | locked | — |
| Per study | exact pins | — | A study pins exact versions and the harness card records them (DESIGN §9). The range above is for users, not for a frozen analysis |

### 6.2 What is public API

Covered by the stability promise:

1. Names in `aim_playground.__all__`, and the documented functions of `aim_playground.audit`,
   `aim_playground.settings` (`Setting`, registry functions), `aim_playground.scenario` and `aim_playground.card`.
2. The three data contracts and their JSON Schemas: episode spec (`spec_version`), scenario file (`aim_scenario`),
   harness card (`card_version`). Old versions stay readable through `migrate()` for at least two minor releases.
3. The `aim` CLI: command names, options and exit codes (0 ok, 1 validation or audit failure, 2 usage; plus 3 runtime
   failure, added by SPEC.md §4.4, 2026-12-14).
4. Inspect-facing names: task names (`aim_playground/costly_helping`, `…/scenario`, …), their `-T` arguments, the
   `aim/mock` provider and the names of shipped organisms.
5. Sample-id format and tidy-export column names (logs from different releases must join).
6. Per-setting `version`: a stimulus change bumps the setting's version even when no code changes.

Not covered: anything starting with `_` (including `_vendor`), `aim_playground.contrib.*`, and, until v1.0,
`aim_playground.mech` and `aim_playground.analysis` (marked "provisional" in the docs). The exact text of error
messages is not API; exception types are.

### 6.3 Versioning and deprecation

- SemVer. Before 1.0: a minor release (0.x) may break, but only with a deprecation warning shipped in the
  previous minor release, and a migration note. Patch releases never break.
- From 1.0: breaking changes only in a major release; a deprecated name keeps working for at least two minor
  releases or six months, whichever is longer.
- Data contracts version independently of the package. A schema change bumps the contract version and ships a
  migration plus a golden file update in the same PR.
- A rendering or stimulus change that alters bytes sent to a model is treated as breaking for the affected
  setting: its version bumps, GOLD-001/005 are regenerated in a reviewed PR, and the CHANGELOG says so.

---

## 7. Risks and mitigations

| Risk | Likelihood / impact | Mitigation |
|---|---|---|
| Stage 1 is about 94 h for a single maintainer | high / high | M/S split (about 70 h must-have); cut order given; Stage 2 absorbs S tasks |
| "Production-ready" and "public alpha in January" pull against each other | high / medium | Small frozen surface at v0.1, production gates on everything shipped (§5.13); the date slips before the gates do |
| Inspect breaks us between releases | medium / high | Range + three-way CI + nightly issue; public exports only; canaries for every behaviour we rely on |
| TransformerLens upgrade changes hook names or numerics | medium / medium | Own environment, narrow pin, MECH-001/002 canaries, nnsight fallback documented |
| Box 1 prompts are public since Sep 2026 (contamination), and GPT-4o may have drifted | high / low for the demo | State both on the card and in the docs; the showcase is about the harness, not a new finding; extension to other models is labelled as such |
| No-code layer invites invalid experiments | medium / high | Placebo required, audits run by default in `aim run`, card always written, authoring guide explains the reporting rule |
| Single maintainer | high / medium | SUPPORT.md sets expectations; CI does the checking; contrib kept outside the promise |
| Vendored code drifts from upstream | low / low | About 400 lines, each file names its source commit; quarterly diff in the maintenance review |
| Licence ambiguity (Peer-Preservation scenario files; specification_curve on GitHub) | low / medium | Copy nothing from the former; re-check the latter's licence file before pinning |
| Windows not supported by Inspect in practice (UNVERIFIED) | medium / low | Non-blocking job, documented as best-effort |

---

## 8. Open decisions

*[All decided on 2026-12-14 and recorded in SPEC.md §11.1; not reopened.]* The questions were:

1. **What "v0.1" is called on PyPI.** Decided: `0.1.0a1` as an engineering pre-release, then a normal `0.1.0` as
   the public alpha (SPEC.md §5).
2. **Supported floor.** Decided: Python 3.11 (Inspect's floor); `[petri]` needs 3.12 and carries a marker.
3. **Licences.** Decided: MIT for code, CC BY 4.0 for stimuli.
4. **Placebo requirement in the no-code format.** Decided: hard error.
5. **Windows.** Decided: Windows and macOS stay in the CI matrix as supported platforms (SPEC.md §5.3).
6. **Where validated stimuli live.** Decided: inside the package for `0.x`; placeholders and Box 1 materials ship in
   the package either way.
