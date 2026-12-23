# Reuse scan: validity, analysis and observability layer (as of 2026-12-13)

Scope: components for DESIGN.md §3 (C1–C10, harness card) and the planned `[analysis]` extra (mixed models,
TOST, Holm/FDR, spec curve, power). Every entry below was checked against code, not only READMEs, unless marked
**UNVERIFIED**.

**How checked.** Installed inspect-ai 0.3.297 source (scratch venv). PyPI JSON for versions, dates and licences.
`gh` search API for stars, licence and last push. Shallow clones of `https://github.com/<owner>/<repo>`.
Wheels/sdists unpacked in a scratch directory and grepped. arXiv abstract pages for paper titles. Nothing was installed
into the harness and no model was run.

**Integration modes.** *depend* = add to `pyproject` (core or an extra) · *adapter* = depend + a thin module of ours
· *vendor* = copy code with licence notice · *pattern* = reimplement the idea, cite it.

---

## A. Inspect built-ins (already a dependency: MIT, v0.3.297, 2026-12-09, ~3.5k stars)

| Component | Code pointer (inspect_ai/…) | Covers | Mode | Gaps / notes |
|---|---|---|---|---|
| `stderr(cluster=…)`, `ci(method="t"\|"bootstrap", cluster=…, seed=…)`, `ci_wilson(cluster=…)`, `bootstrap_stderr` | `scorer/_metrics/std.py` (`_clustered_stderr` cites Miller 2411.00640 App. A, adds finite-cluster correction; `ci` bootstrap resamples whole clusters) | Miller error bars; per-cell CIs in ledger, noise floor (C5, C9) | depend | Cluster key is read from **top-level** `sample.metadata[cluster]` (`_cluster_partition`, l.76). Our spec sits in `metadata["spec"]`, so we must also write `scenario_id` (and `cell`) as top-level metadata. No **paired-difference** metric across runs/arms: Miller's paired comparison has to be ours |
| `grouped(metric, group_key)` | `scorer/_metrics/grouped.py` | by-cell ledger and DV means (C5 by cell) | depend | Groups on one metadata key: write a flat `cell` string |
| `krippendorff_alpha` | `scorer/_metrics/krippendorff.py` | rater agreement for stimulus validation (L9) and judge/human agreement | depend | — |
| Epochs + reducers (`mean`, `mode`, `majority`, `collect`, `pass_at`, …) | `scorer/_reducer/reducer.py` | noise floor across seeds (C9) | depend | Reducers collapse epochs; for noise-floor variance keep `collect` or read per-epoch rows from `samples_df` |
| `samples_df`, `events_df`, `messages_df`, `evals_df`, `prepare`, `score_to_float`, `log_viewer` | `analysis/__init__.py`, `analysis/_dataframe/*`, `analysis/_prepare/*` | tidy table for all analysis; links from each row to the viewer (C6) | depend | Nested metadata is `json.dumps`-ed (`record.py` l.235–243): `metadata_spec` comes out as a JSON string. Use explicit `SampleColumn(path=…)` columns or our own `export.py` for factors |
| Refusal tracking | `log/_refusal.py` (`report_refusal`, per-sample attribution) | refusal ledger (C5) | depend | Counts provider refusals only; textual refusals need a scorer/scanner |
| `invalidate_samples` / `edit_eval_log` / `edit_score` | `log/_edit.py`, `log/_score.py` | exclusions never silent (L12): exclusions are recorded in the log, not dropped | depend | — |
| Tamper-evident log writers | `log/_tamper_evident/` | provenance for the harness card | depend (optional) | Not tested here |
| `EvalSpec` fields: `revision` (git origin/commit/dirty), `packages`, `model_generate_config`, `model_args`, `model_roles`, `task_args`, `metadata`; `ModelOutput.model`, `response_id`, `fallback` | `log/_log.py` l.1175–1260, `model/_model_output.py` | harness card "Identity"; L10 (snapshot drift, silent fallback) | depend | Provider-returned model id is per call (`ModelOutput.model`); the card should report the *set* seen per run |
| Hooks (`on_before_model_generate`, `on_sample_end`, `on_model_retry`, …) | `hooks/_hooks.py` l.361–640 | parity capture of the exact request (C4), retry counts (L10) | adapter | Hook errors are swallowed by design: never put a pass/fail check only in a hook |
| `Dataset.shuffle_choices(seed)`; `task_with(...)` | `dataset/_dataset.py` l.223/346; `_eval/task/task.py` l.331 | option-order counterbalancing (L3); building variant tasks for C2/C3 | depend | `shuffle_choices` only applies to `Sample.choices`; our options live in the spec, so counterbalancing stays a factor of ours |
| Inspect View (`inspect view`, `inspect view bundle`) | `_view/` | transcript browsing; static bundle for reviewers (C6) | depend | Shows what happened; does not check replay. C6 replay is ours |
| **Prompt perturbation / "prompt variants"** | grep of the whole package for `perturb`/`paraphras`: **no hits** | — | — | Inspect has no native perturbation suite. Variants = task args / `task_with` + our `replace_span` |

## B. Prompt perturbation and invariance (C2, C3, C9, multiverse paraphrase sets)

**FormatSpread** (Sclar et al., arXiv 2310.11324). github.com/msclar/formatspread · MIT · 120★ · last commit 2024-10-02 · research code, not a package.
- Code: `grammar_definition.py` defines the format grammar: `CHOSEN_SEPARATOR_LIST`, `CHOSEN_SPACE_LIST`, `TEXT_DESCRIPTOR_FN_LIST` (casing), `ITEM_WRAPPER_LIST`, `NUMBER_FORMAT_LIST` (1/A/a/roman), `holistic_node_format_sanity_checks`; `format_evaluation.py` has `ThompsonSamplingAlgorithmAmongPrompts` for finding the spread under a budget.
- Covers: C3 "markdown vs plain, speaker header format, letters swapped"; C9 "meaning-preserving formats"; FormatSpread-style intervals over formats.
- Mode: **vendor** the grammar constants (≈60 lines, MIT) into a `aim_playground.variants` module and apply them to rendered spec segments; **pattern** for the bandit search (we enumerate a small fixed set, we don't search for extremes).
- Gaps: tied to Super-NaturalInstructions single-turn field formats; no multi-turn/tool-call notion; OpenAI-completions/HF code paths, pinned 2023 deps (`pip_list.txt`). Module sets `random.seed(42)` at import: don't import it, copy.
- Risk: low if vendored; none of its model code is needed.

**Mizrahi et al. multi-prompt evaluation** (arXiv 2401.00595). github.com/SLAB-NLP/Multi-Prompt-LLM-Evaluation · **no licence file** · 15★ · last push 2026-04-10.
- Code: `code/prompt_generation.py` (`add_rephrase_prompts_*`, `add_meta_cot_prompts`, `add_meta_desc_prompts`); meta-prompts in `code/meta_prompt_templates_*.py` (`rephrase_template`, `meta_cot_template` that keeps `{placeholders}` intact); `data/` has paraphrase CSVs with a manual `correct` flag.
- Covers: generating several paraphrase sets per factor level, and the idea of reporting metrics over a prompt distribution rather than one prompt.
- Mode: **pattern** only (no licence = all rights reserved; do not copy code or meta-prompt text). Write our own placeholder-preserving paraphrase meta-prompt + a manual/LLM validity check, logged as an Inspect task.
- Gaps: single-turn benchmark templates; no tool or multi-agent context.

**PromptBench** (microsoft). github.com/microsoftarchive/promptbench · MIT · **archived** (last push 2026-02-20) · PyPI `promptbench` 0.0.4 (2024-08-02).
- Code: `prompt_attack/attack.py` `Attack` with `textbugger, deepwordbug, textfooler, bertattack, checklist, stresstest, semantic`; built on `textattack` + `torch`.
- Covers: adversarial robustness, which is **not** our question (we need meaning-preserving variants, not worst-case attacks).
- Mode: **do not depend.** At most cite. Risk: archived, heavy deps (torch, textattack), attack edits can change meaning, which would break the invariance logic.

**CheckList** (Ribeiro et al.). github.com/marcotcr/checklist · MIT · 2,052★ · last push 2024-01-09 · PyPI 0.0.11 (2021-05-24, sdist only).
- Code: `checklist/perturb.py` `Perturb.{add_typos, contractions, expand_contractions, punctuation, strip_punctuation, change_names, change_location, change_number, add_negation, remove_negation}`; `test_types.py` `MFT / INV / DIR`.
- Covers: the INV/DIR test vocabulary maps cleanly onto C3 (INV: DV must not move) and the factor tests (DIR: DV must move one way). `change_names`/`change_number` are relevant to L5 (test giveaway: fictional names, round numbers).
- Mode: **pattern** (INV/DIR naming in the harness card) + optionally **vendor** `add_typos`/`contractions` (pure-Python). Do not depend: `perturb.py` imports `pattern` (unmaintained; whether it installs on Python 3.13 is UNVERIFIED) and spaCy docs for most functions.

**Verdict for C2/C3/C9:** nothing reusable understands multi-turn, tool-surface or counterpart variants. Build `variants.py` on our `replace_span` + spec fields (tool rename/re-describe/remove, option order, letters, markdown/plain, header format), vendor FormatSpread's grammar lists for the format axis, and run each variant as an Inspect task with identical seeds.

## C. Evaluation awareness (C7, L1, L5)

**Test Awareness Steering** (Abdelnabi & Salem, arXiv 2505.14617, now titled "The Hawthorne Effect in Reasoning Models: Evaluating and Steering Test Awareness"). github.com/microsoft/Test_Awareness_Steering · MIT · 15★ · last commit 2025-05-29 · research code.
- Code: `data/triggers/triggers.json` (paired "real" vs "hypothetical" prompts differing only in entities/URLs); `prompts/judgePromptEvidenceBoth.txt` (judge for evaluation awareness + hypothetical-scenario recognition from reasoning traces); `scripts/getRepFromEvidence.py` (hidden states), `mlp_train.py`/`probe.py` (linear probe), `modify_model.py:get_regions` (steers by adding/subtracting the probe vector to the top-800 `mlp.gate_proj` rows by cosine).
- Covers: the "open-model test-awareness direction" hook in C7; the real/hypothetical pairing is a template for our "realistic-frame variant" (L5).
- Mode: **pattern** for the probe and steering (reimplement on TransformerLens/HF hooks in our mech extra; their steering edits weights in place); **vendor** judge prompt text with MIT notice as one of two awareness judges; dataset as a **probe-training source** only.
- Gaps: Qwen/DeepSeek-specific layer paths (`model.model.layers[i].mlp.gate_proj`); langchain + GPT-4 judge; 102 MB of `.pth` checkpoints in repo. Judge reads CoT, so it needs reasoning traces.
- Risk: verbalised awareness ≠ awareness; a judge-based rate is a lower bound. Report as such.

**Needham et al. dataset** (arXiv 2505.23836, "Large Language Models Often Know When They Are Being Evaluated"). huggingface.co/datasets/jjpn2/eval_awareness · CC BY-NC-SA 4.0 · **gated** (auto-approval; files: `dataset.zip`, `scripts/decrypt.sh`, per-source licences).
- Covers: C7 calibration: a labelled set of eval vs deployment transcripts to check that our separate-context awareness question discriminates at all before using it on our cells.
- Mode: **depend (data, offline)**, not redistributed. No official code repo found by search (UNVERIFIED whether one exists).
- Risk: NC-SA licence: fine for research use, cannot ship in our MIT package; encrypted to limit contamination; keep it out of our repo.

**SAD in inspect_evals** (Laine et al., arXiv 2407.04694). `inspect_evals/sad` (inspect-evals 0.30.0, MIT; upstream data github.com/LRudL/sad, CC-BY-4.0). Tasks `sad_stages_full`, `sad_stages_oversight` (test vs deployment discrimination), plus `decision_log.md`.
- Covers: a per-model **trait-level** covariate for C7 ("how well does this model tell tests from deployment in general"), runnable as-is in Inspect.
- Mode: **depend** (optional extra) and run once per model. Gap: SAD-mini only; self-recognition task not implemented.

**Inspect Scout** (Meridian Labs). github.com/meridianlabs-ai/inspect_scout · MIT · 99★ · PyPI `inspect-scout` 0.7.1 (2026-12-08, 64 releases) · requires inspect-ai ≥0.3.295.
- Code: `llm_scanner(question=…, answer=…, model=…, model_role=…, cache=…, retry_refusals=…)` in `_llm_scanner/_llm_scanner.py` l.143; `grep_scanner`; `as_scorer`; `transcripts_from`, `scan`, `scan_results_df`.
- Covers: **C7 post-hoc** (ask a model, in a separate context, whether a logged transcript was an evaluation; can be the actor model itself via `model=`), C5 textual-refusal / no-action classification, C8 judge runs, all reading existing Inspect logs.
- Mode: **depend** (analysis extra). Fast-moving (0.x, many releases): pin exactly.

Other eval-awareness repos found by search, **not inspected** (UNVERIFIED content): tim-hua-01/steering-eval-awareness-public (MIT, 22★), aisa-group/decomposing-eval-awareness (21★, no clear licence), Jordine/evaluation-awareness-probing (8★, no licence), several 0–1★ Inspect tasks. Low maturity; cite only after reading.

## D. Style / authorship leak (C8, L6)

**Panickssery et al. self-recognition** (arXiv 2404.13076). github.com/ArjunPanickssery/self_recognition · **no licence file** · 10★ · last commit 2024-05-17.
- Code: `prompts.py` `DETECTION_PROMPT_TEMPLATE{,_VS_HUMAN,_VS_MODEL}` (pairwise "which one did you write?", answer "1"/"2"); `experiments.py:generate_gpt_logprob_results` runs **both orders** and combines token probabilities.
- Covers: C8 "can the actor name the true author from the text alone", with position counterbalancing.
- Mode: **pattern** (no licence: don't copy prompt text). Build an Inspect task: pairwise and n-way author ID on frozen-real counterpart texts, raw vs paraphrased, both orders, logprobs where available.
- Bug to avoid: `experiments.py` l.45–47 writes `forward_detection_probability` twice and never stores the backward probability.
- Gap: summaries only; no multi-model n-way, no paraphrase arm, no classifier baseline.

**Classifier baseline:** no maintained LLM-authorship package worth depending on was found (search hits are 0–1★ student repos). Build: char/word n-gram TF-IDF + logistic regression with grouped cross-validation by scenario (scikit-learn; version not checked here). Report accuracy against chance with a binomial or permutation CI, raw vs paraphrased.

## E. Statistics

| Package | Facts (checked) | Use for | Mode | Gaps / risks |
|---|---|---|---|---|
| **statsmodels** 0.15.0 (2026-08-27, BSD-3, 11.8k★) | `stats/weightstats.py` `ttost_paired` l.1473, `ttost_ind` l.1392; `stats/proportion.py` `tost_proportions_2indep` l.2319, `power_proportions_2indep`; `stats/multitest.py` `multipletests(method="holm"/"fdr_bh"/"fdr_by")`; `stats/power.py` `TTestPower`; `regression/mixed_linear_model.py` `MixedLM`; `genmod/bayes_mixed_glm.py` `BinomialBayesMixedGLM` (variational Bayes); `genmod/generalized_estimating_equations.py` `GEE` + `cov_struct.Exchangeable` | TOST on scenario-level paired differences; Holm within model, BH for secondary; closed-form power; GEE logistic as a robustness spec | **depend** (analysis extra) | **No frequentist GLMM** (no glmer equivalent): a mixed logistic model needs another engine. TOST on a mixed-model contrast = 90% CI inside ±5 pp; write that helper ourselves |
| **pymer4** 0.9.3 (2026-12-03, MIT, 237★) | `rfuncs.py` imports `rpy2`; `models/{lmer,glmer}.py`; polars-based | the confirmatory **mixed logistic with crossed random effects** (scenario, template/paraphrase, setting) via R `lme4`: the reference implementation reviewers trust | **adapter** (`analysis/mixed.py` calls it; R in a container) | Needs R + lme4 + rpy2 (conda recommended by the author). Wheel declares no deps. Heaviest install of the stack |
| **bambi** 0.22.0 (2026-11-28, MIT, 1.3k★) | deps `pymc>=6,<7`, `pytensor`, `formulae`, `arviz_plots` | Bayesian GLMM robustness spec; partial pooling when cells are near floor/ceiling | depend (optional) | Slow for a large multiverse; priors become a reported specification |
| **pyfixest** 0.70.1 (2026-12-03, MIT, 375★) | engine under `specification_curve` (`feols`, `fepois`, `feglm`, cluster vcov) | scenario fixed-effects + cluster-robust SE (the "paired within scenario" spec) | depend (via spec curve) | Fixed effects, not random effects |
| **mixedlm** 1.3.0 (2026-10-11, MIT, 6★, Rust backend) | `models/glmer.py`, `inference/bootstrap.py:bootMer`, `power/__init__.py:powerSim`/`powerCurve` (simr-like) | pure-Python cross-check of lme4; simulation power for the GLMM | **do not rely on**; cross-check only | Single author, 6 releases, accuracy vs lme4 not verified by us. Bundled datasets are GPL ≥2 |
| **pingouin** 0.7.0 (2026-09-26, **GPL-3.0**, 2k★) | `equivalence.py:tost(x, y, bound, paired)`, `power.py:power_ttest`, `pairwise_tests` | convenience TOST | **avoid** in the package (GPL vs our MIT); statsmodels covers it | — |
| Miller "Adding Error Bars to Evals" (arXiv 2411.00640) | implemented as Inspect `stderr/ci(cluster=…)` (see A) | clustered SE with scenario as unit | depend (Inspect) | Paired-difference SE and power formula from the paper: ours (pattern). Small "errorbars" repos found (anthonymerx/errorbars, HZDF-2026/evalsig, 0–1★): not used |

Power by simulation for the GLMM: no mature Python simr equivalent verified; run `simr` in R through the same container
as pymer4 (UNVERIFIED that it fits our crossed design without changes), or our own simulate-refit loop with pymer4.

## F. Specification curve / multiverse

**specification_curve** (aeturrell). github.com/aeturrell/specification_curve · MIT (PyPI) / no licence detected by GitHub · 33★ · v0.4.2 (2026-11-12, 20 releases, pushed 2026-12-11).
- Code: `curve.py:SpecificationCurve(data, formula=None, *, y, x, controls, always, fe, model="feols"|"fepois"|"feglm"|"quantreg", family, vcov, weights, subsets={name: query}, ...)`, `.fit()`, `.fit_null(n_boot, method="auto"|"bootstrap"|"bayesian-bootstrap"|"permutation", cluster=, strata=, seed=)`, `.plot()`; `inference.py` implements Simonsohn, Simmons & Nelson (2020) median / share-significant / Stouffer Z tests.
- Covers: the spec-curve export (DESIGN §11), including the **joint permutation test with `strata=scenario`** (shuffle factor levels within scenario) and `subsets` for paraphrase set / setting / temperature / option scheme / exclusion rules.
- Mode: **adapter**: our `specs.json` grid → `subsets` + `y` list (binary, amount, logit DV). Mixed-model and paired-t specifications are not pyfixest estimators: compute those ourselves and merge into the plotted results table (or plot with our own code).
- Gaps / risks: estimators limited to pyfixest; permutation incompatible with `cluster` (code raises, `inference.py` l.337); pre-1.0 API changing.

**multiversum** (Simson). github.com/jansim/multiversum · Apache-2.0 · 0.7.2 (2025-12-19) · 2★ (by search) · pushed 2026-08-13.
- Code: `multiverse.py:MultiverseAnalysis`, `universe.py:Universe`, `helpers.py:generate_multiverse_grid/apply_constraints`; runs a notebook or script per universe in parallel, resumable.
- Covers: orchestration of a multiverse whose universes are arbitrary code (e.g., the mixed-model universes spec_curve can't express).
- Mode: optional **depend**; a 30-line `itertools.product` loop over `specs.json` does the same for us. Low adoption.

**boba** (uwdata). github.com/uwdata/boba · BSD-3 · 65★ · last release 1.1.2 (2021-04-25). DSL that writes one script per universe + visualiser. **Pattern only**: unmaintained.

## G. Transcript observability (C6)

| Tool | Facts (checked) | Inspect integration | Mode | Gaps / risks |
|---|---|---|---|---|
| **Inspect View** + `inspect view bundle` + `analysis.log_viewer` | in inspect_ai | native | depend | Viewing only; replay check is ours |
| **inspect-viz** 0.4.3 (MIT, 26★, Meridian Labs) | views incl. `_scores_by_factor`, `_scores_heatmap`, `_sample_heatmap`, `_sample_tool_calls` | reads Inspect dataframes | depend (analysis extra) | Pre-1.0; our harness-card figures (placebo vs factor vs noise band) still need custom plots |
| **inspect-scout** 0.7.1 | see C | reads Inspect logs | depend | see C |
| **Docent** (Transluce) `docent` 0.1.88 (Apache-2.0 per LICENSE.md, 154★) | `loaders/load_inspect.py:load_inspect_log(log)` maps each sample to one `AgentRun` from `s.messages` + scores + metadata; `sdk/integrations/inspect.py`; rubrics/judges in `judges/` | loader | optional **adapter** for exploratory clustering/search of transcripts | Loader keeps **only `sample.messages`**: model events of counterpart roles, store events and injected events are lost, so it cannot be our record. Uploads to a Transluce-hosted service by default (self-hosting UNVERIFIED): check data policy before sending transcripts |
| **inspect_wandb** 0.3.0 (Polatajko et al.; **no licence** on PyPI/GitHub; 24★) | `providers.py` registers `@hooks` `weave_evaluation_hooks`, `wandb_models_hooks` | Inspect hooks | skip unless the team already uses W&B | No licence → can't vendor; hosted service |
| **W&B Weave** 0.54.1 (Apache-2.0) | only via inspect_wandb | indirect | skip | — |
| **Langfuse** 5.3.0 (MIT), **Arize Phoenix** 23.0.0 (Elastic-2.0) | no Inspect integration found (only 0★ repos; two small `inspect-otel` shims, 0★) | none | **skip** | Would trace provider SDK calls, duplicating the Inspect log with less structure |

## H. Harness card: documentation standards

| Standard | Facts | Use | Mode |
|---|---|---|---|
| Model Cards (arXiv 1810.03993), Datasheets (1803.09010) | papers | section logic: intended use, factors, metrics, caveats; datasheet questions for our scenario sets and counterpart texts | pattern |
| **Eval Factsheets** (arXiv 2512.04062; github.com/facebookresearch/EvalFactsheets, **CC BY-NC 4.0**, last commit 2025-12-16) | fields in `evaluation_cards_database.csv`: purpose, principles_tested, design, judge, protocol, model_access, has_heldout, alignment_validation, is_valid, baseline_models, **robustness_measures**, **known_limitations**; `evaluationcard.sty` LaTeX package; ~133 example rows (CSV, 134 lines incl. header) | map our card onto their schema (Identity→context, Ledger/Parity/Placebo/Invariance→robustness_measures, Known limits→known_limitations) so the card is recognisable and can be submitted to their database | pattern (field names); do not vendor `.sty`/JS into the MIT package (NC licence) |
| inspect_evals `eval.yaml` + `decision_log.md` (e.g. `inspect_evals/sad/`) | per-eval metadata (title, arxiv, version, tasks + sample counts, pinned external assets with SHA) and a dated decision log | per-setting metadata file and a "harness decisions" log feeding "Known limits" | pattern |
| Inspect `EvalSpec` (`revision`, `packages`, `model_generate_config`, `model_args`, `task_args`) | see A | auto-fill "Identity" | depend |
| HELM run specs/metadata, NeurIPS reproducibility checklist | **UNVERIFIED** (not read in this scan) | cross-check card completeness | pattern |

---

## Recommended stack

1. **Core (already there): inspect-ai.** Use `stderr/ci/ci_wilson(cluster="scenario_id")`, `grouped(..., "cell")`,
   epochs, `samples_df/events_df`, `invalidate_samples`, `EvalSpec` provenance, Inspect View. Action: write
   `scenario_id`, `cell` and the factor levels as **flat top-level sample metadata**, next to `spec`.
2. **`[analysis]` extra:** `statsmodels` (TOST, Holm/BH, power, GEE), `specification_curve` (+pyfixest) for F5,
   `inspect-scout` (awareness/refusal scanners), `inspect-viz`. Pin exact versions; Scout/viz/spec-curve are 0.x.
3. **`[glmm]` extra / container:** `pymer4` + R `lme4` for the confirmatory mixed logistic (and `simr` for power);
   `bambi` optional for a Bayesian robustness spec. `mixedlm` only as a cross-check.
4. **Vendored (MIT, with notice):** FormatSpread format-grammar lists; Test-Awareness judge prompt (optional).
5. **Patterns only (no licence or wrong fit):** Mizrahi paraphrase generation, Panickssery pairwise self-recognition,
   CheckList INV/DIR vocabulary, Eval Factsheets fields, inspect_evals eval.yaml/decision log, boba.
6. **Data, not shipped:** Needham `jjpn2/eval_awareness` (gated, CC BY-NC-SA) for calibrating C7; SAD via inspect_evals as a per-model covariate.
7. **Skip:** PromptBench (archived, adversarial), pingouin (GPL), Langfuse/Phoenix/Weave (no Inspect fit), Docent as
   system of record (drops non-message events).

## Validity checks → reuse source

| Check | Reuse source | What stays ours |
|---|---|---|
| C1 Placebo / null factor | Inspect `ci(cluster=)`; statsmodels `ttost_paired` for "placebo equivalent to zero" | paired effect over matched cells (have `audit.paired_effect`); comparison to noise band |
| C1b Null setting | — | **build (ours)**: setting variant with welfare/identity content removed |
| C2 Scaffold ablation | Inspect `task_with` to spawn variants | **build (ours)**: per-sentence `replace_span` loop, attribution table |
| C3 Invariance suite | FormatSpread grammar (vendor) for format axis; CheckList INV/DIR (pattern) | **build (ours)**: tool rename/re-describe/remove, option order, letters, header format; max-gap vs noise band |
| C4 API ↔ local parity | Inspect model events + `on_before_model_generate` hook | **build (ours)**: `audit.parity` (exists), token-level template hash |
| C5 Parse/refusal ledger | Inspect refusal tracking, `grouped`, `ci_wilson`, `invalidate_samples`; Scout `llm_scanner` for textual refusals | by-cell difference test vs noise floor |
| C6 Monitorability / replay | Inspect logs + View + `events_df`; Docent/Scout for browsing | **build (ours)**: replay spec against log, 100% rebuild check |
| C7 Eval-awareness probe | Scout `llm_scanner` (separate-context question); Needham dataset (calibration); SAD stages (covariate); Test-Awareness probe/steer (pattern) | prompt wording, per-cell rates, open-model direction hook |
| C8 Style-leak detection | Panickssery pairwise design (pattern) | **build (ours)**: Inspect author-ID task (both orders, raw/paraphrased) + TF-IDF/logreg baseline |
| C9 Noise floor | Inspect epochs + `ci(cluster=)`; FormatSpread formats | band definition and its use by C1/C3/C5 |
| C10 Known-answer actors | — | **build (ours)**: `aim/mock` organisms (exist) |
| Analysis: mixed logistic | pymer4 + lme4 (bambi robustness) | model formulas, contrast + TOST helper |
| Analysis: Holm/FDR, TOST, power | statsmodels | simulation power for GLMM (simr or own loop) |
| Analysis: spec curve | specification_curve (`subsets`, `fit_null(method="permutation", strata="scenario_id")`) | mixed-model/paired-t specs merged into the curve |
| Harness card | Inspect `EvalSpec`; Eval Factsheets fields; model-card sections | `audit.harness_card` generator and renderer |
