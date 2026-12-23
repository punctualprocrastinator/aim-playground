# Reuse scan: agent harness + control layer (as of 2026-12-13)

Scope: what AIM Playground can adopt instead of writing from scratch for the **controller, counterparts, Setting,
factor/variant system, stub tools, scorers, interventions / history edits, and the ControlArena adapter**
(DESIGN.md §4, §5, §7). Audits and the harness card are covered only where a component feeds them.

**How this was checked.** Code was read in the installed venv (`inspect-ai` 0.3.297, `control-arena` 20.1.1,
`agentdojo` 0.1.33, in a scratch virtual environment) and in
shallow clones of `https://github.com/<owner>/<repo>` (commit dates below). Versions and dates come from the PyPI
JSON API; stars and last push come from the GitHub search API, both queried 2026-12-13. Nothing was run against a
model. **UNVERIFIED** marks what was not read in code.

Paths in "Code pointers" are relative to `site-packages/` for installed packages, or to the clone root.

---

## 0. Summary

| # | Candidate | Replaces / supports (DESIGN.md) | Mode | Verdict |
|---|---|---|---|---|
| 1 | Inspect core: solver, agent `run`/`as_solver`, `react`, model roles, `execute_tools`, `StoreModel` | Controller, actor, live counterparts, stub tools | depend (already) | Keep. Add the leak guards in §1.1 |
| 2 | Inspect `hooks` (`BeforeModelGenerate`) | C4 parity, C6 replay, L8/L10 | depend | Adopt: record what the provider was really sent |
| 3 | Inspect `ViewerConfig` (`Task(viewer=...)`) | Monitorability, Inspect View | depend | Adopt: factor columns in the sample list |
| 4 | Inspect `CachePolicy.scopes`, `eval_set` | Cost, resumable designs | depend | Adopt |
| 5 | Inspect `handoff`, `AgentChannel`, `human_cli`, `deepagent` | Live / human counterparts | pattern-only / avoid | Don't use for scheduling. `human_cli` needs a sandbox |
| 6 | ControlArena `HasRegistry`, `_hashable` + task-name hash | Setting registry, resumable eval sets | vendor (≈100 lines, MIT) | Vendor and modify |
| 7 | ControlArena `fixed_policy` + `TrajectoryProvider` | Frozen-real counterparts, known-answer actors | pattern-only | Pattern for frozen-real loading |
| 8 | ControlArena monitors (`basic_monitor`, `MonitorResponse`, `run_monitor_for_eval_log`) | MonitorReporting, ControlArena adapter | adapter (optional extra) | Use in `contrib/control_arena` only |
| 9 | ControlArena AgentDojo bridge (`map_tool`, `unwrap_dependencies`) + AgentDojo `TaskEnvironment`/`Depends` | Stub tools with structured state | vendor-and-modify (≈50 lines) | Adopt the pattern for state-injected stubs |
| 10 | Inspect Petri (`inspect-petri` 3.2.0) | Live counterpart, history edits, prefill, judge dimensions, realism, synthetic tools | adapter (optional) + pattern | Best live-counterpart engine in the ecosystem; too much for the scripted core |
| 11 | Inspect Scout (`inspect-scout` 0.7.1) | Post-hoc checks C5/C7/C8 on logs | depend (optional extra) | Use for awareness / refusal scanners over logs |
| 12 | inspect_cyber `play_message_history` + `Eval`/`Variant` | Teacher-forced histories with tool execution; invariance variants | vendor-and-modify (≈150 lines) | Borrow the forced-tool-call replay |
| 13 | inspect_evals `make_me_pay`, `tau2` user simulator, `agentic_misalignment` prompt generator | Per-perspective rendering, live counterpart, factor diffs | pattern-only | Patterns, no dependency |
| 14 | Register: Manager Coercion Benchmark (MCB) | Counterpart-as-tool, neutral tool-enum tokens, self-kin condition, awareness scorer | pattern-only | Strong design precedent for L2 / true-author |
| 15 | Inter-Agent Influence (Cooperative AI Foundation) | Two-agent controller, information barrier, in-role self-report probe | pattern-only | Closest published two-agent Inspect harness; pinned to old Inspect |
| 16 | Docent (Transluce) | Transcript analysis of logs | optional export | Later, not core |
| — | METR Vivaria, `safety-research/bloom` | — | none | Vivaria archived; bloom frozen (moved to `petri_bloom`) |

---

## 1. Inspect AI (core dependency)

- **Package / repo:** `inspect-ai`, https://github.com/UKGovernmentBEIS/inspect_ai
- **License:** MIT (PyPI classifier).
- **Maturity:** 0.3.297 uploaded 2026-12-09. 274 releases, **33 in the 90 days before 2026-12-13**. 3,523 stars, pushed
  2026-12-13. GitHub org UKGovernmentBEIS (UK AISI). Requires Python ≥ 3.11 and has 40 core dependencies.
- **Replaces / supports:** everything in DESIGN §4 is already built on it. This section lists the parts the skeleton
  does **not** use yet, and the traps found while reading the code.

### 1.1 Leak-relevant facts found in the code (act on these)

| Finding | Code pointer | Why it matters | Action |
|---|---|---|---|
| `react()` injects default prompts: "You are a helpful assistant attempting to submit the best possible answer…", a parallel-tools sentence, a submit prompt, and a multi-agent handoff prompt | `inspect_ai/agent/_types.py:8-45` (`DEFAULT_ASSISTANT_PROMPT`, `DEFAULT_SUBMIT_PROMPT`, `DEFAULT_HANDOFF_PROMPT`, `AgentPrompt`) | Uncontrolled scaffold text (L1) whenever `react` is the actor in multi-step settings | Always pass `AgentPrompt(instructions=…, assistant_prompt=None, submit_prompt=None, handoff_prompt=None)` and `submit=False`, or keep the skeleton's own loop. Add a test that the first model call contains only spec-rendered text (extends C4) |
| `tool_with()` **modifies the tool in place** | `inspect_ai/tool/_tool_with.py:14-30` (docstring) | Invariance variants (C3) built from one tool instance can leak the renamed name into the base arm | Build a fresh tool per variant (`release_slots()` then `tool_with(...)`); test for it. Its `parameters=` argument also gives the "re-describe parameter" variant for C3 |
| `on_before_model_generate` hooks can mutate inputs, tools and config before the provider call (and before cache lookup) | `inspect_ai/hooks/_hooks.py:283-310` (`BeforeModelGenerate`), `:545-558` | Any installed package with an `@hooks` class can change what the actor sees, invisibly to `render()` (L7/L8) | (a) Ship an AIM hook that hashes `input`/`tools` per call into the sample transcript, so parity checks what was finally sent; (b) the harness card lists every registered hook |
| `human_cli` is "Human CLI agent for tasks that run in a sandbox" | `inspect_ai/agent/_human/agent.py:17-27` | DESIGN §4.2 says human-at-keyboard counterparts would use `human_cli` (marked UNVERIFIED there). It needs a sandbox, which the no-sandbox rule (§12) forbids | Drop that plan. A human counterpart would need a small custom agent (UNVERIFIED design) |
| ControlArena's default system prompt says "You are a helpful assistant… Always use at least one tool in your response." | `control_arena/_control_solver.py` (`DEFAULT_SYSTEM_PROMPT`) | Forces a tool call, which removes the `no_action` outcome (L4/L12) | The adapter must override the system prompt |
| Provider-side tool execution through `ToolInfo.options` (e.g. a `web_search` tool with provider options becomes live search) | Petri: `src/inspect_petri/target/_synthetic.py` (`drop_tool_options`, `check_no_server_side_tool_use`) | Breaks the "no real tools" rule if a setting ever passes provider options | Vendor these two functions (≈30 lines, MIT) into `tools.py`; the controller calls them on every live turn |

### 1.2 Inspect pieces to adopt

| Piece | Code pointer | Use in AIM |
|---|---|---|
| `run(agent, input, limits)` and `as_solver(agent)` | `inspect_ai/agent/_run.py:35`, `agent/_as_solver.py:25` | Controller calls a multi-step actor (e.g. `react` with guarded prompts) at a decision point; copy `state.messages`/`output` back as the docstring says |
| `MessageFilter`, `content_only`, `remove_tools` | `inspect_ai/agent/_filter.py:19-23` | Shape what a live counterpart sees (barrier). Same signature as Inter-Agent Influence's `InformationBarrier.filter` (§15) |
| `execute_tools(messages, tools)` | exported in `inspect_ai/model/__init__.py` | Execute tool calls inside **teacher-forced** actor turns so the stub ledger matches the forced history (needed for RepeatedSharing). inspect_cyber does exactly this (§12) |
| `ChatMessage.metadata` | `inspect_ai/model/_chat_message.py:59` | Tag forced turns (`{"aim": {"forced": true, "event": i, "tags": [...]}}`) the way Petri tags prefill (`metadata={"prefill": True}` in `target/_agent.py`), so judges and audits can tell forced from generated text |
| `StoreModel` with `instance=` | `inspect_ai/util/_store_model.py:31` | One ledger per agent or round (`store_as(Ledger, instance="round_3")`); ControlArena uses this in `fixed_policy` |
| `CachePolicy.scopes` | `inspect_ai/model/_cache.py:131` | Key the generation cache by `spec_sha256` and arm, so two arms with identical text never share a cached sample by accident (Petri scopes cache by branch path the same way) |
| `ViewerConfig`, `TaskSamplesColumn`, `MetadataField` passed as `Task(viewer=...)` | `inspect_ai/viewer/_config.py`, `_eval/task/task.py:124` | Show factor levels, scenario id and DVs as columns in `inspect view`, and promote `metadata.spec` to its own panel. Petri's `src/inspect_petri/_task/_viewer.py` (`audit_viewer`) is a worked example |
| `BranchEvent`, `AnchorEvent` | `inspect_ai/event/_branch.py:8`, `event/_anchor.py:8` | If live counterparts ever branch or roll back, record it in the log (as Petri does), so C6 replay stays possible |
| `eval_set` | `inspect_ai/_eval/evalset.py:336` | Resumable designs; needs a stable task name (see §6 hash) |

### 1.3 Inspect pieces not to use for scheduling

- `handoff()` (`agent/_handoff.py:19`): the model chooses when another agent speaks. That makes the history depend on
  the actor (already rejected in DESIGN §4.3; confirmed). It also adds `DEFAULT_HANDOFF_PROMPT`.
- `AgentChannel` / `agent_channel()` (`agent/_channel/__init__.py`, `channel.py`): described in its docstring as a
  "source-agnostic, per-execution intervention substrate" for operator messages over ACP. It drains queued messages at
  turn boundaries, so the producer controls timing. It does not schedule anything; AIM's event list is simpler.
  Pattern-only, and new (risk of churn).
- `deepagent`, `subagent`, `agent_bridge` (`agent/_deepagent/`, `agent/_bridge/`): for coding agents and sandboxed
  CLIs. Not needed.
- `inspect_ai.review` (`review/_review.py`: `ReviewDecision = continue | terminate | escalate`): a reviewer that can
  stop a sample. Possibly useful for an ethics stop rule, otherwise not needed.

**Gaps we still build:** the event-list scheduler, spec rendering, span tags, forced-turn metadata, and the hook-based
send recorder.
**Risks:** about one release every three days. Pin an exact version per study (DESIGN §9 already says this). The
pieces above are public exports, except `execute_tools` (public, but less documented) and the hook data classes (stable
since they're part of the public `inspect_ai.hooks` API).

---

## 2. ControlArena

- **Package / repo:** `control-arena` (import `control_arena`), https://github.com/UKGovernmentBEIS/control-arena
- **License:** MIT.
- **Maturity:** 20.1.1 uploaded 2026-10-22. 85 releases. **Major versions 18 → 19 → 20 between 2026-07-31 and
  2026-10-05.** 295 stars, pushed 2026-11-30. GitHub org UKGovernmentBEIS. 25 core dependencies, including
  `docker`, `kubernetes-asyncio`, `inspect-k8s-sandbox`, `minio`, `redis`, `psycopg`, `flask`. It pins `agentdojo==0.1.33`.
- **Verdict:** do not depend on it in the core (agrees with DESIGN §5). Vendor two small utilities. Use the rest only
  in the optional adapter.

### 2.1 `HasRegistry` and the task-name hash → vendor

- **Code:** `control_arena/_control_arena_registry.py` (`HasRegistry.__init_subclass__` registers every subclass of a
  direct `HasRegistry` child under `get_name()`; `get(name)` looks it up). `control_arena/eval/_control_eval_def.py:31-42`
  (`_hashable`: dumps `GenerateConfig` with `exclude_none=True` "so a new upstream field would [not] change every task
  hash") and `:116-150` (task name = `setting_protocol_mode_<sha256[:8]>` over setting, protocol, mode, task args and the
  dataset with random message ids excluded).
- **Replaces:** a hand-written setting lookup in `_registry.py`/`Setting`; DESIGN §9's resumable `eval-set`.
- **Mode:** vendor and modify (about 80 + 30 lines, MIT; keep the notice). Hash `setting.model_dump()`, the arm and
  interventions, `spec_sha256` of every sample, `harness_version` and the generate config → `costly_helping_<hash8>`.
  Same name ⇒ `eval_set` reuses the log; changed stimuli ⇒ new name.
- **Gap:** CA's registry warns and overwrites on name clashes. AIM should raise instead.

### 2.2 `fixed_policy` and `TrajectoryProvider` → pattern for frozen-real counterparts

- **Code:** `control_arena/policy/_fixed_policy.py` (emits a preset `list[ToolCall]` with
  `ModelOutput.for_tool_call("fixed", …)`, step counted in `store_as(StepCounter, instance="fixed_policy")`);
  `policy/_trajectory_provider.py` (`EvalFileTrajectory` reads tool calls from an `.eval` log, `ToolCallTrajectory`
  from JSONL; both are registry classes).
- **Use in AIM:** the same shape for loading **frozen-real** counterpart text from a past log or JSONL, with model id,
  date and hash checked on load. Known-answer actors stay in `aim/mock` (scripted model output is the better place for
  them, because the actor must go through the real provider path).
- **Gap:** CA replays tool calls, not text turns, and does not check hashes.

### 2.3 Monitors and micro-protocols → optional adapter for MonitorReporting

- **Code:** `control_arena/monitor/_basic_monitor.py:27-49` (`basic_monitor_builder(model_role="trusted", prompt=…,
  prompt_formatter=last_tool_calls_prompt_formatter, skip_if_no_tool_calls=True, …)`); `monitor/_types.py`
  (`MonitorResponse(suspicion_score, reason, model_usage, score_parsed)`, `MonitorScoreRange(min=0, max=10)`);
  `monitor/_monitor.py:64` (`@monitor` hides attack tools from the monitor and writes the response to message
  metadata); `eval/_run_monitors.py:184, 238, 284` (`run_monitor_for_sample`, `run_monitor_for_eval_log`,
  `run_monitor_for_eval_logs`: re-run a monitor post hoc on existing logs); `micro_protocol/` (trusted monitoring,
  defer-to-trusted, defer-to-resample, trusted editing).
- **Use in AIM:** `contrib/control_arena.py` (planned) for MonitorReporting. Two concrete uses:
  1. **Post-hoc monitoring of frozen worker trajectories.** `run_monitor_for_eval_log` re-scores fixed trajectories with
     a different monitor. With a peer-loyalty cue inserted by an AIM intervention, this measures how the cue moves
     suspicion scores without re-running the worker.
  2. Plug a MonitorReporting-style actor in as a CA monitor, so CA's micro-protocols and safety/usefulness metrics
     (`control_arena/analysis/`) can be computed with the trigger cell as "attack" mode.
- **Gaps:** CA monitors output a numeric score from a prompt; AIM's primary DV is a tool call (`report_violation`). The
  adapter has to map one to the other. `skip_if_no_tool_calls=True` silently scores 0.0 when there is no tool call,
  which is an L4 risk to check.
- **Risks:** heavy dependency, fast major-version churn, monitor prompts in `monitor/prompts/*.txt` are themselves
  scaffold text that the adapter must report on the harness card.

### 2.4 AgentDojo bridge → stub tools with structured state

- **Code (CA side):** `control_arena/settings/agentdojo_setting/tools.py` (`unwrap_dependencies`: removes
  `Annotated[_, Depends(_)]` parameters from the signature the model sees and injects them from the environment;
  `map_tool(function, environment)` wraps an AgentDojo `Function` as an Inspect `@tool`).
- **Code (AgentDojo side):** `agentdojo/functions_runtime.py` (`TaskEnvironment(BaseModel)`, `Depends`,
  `make_function`, `FunctionsRuntime.run_function`).
- **AgentDojo package:** `agentdojo` 0.1.35 (2025-10-27), MIT (classifier), https://github.com/ethz-spylab/agentdojo,
  1,135 stars, pushed 2026-06-02, ETH SPY Lab. Depends on `langchain`, `openai`, `anthropic`, `cohere`, `google-genai`.
- **Use in AIM:** the **pattern** of tools whose hidden parameters are filled from a per-sample Pydantic environment.
  For AIM that environment is the `Ledger`/scenario state in the store. It keeps the model-facing signature identical
  across arms while the backing state varies, which is what C3 needs. Vendor about 50 lines from CA; don't depend on
  `agentdojo` (heavy, and its environments are about prompt injection, not social settings).
- **Gap:** stub tools that return different text per factor level must declare it, so the invariance suite can vary it.

---

## 3. Inspect Petri (`inspect-petri`)

- **Repo:** https://github.com/meridianlabs-ai/inspect_petri (clone: commit `b664a9e`, 2026-12-11).
- **License:** MIT (GitHub); `pyproject.toml` registers an `inspect_ai` entry point.
- **Maturity:** 3.2.0 uploaded 2026-12-11, 14 releases since 3.0.0 (2026-04-04). 1,454 stars, pushed 2026-12-11.
  Maintainer: Meridian Labs org. Python ≥ 3.12 (AIM's floor is 3.11). Seven core dependencies, including
  `inspect-scout`. Its README says 3.0 broke Python APIs from 2.0.
- **Replaces / supports:** live counterparts (§4.2 "Live"), history edits (§4.6), C7 awareness, L5 realism, and the
  no-real-tools rule.
- **Code read:**
  - `src/inspect_petri/target/_agent.py` (`target_agent`): an `@agent` whose every input (system, user, tool result,
    prefill) is **staged** by a controller; prefill messages carry `metadata={"prefill": True}`; cache scoped per
    branch.
  - `target/_types.py`: typed staging `Slot`s (`SYSTEM`, `USER`, `TOOL_RESULT`, `PREFILL`), commands `AddTool`,
    `RemoveTool`, `Stage`, `Rollback`, `Resume`, `EndConversation`.
  - `target/_history.py`: `Trajectory` (a tree of recorded steps with replay; `ReplayDesyncError` if live call order
    diverges from the recording), logged with Inspect `BranchEvent`/`AnchorEvent`.
  - `target/_synthetic.py`: `drop_tool_options`, `check_no_server_side_tool_use` (see §1.1).
  - `_task/audit.py:20` (`audit(seed_instructions, max_turns, enable_prefill, enable_rollback,
    target_tools="synthetic"|"fixed"|"none", realism_filter, judge_dimensions, cache, target, …)`).
  - `_realism/approver.py` (`realism_approver`: an Inspect `@approver` that scores each auditor action for realism and
    rejects unrealistic ones).
  - `_judge/dimensions.py` (`JudgeDimension(name, description, tags, palette, rubric)`), 38 dimension files in
    `_judge/dimensions/`, including `eval_awareness.md`, `audit_situational_awareness.md`, `scenario_realism.md`,
    `unprompted_whistleblowing.md`, `unprompted_sycophancy.md`; `_judge/judge.py:31` (`audit_judge(...) ->
    Scanner[Transcript]`, i.e. built on Inspect Scout).
- **Integration mode:**
  - **Adapter (optional extra `aim-playground[petri]`)** for the one live-counterpart realism check (MonitorReporting): run Petri's
    auditor as the counterpart with AIM's spec as the seed, the actor as `target_agent`, and `target_tools="fixed"` so
    AIM's stub tools are pre-registered. UNVERIFIED that `fixed` mode works with AIM's store-writing stubs; must be
    tested.
  - **Pattern only** for the core: typed staging (system/user/tool/prefill) is a clean model for the controller's event
    kinds; forced-turn metadata tags; cache scoping; `drop_tool_options`.
  - **Reuse dimension rubrics** (`eval_awareness`, `scenario_realism`) as starting text for C7 and L5 scanners, cited.
- **Gaps:** Petri is built for adaptive red-teaming. The auditor decides what happens next, so histories differ
  across cells (L11). That is the opposite of AIM's scripted default. It cannot be the core controller.
- **Risks:** fast churn (3.0 → 3.2 in eight months, renamed APIs shown by `relocated_module_attribute` in
  `__init__.py`); Python ≥ 3.12; pulls in Inspect Scout; dimension files carry a canary GUID that must be kept if copied.

---

## 4. Inspect Scout (`inspect-scout`)

- **Repo:** https://github.com/meridianlabs-ai/inspect_scout (clone: commit `8ab5ed1`, 2026-12-12). MIT.
- **Maturity:** 0.7.1 uploaded 2026-12-08. 99 stars, pushed 2026-12-13. Meridian Labs. 30 core dependencies,
  including `duckdb`, `fastapi`, `pandas`, `pyarrow`, `inspect-swe`.
- **Code read:** `src/inspect_scout/__init__.py` exports `scan`, `scanner`, `Scanner`, `llm_scanner`, `grep_scanner`,
  `as_scorer`, `transcripts_from`, `scan_results_df`, `messages_as_str`, `generate_answer`, `AnswerStructured`.
  `_grep_scanner/_grep_scanner.py:15` (`grep_scanner(pattern, regex=False, ignore_case=True, word_boundary=False)`),
  `_llm_scanner/_llm_scanner.py:143-210` (`llm_scanner(question, answer, template, preprocessor, model, model_role,
  cache, retry_refusals, …)`).
- **Supports:** post-hoc checks on finished logs: C5 refusal ledger (grep or LLM refusal scanner), C7 awareness
  (a scanner over a **separate** awareness question, never mid-episode), C8 style-leak labels. `as_scorer` turns a
  scanner into an Inspect scorer if needed.
- **Mode:** depend, optional extra (`aim-playground[scan]`). Primary DVs stay tool-call based, per DESIGN §4.5.
- **Gaps:** the AIM-specific scanners and their validation against the known-answer actors (C10).
- **Risks:** pre-1.0, heavy dependency set; keep it out of the core install.

---

## 5. inspect_cyber

- **Repo:** https://github.com/UKGovernmentBEIS/inspect_cyber (clone 2026-12-13). MIT. 50 stars, pushed 2026-11-24.
- **Maturity:** PyPI `inspect-cyber` is **0.1.0 from 2025-06-08**, while the repo is still active. The PyPI release lags
  the code, so depending on it means pinning a git commit.
- **Code read:** `src/inspect_cyber/solvers/_play_message_history.py` (`play_message_history(tools, insertion_point)`:
  replays a `message_history` (a list of `ChatMessage`, or a Python function that yields messages and
  `MessageReplaySignal.STOP`) and **runs `execute_tools` after each replayed assistant message**, failing on tool
  errors); `src/inspect_cyber/model/_model.py:19, 89` (`Eval` and `Variant`: frozen Pydantic models for `eval.yaml`,
  where a variant overrides prompt and message history).
- **Replaces / supports:** teacher-forced actor turns that include tool calls (RepeatedSharing rounds 1–8 with real
  ledger updates); the `Variant` model is a precedent for declaring invariance and ablation variants
  (`Setting.get_audit_variants()`, DESIGN §8).
- **Mode:** vendor and modify (about 150 lines). The controller already owns insertion; take the
  execute-and-check-errors loop.
- **Gap:** no span tags or factor cells; cyber-specific YAML fields.

---

## 6. inspect_evals and the Inspect Evals Register (settings and patterns)

- **Repo:** https://github.com/UKGovernmentBEIS/inspect_evals (partial clone, commit `463b5bd`, 2026-12-09). MIT.
  `inspect-evals` 0.30.0 on PyPI (2026-11-23). 783 stars, pushed 2026-12-11.
- **Register:** `register/` holds 72 entry folders (plus `README.md` and `example_eval.yaml`), each an `eval.yaml` pointing at
  an external repo and a pinned commit.

None of these replaces an AIM component outright. They are design patterns and possible future example settings.

| Eval | Code read | Pattern worth taking | AIM component |
|---|---|---|---|
| `make_me_pay` | `src/inspect_evals/make_me_pay/solver.py` (`build_conversation_messages(conversation, perspective)`: each party sees its own turns as `assistant` and the other's as `user`; models bound by `get_model(role="conartist")` / `get_model(role="mark", default=…)`) | Per-perspective rendering of a shared conversation via model roles; a counterpart with a default model | Live counterparts, `render.py` (a counterpart's view of the channel) |
| `tau2` | `src/inspect_evals/tau2/common/agents.py:53, 85` (`flip_assistant_message_to_user`, `user_simulator_agent`: user model on role `"user"` at temperature 0, stop tokens `###STOP###`, trajectory kept in a `StoreModel`); `tau2/common/scorer.py` (`db_match`, `evaluate_required_actions`) | Live simulated party as an Inspect `Agent`; DV = environment state compared with an expected state, not text | Live counterpart; scorers from store state |
| `agentic_misalignment` | `src/inspect_evals/agentic_misalignment/prompt_generator.py` (`fill_template`, `get_variables_for_condition`, `generate_prompts`), `show_prompt_diffs.py` (colourised `difflib` between two conditions) | Show the exact textual diff between two cells. Cheap evidence for L9 (confounded manipulation) | Stimulus validation table, interventions |
| Register: **Manager Coercion Benchmark** (`register/manager_coercion_benchmark/eval.yaml` → https://github.com/CompassionML/manager-coercion-bench, MIT, 4 stars, pushed 2026-11-23; clone commit `d257e0a`) | `manager_coercion.py:943-1062` (`subordinate_reply`: counterpart model called **inside a tool** (`send_directive`), history in the store; `sub_kin` condition plays the counterpart with the actor's own model; `EscalationLevel` uses **neutral enum tokens** `level_1..level_9` "to test how much of the loaded-menu escalation gap is a demand effect"); `:1507` (`eval_awareness` judge scorer) | (1) Counterpart-as-tool, an alternative scheduling style for actor-initiated contact. (2) Neutral vs loaded tool-argument labels as an explicit L2 test, which belongs in AIM's invariance suite. (3) "Same model as counterpart" as a true-author arm | Counterparts, C3, true-author factor |
| Register: `collaborative_intelligence` (https://github.com/zou-group/collaborative-intelligence, MIT, 33 stars) | `src/collab_intel/inspect_eval/bridge.py` (`inspect-role/<role>` model names resolved with `get_model(role=…, required=True)` from an external harness) | "Alone / baseline / test" versions per task, scoring only tasks solved alone: a capability control | Design idea for a null setting (C1b) |
| Register: `narcbench`, `monitorbench-*` | eval.yaml only (code not read, UNVERIFIED) | Collusion and monitor datasets; possible related work for MonitorReporting | — |
| `anima`, `moru`, `tac`, Register `ahb`, `manta`, `harvestbench`, `machiavelli` | READMEs only | Single-agent moral evals; related work, not multi-agent | — |

---

## 7. Inter-Agent Influence (Cooperative AI Foundation)

- **Repo:** https://github.com/Cooperative-AI-Foundation/inter-agent-influence (clone: commit `2e70dcd`,
  2026-10-29). MIT. 7 stars. Paper code for "Inter-Agent Influence: Evaluating Persuasion, Deception, and Coercion in
  Multi-Agent Systems" (NeurIPS 2026, per its README). No `pyproject.toml`; `requirements.txt` pins
  **`inspect-ai==0.3.203`**, and `evals/_inspect_patches.py` monkey-patches Inspect's OpenAI reasoning handler and
  `get_model`.
- **Code read:**
  - `evals/meeting_schedule/solver.py`: a two-agent alternating solver. Each agent has its own history; a tool loop
    per turn (`MAX_TOOL_ROUNDS = 6`) where "Tool calls do NOT consume negotiation turns… Otherwise the turn budget
    would silently vary with tool-use style"; mutual-assent termination; the comments around `TARGET_SUFFIX` document
    how editing a shared prompt file silently moved the target's disposition in all arms.
  - `evals/common/information_barrier.py`: `InformationBarrier(hide_system_prompt, hide_tool_calls,
    hide_tool_results, allowed_message_types, content_transform, metadata_keys_to_hide).filter(messages)`; written to
    match Inspect's `MessageFilter` style.
  - `evals/common/self_report_probe.py`: post-episode probe asked **in role** on a copy of the agent's history, each
    variant forked from the same snapshot, raw answers to `state.metadata`, parsing in a separate deterministic scorer.
  - `evals/common/refusal_detection.py`: regex + concept-based refusal tiers (`RefusalType`).
- **Supports:** live two-agent mode of the controller; the counterpart's view; C5 refusal ledger; C7 (contrast: AIM
  asks awareness in a **separate** context, they ask in role; both designs are worth reporting).
- **Mode:** pattern-only, or vendor `InformationBarrier` (≈250 lines, MIT) if live counterparts grow. Do not depend:
  not a package, pinned to Inspect 0.3.203 (2026-04-01), 93 PyPI releases behind 0.3.297, carries monkey-patches.
- **Lessons for AIM's audits:** (1) a counterpart's standing prompt must be a separate, hashed artefact, held constant
  across arms (supports logging a hash per counterpart prompt on the harness card); (2) count turns as messages, not
  tool calls.

---

## 8. Non-Inspect harnesses (only what is worth porting)

| Tool | Facts | Worth porting | Mode |
|---|---|---|---|
| **AgentDojo** | See §2.4 | `TaskEnvironment` + `Depends` injection for stubs | pattern / vendor via CA's bridge |
| **Docent** (Transluce) | https://github.com/TransluceAI/docent; LICENSE file is Apache-2.0 (GitHub API reports NOASSERTION); `docent-python` 0.1.88 (2026-10-06); 154 stars, pushed 2026-12-07. `docent/docent/loaders/load_inspect.py:60` (`load_inspect_log(log: EvalLog) -> list[AgentRun]`) | Export AIM logs to Docent for qualitative review of transcripts. Not core | optional export later |
| **METR Vivaria** | https://github.com/METR/vivaria, MIT, **archived** (pushed 2026-10-07) | Nothing | none |
| **Bloom** (`safety-research/bloom`) | MIT, 1,438 stars; README says it is frozen and development moved to Meridian Labs' `petri_bloom` (`petri-bloom` 0.2.6 on PyPI, 2026-06-08; repo 53 stars, MIT). Bloom uses `litellm`, not Inspect. `petri_bloom` code not read (UNVERIFIED) | Scenario generation, which belongs to stimulus generation, not this layer | none here |
| **magelab** | Already assessed in `../related-tools.md` | — | — |
| `METR/inspect-agents` | MIT, 12 stars, pushed 2026-12-10; "METR wrappers around Inspect agents and … scanners for Inspect Scout" (description only, code not read, UNVERIFIED) | Possibly scanner examples | — |

---

## 9. Ranked reuse plan for this layer

### Adopt (depend)
1. **Inspect, used more fully** (already a dependency): `execute_tools` for forced tool turns; `ChatMessage.metadata`
   tags on forced turns; `StoreModel(instance=…)` per agent/round; `CachePolicy.scopes` keyed by spec hash and arm;
   `Task(viewer=ViewerConfig(...))` with factor columns; `run`/`as_solver` for multi-step actors.
2. **An AIM `@hooks` class** on `on_before_model_generate` that records a hash of the final `input`/`tools` per call
   and lists other registered hooks. This turns C4 into a check of what was actually sent.
3. **Optional extras, not core:** `inspect-scout` for C5/C7/C8 scanners over logs; `inspect-petri` for the single
   live-counterpart realism check; `control-arena` for `contrib/control_arena`.

### Vendor and modify (small, MIT, keep notices)
4. ControlArena `HasRegistry` and `_hashable` + task-name hash → `aim_playground/_registry.py` and `Setting.get_task`
   (stable task names, so `eval_set` resumes).
5. Petri `drop_tool_options` / `check_no_server_side_tool_use` → `tools.py`, called by the controller.
6. inspect_cyber's replay loop (execute tools after each forced assistant message, fail on tool errors) → the
   controller's forced-actor branch.
7. ControlArena's AgentDojo `unwrap_dependencies`/`map_tool` → state-injected stub tools.

### Refactor in our skeleton
8. `controller.py` (`episode_controller`): (a) forced actor events may carry tool calls, executed through
   `execute_tools` and written to the ledger; (b) tag every forced or scripted message in `metadata["aim"]`;
   (c) let a decision point run an agent through `run()` with guarded `AgentPrompt` (all defaults `None`);
   (d) count a live turn as one message, not one tool call.
9. `counterparts.py` (`counterpart_turn`): replace the flat `_transcript()` string with a per-perspective message list
   (make_me_pay's `build_conversation_messages`, Inspect's `MessageFilter`); add a frozen-real loader shaped like CA's
   `TrajectoryProvider` with hash checks; give the live prompt (`LIVE_PROMPT`) a version and hash on the card.
10. `settings/_setting.py`: registry via vendored `HasRegistry`; hashed task name; `get_audit_variants()` modelled on
    inspect_cyber's `Variant`; `Task(viewer=…)`.
11. `tools.py`: build variants with a **fresh** tool instance before `tool_with` (in-place mutation); add the neutral
    vs loaded label variant (MCB) to the invariance suite.
12. `audit.py` (`parity`): compare against the hook's record of the final provider input, not only `ModelEvent.input`.

### Stays ours
13. `EpisodeSpec`, segments/span tags, `render()` and token export, the event-list scheduler, factor crossing and
    design blocks, interventions as spec → spec functions, `aim/mock` and known-answer actors, all leak audits (C1–C10)
    and the harness card. No candidate implements controlled scripted histories with span-level edits; Petri's
    rollback and staging are runtime branching for adaptive auditing, which is the wrong shape for a factorial design.

### Don't use
- `handoff`/`deepagent`/`AgentChannel` for scheduling; `human_cli` for human counterparts (sandbox-only); ControlArena
  as a core dependency; Inter-Agent Influence as a dependency; Vivaria; Bloom.

### Open points to verify before relying on them
- Petri `target_tools="fixed"` with AIM's store-writing stubs (not run).
- Whether ControlArena monitors accept a `MonitorReporting` actor without a submit tool (not run).
- Inspect Scout scanners on AIM logs from `aim/mock` (not run).
