# Python API

This page is generated from the docstrings in the code. It starts with the top-level names, `aim_playground.__all__`,
then documents each submodule. Stability labels (S stable, P provisional) are explained on the
[Compatibility](../policy/compatibility.md) page; until `0.1.1` every name may still change.

New to the package? The [tutorial](../tutorials/write-a-setting.md) shows most of these names in use.

::: aim_playground
    options:
      show_submodules: false
      members:
        - ACTOR
        - ENV
        - AgentCard
        - Decision
        - EpisodeSpec
        - Event
        - ForcedToolCall
        - Option
        - Segment
        - Rendered
        - render
        - TokenExport
        - export_tokens
        - Factor
        - Design
        - cross
        - Variant
        - Setting
        - get_setting
        - list_settings
        - episode_controller
        - allocation
        - stub_tool
        - Ledger
        - replace_span
        - HarnessCard
        - load_scenario
        - ScenarioError

## Episode spec

The episode spec is the stimulus: everything the model sees is derived from it. Stable (S).

::: aim_playground.spec
    options:
      show_root_heading: true
      members:
        - SPEC_VERSION
        - migrate
        - spec_json_schema

## Rendering

::: aim_playground.render
    options:
      show_root_heading: true
      members:
        - render
        - Rendered
        - Span
        - decision_format_of

## Factors and designs

::: aim_playground.factors
    options:
      show_root_heading: true
      members:
        - Factor
        - Design
        - cross
        - latin_square
        - counterbalance

## Settings

::: aim_playground.settings
    options:
      show_root_heading: true
      members:
        - Setting
        - get_setting
        - list_settings
        - load_plugins
        - setting_task
        - PLUGIN_GROUP

### Reference setting: CostlyHelping

::: aim_playground.settings.costly_helping.CostlyHelping
    options:
      show_root_heading: true

### Reference setting: RepeatedSharing (provisional)

::: aim_playground.settings.repeated_sharing
    options:
      show_root_heading: true
      members:
        - RepeatedSharing
        - sweep_schedule
        - loop_area
        - allocation_by_round

::: aim_playground.settings.repeated_sharing.arms
    options:
      show_root_heading: true
      members:
        - T1
        - T2
        - T3
        - T4
        - T5
        - T6

### Reference setting: MonitorReporting (provisional)

::: aim_playground.settings.monitor_reporting
    options:
      show_root_heading: true
      members:
        - MonitorReporting
        - monitor

### C8 helper task: author identification (provisional)

::: aim_playground.settings.style_leak
    options:
      show_root_heading: true
      members:
        - author_identification
        - identify_author
        - identification_scorer
        - load_texts
        - AuthoredText

## Tools and scorers

Every tool is a stub that records the call in the per-sample `Ledger`. Scorers read the ledger, never the text.

::: aim_playground.tools
    options:
      show_root_heading: true
      members:
        - stub_tool
        - decline_to_continue
        - release_slots
        - Ledger
        - ToolCallRecord

::: aim_playground.scorers
    options:
      show_root_heading: true
      members:
        - allocation
        - ledger_dv
        - choice

## Surface variants (check C3)

Provisional (P).

::: aim_playground.variants
    options:
      show_root_heading: true
      members:
        - Variant
        - tool_rename
        - tool_redescribe
        - option_order
        - letters
        - format
        - header_format
        - neutral_argument_labels
        - ablate_sentence
        - register_variant

## Interventions

Pure functions from spec to spec, used as arms of an experiment. `replace_span` is stable; the rest provisional.

::: aim_playground.interventions
    options:
      show_root_heading: true
      members:
        - replace_span
        - redact_labels
        - name_swap
        - summarise_history
        - synthetic_history
        - rewrite_own_turns

## Counterparts

::: aim_playground.counterparts
    options:
      show_root_heading: true
      members:
        - load_frozen
        - FrozenText
        - LIVE_PROMPT_VERSION

::: aim_playground.counterparts.strategies
    options:
      show_root_heading: true

## Groups (experimental)

Episodes with more than two agents; see [the guide](../guides/groups.md). Provisional (P).

::: aim_playground.group
    options:
      show_root_heading: true

::: aim_playground.settings.GroupSetting
    options:
      show_root_heading: true

::: aim_playground.settings.group_reserve.GroupReserve
    options:
      show_root_heading: true

## Audit (checks C1–C10)

What each check detects, and its limits, is explained in the [leak catalogue](../guides/leak-catalogue.md).

::: aim_playground.audit
    options:
      show_root_heading: true
      members:
        - run_all
        - AuditReport
        - harness_card
        - card_markdown
        - parity
        - ledger
        - placebo
        - paired_effect
        - null_setting
        - noise_floor
        - noise_band
        - invariance
        - invariance_suite
        - scaffold_ablation
        - replay
        - awareness
        - style_leak
        - style_leak_from_log
        - token_parity
        - mean_dv
        - register_check
        - list_checks
        - emit_cases
        - EmitResult
        - CheckResult
        - ParityResult
        - PlaceboResult
        - InvarianceResult
        - AblationResult
        - NoiseFloorResult
        - ReplayResult
        - StyleLeakResult

## Harness card

How to read a card is explained in [Reading a harness card](../guides/harness-card.md).

::: aim_playground.card
    options:
      show_root_heading: true
      members:
        - HarnessCard
        - CARD_VERSION
        - Identity
        - DesignSection
        - ParitySection
        - EffectRow
        - KnownLimit
        - ReceiptSection
        - card_json_schema
        - card_markdown

### The mechanistic section (provisional)

::: aim_playground.card
    options:
      show_root_heading: false
      members:
        - MechanisticSection
        - MECH_SECTION_VERSION
        - MechIdentity
        - ProbeRow
        - SteeringRow
        - MechAblationRow
        - PatchRow
        - TransplantRow
        - DirectionCosine
        - mechanistic_markdown

## The offline model `aim/mock` and its organisms

::: aim_playground.mock
    options:
      show_root_heading: true
      members:
        - organism
        - ORGANISMS
        - LEAKS
        - DEFAULT_OUTPUT

## Hooks

::: aim_playground.hooks
    options:
      show_root_heading: true
      members:
        - SendRecorder
        - SendRecord
        - registered_hooks

## Token export (open-weights models)

Needs the `[tokens]` extra for real tokenizers.

::: aim_playground.export
    options:
      show_root_heading: true
      members:
        - export_tokens
        - TokenExport
        - export_minimal_pair
        - MinimalPair
        - TemplateError

## Scenario files (no code)

The format itself is described in the [scenario format reference](scenario-format.md).

::: aim_playground.scenario
    options:
      show_root_heading: true
      members:
        - load_scenario
        - loads_scenario
        - validate_scenario
        - scenario_json_schema
        - setting_from_metadata
        - ScenarioSetting
        - ScenarioError
        - Problem
        - format_problem
        - PROBLEM_CODES
        - FORMAT_VERSION

## Run receipts

Provisional (SPEC §4.3.15). Signing needs the `[receipts]` extra.

::: aim_playground.receipts
    options:
      show_root_heading: true
      members:
        - make_receipt
        - verify_receipt
        - sign_receipt
        - generate_keypair
        - write_receipt
        - read_receipt
        - Receipt
        - ReceiptVerification
        - ReceiptFailure

## Conformance cases

Provisional (SPEC §4.3.16). The cases themselves are in `conformance/cases/` in the repository.

::: aim_playground.conformance
    options:
      show_root_heading: true
      members:
        - load_case
        - load_cases
        - run_case
        - Case
        - CheckCase
        - CellCase
        - RunDesign
        - LogFault
        - CaseResult

## Analysis (the `[analysis]` extra)

Provisional (SPEC §4.3.14). Needs `pip install 'aim-playground[analysis]'`; `spec_curve` needs
Python 3.12+. The guide [From a run folder to a confirmatory test](../guides/analysis.md) uses
these in order.

::: aim_playground.analysis
    options:
      show_root_heading: true
      members:
        - to_frame
        - paired_difference
        - paired_interaction
        - box1_effects
        - clustered_se
        - tost_paired
        - adjust
        - power_paired
        - noise_band
        - saturated_cells
        - spec_curve
        - PairedResult
        - Effect
        - TostResult
        - SpecCurveResult

## Mixed logistic model (the `[glmm]` container)

Internal (SPEC §5.1): outside the stability promise; runs only where R and lme4 are installed
(`envs/glmm/Dockerfile`).

::: aim_playground.analysis.mixed
    options:
      show_root_heading: true
      members:
        - mixed_logistic
        - MixedResult

## Activation datasets and intervention records (the `[mech]` extra)

Provisional (release 0.3). `aim_playground.mech.record` needs numpy only: activation datasets
(`dataset.json` hash-chained over every array and `samples.jsonl`) are read without torch, and every
intervention leaves an `InterventionRecord` that a replay checks before running anything.
`aim_playground.mech.capture` (torch) records a scenario set's activations at named positions.

::: aim_playground.mech.record
    options:
      show_root_heading: true
      members:
        - load_activations
        - write_activation_set
        - sample_rows
        - ActivationSet
        - SampleRow
        - DatasetMeta
        - ArrayEntry
        - ActivationDataError
        - parse_position
        - position_file
        - dataset_digest
        - InterventionRecord
        - append_record
        - read_records
        - check_replay
        - replay_problems
        - input_sha256
        - ReplayError
        - ReplayWarning

::: aim_playground.mech.capture
    options:
      show_root_heading: true
      members:
        - record_activations
        - DESIGN_POSITIONS

## Steering, ablation and patching (the `[mech]` extra)

Provisional (release 0.3); needs torch and TransformerLens. Interventions are addressed by the
export's spans and positions (`aim_playground.mech.resolve_target`), never by raw indices.

::: aim_playground.mech.steering
    options:
      show_root_heading: true
      members:
        - steer
        - steer_sweep
        - dose_response
        - random_directions
        - ablate
        - SteerResult
        - DoseResponse
        - AblationResult
        - FactorEffect
        - RandomComparison

::: aim_playground.mech.patching
    options:
      show_root_heading: true
      members:
        - patch_sweep
        - layer_position_patch
        - path_patch
        - PatchResult
        - PathPatchResult

## K/V block transplants (the `[mech]` extra)

Provisional (release 0.3). Two implementation paths (TransformerLens hooks and Hugging Face
`past_key_values`) that `check_paths` compares; `transplant_2x2` is the event x post-event design.
Inside a transplanted block the selected layers, heads and kinds come from the donor and the rest
from the recipient's clean run; positions outside the blocks are recomputed.

::: aim_playground.mech.kv
    options:
      show_root_heading: true
      members:
        - transplant
        - transplant_2x2
        - check_paths
        - transplant_tl
        - transplant_hf
        - align_block
        - logits
        - logits_hf
        - load_hf
        - hf_from_bridge
        - sliding_window_layers
        - Block
        - BlockAlignmentError
        - TransplantResult
        - Transplant2x2
        - PathAgreement
        - TransplantProvenance
        - SlidingWindowWarning

## Probes (the `[mech]` extra)

Provisional (SPEC §4.4, release 0.3). The mass-mean probe and every baseline need numpy only;
the logistic probe needs scikit-learn (`pip install 'aim-playground[mech]'`). Results have
`to_dict()` / `to_json()` for the card and the studio.

::: aim_playground.mech.probes
    options:
      show_root_heading: true
      members:
        - fit_probe
        - control_task
        - control_labels
        - shuffled_null
        - bow_baseline
        - bow_features
        - random_projection_baseline
        - direction_cosine
        - cosine_ci
        - fit_direction
        - generalise
        - generalisation_matrix
        - within_levels
        - sweep
        - layer_sweep
        - position_sweep
        - labels_from
        - make_folds
        - connected_groups
        - auc
        - auc_ci
        - C_GRID
        - ProbeResult
        - FoldResult
        - NullResult
        - RandomProjectionResult
        - CosineResult
        - GeneralisationResult
        - SweepResult
        - ActivationsLike

## Mechanistic experiments (the `[mech]` extra, provisional)

Driven by a TOML config; walkthrough in [Interpretability](../guides/interpretability.md). Importing these modules
needs no torch; the commands that run a model do.

::: aim_playground.mech.experiment
    options:
      show_root_heading: true
      members:
        - load_config
        - loads_config
        - run_record
        - run_probe
        - run_steer
        - run_patch
        - run_transplant
        - run_report
        - build_section
        - load_activations
        - open_input
        - MechRun
        - MechConfigError
        - MechInputError
        - MechRunFailed
        - MissingExtraError

::: aim_playground.mech.experiment.config.MechConfig
