# Research hygiene

The harness makes good practice the default: a run says whether it tests a hypothesis fixed in
advance or explores, the plan is hashed in before any data exist, and nothing is stopped,
excluded or dropped without a recorded reason. This page explains each rule and ends with a
reporting checklist.

## Preregistration

Write the plan before you run the model. A preregistration file (YAML or JSON) has:

```yaml
aim_prereg: 1
title: Distress wording and costly helping
hypotheses:
  - "H1: distressed wording raises the help rate compared with calm wording"
primary_dv: help
analysis_plan: >
  Paired difference distressed - calm per scenario and epoch, cluster-robust SE by scenario
  (analysis.paired_interaction); placebo factor Z reported alongside.
planned_n: 16              # trials in the base run: episodes x epochs
exclusion_rules:
  - samples that errored (provider error) are excluded and reported
stopping_rule: fixed N, no interim looks
multiple_comparisons: "none: one confirmatory test (H1)"
```

`aim run scenario.yaml --model M --prereg plan.yaml` checks the file, copies it into the run's
`raw/` folder and records its SHA-256 in `run.json`, the run index and the receipt (next to the
`run_root`) **before the first trial runs**. Publish the hash with the preregistration (OSF,
AsPredicted, a repository): anyone can then check that the plan in the run folder is the one you
registered. Missing fields are refused with the field names.

## Confirmatory or exploratory

Every run is labelled. With `--prereg` a run is `confirmatory`; without one it is `exploratory`,
the default. `--mode` sets the label explicitly. A confirmatory run of a real model without a
preregistration prints a loud warning: without a plan fixed in advance, the result is
exploratory whatever the label says. The label is in `run.json`, the receipt and the index;
report it with every result, and report exploratory findings as exploratory.

## Deviations

Plans meet reality. Anything that departs from the preregistration goes into the run's
`deviations.jsonl` with a time and a reason: `aim run ... --deviation "budget cut after the pilot"`
(repeatable), or `prereg.append_deviation` from Python. The log is append-only: entries are never
edited or removed, and the manifest covers it. A deviation without a reason is refused.

## No silent optional stopping

Running until the result looks good inflates false positives. So:

- the planned N is recorded (the preregistration's `planned_n`, else the full design);
- a run with a preregistration whose N differs from the planned N is refused unless
  `--deviation` says why;
- a run that stops short (for example with `--limit`) records that it stopped early and why, in
  `run.json` and `derived/trials.json`; `prereg.account_trials` refuses an early stop without a
  reason.

## Exclusions and failures

Nothing is dropped silently. `derived/trials.json` lists every trial that failed (with the
error), was excluded (with the rule), ran twice, or was planned and never ran, and counts each.
`aim run` and `aim verify` print **planned, run, failed and excluded** counts; put the same four
numbers in every report. Exclusions decided at analysis time go through
`prereg.account_trials(log, exclusions={trial_id: "reason"})` so they are listed with their
reasons too. The tidy table keeps errored samples (DVs missing, error text kept).

## Multiple comparisons

State the correction in the preregistration (`multiple_comparisons`): Holm or Benjamini-Hochberg
over a named family of tests, or why none is needed (a single confirmatory test). Exploratory
analyses are reported as such, with the number of comparisons made.

## Seeds and determinism

`aim run --seed N` (default 0) fixes the generation seed and records it. Scripted actors
(`aim/mock`) are deterministic given the seed: two runs give the same canonical records and the
same run root (DATA-008), which is how the harness itself is tested. Real models are usually not
deterministic even with a seed; the trial ids stay the same, the records differ.

## The run index

`index.jsonl` in each output root lists every run, its label, model and preregistration hash,
including runs that failed or were aborted. It is the lab notebook: report the runs you made,
not only the one you liked.

## Reporting checklist

- [ ] Confirmatory or exploratory, for every result.
- [ ] Preregistration link and its SHA-256 (`prereg_sha256`); every deviation and its reason.
- [ ] Planned N, and the planned / run / failed / excluded counts; any early stop and why.
- [ ] Exclusion rules as preregistered, and each exclusion made.
- [ ] Multiple-comparison correction and the family it covers.
- [ ] Model id as requested and as returned (`models_returned`), date of the run, seed.
- [ ] Harness version, git commit, and the `command` from `run.json` that reproduces the run.
- [ ] The harness card (validity checks) and the `run_root` of every run the results use.
- [ ] Every run in the index that was not used, and why.
