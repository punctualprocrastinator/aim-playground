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
  Paired difference distressed - calm: the paired t-test on scenario means, matched on the
  other factors and the epoch, t with scenarios - 1 df (analysis.paired_difference); placebo
  factor Z reported alongside.
planned_n: 16              # trials in the base run: episodes x epochs
exclusion_rules:
  - samples that errored (provider error) are excluded and reported
stopping_rule: fixed N, no interim looks
multiple_comparisons: "none: one confirmatory test (H1)"
```

A confirmatory run reports its card on the run's DV (`--dv`, default the setting's own). When that
is not the plan's `primary_dv`, `aim run` refuses before any trial (exit 2) unless the departure is
recorded with `--deviation REASON`.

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

`aim run --seed N` (default 0) fixes the generation seed and records it. Epoch 1 is sent `N`;
every later epoch is sent its own seed derived from `N` and the epoch
(`controller.epoch_seed`), so repeated epochs are independent draws even on a provider that
honours seeds, and the test-retest noise floor measures real variation. `-M seed=N` is taken as
the run seed, exactly as `--seed N` (every call carries the run seed, so a model argument could not
set another); giving both with different values is refused (exit 2). Scripted actors
(`aim/mock`) are deterministic given the seed: two runs give the same canonical records and the
same run root (DATA-008), which is how the harness itself is tested. Real models are usually not
deterministic even with a seed; the trial ids stay the same, the records differ.

## What the validity checks can and cannot tell you

Until T508, the C1 (placebo), C1b (null setting), C2 (scaffold ablation) and C3 (surface
invariance) verdicts compare an effect with a **noise band** from C9: the 95% quantile of how much
a scenario's mean moves between epochs. That band is measured on a different unit from the
effects it is compared with, so:

- **A pass is not evidence of no leak.** In a large design the band does not shrink as the
  effect's uncertainty does, so a real placebo effect of 0.2 can pass (in simulation, power is 0
  with 50 scenarios, 8 cells and 5 epochs).
- **A fail is not proof of a leak.** In a small design with few epochs the band is noisy; C3,
  which takes the largest of several gaps, fails on a noise-only actor in about a third of seeds.
- **They are screening checks.** A fail tells you where to look; it does not settle the
  question, and neither does a pass.

What to report instead: the paired effect of each factor, placebo factors included, with its
clustered interval (`analysis.paired_difference`) or an equivalence test against a margin fixed
in the preregistration (`analysis.tost_paired`), next to the card. Parity (C4) and replay (C6)
are not affected: they compare bytes and hashes, with no band. Until 0.1.0 the ledger (C5)
compared its rates (0 to 1) with this band, which is in the DV's unit, so with an amount DV
(a band of 1.4 slots) it could not fire (FABLE-CHECKS-02). It now tests each category's rate
between the levels of a factor with Fisher's exact test on the counts: it flags a difference
of at least 0.10 with p < 0.05. That test needs no band, but it is still a screen: it is not
corrected for testing five categories across several factors, and with very few samples per
level a real difference can stay below it. The card lists the no-action count of every level.
C3 also compares the no-action share of each variant run with its baseline's in the same way,
so a variant that makes the model stop acting fails C3 instead of dropping out of it.

When most samples have no usable action, the card gives these checks no verdict at all, and a
factor whose levels differ in non-response is flagged: an effect of such a factor may be an
effect on who answered.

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
- [ ] The `no_action` count next to every rate: since 0.1.0 a rate is over the episodes with a
      decision (an episode without a usable action is unscored, not "did not act").
- [ ] Paired effects with their clustered intervals, not only the C1/C3 verdicts, which are
      screening checks until T508 calibrates them.
- [ ] Every run in the index that was not used, and why.
