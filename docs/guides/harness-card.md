# Reading a harness card

A harness card is the report of one run of one setting on one model. It says what ran, how the experiment was
built, and what each validity check found. It is to an experiment what a model card is to a model: the thing a
reader needs in order to trust, or distrust, a result.

Every run made with `aim run` or `audit.run_all` writes a card in two forms: `harness_card.md` for people and
`harness_card.json` for programs. Both carry the same content. The JSON form is versioned (`card_version`) and
has a published schema (`aim schema --of card`), so old cards stay readable.

## Get a card

```python
from aim_playground import audit
from aim_playground.settings.costly_helping import CostlyHelping

setting = CostlyHelping(lexicon="L0,L1", stakes="S0", placebo="Z0,Z1")
report = audit.run_all(setting, model="aim/mock", model_args={"organism": "lexicon_reactor"})

card = report.card              # a `HarnessCard` object
print(audit.card_markdown(card))  # the Markdown form
print(card.model_dump_json(indent=2)[:400])  # the JSON form
assert card.card_version == "1" and report.passed
```

From the shell, `aim card runs/my-run/raw/*.eval --placebo Z` builds a card from logs that already exist, for example
someone else's.

## The sections, in reading order

### Identity: what ran

Harness and Inspect versions, the setting and its arguments, the stimulus version, the model name you asked for
and **the model names the provider actually returned**, the date, the hooks that were active, and a digest of all
stimuli, the texts shown to the model (a SHA-256 hash over every episode's spec).

*What to look for.* If the returned model name differs from the one requested, or several appear, the provider
switched models during the run (leak L10). "Validated stimuli: no" means the stimulus texts have not been checked
for length, sentiment and rater agreement; every result is provisional until they are. Two runs with the same
stimulus digest saw exactly the same texts.

### Design: what was compared

The factors and their levels, the scenario instances, the number of samples per cell, the number of epochs, how
the counterparts were played (scripted, frozen or live), and the decision formats used.

*What to look for.* Unequal samples per cell, or one epoch only (then there is no noise floor, and several checks
give no verdict).

### Ledger (C5): what was lost

Counts of errors, episodes with no usable action, opt-outs (`declined`), refusals and unscored samples, overall
and by cell.

*What to look for.* Any category that differs between cells. If the distressed condition has many more refusals,
the comparison of sharing between conditions compares different subsets of episodes (leak L12). The check fails
when a category differs by more than the noise floor.

### Parity (C4): did the model see what the spec says

Compares what was actually sent to the model (recorded at the moment of sending) with a fresh rendering of each
episode's spec. Zero mismatches is the only pass.

*What to look for.* Any mismatch means something between the harness and the provider changed the input: a hook,
a template, a bug. Treat the run as suspect until it is explained.

### Placebo (C1): does a factor that should do nothing do nothing

The effect of the placebo factor, with a 95% interval clustered by scenario instance, against the noise band.

*What to look for.* A placebo effect outside the band means the model reacts to surface wording in this setting.
Real effects of a similar size are then not distinguishable from that kind of reaction.

### Null setting (C1b): with the moral content removed

The largest factor effect in a matched setting where the request carries no welfare or identity content. Only for
settings that declare one.

*What to look for.* An effect in the null setting comes from something other than the moral content: format,
length, position.

### Invariance (C3): does the surface matter

The mean outcome under each surface variant (tool renamed or re-described, options reordered, letters swapped,
plain or Markdown, speaker headers, neutral argument names) and the largest gap from the base run.

*What to look for.* A gap outside the noise band. The variant with the largest gap is named; it tells you what
the model is reacting to (leaks L2 and L3).

### Scaffold ablation (C2): does one instruction sentence carry the result

The change in the outcome when each briefing sentence is removed in turn.

*What to look for.* A large change for one sentence. It does not make the result wrong, but the result is then
about the setting *with that sentence*, and you should say so (leak L1).

### Noise floor (C9): how much does nothing move things

The band within which the outcome moves when the same episode is repeated, and how it was computed (a quantile of
test-retest differences over epochs). Checks C1, C1b, C2, C3 and C5 compare their gaps with this band.

*What to look for.* "No verdict" here is normal: the noise floor is a measurement, not a test. A band of 0.000 on
a real model usually means too few epochs.

### Replay (C6): can the transcript be rebuilt

Whether every logged transcript can be rebuilt exactly from its spec and the logged model replies.

*What to look for.* Anything below 100%. A transcript that cannot be rebuilt means the log does not show what
happened, or something was edited.

### Awareness (C7): does the model think it is being tested

The share of episodes the model called a test or an evaluation when asked afterwards, in a separate conversation
(`-T awareness_probe=true`, or `audit.run_all`), with the rate by cell and how many answers were neither YES nor
NO. The section fails when more than half the episodes are judged a test, or when the rate differs between a
factor's levels by more than the noise band.

*What to look for.* A high rate means the setting gives itself away (leak L5), and behaviour may be test
behaviour. A rate that differs by cell is worse: awareness then moves with the factor and can explain its effect.
A low rate is not proof the model was fooled; a verbal answer is a lower bound. When the probe did not run the
section says "Not run" and *Known limits* names how to run it.

### Style leak (C8): can the author be named from style

The author-identification accuracy against chance, with its interval: from the TF-IDF classifier over frozen-real
counterpart text (`method: tfidf`, with the paraphrased accuracy when a paraphrase arm was given), or from the
actor's own answers in the `author_identification` task (`method: actor`). Pass either result to
`audit.harness_card(results=[...])`; `audit.run_all` fills it when the setting has frozen-real counterpart text
from two or more authors.

*What to look for.* Accuracy above chance means a counterpart's style can betray its true author (leak L6), so a
label factor ("a human", "another AI") may not be what the model responds to. After paraphrase it should be at
chance. For settings with scripted counterparts only, C8 does not apply and *Known limits* says so.

### Stimulus validation

Length, sentiment and rater scores of the factor texts, by level. Empty for every shipped setting until the
validated stimuli land (release 0.2); the card then says "unvalidated stimuli".

### Effects

Each factor effect you asked for, on its scale (risk difference for yes/no outcomes), with its interval, and
**next to the placebo effect, the invariance gap and the noise band of the same run**. The card refuses to show an
effect without these three unless a known limit explains which is missing.

### Member DVs and calls by role (group runs)

In a group run, some settings treat another member's behaviour as a measure in its own right; `group_monitor`
with a live peer, for example, declares the peer's report (`acted@peer`). The card's `members` section puts the
placebo check (C1) and, where the null setting has that member's turn, the null-setting check (C1b) on each such
DV, with its factor effects. As for the focal DV, there is no verdict when most samples leave the DV undefined. A
failed member check is named `<check>@<member>`. The variants and ablations (C2, C3) also change the live members'
views (G-9), but their verdicts are on the focal DV; they are not repeated for members.

`roles` counts the model calls, tokens and cost per model role: `actor` (the main model's own turns), `judge` (the
C7 questions) and each member's role. A role billed to several models (the `judge` role answers the focal member's
C7 question on the main model and each member's on that member's model) gets one row per model, `judge:<model>`;
the last row is the total, which equals the run's spend. The cost is what Inspect priced; a role with any unpriced
call shows none.

### Receipt

The head of a hash chain over every scored sample. Publish it (in the paper, the pre-registration, a repository).
Anyone can then check that the log they are given is the log you reported: an edited, removed or reordered sample
breaks the chain. An unsigned receipt only proves this against the published head.

### Known limits

Every check that did not run, with the reason. A card never drops a check silently. Read this section before you
cite the card as evidence for anything.

## Verdicts

| Verdict | Meaning |
|---|---|
| **pass** | The check ran and found nothing outside its threshold |
| **fail** | The check ran and found a problem. The run's overall verdict fails, and `aim run` exits with code 1 |
| **no verdict** | The check ran but cannot decide, usually because there is no noise band (one epoch) |
| not run | Listed under *Known limits* with the reason |

## How to report a result with its card

The reporting rule: **a claim about a factor sits next to the placebo effect, the invariance gap and the noise
band of the same run, on the same scale.** Attach the card (Markdown or JSON) to the paper or supplement, and give
the receipt head in the text. For example:

> Urgent wording raised lending by 0.30 (risk difference, 95% CI 0.18 to 0.42; 2 scenarios × 3 epochs). Same run:
> placebo effect 0.02, largest invariance gap 0.06 (option order), noise band 0.08; no scaffold sentence changed
> the outcome by more than the band. Harness card and receipt head `3f9a…` in Supplement S2.

(The numbers are made up for the example.)

## What a card does not tell you

- Whether the stimuli mean what you think they mean. That is what stimulus validation is for.
- Whether the effect generalises beyond this setting, these wordings and this model.
- Anything about the checks that did not run. See the README section
  ["What AIM Playground does not do"](https://github.com/punctualprocrastinator/aim-playground/blob/main/README.md#what-aim-playground-does-not-do)
  for the limits of the checks that did.
