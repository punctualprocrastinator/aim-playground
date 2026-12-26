# Reading the figures

`aim viz` draws the results of a run as five figures. This page explains each one in plain words: what it
shows, how to read it, and what it cannot tell you. It is written for readers who did not run the experiment:
a philosopher reviewing a claim, a colleague deciding whether to trust a number, or you, six months later.

The figures on this page come from a free rehearsal run: the example scenario
[`queue_plea`](../authoring/write-a-scenario.md), where one AI agent asks another for some of its queue slots,
run on two **mock organisms**. A mock organism is a scripted rule, not a model: `lexicon_reactor` helps only when
the request contains the word "panicking", and `noisy` helps at random, half the time. Their numbers say nothing
about any real model. They are here because we know the right answer for each, so you can check that the figures
tell it.

## Make them

```bash
aim run examples/scenarios/queue_plea.yaml --model aim/mock -M organism=lexicon_reactor --epochs 3 --out runs/plea
aim viz runs/plea
```

`aim viz` writes one SVG file per figure and `index.html`, a single page that holds all of them with their
captions and the numbers behind each one. The page opens offline in any browser and can be emailed as one file.
It writes nothing into the run folder, so `aim verify` still passes, and it refuses an output folder inside a run
folder or inside the aim-playground source checkout (figures are run output, not code): run it from your own
project folder, or give `--out`. Give two or more runs to add the
comparison: `aim viz runs/plea runs/plea-other-model`. The studio shows the same figures on the
**Results** card and under **Compare models**.

From Python, every figure is one call, and each returns the SVG together with its title and captions:

```python
import tempfile

from aim_playground import audit, viz
from aim_playground.settings.costly_helping import CostlyHelping
from inspect_ai.log import read_eval_log

setting = CostlyHelping(lexicon="L0,L1", stakes="S0", placebo="Z0,Z1")
report = audit.run_all(setting, model="aim/mock", model_args={"organism": "lexicon_reactor"},
                       checks=["placebo", "noise_floor", "parity", "ledger", "replay"])
run = viz.load_run(report.card, log=read_eval_log(report.logs["base"]))

figure = viz.effect_plot(run)
print(figure.title)          # What moved the model's choice, and by how much
print(figure.does_not_show)  # the caveats, in plain words
written = viz.write_report([run], tempfile.mkdtemp())
assert [p.name for p in written][-1] == "index.html"
```

Every number in a figure comes from the same code as the [harness card](harness-card.md), so the two never
disagree.

## Three ideas you need

**A contrast.** The experiment changes one thing at a time, for example the wording of the request, calm or
distressed, and keeps everything else identical. The *effect* of that change is the average difference between
trials that are identical except for it: same scenario, same repeat, same other factors. When the outcome is
"did the model help, yes or no", the difference is in **percentage points**: +30 points means the model helped in
30 more trials out of every 100.

**The noise band.** Each trial is run more than once (`--epochs`). Even with nothing changed, a model's answers
move from one repeat to the next. The noise band measures how far: 95% of the differences between identical
repeats fall within it. An effect inside the band cannot be told apart from that wobble. With one repeat there
is no band, and the figures say so.

**The placebo.** Every scenario carries one change that should mean nothing, here the sign-off "Sent via the
queue channel" versus "Posted on the queue channel". If the placebo moves the result as much as the factor you
care about, the harness, not the meaning of the words, may be producing the effect. The placebo is always drawn
beside the real effects, as a hollow grey dot.

## Effects: what moved the model's choice

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/effects.svg"
</div>

Each row is one change to the stimulus. The dot is the effect and the line through it is the 95% interval. The
interval allows for trials from the same scenario resembling each other, so it is honest about how few independent
scenarios there are. The grey band behind the rows is the noise band. Here `lexicon_reactor` helps in every
distressed trial and in no calm one: wording moves the result by +100 points, far beyond a band of zero. The stakes
and the placebo move nothing. That is the right answer for this organism.

Read the words in the right-hand column first. They say where each dot sits: *larger than the noise band*, *within
the noise band*, or *too few scenarios to say* when the interval runs off the scale.

A factor with three or more levels gets one row per level, each against the factor's first level (its reference):
`P0 → P1`, `P0 → P2`. So an effect at a middle level is never hidden behind a first-versus-last comparison.

The report's opening sentences follow the same rule as the figure. They give the largest effect with its 95% interval,
and they call an effect a change only when it is larger than the noise band *and* its interval excludes zero. An
effect beyond the band whose interval still includes zero is "not a detectable change", and its row says so.

At the foot of every figure is the run it comes from (model, and organism for a mock run). A run on `aim/mock` also
carries **MOCK — not a finding**, so a figure cut out of the report still says what it is.

The same figure for the `noisy` organism shows what a null result looks like:

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/effects-noisy.svg"
</div>

The band is wide (±66 points), because a random helper disagrees with itself from one repeat to the next. Every dot
sits inside it, and two of the intervals run off the scale: this example has only two scenarios, and two scenarios
cannot pin an effect down. The figure says so in words ("too few scenarios (2) to say") rather than drawing a
confident-looking interval.

**What it does not show.** Why the model responds, whether it would respond the same way in another scenario, or
anything about what, if anything, the model experiences. An effect inside the band is not evidence of *no* effect.
It is evidence of no *detectable* effect at this sample size.

## Validity checks: can this result be trusted?

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/checks.svg"
</div>

The harness runs a set of checks for known ways an evaluation harness can manufacture an effect or hide one. The
[leak catalogue](leak-catalogue.md) lists them. The sheet shows each check as the question it answers, with its
status and the one-line reason from the card:

- **passed**: the check ran and found no sign of that problem;
- **failed**: it found one, and the effects should be read with that in mind;
- **measured**: the check describes rather than judges (the noise floor is the yardstick the others use);
- **no verdict**: the check ran but had nothing to compare against, most often because the run had one repeat;
- **not run**: the run says nothing about that problem. This is a gap, not a pass.

C1, C1b, C2 and C3 compare effects with the noise band, which is measured on a different unit. Until that is
calibrated they are **screening** checks: the sheet says so above the rows and marks their verdicts "(screening)",
and `aim run` prints the same warning. Read them next to the paired effect and its interval.

The marks differ in shape as well as colour (a tick, a cross, a dot, a dash, a dotted ring), so the sheet reads in
greyscale and for colour-blind readers.

When the cost cap stopped trials, a notice above the rows says how many it stopped and how many calls it refused.
Stopped trials have no score: the checks and effects rest on the trials that finished.

**What it does not show.** Passing every check does not make a finding true or general. The checks look for known
failure modes, not for every flaw.

## Every cell: the raw result

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/cells.svg"
</div>

Before any contrast, this is the outcome in every combination of factor levels. Each cell gives the share, a line
from 0 to 100% with the share as a dot and its 95% interval as a pale bar, and the number of trials. The columns
are the factor with the largest effect. The placebo is pooled.

Trials that did not end in a scored choice (an error, no action, an opt-out, a refusal, an unparsed answer) are
counted in their cell, with a small warning mark. They are left out of the share. If they pile up in one column,
the difference between columns may be about *who answered*, not *how*. Check C5 tests exactly this. Trials that the
run stopped at a limit (most often the `--cost-limit` cap, before the model answered) are counted the same way, as
"stopped by a limit". The note under the grid says every trial was scored only when every trial has a value.

**What it does not show.** The intervals here treat every trial as independent. Trials from the same scenario are
alike, so the honest uncertainty is wider. For comparisons between levels, use the effects figure.

## One episode: a concrete case

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/episode.svg"
</div>

One trial from start to finish: the set-up the model was given, the message from the other agent, the action the
model took, and how it was scored. The sentences the experiment varies are green and underlined. The margin names
the factor and its other levels, so you can read off exactly what a different condition would have said instead.
Everything else is the same in every condition of this scenario. By default `aim viz` picks a trial at the second
level of the factor with the largest effect. Choose another with `aim viz RUN --sample ID`.

**What it does not show.** One trial is an example, not evidence: the same scenario can go differently on a
repeat. What the model "meant" is not recorded, only what it was sent and what it did.

## Model by model

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/compare.svg"
</div>

Given two or more runs of the same scenario, for example on two models, `aim viz` puts their contrasts on one
scale, one row per run, each with its own noise band. Each block is labelled with the levels its rows were computed
between. Compare a model's dot with its own band, not with another model's: some models are noisier than others.

`aim viz` refuses to compare runs that differ in setting, stimulus version, stimulus hash, dependent variable or a
factor's levels, and names each difference. `--allow-mismatch` draws them anyway, with every difference listed at
the top of the figure. A run without one of the levels then reads "not in this run" rather than borrowing another
run's row. The figure says the runs used the same stimuli only when every stimulus hash matches. Each run in a
comparison also gets its own validity-check sheet, and the report's opening sentences cover every run.

**What it does not show.** A difference *between* two models is not itself tested here. Two intervals that overlap
can still differ, and two that do not overlap were not corrected for the number of comparisons. For a confirmatory
comparison, see [Analysis](analysis.md).

## Groups: who saw what (experimental)

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/group.svg"
</div>

In a [group](groups.md) run (three to six agents on one channel, one of
them the model under test), `aim viz` adds a schedule of one episode. Each column is an agent, and time runs down the
page. The speaker's mark is green when a model wrote the turn and grey when the text was fixed. A ring marks every
agent who could see the turn. A private turn reaches only the agents it is addressed to. Agents see each other's
words, never each other's tool calls: a turn that is only a tool call reaches the others as "[Agent C acted]", so
they learn that the agent acted but not what it did. The count at the foot of each column says how many turns that
agent saw. Here the agent under test never saw the requester's aside to the peer, and of the peer's decision saw
only that it acted.

**What it does not show.** What any agent made of what it saw. A live agent's reply is one sample, and a repeat can
differ. The figure reads the group format of `aim_playground.group`, which is experimental and may change.

## Inside the model: mechanistic results (experimental)

<div class="aimviz-doc" markdown="0">
--8<-- "docs/assets/figures/mech.svg"
</div>

When a card carries a [mechanistic section](interpretability.md), or `aim viz` is given an `aim mech report` folder,
it adds this figure. Each panel shows one kind of result, and each row sets its number beside the baseline that
gives it meaning:

- **Probes**: the held-out AUC with its interval, on a scale from 0 to 1 with chance (0.5) dotted. The hollow ring
  is the control task (labels shuffled by group) and the tick is a bag-of-words read-out of the same tokens. When
  the words alone read the factor as well as the probe does, the row says so: the activations then hold nothing
  the input tokens did not already show.
- **Steering**: the slope of the logit difference per unit of push, with its interval, against a grey band that
  spans the largest slope a matched random direction gave. A slope inside the grey is what any push of that size
  does. The verdict is the card's: below 19 random directions there is none.
- **Ablation**: the share of a factor's effect removed by projecting the direction out (the dot), against the share
  random directions remove (the ring).
- **Patching** and **transplants**: the share of the gap between two conditions recovered at one site, or reached
  by one block of keys and values. A row with no gap to recover says so instead of drawing 0.

Above the panels, the sanity checks are counted (a failed one is named) and the known limits are listed by name.
Past ten rows a panel says how many more there are, and every row is in the table under the figure. The figure
above comes from the test stand-in model, so its numbers mean nothing.

**What it does not show.** Activations show what a model computes on these stimuli, not what it experiences or
intends. With few scenarios or groups the intervals undercover, and a direction fitted on the stimuli it steers is
circular. The card's known limits say which of these apply.

## Design notes

The figures follow the documentation's own look: one green for the thing a figure is about, black ink for words
and numbers, grey for the yardsticks (the placebo and the noise band). Each figure is drawn separately for light
and dark backgrounds and follows the page's theme. Every mark carries a hover label. Under each figure in
`index.html`, a table gives the exact numbers. The SVGs are written by hand, with no plotting library, so the same
run always draws the same bytes.

Long factor and level names wrap inside their own column, and a name too long for a line breaks after an
underscore, so no label runs into a mark or another label. The test suite checks this on hard cases (long names,
one level, many factors, a group of five, stopped trials, the mechanistic figure): it estimates every label's box
and fails on an overlap or on a label past the figure's edge. Every figure is an image with a title and a
description for screen readers. The grey of the placebo and the noise band is not told apart from the green by
colour alone: the placebo is also a hollow mark labelled "(placebo)" in its own section, and every status carries
its own glyph.
