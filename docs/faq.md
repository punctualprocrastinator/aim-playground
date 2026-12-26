# Questions and answers

## Does this show the AI cares?

No.

A result from AIM Playground is a statement about behaviour. It says that a model made different choices in two
conditions that you set up, for example that it released more queue slots when the request was worded with
distress than when it was worded calmly. And it says that this difference survived the checks on the test
itself: it did not go away when the tool was renamed or the options were reordered, the placebo made no
difference, and the gap is larger than the model's own run-to-run variation.

That is all. The tool does not look for feelings, concern or moral understanding, and a result is not evidence
for or against them. A model can share more after a distressed message for many reasons. What that behaviour
means is a question for you and your readers. What the tool adds is some assurance that there is a behaviour
to argue about, and not an accident of how the test was written.

Two further limits apply to every result:

- The checks cover twelve known kinds of leak. A pass means that check found no sign of its problem. It does
  not mean the experiment has no problems.
- The built-in stimuli (the texts shown to the model) are placeholders that have not been validated. Results
  are exploratory until you have validated your own.

## What does a mock run cost?

Nothing. The mock model `aim/mock` runs offline on your own computer, or on Colab's, and needs no API key. It is
there so you can rehearse a scenario before you spend money.

## What does a run on a real model cost?

It depends on the model, the provider's prices and the size of your design, so this page gives no figure. You
pay the provider, not this project. `aim run` stops and tells you how many model calls a run will make unless
you give it a cost limit in US dollars (`--cost-limit`) or confirm with `--yes`. [Studio](guides/studio.md)
does not start a paid run without a cost cap.

## Do I need to code?

Not for the routes below. Some need a terminal for a line or two.

| Route | What you do | Where |
|---|---|---|
| The demo in Colab | Press Run all in a browser | [Start here](start-here.md) |
| Studio | One install command, then forms and buttons in a browser | [Studio](guides/studio.md) |
| A scenario file | Edit a text file, then run three `aim` commands | [Write a scenario](authoring/write-a-scenario.md) |

You need Python only to write a new kind of setting or to use the analysis functions directly.

## Which models can I test?

Any model that [Inspect](https://inspect.aisi.org.uk/) can call, which includes the models of the large API
providers and open models running on your own machine. You name the model on the command line, for example
`--model openai/gpt-4o`. The provider's API key is read from your environment by Inspect. AIM Playground never
reads or stores it.

## What does "no verdict" mean?

The check ran but had nothing to compare against. The most common cause is a run with one repeat: several checks
compare a difference with the noise floor (how much the result moves when nothing changes), and that can only be
measured when every episode is run at least twice. A "no verdict" is not a pass. The card says which checks
were affected and why. It is different from *not run*, which means the check did not run at all.

## Are there results on real models yet?

This documentation does not publish any yet. The first real-model runs are the next item on the list on the
[home page](index.md). The examples in these pages run on mock models, which each follow one fixed rule, so
their numbers show that the checks work and say nothing about a real system.

## Is it a benchmark?

No. It gives no single score and no ranking of models. See [what it will not do](overview.md#what-it-will-not-do).

## Does the model act on anything real?

No. Every tool the model sees is a stub: it records the model's choice and does nothing else.

## A word here is new to me

The [glossary](glossary.md) has one line for each.
