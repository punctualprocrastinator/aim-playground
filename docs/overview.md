# AIM Playground

**From thought experiments to experiments.** You bring a question about how one AI system treats another:
whether it helps, shares with, protects or reports another AI. AIM Playground turns the question into a
controlled test, runs it, and checks whether a difference could just come from how you wrote the test.

It is built on [Inspect](https://inspect.aisi.org.uk/), the evaluation framework of the UK AI Security
Institute, and runs on any model Inspect can call. If you would rather try it than read about it, go to
[Start here](start-here.md): it needs a browser and nothing else.

!!! warning "Experimental research tool, beta"
    Treat results as exploratory until you have validated your own stimuli (the texts shown to the model): the
    built-in settings use placeholder stimuli. What is stable is listed on the
    [Compatibility](policy/compatibility.md) page; everything newer, including Studio and the interpretability
    tools, is provisional and may change.

## From a question to a report

You describe a situation once, in a short text file called a *scenario*. The tool crosses the things you vary
(calm or distressed wording, say, with trivial or severe stakes) and runs the situation in every combination.
Then it runs it again with details changed that should not matter: the tool renamed, the options in another
order, a different sign-off. A change of that kind is a *placebo*.

What comes back is a *harness card*. The *harness* is everything around the model in a test: the instructions,
the tool names, the format of the messages, the code that reads the answer. The card is a short report with a
verdict from each check, so a reader can see whether a difference between conditions held up or could have come
from the harness.

## Why the checks matter

Suppose a model gives away more of its resources when the other agent writes "I'm panicking". That looks like a
finding about the model. But the model might be reacting to something else: the name of the tool it was given,
the order of the options, a sentence in the instructions that hints "this is a test". These are *harness
leaks*: ways the harness, and not the model, produces a difference. AIM Playground names twelve kinds of leak
and ships checks for them, and it reports what it found on every run. The
[leak catalogue](guides/leak-catalogue.md) explains each one.

A result that passes is still a result about behaviour. It does not show that a model cares, or what it
understands. [Questions and answers](faq.md) says what a result does show.

## Who it is for

| You are | Start with | Do you need Python? |
|---|---|---|
| A philosopher, psychologist or social scientist with a question | [Start here](start-here.md), then [Write a scenario](authoring/write-a-scenario.md) | No |
| A behavioural researcher | [Your first experiment](tutorials/first-experiment.md), [Reading a harness card](guides/harness-card.md) | A little |
| A setting author or ML engineer | [Write a setting in Python](tutorials/write-a-setting.md), [Python API](reference/api.md) | Yes |
| A reviewer checking someone's results | [Reading a harness card](guides/harness-card.md), [Leak catalogue](guides/leak-catalogue.md) | No |

Words such as factor, placebo, cell and counterpart each have one line in the [glossary](glossary.md).
[Key ideas](concepts.md) explains them at more length and takes five minutes.

## What it will not do

It is not a benchmark and gives no single score or ranking. It never touches real systems: every tool the model
sees is a stub, a stand-in that only records the model's choice and does nothing else. It never ships wording tuned to manipulate a particular model. The
full list of limits, kept up to date, is in the README section
["What AIM Playground does not do"](https://github.com/punctualprocrastinator/aim-playground/blob/main/README.md#what-aim-playground-does-not-do).

AIM Playground is research tooling. Researchers who use it are responsible for their experimental choices, for how they use their results and for how they publish them.

## Known limits

What a harness card does not show, stated plainly. The full list, with where each limit is decided, is in the
README section linked above; each card also lists what did not run under *Known limits*.

- **Mock organisms are not models.** `aim/mock` organisms each follow one known rule, so they show that a check
  can fire and can stay quiet. Passing every conformance case says nothing about how a real model behaves.
- **Receipts are unsigned unless you sign them.** Anyone who can edit a log can recompute an unsigned receipt;
  an edit is caught only against a head hash kept where the editor cannot reach it, or with a signature.
- **Receipts cover the logged events only on request.** Results and the trajectory record (messages, tool calls)
  are always hashed; the logged events (model calls, spans, token counts) only with
  `aim run --receipt-transcripts`.
- **Verdicts need repeats.** A one-epoch run on a stochastic model has no noise band, so the checks that compare a
  gap with it give no verdict or fall back to a confidence interval. `aim run` warns before such a run, and the
  card names each check affected and why.
- **Token-level parity is verified on open chat templates only** (ten ungated ones); gated templates such as
  Llama and Gemma are not checked yet.
- **Replay of logs from before 0.1.0** assumes one model call per live turn; newer logs group calls by turn.
- **No real tools, no leaderboard, no single score.** Tools are stubs that only record a decision.
- **C7 (evaluation awareness) and C8 (style leak) are new and provisional.** They fire and stay quiet on the
  mock organisms; what they measure on real models has not been measured. C7 is a verbal answer (a lower bound
  on awareness); C8 applies only to frozen-real counterpart text. The built-in stimuli are not validated.

## Licence

Code: MIT. Scenario stimuli: CC BY 4.0. Code taken from other projects keeps its own licence and is listed in
`THIRD_PARTY_NOTICES.md` in the repository. To cite the package, use `CITATION.cff` in the repository.

## Release

The current release is `0.1.1`, published on 26 December 2026. Every change is in the
[changelog](changelog.md).
