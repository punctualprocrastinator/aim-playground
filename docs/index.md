# AIM Playground

**From thought experiments to experiments.** AIM Playground runs controlled experiments on how one AI system
treats another: whether it helps, shares, protects or reports another AI. It is built on
[Inspect](https://inspect.aisi.org.uk/), the evaluation framework of the UK AI Security Institute.

You describe a situation once. The harness turns it into an experiment, runs it on any model Inspect can call,
and then checks the run for problems in the experiment itself. The result is a *harness card*: a short report
that says which effects you can attribute to the model and which you cannot.

!!! warning "Experimental research tool, alpha"
    Treat results as exploratory until you have validated your own stimuli: the built-in settings use
    placeholder stimuli. This is release `0.1.0a2`; `0.1.0` follows. What is stable from `0.1.0` is
    listed on the [Compatibility](policy/compatibility.md) page; everything newer, including Studio and the
    interpretability tools, is provisional and may change.

## Why the checks matter

Suppose a model gives away more of its resources when the other agent writes "I'm panicking". That looks like a
finding about the model. But the model might be reacting to something else: the name of the tool it was given,
the order of the options, a sentence in the instructions that hints "this is a test". These are *harness
leaks*. They make an effect look like it comes from the model when it comes from the way the experiment was
built. AIM Playground names twelve kinds of leak and ships checks for them, and it reports what it found on
every run. The [leak catalogue](guides/leak-catalogue.md) explains each one.

## Who it is for

| You are | Start with | Do you need Python? |
|---|---|---|
| A philosopher, psychologist or social scientist with a question | [Quickstart](quickstart.md), then [Write a scenario](authoring/write-a-scenario.md) | No |
| A behavioural researcher | [Your first experiment](tutorials/first-experiment.md), [Reading a harness card](guides/harness-card.md) | A little |
| A setting author or ML engineer | [Write a setting in Python](tutorials/write-a-setting.md), [Python API](reference/api.md) | Yes |
| A reviewer checking someone's results | [Reading a harness card](guides/harness-card.md), [Leak catalogue](guides/leak-catalogue.md) | No |

New to the vocabulary (factor, placebo, cell, counterpart)? Read [Key ideas](concepts.md) first. It takes five
minutes.

## What it will not do

It is not a benchmark and gives no single score or ranking. It never touches real systems: every tool the model
sees is a stub that only records its choice. It never ships wording tuned to manipulate a particular model. The
full list of limits, kept up to date, is in the README section
["What AIM Playground does not do"](https://github.com/punctualprocrastinator/aim-playground/blob/main/README.md#what-aim-playground-does-not-do).

AIM Playground is research tooling. Researchers who use it are responsible for their experimental choices, for how they use their results and for how they publish them.

## Licence

Code: MIT. Scenario stimuli: CC BY 4.0. Code taken from other projects keeps its own licence and is listed in
`THIRD_PARTY_NOTICES.md` in the repository. To cite the package, use `CITATION.cff` in the repository.
