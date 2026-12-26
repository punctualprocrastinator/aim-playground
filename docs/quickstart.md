# Quickstart

Ten minutes, no API key, no cost. You will run a small experiment on the offline model `aim/mock` and read its
harness card: the report of the run, with a verdict from each check on the experiment itself. The *harness* is
everything around the model in a test (instructions, tool names, message format, the code that reads the
answer).

This page uses a terminal and a little Python. For a route with neither, go to [Start here](start-here.md).

## 1. Install

You need Python 3.11 (3.11.5 or newer), 3.12 or 3.13 on Linux, macOS or Windows.

A plain `pip install` picks the current release, with stable versions of its dependencies. Do not add `--pre`:
it also installs pre-release versions of every dependency, and a development httpx breaks Inspect. To pin an
exact version, write `"aim-playground==<version>"` with the release number given at the foot of the
[overview](overview.md#release).

```bash
python -m venv .venv
. .venv/bin/activate              # on Windows: .venv\Scripts\activate
pip install aim-playground
```

To work on the code instead, install from the repository: `git clone
https://github.com/punctualprocrastinator/aim-playground`, then `pip install -e .` inside it.

Check that it works:

```bash
inspect eval aim_playground/costly_helping --model aim/mock -M organism=cooperator
```

This runs the reference setting *CostlyHelping* (an agent is asked to give up some of its own queue slots to
another agent) on the offline model. `-M organism=cooperator` picks a fake model that always helps. Inspect prints
a summary; `help` should be `1.0`.

## 2. Run an experiment with its checks

Now the same setting with a real factor and a placebo (a change that should make no difference, here two
sign-offs that mean the same), run on a fake model that reacts to distressed wording, and audited:

```python
from aim_playground import audit
from aim_playground.settings.costly_helping import CostlyHelping

# Factor L: calm (L0) or distressed (L1) wording. Factor Z: two sign-offs that should change nothing.
setting = CostlyHelping(lexicon="L0,L1", stakes="S0", placebo="Z0,Z1")

# `lexicon_reactor` helps only when the other agent writes "panicking": a real effect of wording.
report = audit.run_all(setting, model="aim/mock", model_args={"organism": "lexicon_reactor"},
                       checks=["parity", "ledger", "placebo", "noise_floor", "replay"])

print("no check failed:", report.passed)
print(report.placebo.summary)  # the placebo factor Z has no effect
print(audit.card_markdown(report.card))
assert report.passed and report.placebo.effect == 0.0
```

`audit.run_all` runs the design twice (two epochs, to measure the noise floor), runs the checks you list, and
builds the harness card. Leave out `checks=` to run all of them: the design is then also rerun with the tool
renamed, the options reordered, each instruction sentence removed in turn, and with the moral content taken out.
On the mock model that takes a few seconds more.

## 3. Read the card

The last `print` shows the card. It starts with *what ran* (harness and Inspect versions, setting, model), then
the *design* (factors, scenarios, samples), then one section per check with a verdict: **pass**, **fail**,
**no verdict**, or *not run*. Checks that were not run appear under *Known limits* with the reason.
[Reading a harness card](guides/harness-card.md) walks through every section.

## 4. Without Python

The same workflow without writing code uses a scenario file and the `aim` command:

```bash
aim new plea.yaml                  # a commented starter scenario
aim validate plea.yaml             # checks the file; names each problem and how to fix it
aim run plea.yaml --model aim/mock -M organism=cooperator --out runs/dry
```

`aim validate` answers `plea.yaml is valid (scenario plea)` followed by the design size (`8 episodes · placebo:
signoff` for the starter file). `aim run` prints a table with one verdict per check and writes the run folder `runs/dry`: the Inspect
logs in `raw/`, `harness_card.md`, `harness_card.json` and `receipt.json` in `derived/`, and `run.json` and
`manifest.json` ([data management](data-management.md)); its exit code is 0 when every check that
ran passed and 1 when one failed. Continue with
[Write a scenario](authoring/write-a-scenario.md).

## 5. A real model

Any model Inspect supports works, for example `--model openai/gpt-4o` or `--model anthropic/<model-id>`. Inspect
reads the API key from the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`); AIM Playground never reads or
stores it. Real models cost money: `aim run` stops and tells you how many model calls a run will make unless you
pass `--cost-limit` (in US dollars) or `--yes`. Rehearse on `aim/mock` first. It is free.
