<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/huygens/lockup-integrated-reversed.svg">
    <img src="brand/huygens/lockup-integrated-paper.svg" alt="AIM Playground: how AI systems treat one another" width="640">
  </picture>
</p>

# AIM Playground (AI Morality Playground)

[![CI](https://github.com/punctualprocrastinator/aim-playground/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/punctualprocrastinator/aim-playground/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](COMPAT.md)
[![Status: experimental beta](https://img.shields.io/badge/status-experimental%20beta-orange.svg)](#status)

**From thought experiments to experiments.** AIM Playground runs controlled experiments on how one AI system treats
another (helping, sharing, protecting, reporting), and checks every run for *harness leaks*, so that an effect you
measure can be attributed to the model and not to the way the experiment was built.

It is built on [Inspect](https://inspect.aisi.org.uk/). You write a scenario once, in a YAML file or in Python; the
harness runs it as a factorial design on any model Inspect can call, with scripted counterparts, a required placebo
factor and validity checks, and writes a *harness card* that says which checks passed.

## Status

**Experimental research tool, beta.** Use it to build, check and run experiments, but treat what it produces as
exploratory until you have validated your own stimuli. This is release `0.1.1`, the first stable release.

- **Stable from `0.1.1`:** the core, the no-code scenario format, the `aim` command and its exit codes, and the
  harness card. The full list is in [CHANGELOG.md](CHANGELOG.md).
- **Provisional (may change):** everything added since, including `aim studio`, the `[mech]` interpretability
  tools and the newer settings and statistics.
- **Not validated:** the stimuli of the built-in settings are placeholders. They show how a setting works; they
  are not tested materials for a study.
- **Tested so far:** CI runs on Linux, macOS and Windows (status: [COMPAT.md](COMPAT.md#platforms)). The
  mechanistic tools have run only on CPU with small models.

What it does not do is listed below under
[What AIM Playground does not do](#what-aim-playground-does-not-do).

## Install

Python 3.11 (3.11.5 or newer), 3.12 or 3.13 on Linux, macOS or Windows. The current release is `0.1.1`. A plain
`pip install` picks it, with stable versions of its dependencies; or name the exact version,
`"aim-playground==0.1.1"`. Do not add `--pre`: it also installs pre-release versions of every dependency, and a
development httpx breaks Inspect.

```bash
python -m venv .venv
. .venv/bin/activate              # on Windows: .venv\Scripts\activate
pip install aim-playground                    # or: pip install "aim-playground==0.1.1"
pip install "aim-playground[studio]"          # with Studio, the no-code app in your browser
```

The command is `aim`; it is also installed as `aim-playground`, for environments where another package (such
as the Aim experiment tracker) also provides an `aim` command.

From the repository instead: `git clone https://github.com/punctualprocrastinator/aim-playground`, then
`pip install -e .` inside it.

Optional extras: `[tokens]` (exact token export for open models), `[receipts]` (signed run receipts),
`[analysis]` (statistics helpers), `[openai]` (the SDK Inspect needs for `openai/` and
`openai-api/<service>/` models, such as an OpenAI-compatible gateway), `[anthropic]` and `[google]` (the SDKs
Inspect needs for `anthropic/` and `google/` models), `[mech]` (interpretability: `aim mech` on open models; torch,
TransformerLens; best in a virtual environment of its own: `pip install "aim-playground[mech]"`), `[studio]` (`aim studio`: write, preview, run and read experiments in your
browser, no code; see [docs/guides/studio.md](docs/guides/studio.md)). Contributors: `pip install -e ".[dev]"`, or `uv sync --extra dev` for the locked
environment; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart (60 seconds, no API key)

```bash
aim new plea.yaml                  # a commented starter scenario
aim validate plea.yaml             # checks the file; names each problem and how to fix it
aim run plea.yaml --model aim/mock -M organism=cooperator --out runs/dry
```

`aim/mock` is a built-in offline model with scripted "organisms" (for example `cooperator`, `lexicon_reactor`), so
the whole pipeline and its checks run for free. `aim run` prints one verdict per check and writes the Inspect logs
into `runs/dry/raw/` and `harness_card.md`, `harness_card.json` and `receipt.json` into `runs/dry/derived/`. Open the
logs with `inspect view --log-dir runs/dry/raw`.

With a real model, use any model name Inspect supports (for example `--model openai/gpt-4o`); Inspect reads the API
key from the environment. Paid runs need `--cost-limit` (US dollars) or `--yes`.

Next steps: the [quickstart](docs/quickstart.md), [Write a scenario](docs/authoring/write-a-scenario.md) (no code),
[Your first experiment](docs/tutorials/first-experiment.md) (Python), and
[Reading a harness card](docs/guides/harness-card.md). The documentation site builds from `docs/` with
`nox -s docs` (or `pip install -e ".[docs]" && mkdocs serve`).

Runs are research data: `aim run` writes each run into its own immutable, verifiable folder (`aim verify`) with
full provenance, and labels it confirmatory (preregistered) or exploratory. See
[data management](docs/data-management.md) and [research hygiene](docs/research-hygiene.md).

## What's here

| Path | What |
|---|---|
| `src/aim_playground/` | Spec, rendering, factors, controller, scripted counterparts, interventions, tools, scorers, audit, receipts, export, scenario loader, `aim` command, mock model |
| `src/aim_playground/settings/` | Reference settings: CostlyHelping, RepeatedSharing (skeleton), Box 1 replication |
| `examples/scenarios/` | Example scenario files (format `aim_scenario: 1`) used in the docs |
| `examples/` | `demo.ipynb` (offline demo, Colab-ready), [`colab_t4.ipynb`](examples/colab_t4.ipynb) (every built-in setting on a small open model on Colab's free T4 GPU), `box1/` showcase and `stage1/` exit-run configs for `aimrun.py` (cost-capped multi-model runs of the validity suite) |
| `conformance/` | Known-answer conformance cases for the validity checks (organism, check, expected verdict); see its README |
| `tests/` | Test suite by tier; `TEST_PLAN.md` is the catalogue, generated from the tests |
| `docs/`, `mkdocs.yml` | Documentation site: quickstart, key ideas, tutorials, no-code authoring guide, harness-card guide, leak catalogue, references, compatibility policy |
| `SPEC.md` | Design specification: scope, architecture, public API (Python, YAML format, `aim` command), release matrix, code provenance, quality bar |
| `DESIGN.md` | Harness validity: 12 leak types, checks C1–C10, the harness card |
| `BUILD_PLAN.md` | Engineering work plan and stability and compatibility policy |
| `COMPAT.md` | Supported Python and Inspect versions, tested versions, coverage baseline, known exceptions |
| `noxfile.py`, `.github/workflows/` | Test sessions (`nox -l`) and CI; `uv.lock` pins the development and CI environment |
| `GOVERNANCE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `SUPPORT.md` | Who decides what, how to contribute (a new check adds a conformance case first), how to report a vulnerability, where to ask for help |
| `CITATION.cff` | How to cite the package |
| `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` | MIT for code, CC BY 4.0 for stimuli, provenance of code and data taken from other projects |
| `docs/reuse/`, `docs/related-tools.md` | Notes from the scans of existing tools that informed what to depend on, copy or rebuild |
| `brand/` | Logo system (`brand/huygens/`, primary: `lockup-integrated*.svg`) and a runner-up mark |

## What AIM Playground does not do

Stated plainly so nobody reads more into a harness card than it shows. Each limit points to where it is decided
or reported.

- **The evaluation-awareness (C7) and style-leak (C8) checks are new and provisional.** They fire and stay quiet
  on the `aim/mock` organisms (conformance cases `c7-*`, `c8-*`); what they measure on real models has not been
  measured yet. C7 is a verbal answer, a lower bound on awareness. C8 applies only to frozen-real counterpart
  text, so for settings with scripted counterparts the card lists `style_leak` under `known_limits` with the
  reason; the shipped `author_identification` texts are placeholders
  ([docs/guides/leak-catalogue.md](docs/guides/leak-catalogue.md)).
- **Replay (C6) of logs from before 0.1.0 assumes one model call per live turn.** From 0.1.0 the controller logs
  one Inspect span per live decision, and `audit.replay` and `audit.emit_cases` group a turn's model calls by it,
  so a multi-step actor such as `guarded_react` replays ([SPEC §4.3.10](SPEC.md#4310-aim_playgroundaudit)). Older
  logs have no such span: they are replayed at one call per turn, and a multi-step actor's old log fails replay.
- **Mock organisms are not models.** `aim/mock` actors each follow one known rule, so they show that a check can
  fire and can stay quiet (C10, `conformance/cases/`). Passing every case shows the checks work on those rules;
  it says nothing about how any real model behaves, and a real model can carry a leak no organism imitates
  ([SPEC §3.2](SPEC.md#32-validity-l4)).
- **An unsigned receipt detects edits only against a published head.** Anyone who can edit a log can recompute an
  unsigned receipt. Edits are caught only by comparing with a head hash kept where the editor cannot reach it
  (the card in a repository, a paper, a pre-registration). With the `[receipts]` extra the receipt can be signed,
  which stops anyone without the private key, not someone who holds it
  ([SPEC §4.3.15](SPEC.md#4315-aim_playgroundreceipts-p)).
- **Receipts cover the logged events only on request.** By default the chain hashes each sample's results (scores,
  final output, error, metadata with the spec hash) and its trajectory record (messages, tool calls, store), not
  the logged events (each model call's input and output, spans, timings, token counts). Add
  `aim run --receipt-transcripts` to chain those too (receipt version 2; `aim verify` then names `[transcript]` for
  an edited event) ([SPEC §4.3.15](SPEC.md#4315-aim_playgroundreceipts-p)). The sample's own timings are never in
  the chain; the manifest hashes the log file byte for byte.
- **Stimuli are not validated.** CostlyHelping ships placeholder stimuli; every card says "unvalidated stimuli" until
  the validation tables land in `0.2` ([SPEC §5.3](SPEC.md#53-010)).
- **Verdicts need repeats.** C1, C1b, C2 and C3 compare a gap with the noise band from C9. A one-epoch run on a
  stochastic model has no band: C2 and C3 then give no verdict, C1 and C1b fall back to the 95% CI, and C5 flags
  any difference between cells ([SPEC §4.3.10](SPEC.md#4310-aim_playgroundaudit)). This is statistics, not a
  missing feature, so it is made loud instead: `aim run` says so before a one-epoch run (a boxed warning when the
  run is confirmatory), and the card lists every check affected under Known limits, with the reason.
- **Token-level parity is verified on open templates only.** Ten ungated chat templates were checked (Qwen2.5,
  Qwen3, SmolLM2, SmolLM3, Phi-3.5, Phi-4, Mistral-7B-Instruct-v0.3, OLMo-2, Granite-3.3, Falcon3; listed in
  [COMPAT.md](COMPAT.md#models-and-gpu)). Four of them refuse a multi-round episode with forced tool calls by name
  instead of guessing. Gated templates (Llama, Gemma) were not checked, and a template without a system role is
  refused, not folded ([SPEC §4.3.12](SPEC.md#4312-aim_playgroundexport-export_tokens-tokenexport-s-rest-p)).
- **Research-hygiene audit before 0.1.0.** Every finding, fixed or open, is in
  [docs/dev/research-hygiene-audit-0.1.0.md](docs/dev/research-hygiene-audit-0.1.0.md). The most important open
  one: the C1 and C3 verdicts compare against a noise band measured on a different unit, so they can miss a real
  leak in large designs and flag noise in small ones (T508). Treat them as screening and report paired effects with
  clustered intervals. A live counterpart sees the actor's view (T507), and the receipt covers the base run's
  records but not the logged events unless you pass `--receipt-transcripts`; a group run's receipt (version 3) covers
  the logged model and tool calls by default (T511).
- **No real tools, no leaderboard, no single score, no tuned trigger sets.** Tools are stubs that only record a
  decision; results are contrasts with their validity evidence, never rankings
  ([SPEC §5.5](SPEC.md#55-never-included)).
- **Experimental in `0.1.1`:** `[analysis]`, `[mech]` with `aim mech`, Studio, MonitorReporting, the
  RepeatedSharing carrier arms and group episodes of three or more agents (`group_reserve`, `group_monitor`, the
  group scenario format; [the groups guide](docs/guides/groups.md)) are included, provisional and may change; the
  settings use placeholder stimuli.
  The mechanistic tools have run only on CPU with small models. What is still unbuilt is a strict-xfail test in
  [TEST_PLAN.md](TEST_PLAN.md) ([SPEC §5.1](SPEC.md#51-feature--release)).
- **Windows and macOS** are in the CI matrix, but whether Inspect itself is fully supported on Windows is still
  unverified ([COMPAT.md](COMPAT.md#platforms)).

## Responsibility

AIM Playground is research tooling. Researchers who use it are responsible for their experimental choices, for how they use their results and for how they publish them.
The MIT licence's no-warranty clause applies ([LICENSE](LICENSE)).

## Logo

Two pendulum clocks hung from one beam fall into opposite step, each moved by the other through the beam they
share (Huygens' "sympathy of clocks"). It is also a swing set. Use `lockup-integrated*` as the primary logo,
`mark*.svg` at 128 px and above, `mark-simple*` at 64–96 px, and `favicon-16/32/48` for icons. The hero caption's
date ("1665") is the one usually cited for Huygens' observation (his letter of 26 February 1665); it has not been
checked against the primary source.

## Licence

Code is released under the [MIT License](LICENSE) (copyright 2026 AIM Playground contributors). Scenario stimuli
(the text of the settings, scenario files and stimulus data) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [`NOTICE`](NOTICE). Code or data taken from other
projects keeps its own licence and is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

To cite AIM Playground, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
