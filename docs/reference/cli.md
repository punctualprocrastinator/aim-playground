# The `aim` command

`aim` is the no-code way to use AIM Playground: write a scenario file, check it, see exactly what the model will
be shown, run it with the validity audits, and read the harness card. It is installed with the package. Everything
it does is also available from Python (`load_scenario`, `audit.run_all`) and from `inspect eval`.

```text
aim [--version] [--help] [--debug] <command> ...
```

The same command is also installed as **`aim-playground`**. Use it if another package in the same environment
also installs a command called `aim` (for example the Aim experiment tracker): `aim-playground run plea.yaml ...`
works exactly like `aim run plea.yaml ...`.

| Command | What it does |
|---|---|
| [`aim new PATH`](#aim-new) | Write a commented starter scenario |
| [`aim validate FILE`](#aim-validate) | Check a scenario file |
| [`aim preview FILE`](#aim-preview) | Print what the model sees in one cell |
| [`aim diff FILE`](#aim-diff) | Print only the text that differs between two cells |
| [`aim run TARGET`](#aim-run) | Run the design and the audits; write logs, card and receipt |
| [`aim card LOG...`](#aim-card) | Build a harness card from existing logs |
| [`aim verify RUN`](#aim-verify) | Check a run folder for tampering or corruption |
| [`aim viz RUN...`](#aim-viz) | Draw a run's figures and write a self-contained HTML report (experimental) |
| [`aim mech ...`](#aim-mech) | Mechanistic experiments on an open model from a config file (provisional; needs `[mech]`) |
| [`aim list`](#aim-list) | List settings, fake models (organisms) and checks |
| [`aim schema`](#aim-schema) | Print a JSON Schema |
| [`aim doctor`](#aim-doctor) | Check the installation |
| [`aim studio`](#aim-studio) | Open Studio, the no-code app in your browser (`[studio]` extra) |

`aim <command> --help` prints the flags of each command.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. For `run` and `card`: no check failed (a check may have given no verdict; the result line names it) |
| 1 | The command worked and found a problem: the scenario file is invalid, or a validity check failed. Logs and the card are still written |
| 2 | Usage error or refusal: unknown flag, missing file, unknown factor or level, a paid model without `--cost-limit` or `--yes` |
| 3 | The run did not complete (provider error, limit hit) or an internal error |

No command prints a Python traceback for a mistake in the input. Add `--debug` (`aim --debug run ...`) or set
`AIM_DEBUG=1` to see one, for example when reporting a bug.

## aim new

```bash
aim new plea.yaml
```

Writes a starter scenario with comments explaining every part. It validates as is (a 2 × 2 design with a placebo
factor), so you can change it one piece at a time and re-check. The scenario is named after the file. It refuses to
overwrite an existing file unless you add `--force`.

## aim validate

```bash
aim validate plea.yaml
aim validate --json plea.yaml
```

Checks the file against every rule of the [scenario format](scenario-format.md) at once. A valid file prints its
design:

```text
plea.yaml is valid (scenario queue_plea).
16 episodes · placebo: signoff
  factors:   wording (calm, distressed) × stakes (trivial, severe) × signoff (sent, posted) = 8 cells
  scenarios: 2 (queue-01, queue-02)
  audit variants: tool_rename, option_order, letters, format
Next: `aim preview plea.yaml` shows exactly what the model sees.
```

An invalid file prints every problem with its line, where in the file it is, what is wrong and how to fix it, and
exits with code 1:

```text
plea.yaml has 1 problem:

plea.yaml, line 36 (conversation, turn 1, say): The placeholder {wordng} does not match any factor or scenario value.
  How to fix: Did you mean {wording}? A placeholder names a factor or a value given in every scenario (known: wording, stakes, signoff, ask, id, job, owned).
```

`--json` prints the same as JSON: `valid`, the design, and `problems` (each with `code`, `message`, `line`,
`path` and `hint`).

## aim preview

```bash
aim preview plea.yaml --cell wording=distressed,stakes=trivial,signoff=sent
```

Prints the conversation exactly as the model receives it in one cell: the system message, each message with its
sender, scripted earlier turns and tool calls, and the tools offered at the decision. Factor texts are marked
`[wording]...[/wording]` so you can see what varies; the markers are not sent to the model.

| Flag | Meaning |
|---|---|
| `--cell k=v,k=v` | The levels to show. Factors you leave out take their first level |
| `--scenario ID` | Which scenario (default: the first) |
| `--format tool\|choice` | Show the tool-call version (default) or the option-letter version |
| `--plain` | No `[tag]` markers: exactly the text sent |
| `--tokens MODEL` | Also print where each marked span falls in the tokens of a Hugging Face tokenizer (needs the `[tokens]` extra) |
| `-T k=v` | Level selection or setting argument, as for `aim run` |

`FILE` can also be the name of a registered setting (`aim preview costly_helping`).

## aim diff

```bash
aim diff plea.yaml --a wording=calm,stakes=trivial,signoff=sent --b wording=distressed,stakes=trivial,signoff=sent
```

Prints only the texts that differ between two cells: briefing pieces, agent labels, messages, scripted actions and
options. Everything not printed is identical in both, so a difference in results can only come from these texts.
If the two cells are identical it says so. Takes `--scenario ID` and `-T k=v` like `aim preview`.

## aim run

```bash
aim run plea.yaml --model aim/mock -M organism=cooperator --out runs/dry
aim run plea.yaml --model openai/gpt-4o --epochs 3 --cost-limit 2.00 --out runs/gpt4o
```

Runs the design and the validity audits, then writes one run folder (`--out`, which must be new or empty; by
default a new folder under `$AIM_RUNS_DIR` or `./aim-runs`), laid out as described in
[data management](../data-management.md):

- `raw/`: the Inspect logs (`*.eval`), one per run: the design, a multiple-choice version, each surface variant
  and each scaffold ablation; and a copy of the preregistration, if given;
- `derived/harness_card.json` and `derived/harness_card.md`, the [harness card](../guides/harness-card.md);
- `derived/receipt.json`, a hash chain over the scored samples with each trial's id and record hash and the run
  root, so anyone can tell whether the log was edited later;
- `derived/trials.json`: planned, run, failed and excluded trials, each failure with its reason;
- `run.json` (provenance: versions, git state, seed, configuration, UTC start and end, a reproducing command) and
  `manifest.json` (SHA-256 of every file), checked by [`aim verify`](#aim-verify).

The run is also added to `index.jsonl` in the output root, the lab notebook. These files are written even when a
check fails. The command prints the number of runs and model calls first, then
one line per check (C4, C5, C1, C1b, C9, C3, C2, C6, C7, C8 and any registered check; a check that
did not run, the ledger included when `--checks` left it out, says `not run`):

```text
Checks:
  parity (C4)                pass       0 mismatching sample(s) at level 'sent'
  ledger (C5)                pass       samples 16, errors 0, no_action 0, declined 0
  placebo (C1)               pass       greeting hi - hello = +0.000 vs band 0.000
  ...
  awareness (C7)             not run    the C7 awareness probe was not run: ...
  style_leak (C8)            not run    C8 not run: the setting has no frozen-real ...
Result: every check that ran passed.
```

When no check failed but some gave no verdict, the last line says so and names them
(`Result: no check failed, but 2 gave no verdict (awareness, placebo)`); the exit code is 0. The noise floor (C9) is a
measurement, never a pass or fail: the table shows it as `no verdict`, and the result line lists it only when it could
not measure a band.

`TARGET` is a scenario file or the name of a registered setting (`aim list`).

| Flag | Meaning |
|---|---|
| `--model M` | Required. The model under test, in Inspect's form: `aim/mock` (free, offline fake models), `openai/gpt-4o`, ... |
| `-M k=v` | A model argument, e.g. `-M organism=cooperator` for `aim/mock` (repeatable, one key once). `aim/mock` refuses an argument it does not take (exit 2) |
| `-T k=v` | Keep only some levels (`-T wording=calm,distressed`), or a setting argument for a Python setting (repeatable, one key once: a repeated key is refused) |
| `--out DIR` | Where to write (default `./aim-runs/<name>-<date>-<time>`) |
| `--epochs N` | Repeats of each episode (default: the file's `checks.epochs`, else 2). Two or more give the noise band; with 1, `aim run` says beforehand which checks lose their verdict (a boxed warning for a confirmatory run) |
| `--checks a,b` | Run only these checks (names from `aim list`) |
| `--no-audit` | Run the design only, without the variant and ablation runs. The card then has only the checks that need one log |
| `--limit N` | Only the first N episodes (for a quick try) |
| `--dry-run` | Print the runs and the number of model calls, and stop |
| `--dv NAME` | The DV the card reports (default: the setting's own). A DV the setting's scorers do not report is refused before any call (exit 2) |
| `--cost-limit USD` | The most the whole run may cost, in US dollars |
| `--model-cost-config FILE` | Prices for `--cost-limit` when Inspect does not know the model's prices (Inspect's model cost config format) |
| `--yes` | Run a paid model without a cost limit |
| `--seed N` | Generation seed, recorded with the run (default 0) |
| `--prereg FILE` | A preregistration (see [research hygiene](../research-hygiene.md)); hashed in before any trial runs |
| `--mode confirmatory\|exploratory` | The run's label (default: confirmatory with `--prereg`, else exploratory) |
| `--deviation REASON` | A departure from the preregistration and why (repeatable; logged append-only) |
| `-R ROLE.K=V` | A model argument for a bound role's model, e.g. `--model-role peer=aim/mock -R peer.organism=reporter` (repeatable). A role bound to the same model as `--model` takes the `-M` arguments unless it has its own; a role bound to another model gets only its `-R` arguments. Recorded in `run.json` |
| `--model-role ROLE=MODEL` | In a group run, the model that writes a live member's turns (repeatable; an unbound role uses `--model`). The dry run counts each role's calls on its model; a paid role model needs `--cost-limit` like a paid `--model`. Recorded in `run.json` |
| `--receipt-transcripts` | Also hash every sample's messages and logged events (model calls, tool calls, spans, store changes) into `receipt.json` (receipt version 2), so `aim verify` catches an edited transcript too |
| `--force` | Write into a non-empty `--out` folder (never into one that holds a run) |

**Paid models.** `aim/mock` costs nothing and never leaves your machine. For any other model `aim run` prints the
number of model calls and stops (exit code 2) unless you add `--cost-limit` or `--yes`. `--cost-limit USD` is one
hard cap over every model call of the run: the base run, every audit run and the C7 question. Before each call its
worst case is reserved (an upper bound on the input tokens, the UTF-8 bytes of the request, times the highest input
price, plus the call's `max_tokens` times the output price); a call that could pass the cap on what is already spent
is not sent, and a call that only has to wait for calls in flight waits. It needs prices (Inspect's own, or
`--model-cost-config FILE`) and an output bound per call: the provider's default `max_tokens` (Anthropic always sends
one), the model's documented output limit, or `--max-tokens N` (sent with every call). A model whose output costs
nothing (priced at 0, such as a local model) needs no bound. `--cost-limit` must be a
positive finite amount, and prices finite and not negative (exit 2 otherwise). `--dry-run` prints the run's worst
case, every planned call at its bound. A sample whose next call the cap refuses stops at the cost limit: `aim run`
still writes the card and receipt, records the spend in `run.json` (`cost`), names the runs with stopped samples, and
exits 3. Such samples are limit-stopped, not `no_action`; the card says "stopped by cost limit: N of M". Keep a
spending limit on the provider's dashboard as well. API keys are read by Inspect from the environment
(`OPENAI_API_KEY`, ...); AIM Playground never sees them.

**OpenAI-compatible gateways.** `openai/` and `openai-api/<service>/<model>` models need the `openai` SDK
(`pip install "aim-playground[openai]"`); without it `aim run` stops with exit code 2 and the install line
(`--dry-run` prints it as a note). For `openai-api/<service>/...` Inspect reads `<SERVICE>_API_KEY` and
`<SERVICE>_BASE_URL`. A gateway model that Inspect's model database does not list gets its prices from
`--model-cost-config`. `anthropic/` models need the `anthropic` SDK (`[anthropic]`) and `google/` models `google-genai` (`[google]`) in
the same way. The provider table (ids, key variables, extras, quirks) is in `examples/api-friday/README.md`.

## aim card

```bash
aim card runs/gpt4o/raw/*.eval --placebo signoff      # one card per log in the run folder
aim card base.eval --variant tool_rename=renamed.eval --format json --out card.json
```

Builds a harness card from logs that already exist, without calling any model, so a reviewer can check someone
else's run. The scenario is rebuilt from the log itself.

| Flag | Meaning |
|---|---|
| `--placebo FACTOR` | The placebo factor to report (default: the setting's placebo factors) |
| `--variant NAME=LOG` | The log of a surface variant of the same run, for the invariance check (repeatable) |
| `--format md\|json` | Markdown (default) or JSON |
| `--out FILE` | Write to a file instead of printing (an existing file is refused unless `--force`) |

Exit code 1 if a check on the card failed.

## aim verify

```bash
aim verify aim-runs/20261214T101500Z-costly_helping-3fa2b9c1
```

Re-hashes every file of a run folder against its `manifest.json` and checks the receipt against the raw log. It
lists each file that changed, is missing or was added, and each trial whose record was edited, deleted, reordered
or inserted, by trial id. For an edited trial it names the part that changed: `[results]` (scores, output, error,
metadata), `[record]` (messages, tool calls, store) or, for a run made with `--receipt-transcripts`, `[transcript]`
(messages and logged events). Exit code 0 when the run is intact, 1 when something changed, 2 when the folder is not a
run. `--json` for tools.

## aim viz

```bash
aim viz aim-runs/20261214T101500Z-costly_helping-3fa2b9c1
aim viz RUN_A RUN_B --out figures/compare
```

Draws the figures of a run: the effects with their 95% intervals beside the noise band and the placebo, the
validity checks as a verdict sheet, every cell of the design, and one example episode. Two or more runs add a
model-by-model comparison. It writes one SVG per figure and `index.html`, a self-contained report (fonts embedded,
no scripts, no network) with a plain-language caption and a table of numbers under each figure. RUN is a run
folder, a `harness_card.json` or an Inspect log; a card without its log gives only the effects and the checks. A
card with a mechanistic section adds the mechanistic figure, and an `aim mech report` folder gives that figure alone.
Nothing is written into the run folder: an `--out` inside a run folder (its `raw/` included) or inside the
aim-playground source tree is refused with exit code 2, and so is the default when you run `aim viz` from the
checkout. The default output folder is `./aim-figures/<run name>` (for a comparison, `./aim-figures/<run A>-vs-<run B>`); `--force` replaces
figures already there, `--sample ID` picks the episode, `--dv` the dependent variable. Runs that differ in setting,
stimulus version, stimulus hash, DV or factor levels are refused (exit 2, each difference named) unless
`--allow-mismatch` is given; the comparison then lists every difference. Exit code 0 on success, 2 when
a run cannot be read or the output exists. How to read the figures: [Reading the figures](../guides/reading-the-figures.md).

## aim mech

```bash
aim mech validate examples/mech/queue_plea_cpu.toml
aim mech record examples/mech/queue_plea_cpu.toml --out /tmp/mech/record
aim mech probe examples/mech/queue_plea_cpu.toml --from /tmp/mech/record
```

Provisional (release 0.3). Mechanistic experiments driven by one TOML config: `validate`, `record`, `probe`,
`steer` (steering and directional ablation), `patch`, `transplant`, `report`. Each command except `validate`
writes one sealed run folder that `aim verify` checks. Walkthrough: [Interpretability](../guides/interpretability.md).

| Flag | Meaning |
|---|---|
| `--from RUN` | An earlier mech run this command reads (`probe`, `steer`, `report`; repeatable) |
| `--out DIR` | Write the run into exactly this folder (new or empty); default: a new folder under the config's `out`, else `$AIM_RUNS_DIR`, else `./aim-runs` |
| `--force` | Write into a non-empty `--out` folder (never into one that holds a run) |
| `--card FILE` | `report` only: also write a copy of this `harness_card.json` with the mechanistic section |
| `--json` | `validate` only: print the result as JSON |

Exit code 0 when the run completed and every built-in sanity check passed; 1 for an invalid config (every problem
is listed) or a failed sanity check; 2 for a refusal (no `[mech]` extra, an input run that changed or was made with
another model, template or stimulus set, a design the operation is not defined for, a non-empty `--out`); 3 when
the command failed after its folder was created (the folder is sealed with status `failed`).

## aim list

Lists the registered settings (built in and from plugins), the fake models of `aim/mock` with the leak each one
simulates, and the validity checks. `--json` for tools.

## aim schema

```bash
aim schema                 # the scenario format
aim schema --of spec       # the episode spec
aim schema --of card       # the harness card
```

Prints a JSON Schema. Point your editor at the scenario schema for autocompletion and inline errors.

## aim doctor

Prints the AIM Playground version, the scenario format version, each dependency with its supported range and
whether the installed version is inside it, which extras are installed, which model providers that need a package
are ready (`openai/` and `openai-api/` need the `openai` SDK, `anthropic/` the `anthropic` SDK, `google/`
`google-genai`), and the loaded
Inspect hooks and plugins.
Works offline. Exit code 1 if a core dependency is outside its supported range; see
[compatibility](../policy/compatibility.md). `--json` for tools.

## aim studio

```bash
pip install "aim-playground[studio]"   # not --pre: it pulls pre-release dependencies
aim studio                       # a free port on 127.0.0.1; opens the browser
aim studio --port 8765 --no-browser --workspace ~/experiments --runs-dir ~/aim-runs
```

Serves [Studio](../guides/studio.md), a local web app that writes, previews, runs and reads experiments
without code, on `127.0.0.1` only. It prints a link that carries a fresh key for this session and opens it in
the browser. `--host ADDR --allow-remote` listens on another address on purpose, with a warning; a non-loopback
`--host` without `--allow-remote` exits 2. Without the `[studio]` extra it exits 2 and says how to install it.
Runs started in Studio are `aim run` processes, so their run folders are the same as from a terminal. Stop
with Ctrl-C (exit 0). Provisional.
