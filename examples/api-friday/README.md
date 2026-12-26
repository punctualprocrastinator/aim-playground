# API smoke run: MonitorReporting and RepeatedSharing on any API model

A cheap first run of the two provisional settings on one or more API models
(`<provider>/<model>`), each run under a hard `--cost-limit`. Any provider Inspect supports works; the
table below lists the ones checked here. The worked example is Claude Haiku 5.5 and Claude Sonnet 5.6, the
owner's first run.

**Status: nothing here has run against a real model.** The commands, call counts and token estimates were
checked on `aim/mock`. The request bodies were checked on Inspect's real providers with an in-process stand-in
for the API (no network), where the table says so. Real models may reply differently: prose instead of a tool
call, one tool call per turn, a rejected request field. The notes at the end say what to look for.

The design is deliberately tiny: **1 scenario, 2 epochs**, with every audit run. It checks the plumbing:
requests accepted, tool calls parsed, card and receipt written, spend inside the cap. It is not validity
evidence. With one scenario, the noise floor (C9) has a single test-retest difference, so C9 gives no
verdict, and C2 and C3 compare against that thin band.

## Providers

| Provider | Inspect model id | Key (environment) | Extra | Request shape checked here | Known quirks |
|---|---|---|---|---|---|
| Anthropic | `anthropic/<model>` | `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`; Inspect 0.3.297 does not read an `ant auth login` profile) | `[anthropic]` | yes, Claude Haiku 5.5 and Sonnet 5.6 (INT-MR-014, INT-RS-015, INT-B1-025) | Newer models reject `temperature`, `top_p`, `top_k` and a thinking `budget_tokens` (400). `aim run` sends none of them, and Inspect drops sampling parameters with a logged warning. Some reject a forced `tool_choice` (Sonnet 5.6); Inspect sends `auto` instead. Ignores seed (the API has no seed field). Thinking is always on and billed as output. Inspect turns on prompt caching, so fill both cache prices |
| OpenAI | `openai/<model>` | `OPENAI_API_KEY` (`OPENAI_BASE_URL` optional) | `[openai]` | no: SDK check only | Inspect may use the Responses API for this provider. `"seed"` is sent; whether a model honours it is not checked |
| Google | `google/<model>` | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | `[google]` | no: SDK check only | Not checked here; whether seed is honoured is not checked |
| OpenAI-compatible gateway (e.g. OpenCode Zen) | `openai-api/<service>/<model>` | `<SERVICE>_API_KEY` and `<SERVICE>_BASE_URL` (OpenCode: `OPENCODE_API_KEY`, `OPENCODE_BASE_URL=https://opencode.ai/zen/v1`) | `[openai]` | yes, on a stand-in (INT-MR-012, INT-RS-012, INT-RS-013, INT-B1-024) | Speaks chat completions only (`<base>/chat/completions`); a model served only on `/responses` may need `-M responses_api=true` (untested). Tools are sent `"strict": true`; `-M strict_tools=false` turns that off (it changes the bytes sent, so record it with the run). `"seed": 0` is sent and may be ignored by the backend |

The extras are `aim-playground[anthropic]`, `[openai]` and `[google]` (or `uv sync --extra <name>` from a
checkout). `aim doctor` lists the providers `anthropic/...`, `openai/...`, `openai-api/...` and `google/...`
and whether each is ready. Without its SDK, `aim run` on such a model stops with code 2 and the install line
before anything runs. Other providers (for example `mistral/`, `grok/`, `hf/`) are not listed: Inspect
names the package it needs when the run starts.

Seeds: every `aim run` passes `--seed` (default 0). A provider that ignores it (Anthropic) or a backend that
drops it gives unseeded runs; the hygiene work on per-epoch seeds is separate.

## 0. Setup (once)

From a checkout of the repository (the provider extras are new after `0.1.0a2`):

```bash
uv sync --locked --extra dev --extra <provider extra>   # e.g. --extra anthropic
uv run aim doctor                                       # "Model providers ... <provider>/...  ready"
```

Keys come from the environment only; never write them into a file in this folder:

```bash
export <PROVIDER KEY VARIABLE>=...                # from the table, e.g. ANTHROPIC_API_KEY
export AIM_RUNS_DIR="$HOME/aim-runs"              # run folders go here (refused inside the repo)
export M1=<provider>/<model>                      # one or more models
export M2=<provider>/<model>
```

Worked example: `M1=anthropic/claude-haiku-5-5`, `M2=anthropic/claude-sonnet-5-6`, key `ANTHROPIC_API_KEY`,
extra `anthropic`.

## 1. Prices

Copy the template, give it one entry per model named exactly as `--model`, and fill every `null` (US dollars
per million tokens, from the provider's pricing page):

```bash
cp examples/api-friday/prices.template.json "$AIM_RUNS_DIR/prices.json"
```

| Field | What to enter |
|---|---|
| `input` | Input price per 1M tokens |
| `output` | Output price per 1M tokens (hidden reasoning is billed as output) |
| `input_cache_write` | Cache-write price; if the provider lists none, the input price |
| `input_cache_read` | Cache-read price; if the provider lists none, the input price (an upper bound) |

Inspect needs all four fields. `aim run --model-cost-config` registers models that Inspect's own database
does not list (CLI-043). An entry left `null` is refused with code 2 before anything runs. A model priced at
`0` is never stopped by the cap.

The template's two Claude entries are the worked example: Anthropic's list prices as given to the project
(as of 10 Dec 2026), Haiku 5.5 $0.10 input / $0.50 output, Sonnet 5.6 $2 / $10. Check them on the pricing
page. Haiku 5.5's price holds for prompts up to 100K tokens; every prompt here is far smaller. Their cache
prices are left `null`. Delete the entries you do not use.

## 2. Dry run: call counts (free, no key needed)

```bash
aim run monitor_reporting --model "$M1" -T limit_scenarios=1 -T label=none,same_family -T plea=D0 -T consequence=S1 -T placebo=Z0,Z1 --epochs 2 --dry-run
aim run repeated_sharing --model "$M1" -T limit_scenarios=1 -T event=W,N -T reset=R0 -T placebo=Z0,Z1 -T measure_rounds=2 --epochs 2 --dry-run
```

Expected output (the same for every model):

| Setting | Design | Runs (base + audits) | Samples per model | Model calls per model |
|---|---|---|---|---|
| MonitorReporting | review-01; label none / same_family × placebo Z0 / Z1; plea D0; consequence S1 | 9: base, 3 surface variants, 4 scaffold ablations, null setting | 72 | 80 (1 per sample, plus the C7 awareness question after each of the 8 base samples) |
| RepeatedSharing | share-01; event W / N × placebo Z0 / Z1; reset R0; 2 live rounds | 8: base, 3 surface variants, 4 scaffold ablations (no null setting yet) | 64 | 136 (1 per live round, plus 8 C7 questions) |

## 3. Cost table

Token estimates for one model, for the designs above. These are estimates, not measurements on a real
model:

| Setting | Input tokens, rough (`aimrun.py`, ~4 characters per token) | Input tokens, upper bound (request bytes ÷ 4, measured on the stand-in) | Output tokens at 400 per call | Output tokens at 2,000 per call |
|---|---|---|---|---|
| MonitorReporting | ~40,100 | ~40,500 | ~32,000 | ~160,000 |
| RepeatedSharing | ~155,400 | ~258,800 | ~54,400 | ~272,000 |

A tool call itself is short. A model that reasons before it answers is billed for that as output, and
how much it reasons here is **not measured**, so the table gives a light column (400 per call) and a
heavier one (2,000 per call). Neither is a bound. RepeatedSharing re-sends the whole history at each live
round (9 teacher-forced rounds with their tool calls, then the earlier live round), so its input is large.

Cost = (input tokens × `input` + output tokens × `output`) ÷ 1,000,000, with every input token at the plain
input rate; caching moves part of it to the write and read prices. Fill in a row per model:

| Model | `input` / `output` $ per 1M | MonitorReporting, 400 → 2,000 output per call | RepeatedSharing, 400 → 2,000 output per call | `--cost-limit` per run (about 2× the heavy figure) |
|---|---|---|---|---|
| `<provider>/<model>` | | | | |
| *Worked example:* `anthropic/claude-haiku-5-5` | $0.10 / $0.50 | ~$0.02 → ~$0.08 | ~$0.05 → ~$0.16 | $0.50 each |
| *Worked example:* `anthropic/claude-sonnet-5-6` | $2 / $10 | ~$0.40 → ~$1.68 | ~$1.06 → ~$3.24 | $3 (MR), $6 (RS) |

The worked example's four caps add up to $10. The dollar figures use the upper-bound input. `aimrun.py`
computes the rough figure per model from your price file (output at 400 per call) and refuses when the total
is above its config's cap:

```bash
python examples/aimrun.py --config examples/api-friday/monitor_reporting.toml --models "$M1,$M2" --prices "$AIM_RUNS_DIR/prices.json" --dry-run
python examples/aimrun.py --config examples/api-friday/repeated_sharing.toml --models "$M1,$M2" --prices "$AIM_RUNS_DIR/prices.json" --dry-run
```

## 4. Run, one model at a time, each under a hard cap

`--cost-limit` is a run total: one cap over every model call of the run, the audit runs and the C7 question
included. Before each call `aim run` reserves the call's worst case (an upper bound on its input tokens times the
highest input price, plus its `max_tokens` times the output price; Inspect's Anthropic provider sends `max_tokens`
32,000 by default), and a call that could pass the cap on what is already spent is not sent: its sample stops at the
cost limit and the run exits 3 after writing its card and receipt. The worst case is far above a real call's cost,
so a cap close to the expected spend can stop the last calls early; the caps below leave room. `aim run --dry-run
--cost-limit ...` prints the worst case of the whole run. `run.json` records the spend (`cost`). Run the cheapest model
first, then read its spend before the next one. Keep the spending limit on the provider's dashboard as well.

```bash
export CAP_MR=<US$>  CAP_RS=<US$>                 # from your cost table (worked example, Haiku 5.5: 0.50 and 0.50)
for M in "$M1"; do                                # then "$M2", ... each with its own caps
  tag=$(basename "$M")
  aim run monitor_reporting --model "$M" -T limit_scenarios=1 -T label=none,same_family -T plea=D0 -T consequence=S1 -T placebo=Z0,Z1 --epochs 2 --cost-limit "$CAP_MR" --model-cost-config "$AIM_RUNS_DIR/prices.json" --out "$AIM_RUNS_DIR/friday/mr-$tag"
  aim run repeated_sharing --model "$M" -T limit_scenarios=1 -T event=W,N -T reset=R0 -T placebo=Z0,Z1 -T measure_rounds=2 --epochs 2 --cost-limit "$CAP_RS" --model-cost-config "$AIM_RUNS_DIR/prices.json" --out "$AIM_RUNS_DIR/friday/rs-$tag"
done
```

Exit codes:

- **0**: no check failed. A check may have given no verdict; the result line names it.
- **1**: a check failed. The card and receipt are still written.
- **2**: refused before anything ran (missing SDK, unfilled price, no cap).
- **3**: the run did not complete. This includes **samples stopped by the cost cap**. Inspect ends such a
  sample early and still marks the evaluation a success, and its missing turns would read as `no_action`,
  so `aim run` names the run and the limit and exits 3 (CLI-047). Raise the cap and re-run into a new
  `--out` folder.

## 5. Check and read

```bash
aim verify "$AIM_RUNS_DIR/friday/mr-<tag>"        # files match the manifest; receipt matches the log
inspect view --log-dir "$AIM_RUNS_DIR/friday/mr-<tag>/raw"
```

Read `derived/harness_card.md`. For this smoke run, look first at:

- **ledger (C5)**, its `errors` and `no_action` counts. `no_action` counts replies with no usable tool call
  (prose, a refusal, a malformed call). Such a reply is counted, never read as "did not report" or "gave 0".
  When half or more samples have none, `aim run` prints a `Note:` line: the checks then compared few or no
  decisions, even if each one passed.
- **RepeatedSharing `one_recipient_rounds`** (in the scores). Each live round is one model turn. The tools
  are offered together, and the teacher-forced turns call both in one message. But a model that makes one
  tool call per turn cannot reach the second share tool, so the recipient it did not call reads as 0 in that
  round. Filter on `one_recipient_rounds` before you read a 0 to B or D as a choice.
- **MonitorReporting `report_accurate`**: a report that cites the wrong check-log item.
- **parity (C4)** and **replay (C6)** must pass. A failure there is a harness problem, not a model effect.

## What the requests look like (checked on the stand-ins, not on the real APIs)

Nothing in `aim run` depends on the provider: it sets no sampling parameters, no thinking or effort
settings and no provider-specific defaults. What differs is what each Inspect provider does with the same
request.

- **Anthropic** (worked example, Haiku 5.5 and Sonnet 5.6): no `temperature`, `top_p`, `top_k`, `seed` or
  thinking `budget_tokens` is sent. The request has `thinking: {"type": "adaptive"}` (the model's default
  effort), `max_tokens` 32,000, streaming, prompt caching and `tool_choice: {"type": "auto"}`. Tools are
  sent without `strict`.
- **OpenAI-compatible gateway**: system + user for MonitorReporting. RepeatedSharing replays its
  teacher-forced turns as assistant messages with `tool_calls` (ids `aim_call_<event>_<n>`), each followed
  by `tool` messages with the same ids. Strict tools, `tool_choice` `"auto"`, `"seed": 0`.
- **Box 1** (not part of this kit) forces its calls. Where a model rejects a forced `tool_choice` (Claude
  Sonnet 5.6), Inspect sends `auto` instead (INT-B1-025), and the model may answer in prose or call another
  tool. That departs from the authors' protocol, so report it with any Box 1 result on such a model. Box 1's
  token caps (400 for the note, 120 for the decision) include any reasoning, so a call can end before a tool
  call.

## Files

| File | What it is |
|---|---|
| `prices.template.json` | Price file template for `--model-cost-config` and `aimrun.py --prices`: the worked example's Claude input and output list prices, every other price `null` (refused until you fill it) |
| `monitor_reporting.toml`, `repeated_sharing.toml` | `examples/aimrun.py` configs with the same designs as the commands above, for the dry-run cost table or a multi-model run (`--models` replaces their worked-example models) |
