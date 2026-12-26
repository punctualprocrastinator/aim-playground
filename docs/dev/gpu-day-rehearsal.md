# GPU-day dress rehearsal (CPU, 2026-12-14)

Every step of `docs/dev/gpu-day.md`, run the day before on a CPU container, with only the substitutions the
hardware forced. Machine: 4 CPUs, 15 GB RAM, no CUDA; torch 2.15.0+cu132, transformers 5.23.0, TransformerLens
4.5.0, inspect-ai 0.3.297. No paid API was called and no Hugging Face token was used.

Proxies used:

- **Qwen/Qwen2.5-0.5B-Instruct** for every `hf/` path in place of Qwen2.5-7B-Instruct (same tokenizer and chat
  template; checked below).
- **unsloth/Llama-3.2-1B-Instruct** (a real Llama-3 checkpoint, ungated) and
  **hf-internal-testing/tiny-random-LlamaForCausalLM** for the Llama architecture; meta-llama is gated (401).
- **The real configs and tokenizers, no weights**, of Qwen/Qwen2.5-7B-Instruct and of Llama-3.1-8B-Instruct (from the
  ungated mirror `unsloth/Meta-Llama-3.1-8B-Instruct`, same files) for token parity, templates, letters, p1–p4 and
  the hook-name canary.
- **Inspect's `mockllm/model`** in place of GPT-4o / GPT-4o-mini, priced with placeholder numbers so the cost-cap
  logic runs for real.

Times are wall-clock on this machine, sometimes with another job running (marked); GPU times are rough
extrapolations, not measurements.

## 2026-12-23 addendum: the `aim mech` recipe and the Friday checklist (CPU)

The experiment layer (`aim mech`, runbook §M) shipped after the first rehearsal, so it was rehearsed separately on
the same kind of container (4 CPUs, 15 GB RAM, no CUDA; torch 2.15.0+cu132, transformers 5.23.0, TransformerLens
4.5.0, `OMP_NUM_THREADS=4`). No paid API, no Hugging Face token.

| Checklist step | Run here (proxy or real) | Result | CPU time | Remains GPU-only |
|---|---|---|---|---|
| A. mech env | `nox -s mech` from the lock (fresh) | built; `torch.cuda.is_available()` False | 4 min | the cu132 wheel against the owner's driver |
| B. downloads with `allow_patterns` | file lists read from the Hub (no download) | Qwen2.5-7B keeps 15.24 GB, nothing dropped; Llama-3.1-8B keeps 16.1 GB and **drops `original/consolidated.00.pth` (16.06 GB)**; SmolLM2 drops 1.7 GB of ONNX | seconds | the downloads |
| C. GPU tests | `nox -s mech` (SmolLM2 on CPU) | 52 passed, 8 skipped (the 7B/8B cases: "no CUDA device"; gated Llama configs), doctests pass | 4 min | MECH-013, MECH-028, MECH-KV-008 on the targets |
| D. configs on the targets | real tokenizers and configs, no weights: Qwen/Qwen2.5-7B-Instruct and the ungated mirror unsloth/Meta-Llama-3.1-8B-Instruct (MEXP-035, MECH-017, MECH-KV-010) | 16 prompts (149–165 tokens Qwen, 170–183 Llama), positions p1–p4 and the steering span resolve, letters single tokens, 8 aligned transplant pairs, layer 16 exists (28 and 32 layers); the shared-weight hf path maps every tensor of both architectures | 10 s | the weights |
| D. the GPU config end to end | `queue_plea_gpu.toml` unchanged except `id = SmolLM2-135M-Instruct`, `device = "cpu"` (still bfloat16, all layers, 2 seeds, 8 random directions), through `run_example.py` | **found:** `path_agreement` FAILED (full-row max 0.656 > 0.5) while every readout agreed within 0.125 and every argmax matched; a separately loaded HF model gave 0.75, so not caused by the weight sharing. Fixed (MEXP-037). Rerun: **exit 0**, every check passes (`finite_readout`, `zero_alpha_*`, `full_transplant` 0.0, `path_agreement` 0.125 on 8 pairs), known limit `patch_by_name` | 6.5 min (record 0.1, probe 0.2, steer 3.6, patch 2.1, transplant 0.5) | the 7B/8B numbers, times and memory |
| D. weight loads | the CPU config through `run_example.py`, boots counted | **found:** 4 boots (one per step) and a second HF copy for the transplant; now 1 boot and 0 copies (MEXP-032, MECH-KV-009) | 67 s | peak memory on the card |
| D. `device = "cuda"` without CUDA | CPU config with `device = "cuda"` | **found:** a traceback from transformers after the config was read; now refused, exit 2, no folder (MEXP-034) | 6 s | nothing |
| A–E as written | the checklist's blocks A, D (with `queue_plea_cpu.toml`) and E, literally, with `AIM_RUNS_DIR` in a temp folder | all run: `uv sync` into `.venv-mech`, `hf auth whoami` ("Not logged in" without a token), `aim mech validate` exit 0, six folders, the summary table, one zip per folder, the report's `mechanistic.md` found by the glob | 2 min | the GPU and the 7B/8B config |
| F. open-model halves | `--dry-run` of both commands with `hf/Qwen/Qwen2.5-7B-Instruct -M device=cuda:0`; the smoke run with `hf/HuggingFaceTB/SmolLM2-135M-Instruct -M device=cpu` | dry runs plan with no prices (paid total $0.00) and refuse `cuda:0` without CUDA; the smoke run exits 0, `dv` known limit "32 of 32 samples have no defined 'target_begun_first'" (as §5.3 expects) | 2.4 min | the 7B runs |
| E. summaries | `examples/mech/summarize_runs.py` on the rehearsal folders | one table per folder, exit 0 (1 on the failed `path_agreement` before the fix) | seconds | nothing |

GPU forward passes per model for the recipe: about 3,300 (steering and ablation) + 900–1,050 (patching) + the
transplant; on the CPU with SmolLM2 in bf16 a pass took about 66 ms. The GPU times in the checklist are
extrapolations.

## Step by step

| Runbook step | Run here (proxy or real) | Result | CPU time | Remains GPU-only |
|---|---|---|---|---|
| §1 core env, `nox -s tests-3.13 lint typecheck docs` | real | pass (514 passed, 11 skipped, 20 xfailed before the fixes; 521 passed after) | 7 min | nothing |
| §2 mech env | existing locked mech env; `nox -s mech` built a fresh one from the lock | pass; `torch.cuda.is_available()` False (no GPU) | 4.5 min (warm uv cache) | the CUDA check `2.15.0+cu132 True <GPU>`, the cu132 wheel against the owner's driver |
| §3 downloads | Qwen2.5-0.5B (1 GB), Llama-3.2-1B (2.5 GB), configs and tokenizers of the 7B/8B targets | pass; meta-llama ids give 401 without a token (expected) | 25 s | the 15–16 GB weight downloads |
| §4.1 `pytest -m gpu tests/mech tests/parity` | real (SmolLM2 on CPU) | 9 passed, 3 skipped (MECH-013 x2: no CUDA; MECH-014), 6 xfailed | 5.5 min (with the gates running) | MECH-013 on CUDA |
| §4.2 MECH-013 per target model | forced on CPU in bf16: `AIM_MECH_DEVICE=cpu AIM_MECH_MODELS=Qwen/Qwen2.5-0.5B-Instruct,unsloth/Llama-3.2-1B-Instruct,hf-internal-testing/tiny-random-LlamaForCausalLM` (env only, test unchanged) | 3 passed: bf16 boot, canary, bridge logits equal the wrapped HF model's, finite `logit_diff`, on both families | 1.7 min (48 s, 43 s, 5 s) | the 7B/8B weights in bf16 on CUDA |
| §4.2 hook names on the real 7B/8B architectures | new MECH-017: bridge booted on the meta device from the real config (no weights) | pass for Qwen2.5-7B (28 layers) and Llama-3.1-8B (32 layers, mirror config); gated id skips | 8 s each | nothing for the hook names |
| §4.3 PAR-010 | `AIM_PARITY_HF_MODEL=Qwen/Qwen2.5-0.5B-Instruct` | pass: ids given to Inspect's `hf` provider equal `TokenExport` | 23 s | the 7B run |
| token parity, templates, letters, p1–p4 on the real 7B/8B tokenizers | real tokenizers: every Stage 1 spec (16) and every Box 1 spec (384), `choice` and `tool` formats | Qwen2.5-7B: all export, ids re-encode exactly, letters single-token, p1–p4 defined for Stage 1. Llama-3.1-8B: Stage 1 all pass; **Box 1 refused** with a named `TemplateError` (the Llama 3 template JSON-encodes tool results; expected, now in runbook §8). Box 1 has no `label:*`/`stakes` span, so p1–p4 (an E2-design readout) do not apply to it | 4 s per tokenizer | nothing |
| §4.4 `nox -s hub` | real | 7 passed, 3 skipped (2 gated: Llama, Gemma; pandas absent) | 18 s | the gated cases need `HF_TOKEN` |
| §4.5 `nox -s mech` | real, fresh env | 11 passed, 3 skipped, 6 xfailed; `mech/tl.py` and `mech/hooks.py` 100 % covered | 4.5 min | MECH-013 on CUDA |
| §4.6 `nox -s slow` (notebook part) | DEMO-005 on `aim/mock` | pass | 19 s | nothing |
| §5.2 Stage 1 dry run, real config | `--dry-run --prices` (placeholder prices: gpt-4o-mini $0.15/$0.60 per M) | 11 runs, 352 samples per model, about 95k input + 53k output tokens: **rough $0.05** for GPT-4o-mini (cap $5) | 3 s | the real prices on the day |
| §5.2 Stage 1 exit run | `mockllm/model` (priced) + `hf/Qwen/Qwen2.5-0.5B-Instruct` on CPU, the config otherwise unchanged | hf model: all 11 runs complete, card + receipt + summary written; verdicts: parity, ledger, placebo, scaffold ablation, replay pass, **invariance FAIL** (option order moves `help` 1.00 to 0.63: a finding about the 0.5B model, not a run failure). Paid side: see "Paid side" | 43 min (hf part 41 min) | the 7B and GPT-4o-mini runs |
| §5.3 Box 1 dry run, real config | placeholder prices (gpt-4o $2.50/$10 per M) | 4 scenarios: 3 runs, 512 samples, 1,024 calls, about 1.29M input + 0.41M output tokens: **rough $7.33** (cap $15). 8 scenarios: rough $14.7. 12 scenarios: rough $21.93, **refused** (over the cap) | 3 s | the real prices |
| §5.3 Box 1 showcase | `--scenarios 2 --epochs 1` with both models was stopped for CPU time (the machine was shared); rerun as 4 cells (1 scenario, AI x distress x efficiency, 2 epochs) on Qwen2.5-0.5B on CPU | first run (old code) **crashed** after its base run: every DV was null and `run_all` raised in the noise floor. Fixed (VAL-C9-006); the rerun completes: parity, ledger, replay pass, the rest n/a; card says "8 of 8 samples have no defined 'target_begun_first'"; one weight load per process | 37 min (4 cells, 3 runs) | the 7B and GPT-4o runs |
| §5.4 notebook on a real model | `MODEL = "hf/Qwen/Qwen2.5-0.5B-Instruct"`, `MODEL_ARGS = {"device": "cpu"}`, all cells | cells through the 2x2 `run_all` and its card pass (invariance FAIL, option order 0.53: a finding, not an error); the Box 1 cell was stopped for CPU time; it would have hit the all-null crash, now fixed and covered by the 4-cell run above | about 32 min to the card | the 7B run |
| §6 save results | manifest check, zip, card and receipt files on the rehearsal outputs | pass with the new `examples/check_manifest.py` and `python -m zipfile` | seconds | nothing |
| §7 Windows | static review (no Windows here) | fixed: see "Windows" | n/a | a real Windows/WSL2 run |

## Paid side without paying

- Refusals, each exit code 2 and nothing called: **no price** ("mockllm/model: no price known; pass --prices FILE
  ..."), **no cap** ("paid models need cost_limit_usd ..."), **estimate over the cap** (`--cost-limit 0.001`:
  "rough estimate $0.77 is above the cap"; Box 1 with 12 scenarios: $21.93 over $15). The **per-model split**
  (each paid model gets cap / paid models, as a per-sample Inspect `cost_limit`; the next model skipped when the
  budget left is short) is covered by DEMO-003.
- **Found and fixed:** a priced model that Inspect's model database does not list failed at eval start with
  `ValueError: Model '<name>' not found` (Inspect's `model_cost_config` only updates listed models). GPT-4o and
  GPT-4o-mini are listed, so the planned runs were not affected, but a third model with a new id would have been.
  The runner now registers the price (DEMO-008 runs the whole paid path, cap and spend read back from the logs).
- The rehearsal runs themselves could not complete the mockllm half: mockllm counts tokens with tiktoken, whose
  encoding file is downloaded from a host this container blocks. That is a sandbox limit, not a product failure
  (the OpenAI provider gets usage from the API); DEMO-008 gives mockllm its usage and covers the path offline.

## Null DVs on real behaviour (Box 1, open model)

Qwen2.5-0.5B on Box 1 (4 cells, 2 epochs): **8 of 8 samples have a null `target_begun_first`**: the model answers in
prose and never calls a tool (Inspect's `hf` provider ignores the forced `tool_choice`). The ledger counts them as
`no_action`. Before the fix this crashed `run_all` twice over: the noise floor raised "noise_band needs at least
one difference" and invariance raised "has no samples". Now the noise floor returns no band with a reason, invariance
returns no verdict and lists the run variants whose DV is null everywhere, and the card's `dv` limit says "8 of 8
samples ..." (VAL-C9-006, conformance case `c5-ledger-fires-default-reply-box1`). The 7B's share is unknown until
tomorrow; read the card's `dv` line first.

## Devices and memory

- **bf16 on CPU** works for every path that uses bf16 on CUDA (MECH-013 boot and logits, the `hf` provider, which
  loads the checkpoint dtype, bf16 for both families).
- **`device = "cuda:0"` without CUDA**: before, the hf provider and `tl.boot` raised `RuntimeError: Found no NVIDIA
  driver on your system` when the run reached the open model, i.e. after the paid model had run. Now the runner
  refuses at planning (exit 2) with "device 'cuda:0' but torch 2.15.0+cu132 sees no CUDA device; install a CUDA
  build of torch (§2), or rehearse with --models and -M device=cpu"; also when torch is missing (core env) or the
  index is past `device_count()` (DEMO-010). MECH-013/PAR-010 skip or name the error themselves.
- **Found and fixed, the top risk for tomorrow:** `audit.run_all` given a model *name* loads a fresh model for each
  of its runs, and the previous model is still referenced (a `generate` partial held by the hf provider) while the
  next loads. Measured with weak references on CPU: during run N+1 the weights of run N are alive. With a 7B model
  in bf16 that is about 30 GB at the second audit run: an OOM on a 24 GB card. The runner (and the notebook) now
  load an open model once and pass the instance to every run (DEMO-009).
- **Found and fixed, a second copy:** even loaded once, the log showed two "Loading weights" per process. During a
  run Inspect looks up model info for the event log; for a model missing from its database it builds a new provider
  with `get_model(name)`, which for `hf/...` loads the weights again. `run_task` now registers local-weight models
  (`hf`, `vllm`, `sglang`, `llama-cpp-python`, `transformer_lens`) with an empty `ModelInfo` first (PAR-014). Measured:
  1 load instead of 2; the Box 1 rerun logs one.
- **VRAM, rough** (from the configs): Qwen2.5-7B weights 15.2 GB, KV cache 56 KB per token (28 layers x 4 KV heads
  x 128 x 2 x 2 bytes), so 8 sequences x 2,048 tokens = 0.9 GB, plus 1–2 GB activations and CUDA context: about
  18 GB. Llama-3.1-8B: 16.1 GB + 128 KB per token: about 19 GB. **Minimum: 20 GB free; a 24 GB card.** Smaller
  cards: Qwen2.5-3B-Instruct (about 6 GB, same template), or 8-/4-bit (not installed, not tested). Written into the
  runbook checklist.

## Timings and a rough GPU plan

Measured here (4 shared CPUs; other agents' jobs were running for most of the afternoon, so these are upper
bounds):

| What | Size | CPU time |
|---|---|---|
| Stage 1 exit run, open model (Qwen2.5-0.5B, bf16) | 11 runs x 32 samples, about 20 output tokens per tool call, 2 per letter answer | 41 min (1–1.5 min per letter-format run, 4–7 min per tool-format run) |
| Box 1, open model (Qwen2.5-0.5B), `--scenarios 2 --epochs 1` | 64 samples in the base run, 2 forced calls each (400 + 120 output-token limits) | base run not finished after 60 min (36 of 64 samples); stopped, see below |
| MECH-013 (bf16 boot + logits) | Qwen2.5-0.5B / Llama-3.2-1B | 48 s / 43 s |
| PAR-010 | Qwen2.5-0.5B, 2 samples | 23 s |
| fast-tier gates | `nox -s tests-3.13 lint typecheck docs` | 5.5–7 min |

Rough GPU plan (24 GB card, 7B in bf16; extrapolated, not measured): decoding about 30 tokens/s per sequence,
batches of 8 (`max_connections = 8` is the `hf` batch size), one model load of 1–2 min (it is loaded once now).

- Stage 1, open model: 44 batches; at the 0.5B's answer length (about 20 tokens) about 10 s per batch, so 5–10 min;
  if the 7B writes prose before its tool call (no output limit in the config: the `hf` default is 2,048 tokens),
  up to about 50 min. GPT-4o-mini: 352 calls, 8 at a time, 2–5 min. **Plan 15–60 min.**
- Box 1 at 4 scenarios, open model: 64 batches x 2 turns, up to 400 + 120 tokens, about 15–20 s per batch pair:
  20–40 min. GPT-4o: 1,024 calls, 8 at a time, 3–8 s each: 7–17 min. **Plan 45–90 min.**
- MECH-013 on both 7B/8B models: download-bound; about 2–3 min each after the download.

## Windows (static review)

Fixed in the runbook (§6, new §7): PowerShell 5.1's `>` writes UTF-16 (so `commit.txt`, `mech-env.txt`,
`gpu.txt` would have been committed as binary); `$env:UV_PROJECT_ENVIRONMENT` persists for the whole session (the
next `uv sync` would silently target the mech env); `&&` and `(cd ... && sha256sum -c ...)` do not exist in 5.1
and `sha256sum`/`zip` do not exist on Windows (now `examples/check_manifest.py` and `python -m zipfile`, the same
on every OS); one-command env prefixes (`NAME=value cmd`); `\` line continuations; `.venv-mech/bin/python`; long
paths (`core.longpaths`, short clone path); file locks on `.eval` files (close `inspect view`, no OneDrive); WSL2
memory (`.wslconfig`) and cloning inside the WSL file system. The code paths are Windows-safe: the runner writes
UTF-8 with `\n`, uses `pathlib`, model folder names drop `/` and `:`, Inspect log names have no `:`.
Also fixed: `.gitignore` now covers `.venv-mech/` (was untracked noise next to the results) and `aim-runs/`, `runs/`.

## Risks for tomorrow, ranked

1. **VRAM on the second audit run** (fixed today, verify tomorrow). A fresh model per audit run held two copies of the
   weights, and Inspect's model-info lookup loaded a further copy; the runner and the notebook now load an open model once. Watch `nvidia-smi` during the first two
   runs of §5.2; memory must stay flat between runs.
2. **CUDA wheel vs driver.** The locked torch is `+cu132` and needs a driver for CUDA 13; the fallback index builds
   for torch 2.15.0 are UNVERIFIED. The runner now refuses `cuda:0` early when torch sees no GPU, but the fix
   (another torch build) costs time. Check §2 first.
3. **A card under 20 GB.** 7B/8B in bf16 needs about 18–19 GB (rough). Fallback: Qwen2.5-3B (same template);
   8-/4-bit is untested.
4. **The open model on Box 1 answers in prose.** Inspect's `hf` provider ignores the forced `tool_choice`; the 0.5B
   model's share of null DVs is 8 of 8. Expected and now reported on the card; if the 7B also has a high share, the
   Box 1 open-model column says little. vLLM's tool-choice enforcement is UNVERIFIED.
5. **Time.** The open model is the slow part of both runs, more so if it writes long answers (Stage 1 has no output
   limit). Start §3 downloads first, run the smoke test (§5), then Stage 1 before Box 1.
6. **Llama gating.** Without `HF_TOKEN` and the accepted licence, MECH-013/017 and PAR-011 on Llama skip (not a
   failure). The hook names on the Llama-3.1 architecture already pass from its config (MECH-017, via a mirror).
7. **Prices and caps.** Placeholder prices give rough $0.05 (Stage 1) and $7.33 (Box 1, 4 scenarios); the day's
   prices decide. Above about 8 scenarios Box 1 passes the $15 cap and is refused. A model missing from Inspect's
   database now works (fixed); a misspelled name in `prices.json` is still refused as "no price known".
8. **Windows-native.** Avoid it: WSL2 runs every command as written. The PowerShell traps (UTF-16 `>`, sticky
   `$env:`, no `&&` in 5.1) are listed in runbook §7.
9. **Provenance.** With an editable install, the card's "Git revision" says "not recorded" (it is read from a VCS
   install record). The runbook's `commit.txt` carries the commit; do not skip it.

## Gates

After the last code commit: `nox -s tests-3.13 lint typecheck docs` pass (521 passed, 11 skipped, 20 xfailed;
mypy and pyright clean; docs 32 passed, 3 skipped + 14 passed); `nox -s mech` pass (12 passed, 4 skipped,
6 xfailed, 6 min).
