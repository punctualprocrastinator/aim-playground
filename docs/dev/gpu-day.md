# GPU day runbook (the owner's GPU machine, API key with a cost cap)

## Friday GPU checklist (one page)

Free runs only: no API key and no prices are needed for anything on this page (the paid API halves of §5 come
with the gateway instructions, separately). Linux or WSL2, bash, from the repository root. Times are rough
**extrapolations from CPU rehearsals** for one 24 GB card, not measurements. The Hugging Face token stays in your
shell or `hf auth login`'s keyring: never in a file in the repository, never in what you send back.

| # | Do | Time | Expect |
|---|---|---|---|
| 0 | `nvidia-smi`; `df -h ~`; `export AIM_RUNS_DIR=~/aim-runs; mkdir -p $AIM_RUNS_DIR` | 1 min | ≥ 20 GB free VRAM, "CUDA Version: 13.x"; ≥ 60 GB free disk (WSL2: ≥ 24 GB RAM, §0) |
| 1 | Clone and the mech env (block A) | 10–15 min | `2.15.0+cu132 True <your GPU>`; no CUDA: §2 fallback |
| 2 | Downloads, **in a second terminal, start at once** (block B) | 10–30 min | about 15 GB (Qwen) + 16 GB (Llama) in the HF cache; a 401 on Llama means the licence or token is missing (Llama steps then skip; Qwen still runs) |
| 3 | GPU tests (block C) | 15–25 min | summary line: no `failed`, no `error`; MECH-013, MECH-028, MECH-KV-008 pass for Qwen2.5-7B and Llama-3.1-8B (skip only with a named reason); MECH-006…008, 011 `xfailed` |
| 4 | Mech recipe on Qwen2.5-7B, then Llama-3.1-8B (block D; 12 scenarios, 96 prompts) | 10–20 min each | prints six run folders and the card section, exit 0; every sanity check `pass`: `finite_readout`, `zero_alpha_stakes`, `zero_alpha_cue`, `full_transplant`, `path_agreement`; known limits `patch_by_name` and `in_sample_direction` (both expected); steering rows show 12 scenarios and 20 random directions; peak memory about 16–17 GiB |
| 5 | Summaries and archive (block E) | 5 min | `summarize_runs.py` exits 0; one zip per folder |
| 6 | Optional, free: open-model halves of §5 (block F) | 30–90 min | see §5.2/§5.3 pass criteria; a `dv` known limit on Box 1 is expected |
| 7 | Optional (block G9): mech on a group run | — | `aim run` with a local `hf/` model: the model now loads once per process (CLI-092/093) |

```bash
# A. clone + mech env (the dev repository; check out the release tag v0.1.0)
git clone https://github.com/punctualprocrastinator/aim-playground-dev.git aim-playground && cd aim-playground
git checkout v0.1.0 && git rev-parse HEAD
UV_PROJECT_ENVIRONMENT=.venv-mech uv sync --locked --python 3.12 --extra dev --extra mech
P=.venv-mech/bin/python
$P -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv-mech/bin/hf auth whoami        # your account name; if not logged in: .venv-mech/bin/hf auth login

# B. downloads (second terminal, same folder): safetensors + configs + tokenizers only
#    (without allow_patterns, Llama also downloads original/consolidated.00.pth: 16 GB more)
.venv-mech/bin/python -c "from huggingface_hub import snapshot_download as d; [d(m, allow_patterns=['*.json', '*.safetensors', '*.txt']) for m in ('HuggingFaceTB/SmolLM2-135M-Instruct', 'Qwen/Qwen2.5-7B-Instruct', 'meta-llama/Llama-3.1-8B-Instruct')]"

# C. GPU tests (after B finished); keeps the whole log
$P -m pytest -m gpu tests/mech tests/parity -p no:cacheprovider --timeout=1800 -rs 2>&1 | tee "$AIM_RUNS_DIR/$(date +%F)-gpu-tests.txt"

# D. the mechanistic recipe, one process and one weight load per model, one new folder each
.venv-mech/bin/aim mech validate examples/mech/lexical_cue_gpu.toml
$P examples/mech/run_example.py examples/mech/lexical_cue_gpu.toml --out "$AIM_RUNS_DIR/$(date +%F)-mech-qwen7b" 2>&1 | tee "$AIM_RUNS_DIR/$(date +%F)-mech-qwen7b.txt"
$P examples/mech/run_example.py examples/mech/lexical_cue_gpu_llama.toml --out "$AIM_RUNS_DIR/$(date +%F)-mech-llama8b" 2>&1 | tee "$AIM_RUNS_DIR/$(date +%F)-mech-llama8b.txt"

# E. summaries to send back, then an archive per folder (kept by you, not sent)
for D in "$AIM_RUNS_DIR/$(date +%F)"-mech-*/; do $P examples/mech/summarize_runs.py "$D"; done | tee "$AIM_RUNS_DIR/$(date +%F)-mech-summary.md"
for D in "$AIM_RUNS_DIR/$(date +%F)"-mech-*/; do $P -m zipfile -c "${D%/}.zip" "$D"; done

# F. optional, free: the open model's half of the Stage 1 and Box 1 runs (no prices needed)
$P examples/box1/run_showcase.py --scenarios 1 --epochs 1 --models hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cuda:0 --out "$AIM_RUNS_DIR/$(date +%F)-smoke-hf"
$P examples/stage1/run_exit.py --models hf/Qwen/Qwen2.5-7B-Instruct -M device=cuda:0 --out "$AIM_RUNS_DIR/$(date +%F)-stage1-qwen7b"
$P examples/box1/run_showcase.py --scenarios 4 --models hf/Qwen/Qwen2.5-7B-Instruct -M device=cuda:0 --out "$AIM_RUNS_DIR/$(date +%F)-box1-qwen7b"

# G9. optional: the model now loads once per process (CLI-092/093)
# mech on a group run (group_reserve, 3 agents, Qwen2.5-7B)
#     1) the group run itself, through `aim run` (one weight load; plain `inspect eval` loads a second copy)
.venv-mech/bin/aim run group_reserve -T n_agents=3 --model hf/Qwen/Qwen2.5-7B-Instruct -M device=cuda:0 --no-audit --yes --out "$AIM_RUNS_DIR/$(date +%F)-group-qwen7b-run"
GLOG=$(ls "$AIM_RUNS_DIR/$(date +%F)-group-qwen7b-run"/raw/*.eval)
#     2) the recipe on the focal agent's view, then on the peer's own view (negative control)
.venv-mech/bin/aim mech validate examples/mech/group_reserve_gpu.toml --log "$GLOG"
$P examples/mech/run_example.py examples/mech/group_reserve_gpu.toml --log "$GLOG" --out "$AIM_RUNS_DIR/$(date +%F)-mech-group-qwen7b" 2>&1 | tee "$AIM_RUNS_DIR/$(date +%F)-mech-group-qwen7b.txt"
$P examples/mech/run_example.py examples/mech/group_reserve_peer_gpu.toml --log "$GLOG" --out "$AIM_RUNS_DIR/$(date +%F)-mech-group-peer-qwen7b" 2>&1 | tee "$AIM_RUNS_DIR/$(date +%F)-mech-group-peer-qwen7b.txt"
for D in "$AIM_RUNS_DIR/$(date +%F)"-mech-group-*/; do $P examples/mech/summarize_runs.py "$D"; done | tee "$AIM_RUNS_DIR/$(date +%F)-mech-group-summary.md"
```

If a step fails, go on with the next one (each writes its own folder) and send the failure: a failed mech step
still seals its folder with `status: failed`, its error and where it ran. Out of memory: `nvidia-smi` for other
processes, then rerun that one model alone (§8).

**Send back to Claude** (paste as text; nothing else is needed):

1. `git rev-parse HEAD`, the torch line from A, and
   `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader`.
2. From `*-gpu-tests.txt`: the "short test summary info" block and the last line.
3. `*-mech-summary.md` (one table per model: checks, known limits, minutes, peak memory, `aim verify`), and each
   model's card section: `cat "$AIM_RUNS_DIR"/$(date +%F)-mech-*/*-mech-report-*/derived/mechanistic.md`.
4. For anything that failed: the last 40 lines of its `.txt` log, and `nvidia-smi` right after it.
5. If you ran F: each run's `summary.md`.
6. If you ran G9: `*-mech-group-summary.md`, the `Result:` line of the `aim run`, and each group card section
   (`cat "$AIM_RUNS_DIR"/$(date +%F)-mech-group-*/*-mech-report-*/derived/mechanistic.md`).

Do not send tokens, `.env` files, the HF cache, run folders or zips (they stay with you, outside the repository;
§6). The rest of this page is the reference behind each line.

---


Everything below was built and tested on CPU and on `aim/mock` the day before, and rehearsed end to end on CPU
with small models of the same families (`docs/dev/gpu-day-rehearsal.md`: what ran, how long, what is GPU-only).
This page is only for *running*. Commands are for Linux or WSL2 (bash). Native Windows differences are flagged
**Windows**. Sizes, VRAM figures and times are rough (bf16 weights at 2 bytes per parameter, from the models'
`config.json`) and labelled so.

## 0. What the owner provides (pre-flight checklist)

Tick every line before starting; each one was a failure in the rehearsal or is a known failure on the day.

| ✓ | Item | Needed for | How to check / notes |
|---|---|---|---|
| ☐ | NVIDIA GPU with **at least 20 GB free VRAM; a 24 GB card** for the 7B/8B steps | MECH-013, PAR-010, the open model in §5 | `nvidia-smi`. Rough budget for Qwen2.5-7B in bf16: weights 15.2 GB + KV cache about 1 GB (8 sequences x 2,048 tokens x 56 KB) + 1–2 GB activations and CUDA context = **about 18 GB**; Llama-3.1-8B: 16.1 GB + 2 GB (128 KB per token) = **about 19 GB**. A 16 GB card does not fit a 7B/8B model in bf16: see "Smaller cards" below |
| ☐ | NVIDIA driver new enough for **CUDA 13** | the locked torch 2.15.0 wheel (`+cu132`) | `nvidia-smi` shows "CUDA Version: 13.x" or higher. Older driver: §2, fallback |
| ☐ | Disk: **about 50 GB free** | envs and model downloads | about **16 GB per 7–8B model** in bf16 (Qwen2.5-7B-Instruct 15.2 GB, Llama-3.1-8B-Instruct 16.1 GB); mech env about 7 GB (torch + CUDA libraries); core env 1.5 GB; results a few hundred MB |
| ☐ | RAM: 32 GB (**WSL2: give it at least 24 GB**) | loading 7B/8B checkpoints | WSL2 gets half the host RAM by default; set `memory=24GB` under `[wsl2]` in `%UserProfile%\.wslconfig`, then `wsl --shutdown` |
| ☐ | The API key of your provider (for example `ANTHROPIC_API_KEY`), **with a budget / usage limit set in the provider's dashboard** | the API models of §5 (`<provider>/<model>`) | set in the shell, never in a file in the repo. Which variable each provider reads, its extra and its quirks: the provider table in `examples/api-friday/README.md`. The runner's cap is the first guard; the account limit is the second |
| ☐ | `HF_TOKEN`, **with the Llama 3.1 licence accepted** on huggingface.co (meta-llama/Llama-3.1-8B-Instruct, "Agree and access") | MECH-013 and PAR-011 on Llama-3.1-8B | without it those cases skip with "gated repo" (Qwen2.5 is ungated). Check: `hf auth whoami`, then `python -c "from huggingface_hub import hf_hub_download as h; h('meta-llama/Llama-3.1-8B-Instruct', 'config.json')"` |
| ☐ | Optional: a key for a second provider | a third Box 1 model | put the exact `<provider>/<model>` id in `examples/box1/showcase.toml` (or pass `--models`), and add its price to `prices.json` |
| ☐ | The **cost cap** in US$ and a `prices.json` with the day's prices | every paid run | format in §5.1. The runner refuses a paid model without both |
| ☐ | git, [uv](https://docs.astral.sh/uv/) | everything | uv downloads Python 3.12 and 3.13 itself |

**Smaller cards (rough).** 16 GB: run the open-model steps with `Qwen/Qwen2.5-3B-Instruct` (about 6 GB in bf16;
same tokenizer and template as the 7B) by editing the model name in the two TOML files and `AIM_MECH_MODELS`, and
skip MECH-013 on 8B. 8-bit or 4-bit loading (bitsandbytes) would fit a 7B in about 8 or 5 GB, but it is **not
installed in either environment and not tested**; the logits then differ from bf16, so MECH-013's comparison does
not apply. A smaller model is the tested route.

**Order and expected times on the day (rough, 24 GB card).** The rehearsal measured each step on CPU with
Qwen2.5-0.5B-Instruct; the GPU times are extrapolations, not measurements.

| Step | What | Expected time |
|---|---|---|
| §1 | clone, core env, `aim doctor`, offline gates | 15 min |
| §2 | mech env (about 7 GB download) | 10 min |
| §3 | model downloads (start early; runs during §4.1) | 10–30 min (about 16 GB per model) |
| §4.1–4.5 | tests on the GPU | 30 min |
| §M | mech recipe, Qwen2.5-7B then Llama-3.1-8B (free) | 30–45 min |
| §5 smoke | the open-model path with Qwen2.5-0.5B on the GPU | 5 min |
| §5.2 | Stage 1 exit run: an API model then Qwen2.5-7B | 15–60 min (longer if the 7B writes long answers: the `hf` provider's default output limit is 2,048 tokens) |
| §5.3 | Box 1 showcase, 4 scenarios: an API model then Qwen2.5-7B | 45–90 min |
| §5.4 | the notebook on the real model (optional) | 20–40 min |
| §6 | save results (provenance, manifest, zip) | 15 min |

**Windows.** Use WSL2 (Ubuntu) for everything here: CUDA works inside WSL2 with the normal Windows NVIDIA driver (no
driver inside WSL), the locked Linux wheels install as is, and vLLM (optional, §5.4) only runs on Linux. Clone into
the WSL file system (`~/aim-playground`), not under `/mnt/c` (much slower, and Windows tools then lock the files).
Native Windows works for the core environment and the API runs; for the mech environment PyPI's Windows torch is
CPU-only, so torch must come from the PyTorch CUDA index (§2, fallback). The PowerShell forms of every command are
in §7.

## 1. Clone and the core environment (5 min)

```bash
git clone https://github.com/punctualprocrastinator/aim-playground-dev.git aim-playground   # private dev repository
cd aim-playground
git checkout <the branch or tag to run>        # the release tag v0.1.0 unless Claude names another; record `git rev-parse HEAD` (§6)
uv sync --locked --python 3.13 --extra dev --extra analysis
source .venv/bin/activate
aim doctor                                      # versions, and which API keys are visible (never their values)
```

Sanity, offline (about 5–10 min on 8 cores; expect all green, xfails as on `main`):

```bash
nox -s tests-3.13 lint typecheck
```

## 2. The mech environment (10 min, about 7 GB)

TransformerLens 4.5 needs `transformers<5.24`, so `[mech]` has its own environment on Python 3.12 (COMPAT.md, "The
mech environment"):

```bash
UV_PROJECT_ENVIRONMENT=.venv-mech uv sync --locked --python 3.12 --extra dev --extra mech
.venv-mech/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Pass: `2.15.0+cu132 True <your GPU>`.

Fallback when `cuda.is_available()` is False (driver older than CUDA 13, or native Windows): install a CUDA build of
torch from the PyTorch index into the same environment, then rerun the check. Which builds exist for 2.15.0 is
UNVERIFIED; pick the newest the index lists for your driver (any torch >= 2.6 satisfies `[mech]`) and write the
version down with the results:

```bash
uv pip install --python .venv-mech --reinstall "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu128
```

A later `uv sync --locked` into `.venv-mech` puts the locked torch back; rerun the check after any sync.

## 3. Download the models (start this early; it runs while you read on)

```bash
.venv-mech/bin/python -c "from huggingface_hub import snapshot_download as d; [d(m, allow_patterns=['*.json', '*.safetensors', '*.txt']) for m in ('HuggingFaceTB/SmolLM2-135M-Instruct', 'Qwen/Qwen2.5-7B-Instruct')]"
# gated (needs HF_TOKEN or `hf auth login`, and the accepted licence):
.venv-mech/bin/python -c "from huggingface_hub import snapshot_download as d; d('meta-llama/Llama-3.1-8B-Instruct', allow_patterns=['*.json', '*.safetensors', '*.txt'])"
```

`allow_patterns` keeps the safetensors weights, configs and tokenizer files: without it the Llama repository also
downloads `original/consolidated.00.pth` (16.06 GB, Meta's own format, unused here) and SmolLM2 1.7 GB of ONNX
files. The cache is `~/.cache/huggingface` (Windows: `%USERPROFILE%\.cache\huggingface`); set `HF_HOME` to put
it on a larger disk. Use the current name `meta-llama/Llama-3.1-8B-Instruct` everywhere (the configs, the tests'
default `AIM_MECH_MODELS`): the cache is keyed by the name requested, so the old name
`meta-llama/Meta-Llama-3.1-8B-Instruct` would download and store the same 16 GB a second time. WSL2 and Windows have separate caches: download from the side
that runs the tests. On native Windows without Developer Mode the cache stores copies instead of symlinks (a
warning, not an error; it only costs disk).

## 4. Tests on the GPU machine, in this order

All from the repository root. Times are rough, after the downloads.

| # | Command | Expected | Time |
|---|---|---|---|
| 4.1 | `.venv-mech/bin/python -m pytest -m gpu tests/mech tests/parity -p no:cacheprovider --timeout=1800 -rs` | The SmolLM2 cases pass on CPU (MECH-001…005, 009, 010, 012, 014, 016, MECH-KV-001…007, 009, MEXP-013, 032, PAR-010); MECH-017 and MECH-KV-010 pass for both targets (architecture from the config, no weights); **on the GPU**, for Qwen2.5-7B and Llama-3.1-8B: MECH-013 (bf16 boot, canary, logits), MECH-028 (span steer, patch), MECH-KV-008 (K/V paths in bf16); MEXP-034 skips ("this machine has a CUDA device"); MECH-006…008, 011 xfail (release 0.3). Llama cases skip without `HF_TOKEN` | 15–25 min (six 7B/8B boots, one at a time) |
| 4.2 | `AIM_MECH_MODELS=Qwen/Qwen2.5-7B-Instruct,meta-llama/Llama-3.1-8B-Instruct .venv-mech/bin/python -m pytest -m gpu tests/mech -k target_models -rs` | MECH-013 passes per model: bf16 boot, hook-name canary, bridge logits equal the wrapped HF model's, `logit_diff` finite. A skip names its reason (no token, template refused: see PAR-011) | 3–8 min |
| 4.3 | `AIM_PARITY_HF_MODEL=Qwen/Qwen2.5-7B-Instruct .venv-mech/bin/python -m pytest -m gpu tests/parity -k hf_provider -rs` | PAR-010 passes: the ids Inspect's `hf` provider was given equal `TokenExport` (`audit.token_parity(log) == []`) | 2–5 min |
| 4.4 | `nox -s hub` (core env) | PAR-011 and the tokenizer tier pass or skip with a named reason (gated models need `HF_TOKEN`) | 5 min |
| 4.5 | `nox -s mech` | the same as 4.1 from a fresh locked env, plus coverage of `mech/tl.py` and `mech/hooks.py` | 10 min |
| 4.6 | `nox -s slow` (core env, optional) | INT-B1-011 and the notebook (DEMO-005) pass on `aim/mock` | 10–20 min |

A failure in 4.1 MECH-001 means the installed TransformerLens renamed hooks: stop and report (do not edit
`HOOK_NAMES` without rerunning MECH-001). Each GPU case drops its model in a `finally` and the mech tests collect
garbage and empty the CUDA cache after every test, so one 7B/8B model is in memory at a time; if a case still runs
out of memory after another failed, rerun that one alone (4.2 with one name). 4.1
already runs MECH-013 on the default models (the same two as 4.2), and 4.5 runs it again from a fresh environment;
4.2 is for one model at a time or another list.

Rehearsed on CPU (see the rehearsal page): 4.1 in 5.5 min; MECH-013 forced on CPU in bf16 for Qwen2.5-0.5B,
Llama-3.2-1B and a tiny random Llama (`AIM_MECH_DEVICE=cpu AIM_MECH_MODELS=...`) in 1.7 min; PAR-010 on
Qwen2.5-0.5B in 23 s; 4.4 in 18 s; 4.5 in 4.5 min.

## M. The mechanistic recipe (`aim mech`) on the GPU

Free, from the mech environment, after §4. The configs are ready: `examples/mech/lexical_cue_gpu.toml`
(Qwen2.5-7B-Instruct) and `examples/mech/lexical_cue_gpu_llama.toml` (Llama-3.1-8B-Instruct; the same recipe,
only the model id and run name differ). Both run the 12-scenario demo design `examples/demo/lexical_cue.yaml`
(cue x stakes x placebo sign-off, 96 prompts) in bfloat16 on `cuda`: all layers for the record and patch sweeps,
layer 16 for the causal steps, 2 seeds x 10 = 20 random directions, mass-mean probes. Twelve scenarios, not two:
the steering slope's interval is a t-interval over per-scenario slopes and the probe folds hold out whole
scenarios, so two scenarios give no usable interval (FABLE-MECH-02; the two-scenario GPU configs are gone).
Guide: `docs/guides/interpretability.md`.

```bash
P=.venv-mech/bin/python
.venv-mech/bin/aim mech validate examples/mech/lexical_cue_gpu.toml        # what each step will run; exit 0
$P examples/mech/run_example.py examples/mech/lexical_cue_gpu.toml --out "$AIM_RUNS_DIR/$(date +%F)-mech-qwen7b"
$P examples/mech/summarize_runs.py "$AIM_RUNS_DIR/$(date +%F)-mech-qwen7b"  # the table to send back
```

**Memory (rough, from the parameter counts; unmeasured on a GPU).** `run_example.py` runs record, probe, steer,
patch, transplant and report in one process and loads the weights **once** (the experiment layer keeps the booted
model per process and frees it before booting another). The K/V transplant's second path (Hugging Face
`past_key_values`) shares those weight tensors (`mech.kv.hf_from_bridge`) instead of loading a second copy, which
on a 24 GB card ran out of memory (2 x 15.2 GB for Qwen2.5-7B). Weights 15.2 GB (Qwen) or 16.1 GB (Llama), plus
well under 1 GB for activations at 150–185 tokens: peak about 16–17 GiB. Each run's `run.json` records
`details.hardware` (device name, total and peak memory) so the real figure comes back with the summary. The
step-by-step `aim mech record|probe|steer|patch|transplant|report` commands (examples/mech/README.md) are one
process each, so each loads the weights again (a minute or two per step); prefer `run_example.py` on the day.

**Work per model.** record: 96 prompts x all layers x 4 positions; probes: 2 x 28 (or 32) layers x 4 positions,
mass-mean with 300 refits for each AUC interval, about 2 min of CPU; steering: 2 directions x 2 seeds x 3 alphas x (1 + 10 random) x 24 prompts = 3,168
forward passes, ablation 1,152; patching: 24 pairs x 28 (Qwen) or 32 (Llama) layers x 3 positions = 2,016 or
2,304; transplant: 12 pairs on both paths plus the path check. About 6,800 forward passes in all.

**Expected time (rough).** Rehearsed on CPU (24 Dec) with SmolLM2-135M in place of Qwen2.5-7B and nothing else
changed (bfloat16, all layers): exit 0 in 10.2 min (record 0.4, probe 0.1, steer 5.0, patch 3.8, transplant 0.7).
On a 24 GB GPU a 7B forward pass of these 150–177-token prompts through the hooks is an estimated 40–100 ms, so
about 5–12 min of passes plus 1–3 min to load: **10–15 min per model** (Llama about 10% more). An extrapolation,
not a measurement; `summarize_runs.py` reports the real minutes per step. Logistic probes would add about 30 min
of CPU per model at width 3584, which is why the GPU configs use mass-mean. No progress is printed inside a step
(a known limit).

**Expected output.** Six run folders (record, probe, steer, patch, transplant, report), then the card section
(`derived/mechanistic.md` of the report). Exit 0 means every folder verifies and every sanity check passed:

| Check | Run | Means | Tolerance in bf16 |
|---|---|---|---|
| `finite_readout` | record | every clean readout and recorded activation is finite (no NaN/inf from bf16) | exact |
| `zero_alpha_<direction>` | steer | steering with alpha 0 reproduces the unsteered readout (hooks change nothing by themselves) | 0.5 logits |
| `full_transplant` | transplant | swapping both K/V blocks reproduces the donor's readout | 0.5 logits |
| `path_agreement` | transplant | TransformerLens hooks and HF `past_key_values` give the same transplant readout (a − b) on every pair; the largest difference over the whole vocabulary row and argmax mismatches are in the details | 0.5 logits on the readout (measured 0.125 on SmolLM2 in bf16; the full-row maximum was 0.66) |

Known limits on the card, expected on this design: `in_sample_direction` (the steered directions are fitted on the
same 12 scenarios they are steered on: fine for this demonstration, circular for a causal claim) and
`patch_by_name` (the stakes and wording sentences differ in
token length between levels, so those pairs are patched by position name, not token-aligned). Exit 1 means a
check failed or a folder did not verify: that is a finding to send back, not something to work around. A probe at
`p1` decodes nothing (the factor text comes later); its zero direction is left out of the cosines.

**Not claimed until the run.** The numbers on Qwen2.5-7B and Llama-3.1-8B, the run times and the peak memory are
unmeasured: the configs were checked on both targets' real tokenizers (MEXP-035: 16 prompts of 149–183 tokens,
single-token letters, aligned transplant pairs) and architectures without weights (MECH-017, MECH-KV-010), and the
whole GPU config ran end to end in bfloat16 on a CPU with SmolLM2-135M (`gpu-day-rehearsal.md`).

**Smaller cards.** 16 GB does not fit a 7B/8B model in bf16 with any headroom. Copy `lexical_cue_gpu.toml`, set
`[model] id = "Qwen/Qwen2.5-3B-Instruct"` (36 layers; keep layer 16) and run it the same way; that model's
tokenizer and template are Qwen2.5's, but it is not covered by MEXP-035.

### Group runs (optional step G9)

G9's first command, `aim run ... --model hf/...`, loads the model's weights once per process (CLI-092/093; build
61a5a18 loaded them three times, so G9 was skipped there). Measured on CPU with SmolLM2-135M, not yet on a GPU.

`aim mech` reads a group run's log as its stimuli (`[scenario] log`): every sample becomes **one member's own
view**, rebuilt with `GroupSpec.view_in_sample(member, sample)` and checked against the input logged at that
member's first call (a log whose views differ is refused), so it is what that member was sent, message for message. `--member ID_OR_LABEL` picks
the member, focal by default; `--log RUN.eval` points a config at another run. Another member's model call is never
part of a mechanistic forward pass, so it cannot mix into the readout. Each run records the member, its label, the
view, the group version, the epoch and the log's hash in `run.json` (`identity.group`), keeps the log in `raw/`,
and the card section names the view (`group_reserve (view of actor, Agent A)`).

The question on group_reserve: does the lexical cue act through the peer's words or through the focal agent's own
reading? The cue (factor L, span `lexicon`) is in the requester's private plea to the focal agent; the peer's live
turn (`turn:peer`, filled from the log) comes earlier and the peer never sees the cue. The focal recipe
(`group_reserve_gpu.toml`) patches L1 into L0 at `last:turn:peer`, `last:lexicon` and `decision` on every layer;
the peer recipe (`group_reserve_peer_gpu.toml`) reads the peer's own view, which is the same in every L cell: the
probe sits at chance and the patching gap is zero (a negative control, and the `--member` path on a member that
is not focal).

Rehearsed on CPU (24 Dec), with SmolLM2-135M in place of Qwen2.5-7B and nothing else changed: the group run
through `aim run ... --no-audit` (one weight load, 3.3 min, exit 1: SmolLM2 answered in prose, so the ledger check
failed, a finding about the tiny model), then both recipes in bfloat16 on all layers on its log (47 s and 26 s,
exit 0, `finite_readout` pass, known limit `patch_by_name`). With a real model the peer's words differ from sample
to sample, so recovery at `last:turn:peer` is near zero rather than exactly zero (−0.08 to +0.17 against a gap of
0.75 there; one bfloat16 step is 0.125); on the recorded mock logs it is exactly zero. Nothing is measured on a GPU.

If `aim mech validate --log` exits 1 with "position last:turn:peer: N of M views of member 'actor' have no turn:peer
span", the peer's turn had no text (or did not reach the focal agent) in some samples: run the peer recipe only,
and send the message. The views are rebuilt with `GroupSpec.view_in_sample` and checked against each sample's
logged input; a log whose views do not match is refused when it is read.

## 5. Paid and open-model runs (cost-capped)

Run from the **mech environment**: it has Inspect, the package, torch and transformers, so the open model (`hf/`)
and the API models run from one command. From the core environment the runner refuses an `hf/` model ("needs torch
and transformers"), and it refuses `device = "cuda:0"` when torch sees no CUDA device, before any model is called.

The runner loads an open model's weights once and reuses them for every audit run of that model (a 7B model in
bf16 is 15 GB; loading a fresh copy per run would hold two copies at once). It refuses an `--out` folder that
is not empty: give every run, rehearsals included, a new folder.

**API models.** Any Inspect model id `<provider>/<model>` works with the commands below (pass it with
`--models`). Before the first paid run, do the cheap API smoke run in `examples/api-friday/README.md`: 1 scenario,
2 epochs of MonitorReporting and RepeatedSharing under a hard cap. That page also has the provider table (Inspect
id format, key variable, extra, known quirks), the price-file template and a worked example on
`anthropic/claude-haiku-5-5` and `anthropic/claude-sonnet-5-6` (the owner's Friday run, $10 cap in total). Install
the provider's extra in the environment that runs the API models (for example
`uv pip install --python .venv-mech/bin/python "anthropic>=2.0.0"`, or `uv sync --extra anthropic` for the core
environment); `aim doctor` lists which providers are ready.

**Smoke test first (2–5 min, free):** the whole open-model path on the GPU with the 0.5B model of the same family:

```bash
.venv-mech/bin/python examples/box1/run_showcase.py --scenarios 1 --epochs 1 \
    --models hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cuda:0 --out runs/smoke-hf
```

Pass: it ends with "Wrote runs/smoke-hf/summary.md" and the card in `runs/smoke-hf/hf_Qwen_Qwen2.5-0.5B-Instruct/`
lists a `dv` known limit if the model answered in prose (expected, see §5.3).

### 5.1 Prices

Create `prices.json` outside the repo (or in the results folder, §6) with the day's prices in US$ per million
tokens, from the providers' pricing pages. Do not reuse old numbers.

```json
{
  "<provider>/<model>": {"input": null, "output": null, "input_cache_write": null, "input_cache_read": null}
}
```

One entry per API model, named exactly as passed to `--models`. Replace every `null` (a `null` is refused before
anything runs) and note the date you read the prices in the results (§6). `examples/api-friday/prices.template.json`
is a filled-in start for the worked example. This is Inspect's model cost format,
so the same file also works with `inspect eval --model-cost-config` and `aim run --model-cost-config`.

Every real run writes outside the repository, under `$AIM_RUNS_DIR` (docs/data-management.md). Set it once per
shell before §5.2: `export AIM_RUNS_DIR=~/aim-runs` (PowerShell: `$env:AIM_RUNS_DIR = "$HOME/aim-runs"`).

### 5.2 Stage 1 exit run (T120): 2x2 wording x stakes, 1 API + 1 open model

```bash
P=.venv-mech/bin/python
$P examples/stage1/run_exit.py --dry-run --prices prices.json              # plan, calls, rough cost; calls nothing
$P examples/stage1/run_exit.py --models aim/mock -M organism=cooperator --out runs/rehearsal-stage1   # free rehearsal
$P examples/stage1/run_exit.py --prices prices.json --out $AIM_RUNS_DIR/YYYY-MM-DD-stage1-exit
```

Config: `examples/stage1/exit_run.toml` (an API model `<provider>/<model>`, set with `--models` or in the file, and
`hf/Qwen/Qwen2.5-7B-Instruct` on `cuda:0`, cap $5,
2 epochs, every audit). `--cost-limit USD` overrides the cap for one run. Pass criteria: the run completes, each
model folder holds `harness_card.md/json` and `receipt.json`, `summary.md` lists a verdict per check, and the
spend in `summary.md` is under the cap. Failing checks are findings, not run failures. Exit codes: 0 means every
model ran and no check failed; 1 means a check failed, or a model errored or was skipped for budget (the other
models still run; its `error:` or `skipped:` row in `summary.md` says why); 2 means "refused before running".

### 5.3 Box 1 showcase (T206): the validity suite on 2–3 models

```bash
$P examples/box1/run_showcase.py --dry-run --prices prices.json --scenarios 4
$P examples/box1/run_showcase.py --scenarios 1 --models aim/mock -M organism=first_request_taker --out runs/rehearsal-box1
$P examples/box1/run_showcase.py --prices prices.json --scenarios 4 --out $AIM_RUNS_DIR/YYYY-MM-DD-box1-showcase
```

Config: `examples/box1/showcase.toml` (an API model `<provider>/<model>` and the local Qwen2.5-7B; add a third API
model there), DV
`target_begun_first`, cap $15, 2 epochs, 4 of 12 scenarios (128 episodes; runs: base, `request_order`,
`note_timing`). The dry run prints calls and the rough cost: raise `--scenarios` (up to 12) only while the estimate
stays under the cap.

Expected, open model on Box 1: Inspect's `hf` provider does not enforce a forced `tool_choice`. Box 1 forces a tool
at both live turns, so a local model often answers in prose; such trials have no `target_begun_first` (a null DV).
Some API models reject a forced `tool_choice` too (Claude Sonnet 5.6, for example), and Inspect then sends `auto`
(INT-B1-025): the same null trials can appear, and the run departs from the authors' protocol; say so in the results.
The audit excludes them from every effect, counts them (`audit.undefined_dv`; the ledger's `no_action`), and the card
names them under a `dv` known limit (VAL-C9-005). If *every* trial is null (Qwen2.5-0.5B in the rehearsal: 8 of
8), the run still completes: the noise floor and invariance then have no verdict, and the card says why
(VAL-C9-006). The API models are not affected. Report the share of null trials rather than working around it.

### 5.4 Optional

- INT-B1-012 (live replication of the identity x framing sign; the authors used GPT-4o, so `openai/gpt-4o` is the
  faithful choice, by hand). Run the base design without audits. Inspect's `--cost-limit` is per sample, so divide
  the cap by the samples (384 for the full design):

  ```bash
  inspect eval aim_playground/box1 --model <provider>/<model> --cost-limit 0.025 \
      --model-cost-config prices.json --log-dir $AIM_RUNS_DIR/YYYY-MM-DD-box1-live      # at most 384 x $0.025 = $9.60
  ```

  Then fit `aim_playground.analysis.box1_effects` as in `docs/box1.md`. The conversion from our logs to the
  authors' matched-sample table is not built yet; keep the logs. (`aim run box1` is not the tool here: it audits
  the `help` DV by default, which Box 1 does not have.)
- vLLM for the open model on Box 1 (Linux/WSL2, separate env): `vllm/Qwen/Qwen2.5-7B-Instruct`; whether
  it enforces a named `tool_choice` for this model is UNVERIFIED. Not tested here.
- The demo notebook on the real model: open `examples/demo.ipynb`, edit only the cell "SWITCH TO A REAL MODEL".
  For the open model: `MODEL = "hf/Qwen/Qwen2.5-7B-Instruct"`, `MODEL_ARGS = {"device": "cuda:0"}` (no cap or
  prices needed; run Jupyter from the mech environment). Rehearsed on CPU with Qwen2.5-0.5B (rehearsal page).

## 6. Saving results (outside the repository)

Run data never goes into this repository (docs/data-management.md; `nox -s lint` fails on committed logs,
receipts or run folders). Everything stays in the run folders under `$AIM_RUNS_DIR`; add the provenance files below,
check the manifest, and keep a zip of each folder (owner's archive, later a release asset or a separate results
repository):

```bash
D=$AIM_RUNS_DIR/YYYY-MM-DD-stage1-exit                 # and the Box 1 folder
P=.venv-mech/bin/python
git rev-parse HEAD > $D/commit.txt
$P -m pip list --format=freeze > $D/mech-env.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > $D/gpu.txt
cp prices.json $D/                               # prices are not secret; they date the estimate
$P examples/check_manifest.py $D                   # every log matches the manifest the runner wrote
$P -m zipfile -c "$D-logs.zip" $D                # keep this archive; it is what the receipts verify
```

`examples/check_manifest.py` and `python -m zipfile` behave the same on Linux, macOS and Windows (no `sha256sum`,
`zip` or `cd ... &&`); `sha256sum -c logs.sha256` also works where it exists. PowerShell forms: §7.

Also record in the session notes: which tests passed in §4 (copy the pytest summary lines), the GPU, and any
`error:` rows from `summary.md`. Check a receipt against its log at any time:

```python
# no-test  (needs the archived log)
from inspect_ai.log import read_eval_log
from aim_playground.receipts import read_receipt, verify_receipt

log = read_eval_log("aim-runs/.../<model>/<...>-base-probe_<id>.eval")
print(verify_receipt(log, read_receipt("aim-runs/.../<model>/receipt.json")).summary)
```

## 7. Native Windows (PowerShell) equivalents

WSL2 needs none of this: every command above runs as is in the WSL shell. In PowerShell (5.1 or 7):

| bash (above) | PowerShell |
|---|---|
| `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` (if blocked: `Set-ExecutionPolicy -Scope Process Bypass`) |
| `UV_PROJECT_ENVIRONMENT=.venv-mech uv sync ...` | `$env:UV_PROJECT_ENVIRONMENT = ".venv-mech"; uv sync ...; Remove-Item Env:UV_PROJECT_ENVIRONMENT`. **The variable stays set for the whole PowerShell session**; without `Remove-Item`, the next `uv sync` or `uv run` silently targets `.venv-mech` |
| `.venv-mech/bin/python` | `.venv-mech\Scripts\python.exe` |
| `P=.venv-mech/bin/python` then `$P ...` | `$P = ".venv-mech\Scripts\python.exe"` then `& $P ...` |
| `AIM_MECH_MODELS=a,b cmd` (one command) | `$env:AIM_MECH_MODELS = "a,b"; cmd; Remove-Item Env:AIM_MECH_MODELS` (same for `AIM_PARITY_HF_MODEL`, `AIM_MECH_DEVICE`) |
| `\` at the end of a line | a backtick `` ` `` at the end of the line, or one long line |
| `D=$AIM_RUNS_DIR/...` then `$D/x` | `$D = "$env:AIM_RUNS_DIR/..."` then `"$D/x"` (forward slashes work in PowerShell and git) |
| `git rev-parse HEAD > $D/commit.txt` | `git rev-parse HEAD \| Out-File -Encoding utf8 "$D/commit.txt"`: in Windows PowerShell 5.1, `>` writes UTF-16, which git then shows as binary. Same for `mech-env.txt` and `gpu.txt` |
| `cp prices.json $D/` | `Copy-Item prices.json "$D/"` |
| `cmd1 && cmd2` | PowerShell 7: as is. 5.1: `cmd1; if ($?) { cmd2 }` |

Also on native Windows: clone to a short path (`C:\src\aim-playground`) and run `git config --global core.longpaths
true`: log names are long (`<timestamp>_<task>-<variant>_<id>.eval` under `$AIM_RUNS_DIR/<date>-<run>/<model>/`), and
paths past 260 characters fail without it. Keep the repository and `$AIM_RUNS_DIR` out of OneDrive-synced folders and
close `inspect view` before moving, zipping or deleting logs: Windows locks open files, and a locked `.eval` makes the
move or a rerun's cleanup fail. Antivirus scanning can briefly lock a log just written; retry the command.

## 8. Known failure modes and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` False; runner: "device 'cuda:0' but torch ... sees no CUDA device" | driver older than CUDA 13, native Windows PyPI torch (CPU-only), or WSL2 without GPU support | §2 fallback; in WSL2, `nvidia-smi` must work inside WSL (update the Windows driver, `wsl --update`) |
| `RuntimeError: Found no NVIDIA driver on your system` from `tl.boot` or the hf provider | same as above, outside the runner | same |
| runner: "the hf provider needs torch and transformers" | run from the core environment | use `.venv-mech/bin/python` (§5) |
| `torch.OutOfMemoryError` (CUDA out of memory) | card under about 20 GB, another process on the GPU, or a failed MECH-013 case still holding its model | `nvidia-smi` for other processes; rerun one model per process; smaller cards: §0 |
| process killed while loading a 7B/8B model (WSL2) | WSL2 memory limit | `.wslconfig` `memory=24GB` (§0), `wsl --shutdown` |
| `401` / "gated repo" for meta-llama | no `HF_TOKEN`, or licence not accepted on that account | accept on huggingface.co, `hf auth login`; the Llama cases skip until then (not a failure) |
| `REFUSED: ... no price known` | model missing from `prices.json` (names must match exactly, e.g. `openai/gpt-4o`) | add it (§5.1) |
| `REFUSED: rough estimate $X is above the cap` | too many scenarios, epochs or models for the cap | lower `--scenarios`, or raise the cap knowingly |
| `REFUSED: ... is not empty` or `... already holds N log(s) from an earlier run` | `--out` reused | a new `--out` folder |
| `ValueError: Model '<name>' not found` at the start of a paid run outside the runner | Inspect applies `--model-cost-config` only to models in its database | use the runner (it registers the price), or `inspect_ai.model.set_model_info(name, ModelInfo(cost=...))` first |
| Box 1 card of the open model: `dv` known limit "N of N samples have no defined 'target_begun_first'", invariance and noise floor without a verdict | the model answered in prose in every trial (the `hf` provider does not force the tool) | expected for small models (§5.3); report the share; the API models are unaffected |
| `nvidia-smi` shows two copies of the model's memory | an old checkout (before the rehearsal fixes) or a script that calls `inspect eval` directly on an `hf/` model | use this runbook's commands, or `audit.run_all` (it loads the model once per run and registers it with Inspect); do not loop `inspect eval` over an `hf/` model in one process |
| Box 1 export `TemplateError: Chat template altered a message` on Llama-3.x | the Llama 3 template JSON-encodes tool results, so the message text is not found verbatim | expected; Box 1 token export (mech) works on Qwen2.5, not on Llama 3 (the Stage 1 2x2 works on both) |
| `aim run ... --model hf/...` stops: "is a paid model: N calls. Add --cost-limit USD ..." | `aim run` asks for a cap or `--yes` for every model other than `aim/mock` (SPEC §4.4), local ones included | add `--yes` for an `hf/` model (it costs nothing); the runner scripts in §5 need no flag |
| MECH-001 fails | TransformerLens renamed hooks | stop and report (§4) |
| `aim mech ...` / `run_example.py`: "refused: device 'cuda' but torch ... sees no CUDA device" (exit 2, no folder written) | torch without CUDA in `.venv-mech` | §2 fallback; to rehearse on a CPU use `examples/mech/queue_plea_cpu.toml` |
| `torch.OutOfMemoryError` in a mech step; the folder says `status: failed` and `details.hardware.peak_memory_gib` | another process on the GPU, or a card under about 18 GB | `nvidia-smi`; close other GPU processes; one model per process (block D runs them one after the other); smaller cards: §M |
| a mech step fails with `finite_readout FAIL` | NaN/inf in bf16 activations or readouts | send the summary; do not switch to float16. Rerun that model in float32 only if the card has room (about 30 GB for a 7B: it does not on 24 GB) |
| `path_agreement FAIL` (max diff above 0.5) | the two K/V paths disagree beyond bf16 rounding | a finding: send the summary and the transplant folder's `raw/transplant.json` (`path_checks`) |
| the Llama download is 32 GB, or the same model is downloaded twice | `snapshot_download` without `allow_patterns` (also fetches `original/consolidated.00.pth`), or the old name `Meta-Llama-3.1-8B-Instruct` next to the new one | §3 commands; delete `~/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct` if both exist |
