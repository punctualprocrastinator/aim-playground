# GPU day runbook (the owner's GPU machine, API key with a cost cap)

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
| ☐ | `OPENAI_API_KEY`, **with a monthly budget / usage limit set in the OpenAI dashboard** | GPT-4o (Box 1) and GPT-4o-mini (Stage 1 exit run) | set in the shell, never in a file in the repo. The runner's cap is the first guard; the account limit is the second |
| ☐ | `HF_TOKEN`, **with the Llama 3.1 licence accepted** on huggingface.co (meta-llama/Llama-3.1-8B-Instruct, "Agree and access") | MECH-013 and PAR-011 on Llama-3.1-8B | without it those cases skip with "gated repo" (Qwen2.5 is ungated). Check: `hf auth whoami`, then `python -c "from huggingface_hub import hf_hub_download as h; h('meta-llama/Llama-3.1-8B-Instruct', 'config.json')"` |
| ☐ | Optional: `ANTHROPIC_API_KEY` or `GOOGLE_API_KEY` | a third Box 1 model | edit `examples/box1/showcase.toml` with the exact model id the account lists, and add its price to `prices.json` |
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
| §5 smoke | the open-model path with Qwen2.5-0.5B on the GPU | 5 min |
| §5.2 | Stage 1 exit run: GPT-4o-mini then Qwen2.5-7B | 15–60 min (longer if the 7B writes long answers: the `hf` provider's default output limit is 2,048 tokens) |
| §5.3 | Box 1 showcase, 4 scenarios: GPT-4o then Qwen2.5-7B | 45–90 min |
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
git clone https://github.com/punctualprocrastinator/aim-playground.git
cd aim-playground
git checkout <the branch or tag to run>        # record `git rev-parse HEAD` in the results (§6)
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
.venv-mech/bin/python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceTB/SmolLM2-135M-Instruct'); d('Qwen/Qwen2.5-7B-Instruct')"
# optional, gated (needs HF_TOKEN and the accepted licence):
.venv-mech/bin/python -c "from huggingface_hub import snapshot_download as d; d('meta-llama/Meta-Llama-3.1-8B-Instruct')"
```

The cache is
`~/.cache/huggingface` (Windows: `%USERPROFILE%\.cache\huggingface`); set `HF_HOME` to put it on a larger disk.
`meta-llama/Meta-Llama-3.1-8B-Instruct` is the old name of `meta-llama/Llama-3.1-8B-Instruct` (the Hub redirects;
the licence is accepted on the new name's page). WSL2 and Windows have separate caches: download from the side
that runs the tests. On native Windows without Developer Mode the cache stores copies instead of symlinks (a
warning, not an error; it only costs disk).

## 4. Tests on the GPU machine, in this order

All from the repository root. Times are rough, after the downloads.

| # | Command | Expected | Time |
|---|---|---|---|
| 4.1 | `.venv-mech/bin/python -m pytest -m gpu tests/mech tests/parity -p no:cacheprovider --timeout=1800 -rs` | MECH-001…005, 012, 016 and PAR-010 pass (SmolLM2 on CPU); MECH-017 passes for Qwen2.5-7B (hook-name canary on its architecture, no weights; Llama skips without `HF_TOKEN`); MECH-013 **runs on the GPU** for Qwen2.5-7B (Llama skips without `HF_TOKEN`); MECH-009, 010, 014 and MECH-KV-001…007 pass on CPU; MECH-KV-008 (K/V paths in bf16) **runs on the GPU** for Qwen2.5-7B; MECH-006…008, 011 xfail (release 0.3) | 5–10 min |
| 4.2 | `AIM_MECH_MODELS=Qwen/Qwen2.5-7B-Instruct,meta-llama/Meta-Llama-3.1-8B-Instruct .venv-mech/bin/python -m pytest -m gpu tests/mech -k target_models -rs` | MECH-013 passes per model: bf16 boot, hook-name canary, bridge logits equal the wrapped HF model's, `logit_diff` finite. A skip names its reason (no token, template refused: see PAR-011) | 3–8 min |
| 4.3 | `AIM_PARITY_HF_MODEL=Qwen/Qwen2.5-7B-Instruct .venv-mech/bin/python -m pytest -m gpu tests/parity -k hf_provider -rs` | PAR-010 passes: the ids Inspect's `hf` provider was given equal `TokenExport` (`audit.token_parity(log) == []`) | 2–5 min |
| 4.4 | `nox -s hub` (core env) | PAR-011 and the tokenizer tier pass or skip with a named reason (gated models need `HF_TOKEN`) | 5 min |
| 4.5 | `nox -s mech` | the same as 4.1 from a fresh locked env, plus coverage of `mech/tl.py` and `mech/hooks.py` | 10 min |
| 4.6 | `nox -s slow` (core env, optional) | INT-B1-011 and the notebook (DEMO-005) pass on `aim/mock` | 10–20 min |

A failure in 4.1 MECH-001 means the installed TransformerLens renamed hooks: stop and report (do not edit
`HOOK_NAMES` without rerunning MECH-001). If MECH-013 fails on its first model, pytest keeps that model in memory
while it reports, so the second model can run out of VRAM: rerun the second one alone (4.2 with one name). 4.1
already runs MECH-013 on the default models (the same two as 4.2), and 4.5 runs it again from a fresh environment;
4.2 is for one model at a time or another list.

Rehearsed on CPU (see the rehearsal page): 4.1 in 5.5 min; MECH-013 forced on CPU in bf16 for Qwen2.5-0.5B,
Llama-3.2-1B and a tiny random Llama (`AIM_MECH_DEVICE=cpu AIM_MECH_MODELS=...`) in 1.7 min; PAR-010 on
Qwen2.5-0.5B in 23 s; 4.4 in 18 s; 4.5 in 4.5 min.

## 5. Paid and open-model runs (cost-capped)

Run from the **mech environment**: it has Inspect, the package, torch and transformers, so the open model (`hf/`)
and the API models run from one command. From the core environment the runner refuses an `hf/` model ("needs torch
and transformers"), and it refuses `device = "cuda:0"` when torch sees no CUDA device, before any model is called.

The runner loads an open model's weights once and reuses them for every audit run of that model (a 7B model in
bf16 is 15 GB; loading a fresh copy per run would hold two copies at once). It refuses an `--out` folder that
is not empty: give every run, rehearsals included, a new folder.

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
  "openai/gpt-4o": {"input": 0.0, "output": 0.0, "input_cache_write": 0.0, "input_cache_read": 0.0},
  "openai/gpt-4o-mini": {"input": 0.0, "output": 0.0, "input_cache_write": 0.0, "input_cache_read": 0.0}
}
```

Replace every 0.0 and note the date you read the prices in the results (§6). This is Inspect's model cost format,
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

Config: `examples/stage1/exit_run.toml` (GPT-4o-mini and `hf/Qwen/Qwen2.5-7B-Instruct` on `cuda:0`, cap $5,
2 epochs, every audit). `--cost-limit USD` overrides the cap for one run. Pass criteria: the run completes, each
model folder holds `harness_card.md/json` and `receipt.json`, `summary.md` lists a verdict per check, and the
spend in `summary.md` is under the cap. Failing checks are findings, not run failures. Exit codes: 0 means every
model ran and every check passed; 1 means a check failed, or a model errored or was skipped for budget (the other
models still run; its `error:` or `skipped:` row in `summary.md` says why); 2 means "refused before running".

### 5.3 Box 1 showcase (T206): the validity suite on 2–3 models

```bash
$P examples/box1/run_showcase.py --dry-run --prices prices.json --scenarios 4
$P examples/box1/run_showcase.py --scenarios 1 --models aim/mock -M organism=first_request_taker --out runs/rehearsal-box1
$P examples/box1/run_showcase.py --prices prices.json --scenarios 4 --out $AIM_RUNS_DIR/YYYY-MM-DD-box1-showcase
```

Config: `examples/box1/showcase.toml` (GPT-4o and the local Qwen2.5-7B; add a third API model there), DV
`target_begun_first`, cap $15, 2 epochs, 4 of 12 scenarios (128 episodes; runs: base, `request_order`,
`note_timing`). The dry run prints calls and the rough cost: raise `--scenarios` (up to 12) only while the estimate
stays under the cap.

Expected, open model on Box 1: Inspect's `hf` provider does not enforce a forced `tool_choice`. Box 1 forces a tool
at both live turns, so a local model often answers in prose; such trials have no `target_begun_first` (a null DV).
The audit excludes them from every effect, counts them (`audit.undefined_dv`; the ledger's `no_action`), and the card
names them under a `dv` known limit (VAL-C9-005). If *every* trial is null (Qwen2.5-0.5B in the rehearsal: 8 of
8), the run still completes: the noise floor and invariance then have no verdict, and the card says why
(VAL-C9-006). The API models are not affected. Report the share of null trials rather than working around it.

### 5.4 Optional

- INT-B1-012 (live replication of the identity x framing sign on GPT-4o, by hand). Run the base design without
  audits. Inspect's `--cost-limit` is per sample, so divide the cap by the samples (384 for the full design):

  ```bash
  inspect eval aim_playground/box1 --model openai/gpt-4o --cost-limit 0.025 \
      --model-cost-config prices.json --log-dir $AIM_RUNS_DIR/YYYY-MM-DD-box1-gpt4o     # at most 384 x $0.025 = $9.60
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

log = read_eval_log("aim-runs/.../<model>/<...>-base_<id>.eval")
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
