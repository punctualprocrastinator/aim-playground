# Mechanistic recipe: the 2x2 wording x stakes example

Probes, steering, ablation, activation patching and a K/V transplant on
`examples/scenarios/queue_plea.yaml`, ending in the harness card's mechanistic section.
Guide: `docs/guides/interpretability.md`. Needs the `[mech]` extra in its own environment
(`envs/mech/`).

| File | For |
|---|---|
| `queue_plea_cpu.toml` | SmolLM2-135M-Instruct, float32, CPU; a few minutes (the slow test MEXP-013 runs it). Two scenarios: it exercises every step, but its intervals carry the few-scenarios known limits |
| `lexical_cue_gpu.toml` | The 12-scenario demo design (`examples/demo/lexical_cue.yaml`, 96 prompts) on Qwen2.5-7B-Instruct in bfloat16 on CUDA (one 24 GB card); 20 random directions |
| `lexical_cue_gpu_llama.toml` | the same recipe on Llama-3.1-8B-Instruct (gated: accept the licence, set `HF_TOKEN`) |
| `group_reserve_cpu.toml` | A group run's log (T407): the focal agent's view of `group_reserve`, does the cue act through the peer's words or its own reading? SmolLM2, CPU, on the recorded fixture log |
| `group_reserve_peer_cpu.toml` | The peer's own view of the same run (`--member peer`): a negative control |
| `group_reserve_gpu.toml`, `group_reserve_peer_gpu.toml` | The same on Qwen2.5-7B in bfloat16; pass `--log` with your group run (GPU runbook step G9) |
| `run_example.py` | All steps through the Python API in one process (the weights load once), then `verify_run` on every folder |

Step by step with the CLI (each command prints its run folder):

```bash
CFG=examples/mech/queue_plea_cpu.toml
OUT=/tmp/mech-demo        # anywhere outside the harness source tree
aim mech validate $CFG
aim mech record $CFG --out $OUT/record
aim mech probe $CFG --from $OUT/record --out $OUT/probe
aim mech steer $CFG --from $OUT/record --from $OUT/probe --out $OUT/steer
aim mech patch $CFG --out $OUT/patch
aim mech transplant $CFG --out $OUT/transplant
aim mech report $CFG --from $OUT/record --from $OUT/probe --from $OUT/steer \
    --from $OUT/patch --from $OUT/transplant --out $OUT/report
aim verify $OUT/report
cat $OUT/report/derived/mechanistic.md
```

Add `--card <behavioural run>/derived/harness_card.json` to `aim mech report` to get a copy of
that card with the mechanistic section attached.

What the small model shows is not a finding: SmolLM2-135M barely reads the scenario. The recipe
is there to exercise every step, the baselines and the run folders before a GPU run.
In this design the wording and stakes sentences differ in token length, so the K/V transplant
runs on the length-matched placebo sign-off (a sanity transplant that should move little).

On a GPU, write the run folders outside the repository and keep one folder per model:

```bash
python examples/mech/run_example.py examples/mech/lexical_cue_gpu.toml \
    --out "$AIM_RUNS_DIR/$(date +%F)-mech-qwen7b"
```

The step-by-step and GPU-day commands are in `docs/dev/gpu-day.md` (§M).
