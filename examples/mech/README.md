# Mechanistic recipe: the 2x2 wording x stakes example

Probes, steering, ablation, activation patching and a K/V transplant on
`examples/scenarios/queue_plea.yaml`, ending in the harness card's mechanistic section.
Guide: `docs/guides/interpretability.md`. Needs the `[mech]` extra in its own environment
(`envs/mech/`).

| File | For |
|---|---|
| `queue_plea_cpu.toml` | SmolLM2-135M-Instruct, float32, CPU; a few minutes (the slow test MEXP-013 runs it) |
| `queue_plea_gpu.toml` | Qwen2.5-7B-Instruct in bfloat16 on CUDA; Llama-3.1-8B-Instruct by changing `[model] id` and the layers |
| `run_example.py` | All steps through the Python API, then `verify_run` on every folder |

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
