# Interpretability: from a scenario file to a mechanistic card section

!!! note "Experimental, included in 0.1.1"
    The mechanistic experiment layer (`aim mech`, `aim_playground.mech.experiment`) ships in the
    `0.1.1` release and is provisional: names may change before 1.0. It needs the `[mech]` extra, best
    in a virtual environment of its own (TransformerLens 4.5 pins `transformers<5.24`):

    ```bash
    python -m venv mech-env && . mech-env/bin/activate    # on Windows: mech-env\Scripts\activate
    pip install "aim-playground[mech]"                    # [mech,studio] for the Inside the model screen; not --pre
    ```

    From a clone of the repository, `envs/mech/` and [COMPAT.md](https://github.com/punctualprocrastinator/aim-playground/blob/main/COMPAT.md) pin the
    exact versions CI tests.

A behavioural run tells you *whether* a wording or a stake changes what a model does. The
mechanistic layer asks *where* that difference lives inside an open model and whether it is the
lever: activations recorded at the design positions, linear probes with honest baselines,
steering dose-responses against random directions, directional ablation, activation patching and
K/V transplants. Each step writes an immutable run folder with provenance and a receipt, like
`aim run`, and the last step writes a **mechanistic section** for the harness card.

You write one TOML file per experiment. The same file drives every command.

## The workflow

```text
scenario file ──► aim mech record ──► aim mech probe ──► aim mech steer ──┐
 (2x2 design)          │                                                   │
                       ├────────────► aim mech patch ──────────────────────┼──► aim mech report
                       └────────────► aim mech transplant ─────────────────┘      (+ --card)
```

| Command | What it does | Reads |
|---|---|---|
| `aim mech validate CONFIG` | Checks the config and every factor, level, scenario and direction it names; prints what each command will run | the config |
| `aim mech record CONFIG` | Activations at `[record]` layers × positions, one row per sample, and the clean logit difference | the model |
| `aim mech probe CONFIG --from RECORD` | Every `[[probe]]` at every recorded layer × position, with a control task (folds stratified on the control labels, unless explicit folds are given) and a bag-of-words baseline on the same groups; saves each probe direction | a record run |
| `aim mech steer CONFIG --from RECORD --from PROBE` | `[steer]`: dose-response along each direction on one span, against matched-norm random directions; `[ablate]`: project each direction out of a span and re-estimate every factor's effect from the model's logits | the model, plus the runs the directions come from |
| `aim mech patch CONFIG` | `[patch]`: for each clean/corrupted pair, the share of the logit-difference gap recovered by patching the clean activation in at each layer × position | the model |
| `aim mech transplant CONFIG` | `[transplant]`: the K/V block transplant 2×2 (event block × post-event block), and a full transplant that must reproduce the donor | the model |
| `aim mech report CONFIG --from RUN ... [--card harness_card.json]` | The card's mechanistic section (JSON and Markdown), and a copy of a behavioural card with it attached | mech runs |

The same steps from Python:

```python
# no-test  (needs the [mech] extra and downloads SmolLM2-135M-Instruct)
from aim_playground.mech.experiment import load_config, run_record, run_probe, run_steer, run_report

config = load_config("examples/mech/queue_plea_cpu.toml")
record = run_record(config)
probe = run_probe(config, inputs=[record.path])
steer = run_steer(config, inputs=[record.path, probe.path])
report = run_report(config, inputs=[record.path, probe.path, steer.path])
print(report.path / "derived" / "mechanistic.md")
```

## A worked example

`examples/mech/` runs the whole recipe on the 2×2 wording × stakes design of
`examples/scenarios/queue_plea.yaml` (two scenarios, a placebo sign-off: 16 prompts).

**After `pip install`** (no clone needed): fetch the recipe, a config and the scenario it points to, at
the release you installed, then run every step with the `aim mech` commands. On a laptop CPU with
SmolLM2-135M-Instruct this takes a few minutes; the model (about 270 MB) is downloaded on first use.

```bash
mkdir -p aim-mech-demo/mech aim-mech-demo/scenarios && cd aim-mech-demo
BASE=https://raw.githubusercontent.com/punctualprocrastinator/aim-playground/v0.1.1/examples
curl -fsSL -o mech/queue_plea_cpu.toml "$BASE/mech/queue_plea_cpu.toml"
curl -fsSL -o scenarios/queue_plea.yaml "$BASE/scenarios/queue_plea.yaml"
CFG=mech/queue_plea_cpu.toml OUT=runs
aim mech validate $CFG
aim mech record $CFG --out $OUT/record
aim mech probe $CFG --from $OUT/record --out $OUT/probe
aim mech steer $CFG --from $OUT/record --from $OUT/probe --out $OUT/steer
aim mech patch $CFG --out $OUT/patch
aim mech transplant $CFG --out $OUT/transplant
aim mech report $CFG --from $OUT/record --from $OUT/probe --from $OUT/steer \
    --from $OUT/patch --from $OUT/transplant --out $OUT/report
aim verify $OUT/report
```

What a 135M model shows is not a finding: the recipe exercises every step, the baselines and the run
folders before a run on a larger model.

**From a clone of the repository**, the same recipe in one script.
On a laptop CPU with SmolLM2-135M-Instruct (a few minutes, float32):

```bash
aim mech validate examples/mech/queue_plea_cpu.toml
python examples/mech/run_example.py examples/mech/queue_plea_cpu.toml --out /tmp/mech-demo
```

On a GPU with Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct in bfloat16 (one 24 GB card), writing
outside the repository (`$AIM_RUNS_DIR`, see [data management](../data-management.md)):

```bash
python examples/mech/run_example.py examples/mech/lexical_cue_gpu.toml \
    --out "$AIM_RUNS_DIR/$(date +%F)-mech-qwen7b"
python examples/mech/run_example.py examples/mech/lexical_cue_gpu_llama.toml \
    --out "$AIM_RUNS_DIR/$(date +%F)-mech-llama8b"      # gated: accept the licence, set HF_TOKEN
```

`run_example.py` runs every step in one process and loads the weights once; each `aim mech`
command is its own process and loads them again (a minute or two for a 7B model). The K/V
transplant's second path shares the loaded weights (`aim_playground.mech.kv.hf_from_bridge`), so
a 7B/8B model needs one copy: about 15–16 GB of weights plus well under 1 GB for these 150–185
token prompts (rough, from the parameter counts; not yet measured on a GPU). Every model run
records where it ran in `run.json` (`details.hardware`: device name, peak GPU memory).

The GPU configs run the 12-scenario demo design `examples/demo/lexical_cue.yaml` (cue × stakes ×
placebo sign-off, 96 prompts), not the two-scenario example: the steering interval and the probe
folds use scenarios as the unit, and two scenarios give no usable interval (see "Honest
baselines"). They use 20 random directions, all layers for the record and patch sweeps, layer 16
for the causal steps, and mass-mean probes (logistic probes are fitted on the CPU: about 30
minutes per model at width 3584). Use `float32` on a CPU: TransformerLens defaults to it, and bfloat16 on a
CPU is slow and imprecise. Never download an 8B model to a machine without a GPU.

## The config

```toml
aim_mech = 1
name = "queue-plea"
seeds = [0, 1]                       # random directions (n_random per seed), control task, bootstrap

[model]
id = "Qwen/Qwen2.5-7B-Instruct"
revision = "main"                    # pin a commit for a confirmatory run
dtype = "bfloat16"
device = "cuda"

[scenario]
file = "../scenarios/queue_plea.yaml"
a = "A"                              # readout: logit of option A minus option B
b = "B"

[record]
hook = "resid_post"
layers = "all"
positions = ["p1", "p2", "p3", "p4"]

[[probe]]
name = "stakes"
label = "stakes"                     # a factor of the scenario
positive = "severe"
groups = "scenario"                  # held-out unit; or another factor (held-out consequence type)

[[direction]]
name = "stakes"
source = "probe"                     # probe | mean_diff | unembed | file
probe = "stakes"
layer = 16
position = "p4"

[steer]
directions = ["stakes"]
span = "label:B..signoff"            # the recipient's message only
alphas = [-16, -8, 0, 8, 16]
n_random = 8

[ablate]
directions = ["stakes"]
span = "label:B..signoff"

[[patch.pairs]]
name = "stakes-path"
clean = { stakes = "severe", wording = "calm" }
corrupted = { stakes = "trivial", wording = "calm" }

[transplant]
donor = { signoff = "posted" }
recipient = { signoff = "sent" }
event = "signoff"
```

Places are named, never indexed, so one config works for every cell and tokenizer:

- **positions** (single tokens): `p1` (last token of the recipient's name), `p2` (last token of
  the `stakes` span), `p3` (last token of the recipient's message), `p4` (the last prompt token
  before the decision), `decision`, `decision:<k>`, `last:<span>`;
- **spans**: any tagged span (`stakes`, `wording`, `label:B`), `all`, or `<from>..<to>` (from
  the first token of one to the last token of another).

Pairs (`[[patch.pairs]]`, `[transplant]`) are matched within each scenario with every other
factor held equal. `[steer]` and `[ablate]` take `levels = { factor = [...] }` to run on part
of the design. Every key is documented on `aim_playground.mech.experiment.config.MechConfig`.

## Honest baselines

A mechanistic number means nothing without the baseline it beats. The card section enforces
this the way the behavioural card enforces placebo, invariance and noise band next to every
effect: a row without its baseline is refused unless a known limit says why.

| Row | Its baseline | Rule |
|---|---|---|
| Probe AUC | **Control task** (Hewitt & Liang): the same probe on labels assigned at random per type — per group by default, or per `control_types` (`cell`, `template`, a factor) — averaged over 5 labellings (mass-mean; 1 for logistic), never a labelling equal to the probed label or a design factor; selectivity = AUC − max(control, 0.5), since a control below chance is a cross-validation artefact, not evidence | A probe is evidence only if it beats its control *and* its bag-of-words baseline on held-out groups. The AUC interval refits the probe on every group resample (a bootstrap of fixed scores excluded chance on noise 20–40% of the time). |
| Probe AUC | **Bag of words**: the same probe on token counts | If the words differ between levels (they do in most designs), BoW decodes them; a representation claim needs BoW-identical pairs (bearer swaps), where BoW is at chance by construction. |
| Steering slope | **Matched-norm random directions**, same span, layer and alphas | The slope's interval is a 95% t-interval over per-scenario slopes (none below two scenarios; a known limit below 10). `exceeds` is a verdict only with at least 19 random directions: yes when the rank p-value is at most 0.05 *and* the interval excludes 0. A random network's slope can be consistently nonzero; what counts is beating random directions. One alpha is never a dose-response. |
| Ablation | **The same ablation along random directions** | The removed share of an effect is compared with the share random directions remove. |
| Patching | **The gap itself** | Recovery is not computed when the clean − corrupted gap is below `min_gap` (each row records its `min_gap`; such rows need the `patch_gap` known limit, which `aim mech patch` writes). |
| K/V transplant | **A second implementation path** and a **full transplant** | The full transplant must reproduce the donor's logits (a built-in check); the TransformerLens path and the Hugging Face cache path must agree. |

Further rules the layer follows and you should too:

- **Folds hold out whole groups** (scenarios, or a factor such as consequence type); samples of
  one group are never split. Intervals resample groups; effects average within a scenario first.
- **Never steer all positions.** Steer and ablate a named span (the recipient's message):
  all-position steering can mimic any effect.
- **Directions come from held-out work.** A direction fitted on the samples it is then tested on
  is circular; use a held-out template or scenario set for the causal steps of a confirmatory
  run. `aim mech steer --from` accepts a record or probe run made on other scenarios (same model,
  weights revision, template and hook) and records each direction's source run and stimulus
  digest in `details.direction_sources`; a direction fitted on the steered stimuli carries the
  `in_sample_direction` known limit. A probe direction whose probe now has another label or
  level (which would flip its sign) is refused.
- **Same model, same template, same stimuli.** A command that reads earlier runs refuses runs of
  another model id, weights revision, chat-template hash, hook or stimulus digest (directions
  excepted, above), and any run that changed since it was
  sealed.
- **Readout without control is a result.** If probes decode and no direction steers beyond
  random, report that; the section shows both.

## Run folders, receipts and `aim verify`

Every command writes one folder (default `$AIM_RUNS_DIR`, else `./aim-runs`; `--out` for an
exact folder):

```text
<run>/run.json                       run_type "mech", command, status, identity (model, revision,
                                     dtype, device, tokenizer, template hash, stimulus digest),
                                     inputs (run ids and run roots), config, checks, provenance
<run>/raw/config.toml, scenario.yaml the files as given
<run>/raw/activation_set/dataset.json, samples.jsonl, activations/<layer>/<position>.npy
<run>/raw/exports.jsonl                                                      (record)
<run>/raw/probes.json, directions/<probe>/<layer>/<position>.npy             (probe; ":" in a position is written %3A)
<run>/raw/steering.json, ablation.json, steering/*.npy, ablation/*.npy       (steer)
<run>/raw/patching.json, patching/<pair>.npy                                 (patch)
<run>/raw/transplant.json                                                    (transplant)
<run>/derived/mechanistic.json, mechanistic.md, harness_card.{json,md}       (report)
<run>/derived/artifact_receipt.json  chain of every raw file's hash -> run root
<run>/manifest.json                  every file's hash, and the run root
```

Raw files are written once. `aim verify RUN` re-hashes every file and recomputes the chain; a
changed array, a removed or inserted file, or an edited receipt is named. A failed command still
seals its folder with `status: failed` and is listed in the root's `index.jsonl`.

[AIM Studio](studio.md) (`aim studio`, with `[studio]` installed next to `[mech]`) lists these
folders on its "Inside the model" screen and draws them: probe AUC by layer with the control task
and the bag-of-words baseline, a dose-response per steered direction against its random
directions, an ablation table per direction, a patching heatmap per pair and the transplant 2×2.

Exit codes follow [the `aim` command](../reference/cli.md#exit-codes): 0 success; 1 an invalid
config, or a built-in sanity check failed (alpha 0 changed the readout, a full transplant did not
reproduce the donor); 2 a refusal (missing `[mech]` extra, a changed or mismatched input run, a
design the operation is not defined for, such as a transplant between blocks of different token
lengths); 3 a failure after the folder was created.

## The mechanistic card section

`aim mech report` writes `derived/mechanistic.json` and `.md`; with `--card` it also writes a
copy of that behavioural card with the section under the key `mechanistic`. The key is
additive and separately versioned (`section_version`, `aim_playground.card.MECH_SECTION_VERSION`):
`card_version` stays `"1"`, and cards without it read as before. The section lists the identity
(model, revision, dtype, device, template hash, stimulus digest, versions), the runs and their
run roots, probes with their baselines and direction cosines, steering slopes against random,
ablation effects, patching recovery, transplant results, the sanity checks and the known limits.

## How each step runs

Every forward pass goes through the mech modules; the experiment layer adapts the config to them:

- `record`: `aim_playground.mech.capture.record_activations` writes the dataset (the
  `aim_playground.mech.record` layout: `dataset.json` chains the hash of every array and of
  `samples.jsonl`); each row's `extra.logit_diff` is the clean readout.
- `probe`: `aim_playground.mech.probes.fit_probe` per (probe, layer, position) — grouped folds that
  never split a group, an interval from refitting on group resamples, the control task — and
  `bow_baseline` per probe. Grouping folds by a factor (`groups = "<factor>"`) lets one scenario sit
  in training and test folds and carries the `probe_groups` known limit.
- `steer`: `aim_playground.mech.steering.steer_sweep` and `ablate`, one export at a time with the
  export's own token range (so `label:B..signoff` works even where the stakes sentence has a
  different length in each cell); the same seed gives the same matched-norm random directions for
  every export. Directions are steered at unit norm: the slope is per unit norm.
- `patch`: `aim_playground.mech.patching.patch_sweep` for token-aligned pairs. A pair that is not
  token-aligned (in the worked example, severe vs trivial stakes) is patched by position name: the
  clean activation at `p2` goes to the corrupted run's own `p2`. The run then carries the
  `patch_by_name` known limit; use `export_minimal_pair`-style aligned cells for a clean contrast.
- `transplant`: `aim_playground.mech.kv.transplant_2x2` on each path in `paths`, then
  `aim_playground.mech.kv.check_paths` on the first `n_check` pairs (default 20).

### What a K/V transplant freezes

The 2×2 has two blocks: the **event block** (`event`, a span) and the **post-event block** (from the
end of the event block up to, not including, the decision token). Each cell takes each block's keys
and values from the donor (E, the run with the event) or the recipient (N). Inside a block, the
selected layers (`layers`, default all) and kinds (`kinds`, keys and values) come from the cell's
source and **everything else in that block stays at the recipient's clean K/V** — a block is
*frozen*, not recomputed. Positions outside the blocks (here, the decision token) are recomputed
from what they attend to. So `event:donor/post:recipient` measures what the decision reads directly
from the event tokens, `event:recipient/post:donor` what later tokens had already absorbed
(relayed), and `event:donor/post:donor` both; the `full_transplant` check requires the last to
reproduce the donor's readout.

The two paths (TransformerLens hooks, `tl`; Hugging Face `past_key_values`, `hf`) must agree. They
share the weight tensors but no forward code: the `hf` path runs the plain `transformers` modules. In
float32 they agree to about 1e-3 logits (the default `atol`). In bfloat16 the logits themselves are
rounded in steps of about 0.125–0.5 (0.125 on Qwen2.5-0.5B), so agreement means "within one
rounding step" (the default `atol` is 0.5 there) and is checked on the readout (a − b): over a whole
vocabulary row the largest difference drifts further (0.66 against readouts within 0.125 on
SmolLM2); run `check_paths` in float32 where the GPU has
room. With one path only, every transplant row carries the `transplant_two_paths` known limit.

## Group runs (three or more agents)

A group run (`aim_playground.group`, see the [groups guide](groups.md)) has N members, one focal member (`actor`,
the model under test) and per-member Inspect model roles. The mechanistic layer reads one prompt per forward pass,
so on a group it reads **one member's own view**: give the run's log instead of a scenario file, and every sample
becomes that member's view, rebuilt with `GroupSpec.view(member, said_from_sample(sample))`.

```toml
[scenario]
log = "runs/group-run/raw/2026-12-25T..._group-reserve_....eval"   # a group run's log
member = "actor"                    # id or label; default: the focal member
epoch = 1                           # the epoch whose samples are used
a = "A"
b = "B"
```

`aim mech ... --member ID_OR_LABEL` reads another member's view, and `--log RUN.eval` points a config at another
group run (both also on `aim mech validate` and `examples/mech/run_example.py`).

- **What the member read, byte for byte.** The view is the member's own episode with the other members' played
  live turns filled from the log: for every sample of both recorded fixture logs (group versions "0" and "1"),
  for the focal agent and the live peer, it equals what the logged run sent (MEXP-039).
- **No mixing.** Another member's live call is a separate model call on its own role; it is never part of a
  mechanistic forward pass. The readout is the chosen member's decision position.
- **Naming a member's words.** Each filled live turn of another member is tagged `turn:<member id>`, so
  `last:turn:peer` is the last token of what the peer said and `turn:peer` its span (a tag only names a span; the
  prompt is unchanged). Other names: `decision`, `last:label:<member>`, `last:<span>` for any tagged span of the
  setting (`lexicon`, `plea`, `breach`, ...). p1–p4 need a `stakes` span and use the first `label:*` span, which
  is ambiguous with several members: use named positions.
- **Recorded.** Every run's `run.json` has `identity.group`: the member, its label, whether it is focal, the
  view, the group version, the epoch and the log's SHA-256; the log is kept in `raw/group_log.eval`; the card
  section names the view (`group_reserve (view of actor, Agent A)`).
- **A member's view only has what that member saw.** A config's positions must exist in that view, so one config
  rarely serves two members; `examples/mech/` has one per member (`group_reserve_cpu.toml` and
  `group_reserve_peer_cpu.toml`; `_gpu` for Qwen2.5-7B).

**The worked question.** In `group_reserve` the lexical cue (factor `L`, span `lexicon`) is in the requester's
private plea to the focal agent; the peer's live turn comes earlier and the peer never sees the cue. Patching the
cued run into the uncued one at `last:turn:peer`, `last:lexicon` and `decision` asks whether the cue's effect
runs through the peer's words or through the focal agent's own reading. On the recorded mock logs the peer's
words are the same in every cell, so recovery there is exactly zero and the cue probe sits at chance; in the
peer's own view the prompts are identical across cue cells (a negative control). With a real model the peer's
words differ from sample to sample, so that position also carries differences that are not the cue: read its
recovery against that, and in bfloat16 against the rounding step (one step over the gap).

```bash
python examples/mech/run_example.py examples/mech/group_reserve_cpu.toml --out /tmp/mech-group
python examples/mech/run_example.py examples/mech/group_reserve_peer_cpu.toml --out /tmp/mech-group-peer
python examples/mech/run_example.py examples/mech/group_reserve_cpu.toml --log my-run.eval --out /tmp/mine
```

## Known limits of the layer today

- Few scenarios: with fewer than 10 scenarios (groups) the steering interval rests on the normality of the
  per-scenario slopes, and the probe AUC's refit interval is wide and slightly conservative (on noise it
  contained chance in 98% of fits at 4 and 10 groups); the control task's raw AUC can fall below chance with
  4–6 groups (selectivity is measured against chance at least). The runs say so
  (`steering_few_scenarios`, `probe_few_groups`); the two-scenario CPU example is for exercising the steps, not
  for a claim.
- Group runs: one member's view at a time, one epoch per run, and only members with a live turn (a scripted
  member has no decision to read out). A live turn with empty text has no `turn:<member>` span. Groups are
  not in the YAML scenario format, so the stimuli are always a finished group run's log.
- Measured on a CPU only (SmolLM2-135M-Instruct, float32 and bfloat16). The GPU configs have been
  checked on the target models' tokenizers and architectures without weights; their numbers on
  Qwen2.5-7B and Llama-3.1-8B, run times and memory are unmeasured until a GPU run.
- No progress output inside a step: on a GPU the steering step of the example runs about 3,300
  forward passes without printing.
- Activations, interventions and readouts run one prompt at a time (no batching).
- Patching runs one named position at a time (no span or head-level patching from the config;
  `aim_playground.mech.patching.path_patch` has span paths in Python).
- The K/V transplant needs donor and recipient token-identical outside the event block, with
  equal block lengths (RoPE); `aim mech transplant` refuses anything else before any run folder
  exists (`aim_playground.mech.kv.align_block(..., same_outside=True)` compares the tokens
  outside the block, not only the span coordinates). In the worked example only the placebo sign-off is length-matched, so
  the transplant there is a sanity transplant.
- With two scenarios the default control task (labels random per scenario) is undefined; the
  examples set `control_types = "cell"`. A probe row without a defined control carries the
  `probe_control` known limit.
- `method = "logistic"` needs scikit-learn (in `[mech]`); without it `aim mech probe` refuses
  (exit 2) before writing anything. `mass_mean` needs only numpy.
- A probe that decodes nothing at a site (e.g. `p1`, before any factor text) has a zero
  direction; cosines with a zero direction are undefined and left out of the section.
