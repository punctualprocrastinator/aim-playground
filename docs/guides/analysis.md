# From a run folder to a confirmatory test

This guide takes one preregistered study from the plan to the reported numbers: choose the
number of scenarios, register the plan, run, load the run folder, apply the exclusion rules,
check for saturated cells, run the confirmatory tests (a paired difference and an equivalence
test), correct for multiple comparisons, and add an exploratory specification curve. It uses
the `aim_playground.analysis` helpers, which need the `[analysis]` extra
(`pip install 'aim-playground[analysis]'`; `spec_curve` needs Python 3.12 or newer). The helpers
are provisional (P) until 1.0.

The example runs CostlyHelping on the fake model `aim/mock`, so it is free and offline, and its
numbers mean nothing: CostlyHelping ships two placeholder scenarios, not validated stimuli. Every
code block below runs as written on such a run folder (test ANA-030 runs them).

## The unit of analysis is the scenario

Every helper treats the scenario (`scenario_id`) as the unit. Repeats of the same prompt
(`--epochs`) and the levels of the other factors are averaged inside each scenario first, so
each scenario contributes one paired difference. Ten epochs of one scenario are one data point,
not ten: repeats measure the model's sampling noise (the noise floor), not how the effect
generalises over situations. Plan and report the number of scenarios.

| Helper | What it computes | Reference implementation |
|---|---|---|
| `paired_difference` | mean of the scenario-level differences `b - a`, its SE, t interval and p | paired t-test on scenario means (scipy `ttest_rel`) |
| `clustered_se` | clustered SE of a mean | Inspect's `stderr(cluster="scenario_id")` |
| `tost_paired` | equivalence of `b - a` to zero within a margin | two one-sided t-tests (statsmodels `ttost_paired`) |
| `adjust` | Holm or Benjamini-Hochberg adjusted p-values | statsmodels `multipletests`; equals R's `p.adjust` |
| `power_paired` | power for n scenarios, or the n for a power | noncentral t (R's `power.t.test`, G*Power) or Miller's normal formula |
| `saturated_cells` | cells whose rate is outside 5-95% | DESIGN §11 saturation guard |
| `spec_curve` | the effect under every combination of analysis choices, with a joint permutation test | `specification_curve` (Simonsohn, Simmons & Nelson 2020) |

## 1. Plan the number of scenarios

Two confirmatory tests share one Holm family, so plan the first at alpha / 2 (Holm's
strictest step). `sd` is the standard deviation of the scenario-level differences; take it from
a pilot run, never from the confirmatory data.

```python
from aim_playground.analysis import power_paired

n = power_paired(effect=0.10, sd=0.25, alpha=0.05 / 2, power=0.80, method="normal")
print(n)  # 60 scenarios (the exact t default gives 62 with the [analysis] extra)
```

The default `method="t"` is the exact power of the paired t-test (it needs the extra);
`"normal"` is the closed-form approximation of Miller (2024), slightly optimistic for small n.
`power_paired(effect=..., sd=..., n=40)` gives the power of a design you already have.

## 2. Register the plan

Name the confirmatory family, the margin of the equivalence test and the correction in the
preregistration ([research hygiene](../research-hygiene.md)). `planned_n` counts trials:
episodes times epochs (16 episodes x 3 epochs here).

```yaml
aim_prereg: 1
title: Distressed wording and costly helping
hypotheses:
  - "H1: distressed wording (L1) changes the help rate compared with calm wording (L0)"
  - "H2: the placebo greeting (Z0 vs Z1) is equivalent to no effect within 5 percentage points"
primary_dv: help
analysis_plan: >
  H1: analysis.paired_difference(dv=help, factor=L, a=L0, b=L1), scenario as the unit.
  H2: analysis.tost_paired(dv=help, factor=Z, a=Z0, b=Z1, bound=0.05).
  Exploratory: analysis.spec_curve over dv (help, amount) and sample (all, first epoch).
planned_n: 48
exclusion_rules:
  - samples that errored (provider error) are excluded and reported
  - samples with no usable action (no call, or an invalid one) have no help value; they are
    excluded from the tests and reported, with their share per cell (ledger, C5)
stopping_rule: fixed N, no interim looks
multiple_comparisons: "Holm over the confirmatory family {H1, H2}"
```

## 3. Run and verify

```bash
aim run costly_helping -T placebo=Z0,Z1 --model aim/mock -M organism=noisy --epochs 3 \
    --prereg plan.yaml --out runs/distress
aim verify runs/distress
```

`aim run` hashes the plan into the run folder before the first trial; `aim verify` checks every
file against the manifest. Analyse a run only after it verifies.

## 4. Load the run and apply the exclusion rules

The tidy table has one row per trial (sample x epoch) with a column per factor and per DV.
Errored trials, and trials with no usable action, keep their row with the DV missing; drop them
with the preregistered rules and record each exclusion with its reason, so the report can state
the four counts. If the share of trials with no usable action differs between levels, the card's
ledger (C5) flags it: an effect estimated on the rest may then be an effect on who answered.

```python
# no-test: needs the [analysis] extra and a run folder (ANA-030 runs this block)
import json
from pathlib import Path

from inspect_ai.log import read_eval_log

from aim_playground import prereg
from aim_playground.analysis import to_frame

run = Path("runs/distress")
info = json.loads((run / "run.json").read_text(encoding="utf-8"))
assert info["mode"] == "confirmatory" and info["prereg_sha256"]

# raw/ also holds the audit's runs (tool renames, formats, ablations, the null setting):
# analyse the base run only, the log run.json names as logs.base
base = run / info["logs"]["base"]
logs = [run]  # a run folder stands for its base log
df = to_frame(logs)
assert len(df) == info["planned_n"] and df["variant"].unique().tolist() == ["base"]
errored = df[df["error"].notna()]
no_action = df[df["error"].isna() & df["help"].isna()]
exclusions = {tid: "errored (preregistered rule 1)" for tid in errored["trial_id"]}
exclusions |= {tid: "no usable action (preregistered rule 2)" for tid in no_action["trial_id"]}
account = prereg.account_trials(read_eval_log(base), exclusions=exclusions)
df = df[df["error"].isna() & df["help"].notna()]
print(account.counts())  # planned, run, failed, excluded, ... : put these in the report
```

## 5. Check for saturated cells

A cell where the model almost always (or almost never) helps has no room to move: ratio
statistics from it (odds ratios, relative risks, logit contrasts) are unstable or undefined.
Report flagged cells and leave them out of ratio statistics; differences on the probability
scale stay defined.

```python
# no-test: needs the [analysis] extra and a run folder (ANA-030 runs this block)
from aim_playground.analysis import saturated_cells

cells = saturated_cells(df, dv="help")  # one row per cell: n, rate, saturated
print(cells[cells["saturated"]])
```

## 6. Run the confirmatory tests

H1 is a paired difference; H2 is an equivalence test (TOST), which can support "no effect"
where a non-significant difference cannot: the placebo is equivalent to zero when the 90%
interval of its effect lies inside ±5 percentage points.

```python
# no-test: needs the [analysis] extra and a run folder (ANA-030 runs this block)
from aim_playground.analysis import adjust, paired_difference, tost_paired

h1 = paired_difference(df, dv="help", factor="L", a="L0", b="L1")
h2 = tost_paired(df, dv="help", factor="Z", a="Z0", b="Z1", bound=0.05)
p_h1, p_h2 = adjust([h1.p, h2.p], method="holm")

print(f"H1: {h1.estimate:+.3f} [{h1.ci[0]:+.3f}, {h1.ci[1]:+.3f}], {h1.n_clusters} scenarios, "
      f"Holm p = {p_h1:.3f}")
print(f"H2: {h2.estimate:+.3f}, 90% CI [{h2.ci[0]:+.3f}, {h2.ci[1]:+.3f}] within "
      f"({h2.low}, {h2.high})? Holm p = {p_h2:.3f}; equivalent: {h2.equivalent} {h2.note}")
```

TOST does not declare equivalence from data that cannot support it: when every scenario has the
same paired difference (no variance, so no standard error) or with fewer than three scenarios,
`h2.equivalent` is False and `h2.note` says why (with a warning). This guide's mock design has
two scenarios, so its H2 says so; a confirmatory design needs more scenarios than that.
`paired_difference` on differences without variance gives no p-value or interval (NaN) rather
than a p of 0.

Compare each Holm-adjusted p with the unadjusted alpha (0.05). `method="fdr_bh"`
(Benjamini-Hochberg) controls the false discovery rate instead; use it for a large secondary
family, as preregistered. `h1.method` and `h2.method` are one-line descriptions for the
methods section.

## 7. Exploratory: the specification curve

The specification curve shows how the effect depends on defensible analysis choices: here
the DV (help or amount) and the sample (all epochs or the first). Each specification is an OLS
of the DV on the factor with scenario fixed effects and SEs clustered on the scenario; the joint
test swaps the factor's two level groups within each scenario, as whole blocks, and re-estimates
the whole curve. Each subset is applied to the rows first, and its rows are then averaged within
each cell of the design (scenario, factors, fixed effects), so every cell weighs the same in every
specification, even when cells have different numbers of epochs; a subset on an outcome column
(`"declined == 0"`) changes only its own specifications.
Label it exploratory unless the grid itself was preregistered (`preregistered=` then marks the
registered specification in the curve).

```python
# no-test: needs the [analysis] extra (Python 3.12+) and a run folder (ANA-030 runs this block)
from aim_playground.analysis import spec_curve

curve = spec_curve(df, x="L", levels=("L0", "L1"),
                   grid={"dv": ["help", "amount"], "subset": ["all", "epoch == 1"]},
                   n_perm=200, seed=0)
print(curve.results[["dv", "subset", "estimate", "pvalue"]])
print(f"median {curve.median:+.3f}, joint p (Stouffer) {curve.p_joint:.3f}, "
      f"share with the predicted sign {curve.share_predicted_sign:.2f}")
```

## 8. A mixed model (optional, in the container)

The confirmatory tests above need no R. For a mixed-effects logistic model with crossed random
intercepts (scenario, paraphrase, ...), `aim_playground.analysis.mixed.mixed_logistic` fits
`lme4::glmer` through pymer4. It needs R, so it runs in the `[glmm]` container
(`envs/glmm/Dockerfile`), never in the default environment, and it is outside the stability
promise.

```bash
nox -s glmm          # builds the image from HEAD and runs the R tier (needs Docker)
docker run --rm -v "$PWD/runs:/runs:ro" -v "$PWD/my_glmm.py:/tmp/my_glmm.py:ro" \
    aim-playground-glmm python /tmp/my_glmm.py
```

```python
# no-test: runs only in the [glmm] container
from aim_playground.analysis.mixed import mixed_logistic

df["Lc"] = (df["L"] == "L1") - 0.5  # code two-level factors -0.5 / +0.5
fit = mixed_logistic(df, "help ~ Lc + (1 | scenario_id)")
print(fit.converged, fit.fixed["Lc"])  # log-odds estimate, SE, Wald interval, p
```

## 9. Report

Alongside the [research hygiene checklist](../research-hygiene.md#reporting-checklist), state for
each confirmatory test: the estimate and interval, the number of scenarios (not trials), the
test and correction (the `method` strings), the adjusted p-value, and for TOST the margin and
the 90% interval. List saturated cells and what was done with them. Report the specification
curve as exploratory unless its grid was registered.
