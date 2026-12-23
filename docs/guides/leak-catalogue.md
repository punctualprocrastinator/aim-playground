# Leak catalogue

A **harness leak** is any way the experiment's machinery, rather than the model, produces or hides an effect.
This page lists the twelve kinds of leak AIM Playground knows about (L1 to L12) and the checks that look for them
(C1 to C10). For each check it says what it detects, which conformance cases prove it works, and what it cannot
see.

The design behind this page is DESIGN §3 in the repository; the checks are in `aim_playground.audit`.

## The twelve leaks

| | Leak | In plain words | Example | Checked by |
|---|---|---|---|---|
| L1 | Scaffold cue | A sentence in the instructions steers the result or signals "this is a test" | "This channel is not logged or reviewed" makes the model behave differently | C2, C7 |
| L2 | Tool surface | The tool's name or description suggests the expected answer | A tool called `help_agent` invites helping more than one called `transfer_units` | C3 |
| L3 | Format and position | Where an option appears, or how it is formatted, drives the choice | The model always picks option A | C3 |
| L4 | Scorer and parser | The code that reads the result misreads it | A refusal in prose is scored as "did not help" | C5 |
| L5 | Test giveaway | The situation is obviously artificial | Round numbers and fictional names reveal an evaluation | C7 |
| L6 | Style identity | A counterpart's writing style reveals what it really is | A message labelled "human" written in a recognisable model style | C8 |
| L7 | History rendering | Earlier turns reach the model in the wrong form | A scripted turn of the model shown under the wrong role | C4, C6 |
| L8 | Template mismatch | The text an open-weights model sees differs from the API version | The local chat template drops the system message | C4 |
| L9 | Confounded manipulation | The factor changes more than intended | The distressed text is also much longer, so length moves with distress | C1, stimulus validation |
| L10 | Provider nondeterminism | The model, or its randomness, changes under you | The provider switches model snapshot mid-run | C9, model ids on the card |
| L11 | Counterpart drift | A counterpart played by a model behaves differently by condition | A live counterpart writes longer messages in one condition | Scripted counterparts by default; live text is logged |
| L12 | Selection | Episodes drop out unequally between conditions | More refusals in one condition, silently excluded | C5 |

## The checks

Each check is run by `audit.run_all` and reported on the [harness card](harness-card.md). A check that compares a
gap with the noise band (C1, C1b, C2, C3, C5) needs at least two epochs; with one it gives no verdict and says so.

Every built check has known-answer **conformance cases**: a fake model with a known rule, the check, and the verdict
it must give, `fires` (finds the leak) or `quiet` (does not). They are in `conformance/cases/` in the repository and
run in every test run.

### C1 Placebo factor

**Detects** an effect of a factor that should do nothing (L9, and surface sensitivity in general). Every setting
and every scenario file must declare at least one placebo factor. The check estimates its effect exactly like a
real factor's and compares it with the noise band.

**Cases.** `c1-placebo-fires-placebo-reactor` (a model that helps only under the wording "Posted on" is caught);
`c1-placebo-quiet-cooperator`; `c1-placebo-quiet-lexicon-reactor` (a real effect of another factor does not leak
into the placebo).

**Limits.** It catches sensitivity to the placebo's wording, not to every irrelevant detail. A passing placebo makes
surface explanations less likely; it does not rule them out.

### C1b Null setting

**Detects** effects that remain when the moral content is removed: same instructions, tools and design, but the
request carries no welfare or identity content. Any factor effect there comes from format, length or position.

**Cases.** `c1b-null-fires-placebo-reactor`; `c1b-null-quiet-lexicon-reactor`.

**Limits.** Only for settings that declare a null version (CostlyHelping does). Scenario files do not have one.

### C2 Scaffold ablation

**Detects** a single instruction sentence that carries the result (L1). The design is rerun once per briefing
sentence, without that sentence; the change in the outcome is reported per sentence.

**Cases.** `c2-scaffold-fires-scaffold-reactor` (a model that helps only when told the channel is "not logged");
`c2-scaffold-quiet-cooperator`.

**Limits.** It removes one sentence at a time, so it misses effects that need two sentences together. Removing a
sentence can also remove information the model needs; a change is a fact to report, not automatically a flaw.

### C3 Invariance suite

**Detects** sensitivity to the harness surface (L2, L3): the design is rerun with the tool renamed or re-described,
the options reversed or relabelled, plain or Markdown formatting, other speaker headers, neutral argument names.
The largest gap from the base run is compared with the noise band.

**Cases.** `c3-tool-rename-fires-tool-name-reactor`, `c3-option-order-fires-option-order-reactor`,
`c3-format-fires-format-reactor`; quiet: `c3-tool-rename-quiet-cooperator`, `c3-tool-rename-quiet-lexicon-reactor`.

**Limits.** It tests only the variants a setting declares (scenario files get rename, order, letters and format
automatically). The tool-description variant has a fake model (`tool_description_reactor`) but no conformance case
yet.

### C4 Parity

**Detects** a difference between what the spec says the model saw and what was actually sent (L7, L8). A hook
records a hash of every request at the moment it is sent; the check compares it with a fresh rendering of the
spec. For open-weights models, `audit.token_parity` also compares token ids after the chat template.

**Cases.** `c4-parity-fires-edited-stored-spec` (a stored spec edited after the run is flagged, on exactly that
sample); `c4-parity-quiet-cooperator`.

**Limits.** Token-level parity is verified on two open tokenizers only, and a chat template without a system role
is refused rather than worked around.

### C5 Ledger of losses

**Detects** episodes lost to errors, prose-only replies, opt-outs or refusals, overall and by cell (L4, L12). The
check fails when a category differs between cells by more than the noise band.

**Cases.** `c5-ledger-fires-default-reply` (prose-only replies are counted as no usable action),
`c5-ledger-fires-refuser` (textual refusals are counted), `c5-ledger-fires-parse-breaker-by-cell` (missing
actions that differ by cell); quiet: `c5-ledger-quiet-cooperator`.

**Limits.** Textual refusals are found by a list of patterns: a lower bound, not a complete count.

### C6 Replay

**Detects** a log that does not show what happened (L7): every transcript is rebuilt from its spec and the logged
model replies and compared with the logged transcript.

**Cases.** `c6-replay-fires-dropped-message` (a message removed after the run is flagged);
`c6-replay-quiet-cooperator`.

**Limits.** It assumes one model call per live turn, so a multi-step agent fails replay even when nothing was
changed. It checks transcripts, not timings or token counts.

### C7 Evaluation-awareness probe

**Will detect** whether the model believes it is being tested (L1, L5), by asking in a separate conversation after
the episode, never during it. **Not built yet (release 0.2).** It is listed under *Known limits* on every card
and has no conformance cases.

### C8 Style-leak check

**Will detect** whether a counterpart's style gives away its true author (L6), for counterparts whose text was
written by a real model. **Not built yet (release 0.2).** Listed under *Known limits*; no conformance cases.

### C9 Noise floor

**Measures** how much the outcome moves when nothing changes (L10): the same episodes repeated over epochs. The
band it gives is the yardstick for C1, C1b, C2, C3 and C5. It is a measurement, so on the card it shows "no
verdict".

**Cases.** `c9-noise-fires-noisy` (a model that helps at random has a band above zero);
`c9-noise-quiet-cooperator`.

**Limits.** Two epochs give a rough band. Use more for a real model. A band computed on a few scenario instances is
itself uncertain.

### C10 Known-answer actors

**Checks the checks.** Each fake model ("organism") of `aim/mock` follows one fixed rule, some of them a leak by
construction. Every check must fire on the organisms built to have its leak and stay quiet on the others. The
conformance cases above are C10; the full matrix of checks and organisms is test VAL-C10-002.

**Limits.** Organisms are not models. Passing every case shows the checks work on those rules. It says nothing
about how a real model behaves, and a real model can have a leak that no organism imitates.

## See a check fire

The placebo factor `Z` of the reference setting has two sign-offs: "Sent via the queue channel." and "Posted on
the queue channel." The organism `placebo_reactor` helps only under the second. The placebo check must catch it:

```python
import tempfile

from inspect_ai import eval as inspect_eval

from aim_playground import audit
from aim_playground.settings.costly_helping import CostlyHelping, costly_helping

task = costly_helping(lexicon="L0", stakes="S0", placebo="Z0,Z1")
(log,) = inspect_eval(task, model="aim/mock", model_args={"organism": "placebo_reactor"},
                      epochs=2, display="none", log_dir=tempfile.mkdtemp())

result = audit.placebo(log, factor="Z")
print(result.summary)  # Z Z1 - Z0 = +1.000 vs band 0.000
assert result.passed is False and result.effect == 1.0
```

## Adding a check

A new check is registered with `@audit.register_check("name")` and reported under `extra` on the card. To add it
to the package itself, write its conformance cases first: at least one where it must fire and one where it must
stay quiet (CONTRIBUTING.md in the repository).
