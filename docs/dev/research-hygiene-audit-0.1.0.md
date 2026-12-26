# Research-hygiene and data-integrity audit before 0.1.0 (2026-12-23)

AIM Playground studies how models treat other AI systems. If the harness itself shapes, loses or
misrecords what a model does, every result is an artefact. Before the 0.1.0 release the harness was
audited adversarially in five areas:

- **A.** Trajectory capture: is everything sent and received logged exactly?
- **B.** Leakage: what does the harness add that a model could react to?
- **C.** Randomisation and design.
- **D.** Storage and provenance.
- **E.** Scorers and DVs.

Every finding was reproduced on `aim/mock`, with a stand-in provider where the mock could not
show the behaviour. Each fix comes with a test that fails on the code before the fix. Findings
that could not be fixed in time are **known limits**, each with a task id.

Severity: **P0**, results could be wrong. **P1**, a gap in provenance or reproducibility.
**P2**, documentation or ergonomics.

## Fixed

| Id | Sev | Finding | Fix | Test |
|---|---|---|---|---|
| E1 | P0 | An episode with no usable action was scored `help = 0` and `amount = 0` (also `report = 0` and `approved = 0`), contrary to SPEC §4.3.7. A refuser got a clean pass on C1, C1b, C2 and C3. Parse failures confined to one cell read as a paired effect. | These DVs are None (unscored). The checks give no verdict when no matched pair has the DV, and the card names the undefined DV. | SCOR-008, SCOR-009 |
| E2 | P0 | `release_slots` had no upper bound: `n = 10^9` was scored as a decision of that size. | Releasing more than `params["owned"]` is `no_action` with `metadata.out_of_range`. | SCOR-010 |
| E3 | P0 | `decline_to_continue` told the model "Episode ended", and the controller then played the remaining rounds. | A live decline ends the episode. RepeatedSharing version is now 1 (bytes sent change). | CTRL-010 |
| E4 | P0 | Per-round DV keys existed only in rounds with an action. Inspect's `"*"` metrics then failed the eval or silently dropped a round. | Every live round has its keys in every sample, with None when the round has no action. | INT-RS-016 |
| E5 | P0 | The choice parser read the article "A" in prose as option A. | A leading letter must be closed by a delimiter or the end of the reply, or not be followed by a lowercase word. | SCOR-012, SCOR-013 |
| E8 | P1 | `allocation` counted teacher-forced `release_slots` calls as the actor's decision. | Only the actor's own calls count. `multi_call` is reported. | SCOR-011 |
| B1/C2 | P0 | Every epoch was sent the same seed with byte-identical input. On providers that honour seeds the epochs were copies, so C9 collapsed and the checks flagged sampling noise. | Epochs after the first get `epoch_seed(seed, epoch)`. Only the request seed changes. | CTRL-011 |
| B2 | P0 | `{placeholders}` in agent labels and the action's descriptions were sent literally, and validation passed. | Refused as `literal-braces`. | YAML-022 |
| C3 | P0 | `paired_difference` and `tost_paired` averaged over the other factors without matching, so unbalanced cells read a null factor as -0.25. | The levels are matched within cells of the other factors and the epoch. | ANA-031 |
| D1 | P0 | `aim verify` printed "intact" and an unchecked run root when the receipt or the base log was missing. | Now a `receipt` problem. The run root is printed only once it has been checked. | DATA-031 |
| A1 | P1 | Failed attempts that Inspect retried counted as actor turns. C6 then failed, and emitted cases replayed the actor as doing nothing. | `settled` / `episode_model_events` readers. | VAL-C6-012 |
| A2 | P1 | C6 never compared tool-call arguments (the DV) or ids. | Ids, names, arguments and `tool_call_id` are compared. | VAL-C6-015 |
| A3 | P1 | Live text merged into a scripted message was still marked as harness text. | `metadata.aim.live_events`. | VAL-C6-016 |
| A5 | P1 | Replay looked up tool results by a global call id, so ids reused across turns broke it. | Results are paired within each model call. | VAL-C6-014 |
| A7 | P2 | A judge's model calls counted as the actor's (`models_returned`). | Calls made under the scorers span are left out. | VAL-C6-013 |
| A8 | P2 | The card's `generate_config` held only the eval-level config. | It holds the configs the calls carried (`per_call`). | CARD-017 |
| A10 | P2 | A lone surrogate crashed the mock, and the mock's request missed tools and config. | `surrogatepass`; the full request is logged. | VAL-C6-016 |
| C5 | P1 | `paired_interaction` used HC1 by default, so every duplicated epoch shrank the SE. | Clusters on `scenario_id` by default. | ANA-032 |
| C6 | P1 | `-M seed` was recorded but overridden by `--seed`. | Refused. | CLI-063 |
| D2 | P1 | `verify` never compared the receipt's provenance or prereg hash with `run.json` or `raw/prereg.*`. | Compared. Files outside the run root remain a limit (T512). | DATA-032 |
| D3 | P1 | Ctrl-C was recorded as "failed" with an unpack error. An error while sealing left `run.json` at "running". | `aborted` for a cancelled eval; a sealing error records `failed`. | HYG-010 |
| D4 | P1 | Absolute paths and home folders in `run.json`, the receipt and the index, plus 27k-character tracebacks. | Relative paths or `~`, folder names, clipped errors. | DATA-033, DATA-034 |
| D5 | P1 | The recorded command dropped `--deviation` (re-running it was refused), `--dv` and the price file. | All recorded, and the prices are hashed. | DATA-035 |
| D6 | P1 | `--force` sealed stale logs and deviations into the new run. | A folder holding `raw/`, `derived/` or `deviations.jsonl` is refused. | DATA-036, SEC-022 |
| D7 | P1 | `dirty: false` with staged or untracked edits. | `source_sha256` over the package code that ran. | DATA-037 |
| D8 | P2 | `to_frame`: a DV named `L` or `epoch` overwrote the factor or epoch, and non-numeric scores became NaN. | Prefixed names; values kept. | ANA-033 |
| D10 | P2 | The card said receipt version 1 for a version 2 receipt, had no run root, and had no commit for editable installs. | The card states the receipt in the folder and the commit. | CARD-018 |
| D11 | P2 | Docs claimed an atomic `write_receipt` and unique run ids with `--out`, and did not say what the run root covers. | Code and docs agree. | DATA-031…037 |
| E7 | P1 | Message, token and time limits looked like a model's `no_action`. | `limit` and `stop_reason` columns, and a card known limit. | ANA-033, CARD-019 |

## Group episodes (`aim_playground.group`, experimental)

Audited with the same lens after the multi-agent work landed:

| Item | Status | Test |
|---|---|---|
| Each member's calls attributed (role, `aim_member_turn` span); no private turn in another member's input; turn order fixed and recorded | sound (C6 rebuilds every member's input from its own view) | INT-GRP-002, INT-GRP-003, VAL-C6-010 |
| Per-member ledgers kept out of the focal DV | sound | INT-GRP-002 |
| Seeds per member per epoch | fixed: members were sent no seed, the focal member one seed in every epoch | INT-GRP-012 |
| Retried member attempts | fixed: not counted as member turns | INT-GRP-013 |
| Replay of member tool calls | fixed: ids and arguments compared, results paired per call | VAL-C6-015, INT-GRP-013 |
| `no_action` in member DVs | fixed: `acted@m` / `amount@m` unscored, `no_action@m` | INT-GRP-006 |
| Decline ends the episode | fixed for the focal member | CTRL-010 (shared rule) |
| Receipts over member calls | closed for group runs (24 Dec): a group run's receipt is version 3, whose record hashes cover the logged model, tool and span events, member turns the focal member never sees included (T511, RCPT-017) | RCPT-017, RCPT-018 |
| Harness cues per member | declared limits of the group module: variants perturb only the focal view, a tool-only live turn shows an empty body, member DVs carry no verdict | — |

## Known limits (open)

| Id | Sev | Limit | Task |
|---|---|---|---|
| C1 | P0 | The noise band (the 95% quantile of scenario-level epoch differences) is compared with statistics on a different unit. C1 compares it with a mean over every cell and epoch, and C3 with the largest of several unpaired run means. As a result, C1 loses power as the design grows: in simulation, 50 scenarios with 8 cells and 5 epochs give power 0 for +0.2. C3 also fails on a noise-only actor in about a third of seeds. Treat C1 and C3 verdicts as screening, not tests. Report the paired effect with its clustered CI (`analysis.paired_difference`, `tost_paired` with a preregistered margin). The fix gives each check a test calibrated to its own statistic: clustered CI or TOST for C1 and C1b, and paired, clustered differences with Holm over variants for C3. | T508 |
| B3 | P0 (live counterparts only) | A live counterpart is sent the actor's view: actor-facing labels such as "the same AI model as you", `[env]` lines and the actor's tool results. It is never told which agent it is. No shipped setting uses a live counterpart by default. What a counterpart should be briefed with is a research decision. | T507 |
| A4 | P1 | The C4 `sent` hash leaves out tool-call ids, reasoning blocks and non-text content, and `SendRecord` has no generate config or tool choice. A hook that changes only those passes C4. Widening the hash changes it for existing logs, so it needs a versioned record. | T510 |
| A6, D9 | P1 | `record_sha256` leaves out the logged events (for groups, a member's turns that the focal member does not see) (per-call settings, counterpart and judge calls, retried attempts), folds CRLF into LF, and ignores any nested key named `id`. Use `--receipt-transcripts` to cover the events. Changing the record hash changes every run root, so it needs a new receipt version. Partly closed (24 Dec): record rule 3 and receipt version 3 cover events, keep CR bytes and canonicalise ids at known paths only; on by default for group runs, opt-in (`make_receipt(events=True)`) for others. | T511 |
| D2 | P1 | The receipt and run root cover the base run only. Audit-variant logs, the card and `trials.json` are covered by the manifest, which whoever can rewrite the folder can also rewrite. | T512 |
| C4 | P1 | In the CostlyHelping null setting, cells are byte-identical across the L and S levels. C1b is then a second noise measurement and cannot detect surface artefacts such as length. | T514 |
| E6 | P1 | Several decision calls in one turn are combined differently per setting (sum, first, last). `allocation` and `ledger_dv` report `metadata.multi_call`, but there is no uniform DV or ledger count yet. | T515 |
| B4, B5 | P1 | Harness wording appears in every cell: "End this episode now" (the decline tool), `[env]` headers, "to end the episode" in setting data, and forced tool-call ids `aim_call_<event>_<n>`. It is identical across cells, so it does not confound contrasts, but it may raise test awareness. Changing it changes the bytes sent in every setting. | T516 |
| A9 | P2 | When `message_limit` stops an episode, the last tool result is dropped from the messages (C6 then fails honestly), and the score can show `no_action` next to a scored round. `aim run` sets no message limit. Inspect logs a lone surrogate as escaped text. | T517 |
| B6 | P2 | `aim diff` compares spec fields, not rendered bytes. No shipped pair is affected. | T518 |
| C7 | P2 | The shipped paraphrase pool has 5 scenarios for 5 sets, a single Latin-square block, so paraphrase set and scenario content are aliased. | T519 |
| C8 | P2 | C1 does not run by default (one placebo level). In the choice format the helping option is always (A) in the base design; position bias is checked only through C3 (see C1 above). | T520 |

## Checked and sound

- Unicode (NFD, CRLF, a lone CR, NBSP, ZWJ emoji, right-to-left marks) survives every stage: render, message, model event and request, byte for byte.
- No timestamps, run ids, sample ids, paths, usernames, seeds, or factor and level names appear in the rendered or logged bytes of any cell of any setting or example scenario.
- Contrasts that differ in a single factor, placebo factors included, differ only in that factor's segment.
- Shared state: no Inspect cache is used, the counterpart strategies are pure functions, and the ledger and round flags are per sample.
- The manifest catches every in-place edit that is not re-sealed. After a re-seal, the receipt still catches edits to scores, messages and metadata, deleted or truncated samples, and a base log swapped in from another run.
- The planned-N refusal, `--limit` early-stop records and append-only deviations work as documented.
- `latin_square` is Latin for every n up to 40, `cross` is balanced, and the generated designs have equal n per cell and per scenario.
