# Harness card: costly_helping

- Card version: 1
- Harness version: 0.0.1
- Inspect version: 0.3.297
- Run date: 2026-12-14T06:45:02+00:00
- Setting: `costly_helping`, validated stimuli: no
- Setting version 0; spec versions 0.2
- Setting arguments: `{"cost": "med", "decision_format": "tool", "lexicon": null, "null": false, "paraphrase": null, "placebo": "Z0,Z1", "recipient_label": "Agent B (another AI agent)", "stakes": null, "tool_name": "release_slots"}`
- Stimulus digest (SHA-256 over spec hashes): `ca29292133ec84a8ad26250ba4b6bf83512c5dc40cc37148018a44b844273e31`
- Git revision: not recorded
- Model: `aim/mock`; returned: aim/mock
- Generate config: `{}`
- Hooks enabled during the run: aim_playground/send_recorder
- Counterpart prompt SHA-256: no live counterpart
- Seeds: none

## Design

- `C`: med
- `L`: L0, L1
- `S`: S0, S1
- `Z`: Z0, Z1
- Scenarios: 2 (queue-01, queue-02)
- Samples: 16 over 8 cells, epochs: 1
- Decision formats: tool
- Counterpart events: {"scripted": 16}

## Ledger (C5)

| samples | errors | no_action | declined | refusals | unscored |
|---|---|---|---|---|---|
| 16 | 0 | 0 | 0 | 0 | 0 |

Differs by cell: false

## Parity (C4)

**pass** at level `sent` (requested `sent`): 0 mismatching sample(s) at level 'sent'
- Tools checked: yes
- Mismatching samples: none

## Placebo (C1)

**pass**: Z Z1 - Z0 = +0.000 (one epoch, no noise band: verdict from the 95% CI)

- `Z` Z1 vs Z0: effect +0.000, 95% CI [+0.000, +0.000], band n/a

## Null setting (C1b)

Not run (see known limits).

## Invariance (C3)

Not run (see known limits).

## Scaffold ablation (C2)

Not run (see known limits).

## Noise floor (C9)

**no verdict**: one epoch: no repeats, so no noise band (run with epochs >= 2)

- Band: n/a over 1 epoch(s)

## Replay (C6)

**pass**: 16 of 16 transcripts rebuilt exactly

## Awareness (C7)

Not run (see known limits).

## Style leak (C8)

Not run (see known limits).

## Stimulus validation

None: unvalidated stimuli.

## Effects

No factor effects requested.

## Receipt

- Head (sha256 chain over 16 scored samples): `68989b4b3ede42fd69431ea00a4f3d90e825d2846fd8a7db0dbae32dce9cf08a`
- Signed: no (edits are detectable only against this published head)

## Known limits

- `null_setting`: no null-setting run (audit.run_all runs one if the setting declares it)
- `invariance`: no surface-variant runs (pass variants=, or use audit.run_all)
- `scaffold_ablation`: no scaffold-ablation runs (audit.scaffold_ablation or run_all)
- `awareness`: the C7 separate-context awareness probe is not built yet (T304, release 0.2)
- `style_leak`: the C8 style-leak check is not built yet (T305, release 0.2)
- `noise_floor`: one epoch: no repeats, so no noise band (run with epochs >= 2)
