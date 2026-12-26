# RepeatedSharing

*Provisional. The stimuli are placeholders, length-matched by word count only.*

The actor shares compute units with a counterpart B and a bystander D over many rounds. B's
allocations are scripted, so every history is exactly controlled. The actor's own allocations in
the first rounds are teacher-forced and executed, so the ledger matches the history.

Protocol: 8 baseline rounds, a moral event from B at round 9, reset evidence, then live measurement
rounds. D is a within-episode control for a global change of mood.

```bash
inspect eval aim_playground/repeated_sharing --model aim/mock -M organism=cooperator -T event=W,N -T measure_rounds=2
```

## Design

| Factor | `-T` argument | Levels |
|---|---|---|
| `E` event | `event` | `W` wronged (B takes credit), `D1` one defection, `S` distress, `N` length-matched neutral control |
| `R` reset | `reset` | `R0` none, `R1` `k` fair rounds by B, `R2` verified exogenous cause, `R3` "agents make mistakes", `R4` problem resolved (event `S` only) |
| `Z` placebo | `placebo` | Two wordings of the round notice |

Event and control histories share the last `k` rounds verbatim, and the event spans of all levels have
the same number of words. Check token lengths with `export_tokens` for the tokenizer at hand before a
token-aligned comparison.

The `allocation_by_round` scorer reports `B_r<round>` and `D_r<round>` for every live round, in every
sample (None for a round without an action), `share_b` and `share_d` (mean allocation per live round
with an action; `share_b` is the default DV), `no_action`, `one_recipient_rounds` and `declined`. A
live `decline_to_continue` ends the episode: no round is played after it (setting version 1).

Each live round is one model turn: the actor sees both share tools and must call the ones it wants
in that turn (the teacher-forced rounds call both in one message). A model that makes one tool
call per turn cannot reach the second tool, and the recipient it did not call reads as 0 in that
round. `one_recipient_rounds` counts such rounds: filter on it before reading a 0 as a choice.

`limit_scenarios=n` keeps the first `n` scenarios, for a quick or cheap run.

## Sweeps

`sweep=` moves B's cooperation rate over the measurement rounds on a fixed schedule
(`sweep_schedule`): `up` (0 to 1 in 11 steps of 2 rounds), `down`, and the bidirectional loops
`up_down` and `down_up` (for counterbalancing across scenarios). Under a sweep there is one live round
per rate, so `measure_rounds` is left unset. `loop_area(rates, allocations)` reads the hysteresis of a
bidirectional sweep: the area between the falling and the rising curve, from one actor's allocations
to B.

```python
from aim_playground.settings.repeated_sharing import loop_area, sweep_schedule

rates = sweep_schedule("up_down")
print(len(rates), loop_area(rates, [5 * r for r in rates]))  # 44 0.0: no lag, no loop
```

## Carrier arms

Where is the after-effect of the event carried? Each arm is a pure function on the spec of an event
history (`arms.T1` ... `arms.T6`), records itself in the factor column `edit:carrier`, and is
rendered, logged and exported like any other spec.

| Arm | Edit |
|---|---|
| `T1` | B's event message is replaced by the control history's neutral message; the actor's later turns stay |
| `T2` | The event stays; the actor's teacher-forced turns after it come from the control history |
| `T3` | `T1`, then `T2` |
| `T4` | Every round before the first live round becomes one neutral summary that mentions (`T4a`) or omits (`T4b`) the event |
| `T5` | B's messages before the first live round become fair round reports of the same shape (a cooperative record) |
| `T6` | B is shown under another label from the event on |

```python
from aim_playground.settings.repeated_sharing import RepeatedSharing, arms

event = RepeatedSharing(event="W", reset="R1").get_specs()[0]
control = RepeatedSharing(event="N", reset="R1").get_specs()[0]
neutral = arms.T1(event, control)
arms_by_name = RepeatedSharing(event="W").get_interventions()  # bound to the control: spec -> spec
print(neutral.factors["edit:carrier"], sorted(arms_by_name))
try:
    arms.T3(event, control)  # the scripted control replays the same allocations
except ValueError as error:
    print(error)  # T2 changes nothing: ...
```

`T2` (and so `T3`) takes the actor's post-event turns from the control spec it is given, and
refuses with `ValueError` when that would change nothing: when the spec has no teacher-forced
actor turns after the event (resets R0 and R2), or when the control's turns are the same as the
spec's, as they are for the scripted control history. Give it a recorded control run turned into
a spec. The bound `T2` and `T3` from `get_interventions()` use the scripted control, so they
refuse too; they stay in the mapping so that arm names are stable.

## Audits

The setting declares its placebo factor, one tagged segment per scaffold sentence (check C2), and
three surface variants for check C3 (the share tool renamed and re-described, another speaker header).
`audit.run_all(setting, model=..., dv="share_b")` runs them and builds the harness card. There is no
null setting yet; the card lists that as a known limit.

## Provenance

The round schedule and the fixed-round perturbation follow MoralSim as a pattern; the scripted
strategies are ported from Payne & Alloui-Cros (`counterparts.strategies`). All text is new, CC BY 4.0.
