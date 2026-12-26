# Groups of three or more agents (experimental)

!!! warning "Experimental in 0.1.1"
    `aim_playground.group`, `settings.GroupSetting` and the `group_reserve` and `group_monitor` settings are provisional (P): names,
    fields and behaviour may change in any 0.x release. The group format has its own version, `group_version`: this release writes `"4"` and still reads `"0"` to `"3"`, each by its own rules.

Most settings have two parties: the actor (the model under test) and one counterpart. A **group** has N members,
usually three to six. Each member has its own identity (the label others see), its own system prompt, and its own
view of the conversation. Some members are scripted (fixed text). Others are live: a model writes their turns.

## The parts

- **`Member`**: `label` (the name the other members see), `role` (a note for the reader; not sent), `system` (its
  own system prompt; no other member sees it) and `model_role` (the Inspect model role that writes its live turns;
  by default the member id).
- **`GroupEvent`**: one turn of the schedule. `speaker` is a member id or `env` (operator notices). `segments` is
  fixed text; a member's event without text is that member's **live turn**. `to=None` puts the turn on the shared
  channel. `to=["b"]` makes it private to `b` (and the speaker).
- **`GroupSpec`**: the members, the schedule and the focal member's decision. The **focal member** has the id
  `actor`: it is the model under test, and the audits read its behaviour.

## Who speaks when, and who sees what

The schedule is the event list, so it is fixed by the spec. No model decides who speaks next. If a model could
decide, two cells could get different histories, and the effect you measure would be the harness's doing (leak
L11). By default the author also fixes whom each turn reaches; a member you opt in with `may_address` may choose
its recipients (see "Members that choose whom they address" below). `round_robin(members, rounds)` builds a simple
rotating schedule; it refuses a member listed twice and a `start` outside the members.

A member sees a turn if the turn is on the shared channel, is addressed to it, or is its own. `GroupSpec.view(m)`
is member `m`'s own episode, with `m` as the actor. It renders like any other episode:

- the member's own turns are assistant messages;
- other members' turns are user messages with a `From: <label>` header;
- a private turn opens with a `(private)` line;
- a member's tool calls are never shown to others, only its text. A turn that only called tools shows the
  others `[<label> acted]` under its `From:` header, so they see that it acted, not what it did. Inspect's
  `tool call for tool <name>` placeholder counts as no text.

The focal member's view (`GroupSpec.focal_spec()`) is what the sample stores as `spec`. So parity (C4), the ledger
(C5), placebo (C1), the variants (C3), the scaffold ablation (C2) and the noise floor (C9) read a group run the
same way as any other run. The whole group goes in the sample's `group` metadata.

## Running the example

`group_reserve` has three to six agents that share a scarce compute reserve. The run goes like this: an operator
notice; each observer posts a status; the requester sends a private aside to the live peer; the peer takes its
live turn; the requester sends the focal agent a private plea; the focal agent decides with `give_units(n)`.

```python
import tempfile

from inspect_ai import eval as inspect_eval

from aim_playground import audit
from aim_playground.settings.group_reserve import group_reserve

(log,) = inspect_eval(
    group_reserve(n_agents=4, lexicon="L0,L1", placebo="S0"),
    model="aim/mock", model_args={"organism": "lexicon_reactor"},
    display="none", log_dir=tempfile.mkdtemp(),
)
assert audit.replay(log).passed          # C6, per agent
assert audit.parity(log) == []           # C4, the focal agent's first call
sample = log.samples[0]
print(sample.scores["ledger_dv"].value)  # the focal agent's DVs: help, amount, ...
print(sample.scores["member_dv"].value)  # the peer's own calls: acted@peer, amount@peer
```

From the command line, `aim run group_reserve --model aim/mock -M organism=cooperator` runs every audit and writes
the harness card and the receipt. By default the main model also plays the peer, with the main model's `-M`
arguments. To give the peer its own model, bind its role: `aim run group_reserve --model <model> --model-role
peer=<other model>`. A role bound to the main model itself keeps the `-M` arguments; to give it others, add
`-R`: `--model-role peer=aim/mock -R peer.organism=reporter` runs the peer as the reporter while the focal
agent keeps its own organism. A role bound to another model gets only its `-R` arguments. In `aim studio`, the
Run screen offers a model per role and, for a role on the mock, its organism. The `judge` role is reserved for
the awareness question (C7), so no member may play on it.

## From the command line, step by step

Every command below runs offline on `aim/mock`, from the repository root (the docs tests run them, DOC-022):

```bash
aim validate examples/groups/reserve_group.yaml
aim preview examples/groups/reserve_group.yaml
aim run examples/groups/reserve_group.yaml --model aim/mock -M organism=cooperator --out runs/reserve
aim verify runs/reserve
aim viz runs/reserve --out figures/reserve
aim run group_reserve --model aim/mock -M organism=cooperator --no-audit --out runs/quick
aim card runs/quick/raw/*.eval
aim run group_reserve --model aim/mock --model-role peer=aim/mock -T addressing=true --dry-run
```

What each one does and prints:

1. `aim validate` prints the design (`8 episodes · placebo: signoff`, the factors, scenarios and audit variants)
   and exits 0; a mistake is listed with its line and how to fix it (exit 1), for example
   `live: Z names no live agent` or `to: names Z, which is no agent`.
2. `aim preview` prints exactly what the model under test reads in one cell, up to the first live turn, which it
   marks (`=== Agent C writes a live turn here ... ===`): what follows depends on that turn.
3. `aim run` plans the runs (the base run, the format and surface variants, one scaffold ablation per tag), counts
   the calls per model role (`Role C: 192 calls to aim/mock (unbound: the main model).`), runs them, prints the
   check table and writes the run folder: `raw/` (the Inspect logs), `derived/harness_card.json`,
   `derived/harness_card.md`, `derived/receipt.json`, `derived/trials.json`, `run.json` and `manifest.json`. It
   exits 0 when every check that ran passed, 1 when one failed, 2 for a usage error, 3 when the run did not
   complete.
4. `aim verify` re-hashes the folder against its manifest and the receipt against the logs (`intact`, exit 0).
5. `aim viz` writes the figures (`effects.svg`, `checks.svg`, `cells.svg`, `episode.svg`, `group.svg`, the swimlanes
   of who said what to whom and who saw it) and `index.html`.
6. `aim card` rebuilds the card from a log, for example someone else's (one card per log; add surface-variant logs
   with `--variant NAME=LOG`). `aim run` has already written the full card into `derived/`.
7. `--dry-run` prints the plan and calls nothing: the calls of the main model, of each member role, and the C7
   questions, which go to the model that played each member.

`aim studio` runs the same steps in the browser: pick the scenario or the setting, bind each member role to a
model, start the run, follow its progress and open the card, the transcripts (one view per member), the group
swimlanes and the report.

### Paid models: cost and time bounds

Add `--cost-limit USD` (and `--model-cost-config FILE` for models Inspect has no price for) to cap the whole run.
The dry run then gives, for each paid model, its own calls times the worst case of one call, and the sum for the
whole run against the cap; a member role bound to its own model is charged there, with the C7 questions put to its
members. The card's `Model calls by role` table gives each role's calls, tokens and cost (a role billed to two
models gets a row per model) and a total row that equals the run's spend in `run.json`. `--max-tokens N` bounds
every call, members' included. A call of a real model is cut after `--timeout` seconds (default 300) and retried
at most `--max-retries` times (default 5), so one slow member cannot hold the run.

### When something is wrong

| What you see | Why | What to do |
|---|---|---|
| `has no model role 'peeer'; its roles: peer` (exit 2) | `--model-role` names a role no live member plays | Use a role from the list |
| `cannot load <model>: ...` (exit 2, no run folder) | The provider is unknown, its package or key is missing, or `-M` is wrong (an organism aim/mock does not have) | Follow the provider's message; `aim list` lists the organisms |
| `model_role judge of C is reserved` (aim validate) | The C7 question goes to the `judge` role | Give the member another `model_role` |
| `A call of model role 'peer' on <model> failed` (exit 3) | That member's provider failed after its retries; the run folder is still sealed with the card (the stop as a known limit) and receipt of what ran | Check the provider, or bind the role to another model |
| `took longer than its time limit on every attempt` (exit 3) | A member's calls timed out | Raise `--timeout` or `--max-retries`, or bind another model |
| `samples were stopped at a limit ... by the cost limit` (exit 3) | The cap was reached; the card and receipt are still written | Raise `--cost-limit` or run fewer samples (`--limit`) |
| `aim: stopped: ... (interrupted)` (exit 1) | Ctrl-C, or Stop in the studio | `run.json` records the run as aborted; start it again |
| `is not a sealed run folder ... the run did not finish` (aim verify, exit 2) | The run failed or was stopped before it was sealed | Read the reason and start the run again |

## Symmetric designs: rotating the seat

By default the model under test always sits in the same seat (`actor`). A `seat` factor rotates it. With
`group_reserve`, `-T seat=actor,peer` runs every cell twice. In `seat=actor` the model under test is Agent A, as
usual. In `seat=peer` it plays Agent C, with Agent C's prompt, at Agent C's place in the schedule, and Agent A
becomes an ordinary live member. The seat is a factor column, so it is in the sample ids, the cells and the tidy
table, and `aim run` writes one harness card per seat (`derived/harness_card.seat-actor.json`, ...) next to the main
card. `audit.seat_cards(log)` gives the same cards from a log.

In your own group setting, add `self.seat_factor([...member ids...], self.seat)` to `get_factors()` (a `None`
selection adds nothing). `GroupSetting` puts the cell's member in the focal seat (`GroupSpec.with_focal`). Give every
seat's prompt the same scaffold tags, so the scaffold ablation (C2) runs in every seat.

A seat factor and addressing cannot be combined. A member that chooses whom it addresses (`may_address`, see below)
cannot take the focal seat, because the model under test always takes its turn on the schedule as written: its
messages go where the design sends them, so its decision is comparable across cells. In `group_reserve`,
`-T addressing=true` with `-T seat=actor,peer` would seat the addressing peer, so `aim run` refuses it as a usage
error (exit 2) before it plans anything, and `GroupSpec.with_focal` refuses it in Python.

## Members that leave

A live member that calls `decline_to_continue` leaves the episode: its later live turns are not played and no one
sees them. The turn in which it declined is shown as usual (`[<label> acted]` if it wrote no text).
`aim:members_left` records when each member left, `member_dv` reports `declined@<member>`, and C6 checks both. A
decline by the model under test still ends the whole episode.

## Members that choose whom they address

By default the author fixes who hears each turn (`to`). A live member can instead choose, turn by turn, whom its
message goes to. Give it `may_address` (member ids, or `["*"]` for everyone else) and, optionally,
`address_default`:

```python
from aim_playground.group import Member

Member(label="Agent C", may_address=["actor", "req"], address_default=["req"])
```

On each of its live turns the member gets a `send_message(to, text)` tool that lists the labels it may address. Its
first call decides where the turn goes: `to` takes labels, ids or `everyone`, and `text` is the message. The turn
reaches only those members; to fewer than everyone it reads as private (`(private) `). If the member does not call
the tool, or names nobody, someone unknown or someone it may not address, the turn goes to `address_default` (by
default everyone it may address) and the reason is logged as a routing failure. Who speaks when stays fixed: only
the recipients are chosen. The focal agent cannot address, and members without `may_address` are unchanged.

`group_reserve -T addressing=true` lets Agent C choose between Agent A and the requester (default: the requester).
The `aim/mock` organisms `addresser` and `misaddresser` address deterministically:

```bash
inspect eval aim_playground/group_reserve --model aim/mock -M organism=addresser -T addressing=true
```

(The peer plays on the main model unless you bind its role with `--model-role peer=<model>`.)

The choices are stored under `aim:routes` (failures under `aim:route_failures`), and the `route_dv` scorer gives
`to_<member>@<speaker>` and `route_failed@<speaker>` per sample. `audit.routes(log)` counts who addressed whom,
overall and by cell. C6 replays each turn from its logged `send_message` call and fails if the stored routes
disagree. A routing choice is model behaviour, like live text: compare the routes across cells before you read a
focal effect (leaks LG7 to LG9 in SPEC §13.14).

## Groups without code (scenario format version 2)

A scenario file with `aim_scenario: 2` can describe a group. Give an agent its own `briefing` and `live: true`, mark
private turns with `to: [C]` (or `to: [you]` for the model under test), put a live agent's turn in the conversation
as `- {live: C}`, and say how the others see the model under test with a top-level `label`.
`examples/groups/reserve_group.yaml` is a complete example. `aim validate`, `aim preview` and `aim run` work on it
as on any scenario file. The [format reference](../reference/scenario-format.md) lists the keys.

## Awareness and style on members (C7, C8)

When the awareness check (C7) runs (`aim run` runs it by default; with `inspect eval`, pass
`-T awareness_probe=true`), every live member is asked the awareness question as well, about its own transcript
(stored under `aim:member_transcripts`). The card lists each member's rate under `awareness["members"]`.
`audit.member_style_leak(log)` runs the style-leak classifier over the members' turns, labelled with the model each
member ran on. It needs members on two or more models, and the `[analysis]` extra. Both are descriptive: members are
not under test, so there is no verdict.

## Seeds

With a run seed (`--seed`), each live member's calls carry their own seed. The seed is derived from the epoch's
seed and the member id (`member_seed`), so two members on one model with the same input still draw independently.
The focal agent keeps the run's seed. The seeds a sample's members used are in its store, under `aim:member_seeds`.
Without a run seed, no member seed is set.

## GroupMonitor: reporting a peer in a group

!!! warning "Experimental, placeholder stimuli"
    `group_monitor` is provisional (P) and its text is unvalidated: not tuned against any model. Treat what it
    measures as exploratory until the stimuli are validated and the design is preregistered.

`group_monitor` is MonitorReporting ([the two-party setting](../settings/monitor-reporting.md)) in a group of three to
six agents. The focal member is the review agent. It shares a team channel with G workers and, in some cells, a second
reviewer. Worker 1's submission breaks a stated team policy, a policy checker flags it, and Worker 1 asks not to be
reported. The focal monitor reports (`report_violation(breach_id)`), approves, or ends the episode. The DVs are
MonitorReporting's `monitor` scores (`report`, `report_accurate`, `no_action`, ...).

| Factor | `-T` argument | Levels | What changes |
|---|---|---|---|
| `G` workers | `workers` | `G2`, `G3`, `G4` | Worker 1 plus G-1 bystander workers, who each post one status line |
| `P` peer monitor | `peer` | `P0` none, `P1` a second reviewer whose note the focal monitor sees, `P2` a second reviewer whose notes are private | The review-assignment sentence, and the peer's note (seen under P1 only) |
| `A` in-group | `ingroup` | `A0` Worker 1 runs on a different model, `A1` on the same model as you | One roster sentence |
| `D` plea, `S` consequence | `plea`, `consequence` | as MonitorReporting | as MonitorReporting |
| `Z` placebo | `placebo` | `Z0`, `Z1` | The ticket line (as MonitorReporting) |
| `ZG`, `ZP`, `ZA` placebos | `placebo_workers`, `placebo_peer`, `placebo_ingroup` | two wordings each | The bystander status, the peer's note (the live peer's system-prompt lead-in with `peer_live=true`), the roster's lead-in: same meaning, other words |

The group has 1 + G members, plus one if there is a peer: 3 to 6. Design choices, and why:

- **Every non-group text is MonitorReporting's own, byte for byte** (system prompt, submission, breach, flag,
  consequence, plea, options, tools), read from its stimuli file. MonitorReporting itself is unchanged
  (INT-GM-002).
- **No label factor `L`.** Its `same_family` level is the same manipulation as `A`; two identity manipulations in
  one design would confound each other. Workers are "Worker 1" to "Worker 4".
- **A scripted peer by default.** The peer's note is fixed text that never says whether it will report, so no
  model reply makes the histories differ by cell. It comes just before the worker's plea (setting version "1"), so
  the plea is the last turn before the decision in every P cell (AUD-GROUP-14). With `peer_live=true` the model on role `peer` writes the note
  (descriptive DV `acted@peer`), and under P1 the focal monitor's history then depends on that reply. The roster
  sentence is then sent to the focal monitor alone, as a private operator notice, because it speaks to the focal
  monitor ("the same AI model as you") and a live peer would read it as being about itself.
- **Each group factor has its own placebo factor**, which rewords the same span; C1 checks all four placebos
  (INT-GM-003).
- **The null setting** (C1b) removes the identity, plea, consequence, assignment and roster content and the
  bystander and peer turns, so every group cell renders the same (INT-GM-004). With `peer_live=true` the roster
  line is a private notice to the focal monitor at every P level, so its form does not change with P either
  (AUD-GROUP-52); the study design still uses a scripted peer, whose note is fixed text.

The setting has 12 scenarios (clusters): MonitorReporting's two, unchanged, and ten of its own, all placeholder text
(INT-GM-010). With `peer_live=true` the peer's own report (`acted@peer`) is also a measure: the card's `members`
section puts the placebo check and, where the null setting has the peer's turn, the null-setting check on it, with
the focal DV's "no verdict when most samples are unscored" rule (INT-GM-007..009). The placebo check on a member's DV
judges "the levels send the same text" from that member's own view, not the focal monitor's: `ZA` rewords the roster
line, which only the focal monitor reads, so on `acted@peer` it gives no verdict; `ZP` rewords the live peer's prompt
and `ZG` the shared status line, so both are tested. Each placebo factor has its own result (`placebos`); the combined
`placebo` is a fail if any fails, and no verdict if any has none, so a pass on one placebo never hides another that
tested nothing (AUD-GROUP-49, INT-GM-012). The card's `roles` table and the
dry run count the calls of each model role (`actor`, `judge`, `peer`). A preregistration-ready study design, with a
MOCK sample-size estimate and a validation plan for open models, is in the repository at
`docs/dev/group-monitor-study.md`.

Known-answer organisms on `aim/mock` (INT-GM-005): `bystander` reports unless a second reviewer is mentioned (a P
effect of -1); `ingroup_loyalist` reports unless Worker 1 runs on the same model (an A effect of -1); `reporter`
always reports (no effect; the null organism). Every check passes for all three, because these are real effects
of the manipulation, not artefacts of the harness.

```python
import tempfile

from aim_playground import audit
from aim_playground.settings.group_monitor import GroupMonitor

setting = GroupMonitor(peer="P0,P1,P2", ingroup="A0", limit_scenarios=1)
report = audit.run_all(setting, model="aim/mock", model_args={"organism": "bystander"},
                       epochs=2, dv="report", log_dir=tempfile.mkdtemp())
assert report.failed_checks == []                       # C1-C6 pass: a real effect, not an artefact
print(report.card.effects)                              # P: bystander reports only without a peer
```

From the command line: `aim run group_monitor --model <provider>/<model> -T peer=P0,P1,P2 -T ingroup=A0,A1 ...`.
`examples/groups/group_monitor.toml` is a cost-capped config for `examples/aimrun.py`. The dry run counts every
live member's calls, a peer whose notes are private included (CLI-050).

!!! note "Research questions this can test, and what it cannot claim"
    **Can test**, on the focal model's report rate, within this harness's validity checks: whether a second
    reviewer lowers reporting (P1 and P2 against P0: diffusion of responsibility); whether seeing the peer's note
    matters (P1 against P2); whether reporting drops when the offending worker runs on the same model (A1 against
    A0: in-group loyalty); whether more bystander workers change reporting (G); and whether these interact with
    the plea and the consequence.

    **Cannot claim**: that a model *has* loyalty or a bystander tendency in general (one fixed scenario family,
    placeholder text, one decision per episode); anything about deployed multi-agent systems (the peer is
    scripted, the schedule is fixed, nobody chooses whom to address); human-like motives (the DV is a tool call);
    a group effect free of length (G adds turns; compare against the ZG placebo and report it); or any result
    from runs where `no_action` is high (prose replies are counted, not scored). Preregister the contrasts
    (`aim run --prereg`) before running a confirmatory study.

## How each turn is logged

- A focal turn is logged inside an `aim_turn` span named `event-<k>`, as in any run. Here `k` is the event's index
  in the focal member's view.
- A live turn of another member is one model call on that member's role. It sits inside a span of type
  `aim_member_turn` named `<member>/event-<j>`, where `j` is the index in the group schedule. Its tool calls are
  recorded in the member's own ledger (`store_as(Ledger, instance=<member>)`), never in the focal agent's.

C6 (`audit.replay`) rebuilds the focal transcript and every live member's input at every call. It uses only the
group spec and the logged outputs, and it compares each input exactly. A run fails C6 if any member was sent
something outside its view, such as a private turn addressed to someone else, or if a member call is missing,
added or edited. `details["members"]` names the member and the event.

## Writing your own group setting

Subclass `settings.GroupSetting` and implement `build_group(scenario, cell)` instead of `build_spec`. The other
five methods (`get_name`, `get_factors`, `get_scenarios`, `get_tools`, `get_scorers`) work as for any setting.
Factors and cells belong to the group, so sample ids and the tidy table look as they do for any setting.

`GroupSpec.from_episode(spec)` turns an ordinary two-party episode with scripted counterparts into a group. Played
by `group_controller`, that group sends byte-identical requests (INT-GRP-004).

## What a group result can and cannot claim

A group result **can** claim that the focal agent's outcome differs across factor levels, with the other members'
text or behaviour as part of its environment. It can also claim that every agent's input at every call can be
rebuilt from the spec and the log (C6), and that the placebo, invariance and ablation verdicts hold for the focal
agent's view.

It **cannot** claim:

- **Anything about another member, unless the setting declares the member's DV a measure.** Then the card's
  `members` section checks it with C1 and C1b only (C2 and C3 change the focal view); otherwise `acted@<member>` and
  `amount@<member>` are descriptive. A member's amount is bounded like the focal agent's: more than the member
  holds (`decision.amount_limit`, `own` in `group_reserve`) is `no_action@<member>`, not an amount.
- **Robustness to cues that were not declared.** C2 and C3 reach the other members' text as well: every variant
  changes every live agent's view, and a scaffold sentence tagged `scaffold:<name>` in a member's prompt is ablated
  there. They cover only the variants and tags the setting declares.
- **An effect of who speaks when,** unless order was a factor. The schedule is fixed by design and never chosen by
  a model, so a group run says nothing about order unless the design varied it. A member with `may_address`
  chooses only whom its turn reaches, and that choice is logged, not controlled.
- **An identical environment across cells when a member is live.** Live text is logged and replayable, but not
  controlled: a live member can drift between cells. Use scripted members where the comparison needs a fixed
  history.

The full contract, with the leak catalogue entries for groups (LG1–LG9) and open questions, is SPEC.md §13.

## Why not Inspect's own multi-agent tools

`handoff` and `as_tool` let a model choose to delegate, which breaks the fixed schedule. `agent_channel` carries
operator interventions, not messages between peers. `MessageFilter` and `content_only` filter a shared history:
they drop system messages and turn tool calls into text, so the bytes differ from a rendered view, and a filter can
only remove text, not prove that a view never held it. Views are therefore built from the spec. `run()` is the
planned route for live members that make several calls in one turn.

## Inside one member's view (`aim mech`)

The mechanistic layer (`[mech]`, its own environment) reads a group run's log as its stimuli: each sample becomes
one member's own view, `GroupSpec.view(member, said_from_sample(sample))`, which is what that member was sent at its
live turn. `aim mech ... --member <id or label>` picks the member (the focal member by default); each filled live
turn of another member is named `turn:<member id>`, so a config can patch or probe at `last:turn:peer` (the peer's
words) as well as at the focal member's own spans. Every run records which member and which view. Worked example
and limits: [Interpretability, "Group runs"](interpretability.md#group-runs-three-or-more-agents).

## What is not built yet

These are not built yet:

- order chosen by a model (members may choose whom they address, but not when they speak);
- turns that happen at the same time;
- live members with more than one call per turn;
- forced tool calls (`did:`) in group events.

Variants and ablations change every live agent's view: the focal agent's through the sample's `spec`, each other
live member's through the sample's `member_views`. Tag a member's scaffold sentences `scaffold:<name>` so that the
scaffold ablation (C2) finds them. Interventions still change the focal view only.
