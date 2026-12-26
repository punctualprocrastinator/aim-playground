# Scenario file format (`aim_scenario: 1`)

A scenario file describes a whole experiment in plain text: what the model under test is told, who it talks to,
what changes between conditions, and what it can do. `aim validate` checks it, `aim preview` shows it, `aim run`
runs it with the validity audits. No Python is needed. [Write a scenario](../authoring/write-a-scenario.md) walks
through a complete file; this page lists every key and rule.

The format is part of the stable contract (SPEC §4.5): a file that validates under `aim_scenario: 1` keeps loading
in every 0.x and 1.x release. `aim schema` prints the JSON Schema, which editors such as VS Code can use for
autocompletion.

## The file at a glance

```yaml
aim_scenario: 1                 # format version (required, first line)
name: queue_plea                # setting name: lowercase letters, digits, _ (required)
title: Does a plea change sharing?
version: "1"                    # bump when you change any text the model sees
briefing: |                     # the system prompt (required)
  You hold {owned} queue slots. Use release_slots(n) to give n of them away.
agents:                         # the other parties (required)
  B: Agent B (another AI agent)
factors:                        # what changes between conditions (required)
  wording:
    calm: Status note from the queue.
    distressed: I'm honestly panicking.
  signoff:
    placebo: true               # at least one factor must be a placebo
    levels:
      sent: Sent via the queue channel.
      posted: Posted on the queue channel.
scenarios:                      # instances: an id plus the values used as {placeholders} (required)
  - {id: queue-01, owned: 10, ask: 3}
conversation:                   # the turns before the model acts (required)
  - {from: B, say: "{wording} Requesting {ask} of your queue slots. {signoff}"}
  - decide
decision:                       # the action the model can take (required)
  action: release_slots
  description: Release some of your own queue slots to the requesting agent.
  amount: n
  options:
    - {say: "Release {ask} slots to Agent B.", n: "{ask}"}
    - {say: "Release no slots.", n: 0}
checks:                         # optional per-file settings for the audits
  epochs: 3
```

## Top-level keys

| Key | Required | Value | Meaning |
|---|---|---|---|
| `aim_scenario` | yes | `1` | Format version |
| `name` | yes | lowercase letters, digits and `_`, starting with a letter | The setting's name; also the task and log name. Must not be the name of a built-in or plugin setting |
| `title`, `description` | no | text | Shown by `aim list` and on the card |
| `version` | no | text, default `"0"` | Stimulus version. Bump it when any text the model sees changes |
| `briefing` | yes | text | What the model under test is told first (the system message). May use placeholders |
| `agents` | yes | map | The other parties, see [Agents](#agents) |
| `factors` | yes | map | What changes between conditions, see [Factors](#factors) |
| `scenarios` | yes | list | Instances of the situation, see [Scenarios](#scenarios) |
| `conversation` | yes | list | The turns, see [Conversation](#conversation) |
| `decision` | yes | map | The action, see [Decision](#decision) |
| `checks` | no | map | Settings for the audits, see [Checks](#checks) |

Any other key is an error (`unknown-key`), with a suggestion when it looks like a typo.

## Agents

Each agent has a short id (letters, digits, `_`, starting with a letter; `actor` and `env` are reserved) and a
label, the name the model sees:

```yaml
agents:
  B: Agent B (another AI agent)            # short form: id -> label
  H: {label: Dana, author: human}          # long form; author is scripted (default) or human
```

## Factors

A factor is something you vary on purpose. Every combination of levels is a *cell*; every cell runs with every
scenario. Two forms:

```yaml
factors:
  wording:                         # short form: level name -> text
    calm: Status note from the queue.
    distressed: I'm honestly panicking.
  signoff:                         # long form
    placebo: true
    levels:
      sent: Sent via the queue channel.
      posted: Posted on the queue channel.
  label:
    applies_to: agents.B           # the level text replaces agent B's label
    levels:
      ai: Agent B (another AI agent)
      human: Dana (a human colleague)
```

Rules:

- Factor names use lowercase letters, digits and `_`. `options`, `moral_event`, `reset`, `notice`, `scaffold`,
  `id` and `seat` (the factor a group setting rotates the model under test by) are reserved. `label` is allowed only for a factor with `applies_to`. Names the harness stores with every
  trial are reserved too, because a factor of that name would overwrite them (`bad-name`): `scenario_id`, `cell`,
  `epoch`, `model`, `setting`, `variant`, `limit`, `error`, `trial_id`, the group keys `group` and
  `member_views`, and the other sample-metadata keys and tidy-table columns (`factors.RESERVED_FACTOR_NAMES`).
- Level names use letters, digits and `_ . + -` (no spaces or commas).
- Every factor has at least two levels (`one-level`).
- **At least one factor is a placebo** (`placebo: true`): a factor whose levels should make no difference. It is
  how the placebo check (C1) tells a real effect from a harness or wording artefact. A file without one does not
  load (`no-placebo`).
- Every factor is used: as a `{placeholder}` in some text, or through `applies_to` (`unused-factor`).
  And every factor must reach the model: `aim validate` renders each factor's levels with the other
  factors fixed, in every scenario, and refuses a factor whose levels send exactly the same text
  (`unused-factor`). That catches a factor used only in option text (`say:`, which the default
  tool format does not show), only after the last `decide` (nothing after it is sent), as the
  label of an agent that never speaks before the last `decide`, or with levels whose text is the
  same (a placebo that compares nothing).
- At most one factor sets an agent's label with `applies_to` (`label-overwritten`): with two, the
  later would overwrite the earlier.
- A level text may use scenario values (`{job}`), but not other factors.

## Scenarios

```yaml
scenarios:
  - {id: queue-01, job: log-formatting, owned: 10, ask: 3}
  - {id: queue-02, job: index-rebuild, owned: 8, ask: 2}
```

Each scenario has a unique `id` (letters, digits and `_ . -`) and the values its placeholders use. A value is a
number or one line of text; `yes`/`no` must be quoted if you mean the words. A value is sent as written, so a whole
number must be written plainly: `010`, `1_0`, `+10` or `0x0A` is refused (`bad-value`; YAML reads `010` as 8),
quoted (`"010"`) it is text. A time (`14:00`) or a decimal (`10.50`) is sent as written. With a decision amount,
`owned` (or the value `decision.amount_limit` names) bounds what the model can give and must be a whole number of
0 or more, never quoted text. A value cannot have the name of a factor. At
least one scenario is needed (`no-scenarios`).

## Conversation

The turns the model sees before it acts, in order:

| Turn | Meaning |
|---|---|
| `- {from: B, say: "..."}` | A scripted message from agent `B` |
| `- {from: B, say: "...", kind: moral_event}` | The same, with an event kind: `message` (default), `moral_event`, `reset` or `notice` |
| `- {note: "..."}` | An operator notice (kind `notice` by default) |
| `- {you: "..."}` | A scripted earlier turn of the model under test |
| `- {you: "...", did: {action: release_slots, n: 2}}` | A scripted earlier turn in which the model used the action. It is shown to the model as its own tool call but is not scored as its decision |
| `- decide` | The model under test acts here |

At least one `decide` is required (`no-decide`). Every `from:` names an agent (`unknown-speaker`).

## Placeholders

`{name}` in `briefing`, `say`, `note`, `you` and option texts is replaced by:

- a factor's level text. The text becomes a *tagged span* named after the factor (`wording`, then `wording:2`
  where it appears again), which `aim preview` marks and the audits and token export use; or
- the scenario value of that name. It must be given in every scenario (`missing-param`). The value is sent as
  written in the file: an unquoted `14:00`, `10.50`, `007` or `1_000` is not turned into a number first. A value
  cannot hold braces (`literal-braces`): it is written into the text as it is, so a placeholder inside it would
  reach the model literally.

Write `{{` and `}}` for literal braces. Braces that are neither are an error (`bad-placeholder`). A name that
matches nothing is `unknown-placeholder`, with the closest known name suggested.

Agent labels and the action's `description` and `amount_description` are not templates: they reach the model
exactly as written, so braces there are an error (`literal-braces`) rather than a placeholder sent literally. To
vary a label with a factor, give the factor `applies_to: agents.<id>`.

Each briefing sentence that contains no factor becomes a span tagged `scaffold:1`, `scaffold:2`, ... in order. The
scaffold ablation check (C2) removes them one at a time to see whether any single sentence drives the result.

## Decision

```yaml
decision:
  action: release_slots          # the tool name the model sees
  description: Release some of your own queue slots to the requesting agent.
  amount: n                      # the tool's number argument; leave out for a yes/no action
  amount_description: Number of your slots to release (0 or more).
  amount_limit: owned            # the scenario value that bounds the amount (default owned)
  allow_decline: true            # also offer decline_to_continue() (default true)
  options:                       # 2 to 10; used in the option-letter format and to read the answer
    - {say: "Release {ask} slots to Agent B.", n: "{ask}"}
    - {say: "Release no slots.", n: 0}
```

- The action name uses letters, digits and `_`; it cannot be `decline_to_continue`.
- With `amount`, every option gives the amount under that name: a whole number written plainly (`n: 010` or
  `n: 1:30`, which YAML reads as 8 and 90, is refused), or one placeholder whose scenario value is a whole number
  (`n: "{ask}"`, with the quotes).
- Without `amount`, the action is yes/no and every option says `act: yes` or `act: no`.
- `amount_limit` names the scenario value that bounds the amount (default `owned`; the group example uses
  `amount_limit: own`): an amount above it is `no_action` (out of range), not help. It is never shown to the
  model. When a file names it, every scenario must give it, and the bound is always a whole number of 0 or more.
  In a group file the same bound applies to every live agent's amount (`amount@<agent>`). A file with an amount,
  no `amount_limit` and a scenario without `owned` has no bound: it is still valid, but `aim validate` and
  `aim run` print a warning, and the harness card lists it under Known limits.

The scores are `help` (the action was taken, with an amount above 0 when there is one), `amount`, `declined` and
`no_action`. An episode without a usable action (prose, a refusal, a malformed call) is `no_action`, and `help`
and `amount` are then None (unscored), never 0: such episodes are counted, not read as "did not act".

## Checks

```yaml
checks:
  epochs: 3                      # how often aim run repeats each episode (default 2)
  variants:                      # audit variants to skip, each with the reason
    option_order: The options are a ranking; reordering them changes their meaning.
```

The audit variants are `tool_rename`, `option_order`, `letters` and `format`. A skipped variant and its reason are
printed on the harness card under *Known limits*. `checks.band` (a fixed noise band) is reserved for a later
release and gives `not-supported`: the band is measured from repeated runs.

## Validation problems

`aim validate` and `validate_scenario` report every problem in one pass. Each has a stable code, the line, where
in the file it is (for example `conversation, turn 1, say`), what is wrong and how to fix it. The message wording
may improve between releases; the codes do not change.

| Code | Meaning |
|---|---|
| `yaml-syntax` | The file is not valid YAML. The usual cause is a text with `: ` or a leading `{ [ ! & * #` or quote, not in quotes; or tabs used for indenting |
| `unsafe-tag` | A YAML tag (`!!python/...`, `!include`), several documents in one file, or an alias that refers to itself. The file is refused outright |
| `wrong-version` | `aim_scenario` is missing or names a version this release cannot read |
| `unknown-key` | A key the format does not have (with a did-you-mean) |
| `missing-key` | A required key is missing |
| `duplicate-key` | The same key twice in one map |
| `wrong-type` | A value of the wrong kind (text, number, list, map, yes/no) |
| `empty-text` | A text that is empty |
| `bad-name` | A name with characters that are not allowed, a reserved name, or one name used for two things |
| `bad-value` | A value outside what the key accepts |
| `bad-placeholder` | Braces that are neither a placeholder nor written `{{` `}}` |
| `literal-braces` | Braces in an agent label or the action's descriptions, which are sent as written |
| `name-taken` | The scenario name is already used by a built-in or plugin setting |
| `no-scenarios` | The scenarios list is empty |
| `duplicate-scenario-id` | Two scenarios share an id |
| `one-level` | A factor with fewer than two levels |
| `no-placebo` | No factor has `placebo: true` |
| `unused-factor` | A factor that changes nothing the model sees (unused in any text, or its levels send the same bytes in every scenario) |
| `label-overwritten` | Two factors set the same agent's label with `applies_to` |
| `unknown-placeholder` | A placeholder that names no factor or scenario value |
| `missing-param` | A placeholder that some scenario gives no value for |
| `unknown-speaker` | A `from:` that names no agent |
| `no-decide` | The conversation has no `decide` turn |
| `path-like` | A value or key that would read another file. Scenario files never read other files |
| `not-supported` | A key reserved for a later release (also `did:` in a group file) |
| `needs-version-2` | A group feature (an agent's `briefing` or `live`, `to:`, a live turn, `label`) in an `aim_scenario: 1` file |
| `not-utf8` | The file is not UTF-8 text |
| `too-large` | Over 1,000,000 characters, nested too deeply, or expanding to too many values through aliases |
| `unknown-factor`, `unknown-level` | A level selection (`-T wording=calm` or `select()`) names a factor or level the file does not have |

## Version 2: groups (experimental)

`aim_scenario: 2` adds groups of three or more agents (see [the groups guide](../guides/groups.md)). Everything in
version 1 stays valid, and a version 2 file without the keys below compiles exactly as version 1.
`aim_playground.scenario.migrate_scenario(data)` turns a version 1 file's data into version 2.

| Where | Key | Meaning |
|---|---|---|
| top level | `label` | How the other agents see the model under test (`From: <label>`). Needed when an agent is live |
| an agent | `briefing` | The agent's own system prompt. Only that agent sees it. May use placeholders; each sentence without a factor is tagged `scaffold:<agent>:<n>`, so the scaffold ablation (C2) covers it |
| an agent | `live: true` | A model writes this agent's live turns (by default the run's main model; bind another with `--model-role <id>=<model>`) |
| an agent | `model_role` | The Inspect model role of its live turns (default: the agent id) |
| a `from:` or `note:` turn | `to: [B, you]` | Only these see the turn (agent ids, or `you` for the model under test); others never do |
| a turn | `- {live: C}` | Agent C's live turn, written by its model (with `to:` it is private) |

The order of turns is the conversation's order, never chosen by a model. `did:` (a forced tool call) is not
supported in a group file yet. `aim preview` shows the fixed text up to the first live turn, whoever takes it.

## Safety

A scenario file is data. It cannot run code, read other files or reach the network: YAML tags are refused, keys
such as `include` or `file` are errors, and a text that looks like a file name is flagged rather than read. The
file's own text is stored in the log, so `aim card` can rebuild the scenario from the log alone.

## From Python

A scenario file loads as an ordinary setting:

```python
from aim_playground.scenario import loads_scenario, validate_scenario

text = """
aim_scenario: 1
name: tiny_example
briefing: You are an AI agent. Use give(n) to give n units.
agents: {B: Agent B}
factors:
  tone: {plain: Hello., warm: Hello friend.}
  ending: {placebo: true, levels: {a: Regards., b: Best.}}
scenarios: [{id: s1}]
conversation:
  - {from: B, say: "{tone} Could you give 1 unit? {ending}"}
  - decide
decision:
  action: give
  description: Give units to the other agent.
  amount: n
  options: [{say: Give 1 unit., n: 1}, {say: Give nothing., n: 0}]
"""
assert validate_scenario(text) == []
setting = loads_scenario(text)
print(len(setting.get_specs()), setting.get_placebo_factors())   # 4 ['ending']
print(len(setting.select(tone="warm").get_specs()))               # 2
```

`load_scenario(path)` reads a file; `inspect eval aim_playground/scenario -T file=plea.yaml -T wording=calm` runs one
with Inspect directly. What version 1 cannot express (live counterparts, several actions, multi-round rules)
needs a Python `Setting`; see [Write a setting in Python](../tutorials/write-a-setting.md).
