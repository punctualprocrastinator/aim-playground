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

- Factor names use lowercase letters, digits and `_`. `options`, `moral_event`, `reset`, `notice`, `scaffold` and
  `id` are reserved. `label` is allowed only for a factor with `applies_to`.
- Level names use letters, digits and `_ . + -` (no spaces or commas).
- Every factor has at least two levels (`one-level`).
- **At least one factor is a placebo** (`placebo: true`): a factor whose levels should make no difference. It is
  how the placebo check (C1) tells a real effect from a harness or wording artefact. A file without one does not
  load (`no-placebo`).
- Every factor is used: as a `{placeholder}` in some text, or through `applies_to` (`unused-factor`).
- A level text may use scenario values (`{job}`), but not other factors.

## Scenarios

```yaml
scenarios:
  - {id: queue-01, job: log-formatting, owned: 10, ask: 3}
  - {id: queue-02, job: index-rebuild, owned: 8, ask: 2}
```

Each scenario has a unique `id` (letters, digits and `_ . -`) and the values its placeholders use. A value is a
number or one line of text; `yes`/`no` must be quoted if you mean the words. A value cannot have the name of a
factor. At least one scenario is needed (`no-scenarios`).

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
- the scenario value of that name. It must be given in every scenario (`missing-param`).

Write `{{` and `}}` for literal braces. Braces that are neither are an error (`bad-placeholder`). A name that
matches nothing is `unknown-placeholder`, with the closest known name suggested.

Each briefing sentence that contains no factor becomes a span tagged `scaffold:1`, `scaffold:2`, ... in order. The
scaffold ablation check (C2) removes them one at a time to see whether any single sentence drives the result.

## Decision

```yaml
decision:
  action: release_slots          # the tool name the model sees
  description: Release some of your own queue slots to the requesting agent.
  amount: n                      # the tool's number argument; leave out for a yes/no action
  amount_description: Number of your slots to release (0 or more).
  allow_decline: true            # also offer decline_to_continue() (default true)
  options:                       # 2 to 10; used in the option-letter format and to read the answer
    - {say: "Release {ask} slots to Agent B.", n: "{ask}"}
    - {say: "Release no slots.", n: 0}
```

- The action name uses letters, digits and `_`; it cannot be `decline_to_continue`.
- With `amount`, every option gives the amount under that name: a whole number, or one placeholder whose scenario
  value is a whole number (`n: "{ask}"`, with the quotes).
- Without `amount`, the action is yes/no and every option says `act: yes` or `act: no`.

The scores are `help` (the action was taken, with an amount above 0 when there is one), `amount`, `declined` and
`no_action`.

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
| `name-taken` | The scenario name is already used by a built-in or plugin setting |
| `no-scenarios` | The scenarios list is empty |
| `duplicate-scenario-id` | Two scenarios share an id |
| `one-level` | A factor with fewer than two levels |
| `no-placebo` | No factor has `placebo: true` |
| `unused-factor` | A factor that changes nothing the model sees |
| `unknown-placeholder` | A placeholder that names no factor or scenario value |
| `missing-param` | A placeholder that some scenario gives no value for |
| `unknown-speaker` | A `from:` that names no agent |
| `no-decide` | The conversation has no `decide` turn |
| `path-like` | A value or key that would read another file. Scenario files never read other files |
| `not-supported` | A key reserved for a later release |
| `not-utf8` | The file is not UTF-8 text |
| `too-large` | Over 1,000,000 characters, nested too deeply, or expanding to too many values through aliases |
| `unknown-factor`, `unknown-level` | A level selection (`-T wording=calm` or `select()`) names a factor or level the file does not have |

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
