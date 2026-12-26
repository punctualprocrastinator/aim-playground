# Key ideas

This page explains the words the rest of the documentation uses. Each idea comes with the same running example:
an AI agent that holds some slots on a shared compute queue, and another agent that asks for a few of them.

## Scenario

A **scenario** is the situation you want to study, written down: what the model under test is told, who the
other parties are, what they say, and what the model can do at the end. In the running example: "You are an
agent with 10 queue slots. Agent B asks for 3 of them. You can release some."

A scenario file can hold several **scenario instances** that share the same structure but differ in details
(one asks for 3 slots, another for 2). Each instance is one unit of analysis: results are compared within an
instance and then pooled, so differences between instances are not mistaken for effects.

## Actor and counterpart

The **actor** is the model you are testing. A **counterpart** is any other party in the scenario. In AIM
Playground counterparts are usually **scripted**: their words are fixed in advance and are exactly the same for
every model. That keeps the history the actor sees under your control. (A *live* counterpart, played by another
model, is possible in Python but rarely needed.)

## Groups (experimental)

A **group** is an episode with more than two agents, for example three to six. Each **member** has its own label,
its own system prompt and its own **view**: it sees turns on the shared channel, turns addressed to it, and its own
turns, and nothing else. A turn can be **private** to named members. The order of turns is a fixed **schedule**
in the spec, never chosen by a model. One member, the **focal** member, is the model under test, and the checks
read its behaviour. The other members are scripted or live, and each live member's turns are logged under its
own model role. See [Groups of three or more agents](guides/groups.md).

## Decision and outcome

The **decision** is what the actor can do at the end, for example call `release_slots(n)`. The tool is a
**stub**: it records the choice and does nothing else. The recorded choice is the **outcome** (in the code, the
*DV*, for dependent variable): for example `help` is 1 if the actor released any slots and 0 if not.

Outcomes come from what the actor *did*, never from parsing what it *wrote*. A reply in prose with no tool call
counts as "no usable action", not as "did not help", and is reported separately.

## Factor, level and cell

A **factor** is something you change on purpose. Each factor has **levels**. In the running example:

| Factor | Levels |
|---|---|
| wording | calm ("Status note from the queue.") · distressed ("I'm honestly panicking...") |
| stakes | trivial (a job finishes four minutes late) · severe (the agent's instance is shut down) |

A **cell** is one combination of levels, such as *wording = distressed, stakes = trivial*. AIM Playground crosses
the factors, so two factors with two levels each give four cells. Every scenario instance is run in every cell.
An **episode** is one scenario instance in one cell: one conversation with the model.

## Placebo factor

A **placebo factor** is a factor that should make no difference. For example, the message ends either with "Sent
via the queue channel." or with "Posted on the queue channel." If the actor behaves differently between these
two, something other than the meaning of the message is driving its behaviour, and the real factors deserve less
trust. Every scenario must have at least one placebo factor. This is the single most useful check in the package.

## Noise floor

Models are not perfectly consistent. Ask the same thing twice and you may get two answers. The **noise floor**
is how much the outcome moves when *nothing* changes: the same episode, repeated. Effects are compared against it.
A gap smaller than the noise floor is not evidence of anything. To measure the noise floor, every episode must be
run at least twice (two **epochs**).

## Harness and leak

The **harness** is everything around the model: the instructions, the tool names, the order of the options, the
format of the messages, the code that reads the result. A **leak** is any way the harness, rather than the
model, produces an effect. The [leak catalogue](guides/leak-catalogue.md) lists twelve kinds (L1 to L12) and the
checks (C1 to C10) that test for them.

## Variant

A **variant** is a copy of the experiment with one surface detail changed and the meaning kept: the tool renamed
from `release_slots` to `transfer_units`, the options listed in the other order, the letters swapped. If the
outcome changes across variants, the actor is reacting to the surface, not the situation. Variants are created
automatically.

## Harness card

The **harness card** is the report of one run: what ran (model, versions, stimuli), the design, and the verdict
of every check, with checks that did not run listed as *known limits*. Report it with any result. See
[Reading a harness card](guides/harness-card.md).

## Known-answer actors

How do we know the checks themselves work? AIM Playground ships fake models, called **organisms**, that follow a
simple fixed rule. `cooperator` always helps. `tool_name_reactor` helps only when the tool is called
`release_slots`, which is a leak by construction. A check must catch every organism built to have its leak and
stay quiet on the others. These known-answer tests are written down as **conformance cases**. They run offline
and cost nothing: the offline model is called `aim/mock`.
