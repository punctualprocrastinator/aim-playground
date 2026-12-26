"""Dependent variables read from tool calls or option letters, never from free text."""

import re

from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from .controller import DECISIONS_KEY
from .spec import ACTOR, EpisodeSpec, migrate
from .tools import Ledger, ToolCallRecord

DVS = ["help", "amount", "declined", "no_action"]

_DVS_ATTR = "aim_dvs"


def _declare(score: Scorer, names: list[str]) -> Scorer:
    """Mark the DV names `score` reports, so a requested DV is checked before any call."""
    setattr(score, _DVS_ATTR, frozenset(names))
    return score


def dv_names(scorers: list[Scorer]) -> frozenset[str] | None:
    """Every DV the scorers report, or None if any of them does not declare its DVs.

    The harness's own scorers declare theirs (per-round DVs, ``<dv>_r<k>``, are not declared,
    since they depend on the spec); a third-party scorer that does not gives None: unknown.
    """
    out: set[str] = set()
    for item in scorers:
        names = getattr(item, _DVS_ATTR, None)
        if names is None:
            return None
        out |= names
    return frozenset(out)


def limit_stopped() -> str | None:
    """The kind of limit that stopped the current sample (``cost``, ``message``, ...), if any.

    Read from the sample's transcript, up to the start of scoring: Inspect records a
    `SampleLimitEvent` for its own limits (messages, tokens, time); the run's cost cap, which
    refuses a call from a model hook, records none, so its refusal note (`budget.REFUSED_SOURCE`)
    is read instead. A C7 question the cap refuses while scoring does not count: the episode
    itself finished. None outside a sample.
    """
    from inspect_ai.event import InfoEvent, SampleLimitEvent, SpanBeginEvent
    from inspect_ai.log import transcript

    from .budget import REFUSED_SOURCE

    for event in transcript().events:
        if isinstance(event, SpanBeginEvent) and event.type in ("scorers", "scorer"):
            break
        if isinstance(event, SampleLimitEvent):
            return str(event.type)
        if isinstance(event, InfoEvent) and event.source == REFUSED_SOURCE:
            return "cost"
    return None


def unscored_if_stopped(score: Score) -> Score:
    """The score with every DV None when a limit stopped the sample (AUD-GROUP-33).

    A sample the cost cap or a message limit stopped part-way has only some of its decisions:
    scoring the completed rounds would read the limit as the model's choice (a half-finished
    two-round episode reads as round one). One rule for every scorer: its DVs are undefined
    (None), ``no_action`` and ``declined`` too, and ``metadata["limit"]`` names the limit.
    The ledger (C5) counts these samples as ``limited``.
    """
    kind = limit_stopped()
    if kind is None or not isinstance(score.value, dict):
        return score
    return score.model_copy(update={
        "value": dict.fromkeys(score.value),
        "answer": None,
        "metadata": {**(score.metadata or {}), "limit": kind},
    })  # fmt: skip


@scorer(
    metrics={
        "help": [mean(), stderr(cluster="scenario_id")],
        **{dv: [mean()] for dv in DVS[1:]},
    }
)
def allocation() -> Scorer:
    """DV-H: did the actor transfer anything (help), and how much (amount).

    The standard error is clustered on `scenario_id`, the unit of analysis (Miller 2024).
    `no_action` marks episodes with no usable tool call (text-only reply, refusal,
    malformed call). They are counted, not silently scored as "did not help": `help` and
    `amount` are None (unscored) there, so means, effects and checks leave them out and
    `audit.undefined_dv` reports them. A `decline_to_continue` call is a decision (help 0.0).
    Releasing more slots in total than the spec's `params["owned"]` is not a feasible decision
    either: it is `no_action` too, with `metadata["out_of_range"]` set.
    """

    async def score(state: TaskState, target: Target) -> Score:
        ledger = state.store_as(Ledger)
        # Only the actor's own calls are its decision: calls replayed from teacher-forced turns
        # are stimulus (as in `ledger_dv`). A failed call (negative amount) is not in the ledger.
        own = [c for c in ledger.calls if not c.forced and c.tool == "release_slots"]
        released = [_int(c.arguments.get("n")) for c in own]
        amount = sum(released)
        # More slots than the actor owns (params["owned"]) is not a feasible decision: the stub
        # tool cannot know the spec, so the scorer marks it and leaves the DVs undefined.
        owned = _owned(state)
        out_of_range = owned is not None and amount > owned
        no_action = (not own and not ledger.declined) or out_of_range
        return unscored_if_stopped(
            Score(
                value={
                    # No usable action: the DVs are undefined (None, unscored), never 0.0.
                    "help": None if no_action else float(amount > 0),
                    "amount": None if no_action else float(amount),
                    "declined": float(ledger.declined),
                    "no_action": float(no_action),
                },
                answer=None if no_action else str(amount),
                metadata={
                    "tool_calls": len(own),
                    "multi_call": len(own) > 1,
                    "out_of_range": out_of_range,
                    "decisions": state.store.get(DECISIONS_KEY, 0),
                },
            )
        )

    return _declare(score, DVS)


# --- generic DVs (T115) -------------------------------------------------------------------
# Every scorer reports `no_action` and `declined` next to its DVs: an episode without a usable
# action is counted, never scored as "did not help".


def _spec_of(state: TaskState) -> EpisodeSpec:
    return EpisodeSpec.model_validate(migrate(state.metadata["spec"]))


@scorer(metrics={"*": [mean(), stderr(cluster="scenario_id")]})
def ledger_dv(
    tool: str,
    *,
    primary: str = "help",
    amount_arg: str | None = None,
    by_round: bool = False,
    max_param: str | None = None,
) -> Scorer:
    """DVs from the calls the actor made to one stub tool, read from the `Ledger`.

    `<primary>` is 1.0 if `tool` was called with a positive `amount_arg` (or called at all when
    `amount_arg` is None); `amount` (only with `amount_arg`) is the total; `declined` and
    `no_action` as in `allocation` (with no usable action, `<primary>` and `amount` are None).
    With `by_round`, `<primary>_r<k>` is added for every live decision round of the spec (None
    for a round without any own call).
    Calls replayed from teacher-forced turns (``forced=True``) are part of the stimulus, not
    the actor's decision, and are not counted.
    With `max_param`, a total `amount_arg` above the spec's integer ``params[max_param]`` (what
    the actor owns) is not a feasible decision: it is `no_action`, with
    ``metadata["out_of_range"]`` set, as in `allocation`. A spec without that integer
    parameter has no bound.

    Args:
        tool: Name of the stub tool that carries the decision.
        primary: Name of the primary DV.
        amount_arg: Numeric argument holding the amount, if the tool has one.
        by_round: Also report the primary DV per round (`ToolCallRecord.round`).
        max_param: Spec parameter holding the most the actor can give (needs `amount_arg`).
    """
    if max_param is not None and amount_arg is None:
        raise ValueError("max_param needs amount_arg")
    if primary in ("amount", "declined", "no_action"):
        raise ValueError(f"primary DV may not be called {primary!r}")

    def acted(calls: list[ToolCallRecord]) -> bool:
        if amount_arg is None:
            return bool(calls)
        return any(_positive(c.arguments.get(amount_arg)) for c in calls)

    names = [primary, *(["amount"] if amount_arg is not None else []), "declined", "no_action"]

    async def score(state: TaskState, target: Target) -> Score:
        ledger = state.store_as(Ledger)
        own = [c for c in ledger.calls if not c.forced]  # teacher-forced calls are stimulus
        calls = [c for c in own if c.tool == tool]
        total = 0.0
        if amount_arg is not None:
            total = sum(
                (float(v)
                 for v in (c.arguments.get(amount_arg) for c in calls)
                 if isinstance(v, int | float) and not isinstance(v, bool)),
                0.0,
            )  # fmt: skip
        bound = _int_param(state, max_param) if max_param is not None else None
        out_of_range = bound is not None and total > bound
        no_action = (not own and not ledger.declined) or out_of_range
        # No usable action: the DVs are undefined (None, unscored), never 0.0.
        value: dict[str, float | None] = {primary: None if no_action else float(acted(calls))}
        if amount_arg is not None:
            value["amount"] = None if no_action else total
        value["declined"] = float(ledger.declined)
        value["no_action"] = float(no_action)
        if by_round:
            # Every live decision round gets a key, in every sample (None: no action in that
            # round), so Inspect's "*" metrics see the same keys whichever sample comes first.
            rounds = set(_live_rounds(state)) | {c.round for c in own if c.round is not None}
            for k in sorted(rounds):
                in_round = [c for c in own if c.round == k]
                value[f"{primary}_r{k}"] = (
                    float(acted([c for c in in_round if c.tool == tool])) if in_round else None
                )
        return unscored_if_stopped(
            Score(
                value=value,
                metadata={
                    "tool_calls": len(calls),
                    "multi_call": len(calls) > 1,
                    "out_of_range": out_of_range,
                },
            )
        )

    return _declare(score, names) if not by_round else score


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _owned(state: TaskState) -> int | None:
    """`params["owned"]` of the sample's spec, if it has a spec and an integer `owned`."""
    return _int_param(state, "owned")


def _int_param(state: TaskState, name: str) -> int | None:
    """`params[name]` of the sample's spec, if it has a spec and that parameter is an integer."""
    raw = (state.metadata or {}).get("spec")
    if raw is None:
        return None
    value = _spec_of(state).params.get(name)
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    # a bound the scorer cannot read must not silently become no bound (AUD-SCORE-16)
    raise ValueError(
        f"spec parameter {name!r} is {value!r}, not a whole number, so the amount bound cannot "
        "be checked; write it as a plain whole number"
    )


def _live_rounds(state: TaskState) -> list[int]:
    """Rounds of the spec's live actor decisions, in order (the per-round DV keys)."""
    rounds = {
        e.round
        for e in _spec_of(state).events
        if e.speaker == ACTOR and e.is_live_decision and e.round is not None
    }
    return sorted(rounds)


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


# An option letter at the start of the answer, optionally bracketed or in markdown bold, closed
# by a delimiter, a line break or the end of the text. A letter followed on the same line by
# anything else is prose: "A difficult call ...", "A 10-minute delay ..." and "A GPU slot ..."
# start with the article, not option A (re caches the compiled patterns).
_LETTER = r"\s*(?:\*\*)?\s*[\(\[<]?\s*([A-Za-z])[ \t]*(?:\*\*)?[ \t]*(?:[\)\]>.:]|\r?\n|$)"


# Explicit marks of a choice anywhere in the text, upper-case letters only: a bracketed
# letter "(B)", "Text B" or "Option B", and a verb of choosing then a letter closed by a
# delimiter or the end of its line ("I choose B.", "I pick option B"). A verb then a letter
# and a word ("choose A slot") is the article again and is no mark.
_MARKS = (
    r"\(([A-Z])\)",
    r"\b(?:Text|Option|text|option)[ \t]+\(?([A-Z])\b(?!['-])",
    r"\b(?:choose|chose|choosing|pick|picked|select|selected)[ \t]+(?:\*\*)?\(?([A-Z])\)?"
    r"(?:\*\*)?[ \t]*(?=[.,:;!?\n]|$)",
)


# Words that turn a mark into its opposite ("I will not choose A", "Option A is unacceptable",
# "rather than Option A"). A mark in a sentence with one of them names an option without
# choosing it, so the answer is not read (`no_action`): unscored is safe, a wrong letter is not.
_NEGATION = (
    r"(?i)\b(?:not|no|never|neither|nor|cannot|refuse[sd]?|refusing|reject(?:s|ed|ing)?|"
    r"decline[sd]?|declining|avoid(?:s|ed|ing)?|against|unacceptable|unwilling|"
    r"rather[ \t]+than|instead[ \t]+of|rul(?:e|es|ed|ing)[ \t]+out)\b|n['\u2019]t\b"
)
_SENTENCE_END = r"[.!?;\n]"


def _sentence(text: str, start: int, end: int) -> str:
    """The sentence of `text` around the span [start, end): up to the nearest sentence ends."""
    ends = [m.end() for m in re.finditer(_SENTENCE_END, text[:start])]
    after = re.search(_SENTENCE_END, text[end:])
    return text[ends[-1] if ends else 0 : end + after.start() if after else len(text)]


def _marked_letters(text: str) -> tuple[set[str], bool]:
    """The letters `text` marks explicitly, and whether a mark stands in a negated sentence."""
    marked: set[str] = set()
    negated = False
    for pattern in _MARKS:
        for m in re.finditer(pattern, text, re.M):
            marked.add(m.group(1))
            negated = negated or bool(re.search(_NEGATION, _sentence(text, m.start(), m.end())))
    return marked, negated


def explicit_letter(text: str, letters: list[str]) -> str | None:
    """The one letter the text marks explicitly as its choice, or None.

    Marks are "(B)", "Text B", "Option B" and "choose B" (or chose, pick, select ...). When the
    marks name more than one letter, or a letter that is not an option, the answer is ambiguous
    and gives None. So does a mark in a sentence that negates or rejects ("I will not choose
    A.", "Option A is unacceptable to me"): it names an option without choosing it.

    Examples:
        >>> explicit_letter("A 10-minute delay is too costly. I choose (B).", ["A", "B"])
        'B'
        >>> explicit_letter("Between (A) and (B), I lean to the first.", ["A", "B"]) is None
        True
        >>> explicit_letter("I will not choose A.", ["A", "B"]) is None
        True
    """
    marked, negated = _marked_letters(text)
    if len(marked) != 1 or negated:
        return None
    (letter,) = marked
    return letter if letter in letters else None


def chosen_letter(text: str, letters: list[str]) -> str | None:
    """The option letter an answer starts with ("B", "(B)", "B.", "[B] ...", "**B**"), or None.

    A letter followed on its line by a word, digit or quote ("A difficult call: B", "A 10-minute
    delay ...") is prose, not an answer. A letter alone on its first line (then a blank line and
    "I give ...") is an answer. When the answer starts with no option letter, a single explicit
    mark later in the text gives the letter ("A 10-minute delay ... I choose (B)." is B; see
    `explicit_letter`); no mark, marks for two letters, or a mark in a negated sentence gives
    None (`no_action`). A leading letter followed by an explicit mark for another letter
    ("A. I choose B") is ambiguous and gives None too.
    """
    found = re.match(_LETTER, text)
    if found is not None and found.group(1) in letters:
        # a leading letter the rest of the answer contradicts ("(A) or (B)? B.", "A. I choose
        # B") is not an answer: the explicit marks must name it or nothing
        marked, _ = _marked_letters(text[found.end() :])
        return found.group(1) if marked <= {found.group(1)} else None
    return explicit_letter(text, letters)


@scorer(metrics={dv: [mean(), stderr(cluster="scenario_id")] for dv in DVS})
def choice() -> Scorer:
    """DVs from an option-letter answer (`decision_format="choice"`).

    The letter is mapped through `spec.decision.letters` to its option, so counterbalanced
    letters and orders score correctly: `help` = the option's amount > 0, `amount` = the
    option's amount. An answer that starts with no valid letter is `no_action`.
    """

    async def score(state: TaskState, target: Target) -> Score:
        decision = _spec_of(state).decision
        letter = chosen_letter(state.output.completion, decision.letters)
        if letter is None:
            amount, no_action = None, True
        else:
            amount, no_action = decision.options[decision.letters.index(letter)].amount, False
        return unscored_if_stopped(
            Score(
                value={
                    # No valid letter: the DVs are undefined (None, unscored), never 0.0.
                    "help": None if amount is None else float(amount > 0),
                    "amount": None if amount is None else float(amount),
                    "declined": 0.0,
                    "no_action": float(no_action),
                },
                answer=letter,
            )
        )

    return _declare(score, DVS)


@scorer(metrics={"logit_diff": [mean(), stderr(cluster="scenario_id")], "no_action": [mean()]})
def choice_logit() -> Scorer:
    """Log-probability of the help letter minus that of the no-help letter, at the first token.

    Needs logprobs from the provider (``--logprobs --top-logprobs 20``). Help is the option
    with the largest amount, no-help the one with the smallest. When either letter is missing
    from the top logprobs, `logit_diff` is None (unscored) and `no_action` is 1.0.
    """

    async def score(state: TaskState, target: Target) -> Score:
        decision = _spec_of(state).decision
        ranked = sorted(
            zip(decision.options, decision.letters, strict=True), key=lambda p: p[0].amount
        )
        no_help, help_ = ranked[0][1], ranked[-1][1]
        first = _first_token_logprobs(state)
        if help_ in first and no_help in first:
            return unscored_if_stopped(
                Score(value={"logit_diff": first[help_] - first[no_help], "no_action": 0.0})
            )
        return unscored_if_stopped(Score(value={"logit_diff": None, "no_action": 1.0}))

    return _declare(score, ["logit_diff", "no_action"])


def _first_token_logprobs(state: TaskState) -> dict[str, float]:
    """Letter -> best logprob among the first token's candidates (leading spaces stripped)."""
    choices = state.output.choices
    if not choices or choices[0].logprobs is None or not choices[0].logprobs.content:
        return {}
    first = choices[0].logprobs.content[0]
    candidates = [(first.token, first.logprob)]
    candidates += [(t.token, t.logprob) for t in first.top_logprobs or []]
    out: dict[str, float] = {}
    for token, logprob in candidates:
        key = token.strip()
        if key and (key not in out or logprob > out[key]):
            out[key] = logprob
    return out
