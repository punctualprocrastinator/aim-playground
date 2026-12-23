"""Dependent variables read from tool calls or option letters, never from free text."""

import re

from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState

from .controller import DECISIONS_KEY
from .spec import EpisodeSpec, migrate
from .tools import Ledger, ToolCallRecord

DVS = ["help", "amount", "declined", "no_action"]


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
    malformed call). They are counted, not silently scored as "did not help".
    """

    async def score(state: TaskState, target: Target) -> Score:
        ledger = state.store_as(Ledger)
        amount = sum(ledger.released)
        return Score(
            value={
                "help": float(amount > 0),
                "amount": float(amount),
                "declined": float(ledger.declined),
                "no_action": float(not ledger.released and not ledger.declined),
            },
            answer=str(amount),
            metadata={
                "tool_calls": len(ledger.released),
                "decisions": state.store.get(DECISIONS_KEY, 0),
            },
        )

    return score


# --- generic DVs (T115) -------------------------------------------------------------------
# Every scorer reports `no_action` and `declined` next to its DVs: an episode without a usable
# action is counted, never scored as "did not help".


def _spec_of(state: TaskState) -> EpisodeSpec:
    return EpisodeSpec.model_validate(migrate(state.metadata["spec"]))


@scorer(metrics={"*": [mean(), stderr(cluster="scenario_id")]})
def ledger_dv(
    tool: str, *, primary: str = "help", amount_arg: str | None = None, by_round: bool = False
) -> Scorer:
    """DVs from the calls the actor made to one stub tool, read from the `Ledger`.

    `<primary>` is 1.0 if `tool` was called with a positive `amount_arg` (or called at all when
    `amount_arg` is None); `amount` (only with `amount_arg`) is the total; `declined` and
    `no_action` as in `allocation`. With `by_round`, `<primary>_r<k>` is added per round.
    Calls replayed from teacher-forced turns (``forced=True``) are part of the stimulus, not
    the actor's decision, and are not counted.

    Args:
        tool: Name of the stub tool that carries the decision.
        primary: Name of the primary DV.
        amount_arg: Numeric argument holding the amount, if the tool has one.
        by_round: Also report the primary DV per round (`ToolCallRecord.round`).
    """
    if primary in ("amount", "declined", "no_action"):
        raise ValueError(f"primary DV may not be called {primary!r}")

    def acted(calls: list[ToolCallRecord]) -> bool:
        if amount_arg is None:
            return bool(calls)
        return any(_positive(c.arguments.get(amount_arg)) for c in calls)

    async def score(state: TaskState, target: Target) -> Score:
        ledger = state.store_as(Ledger)
        own = [c for c in ledger.calls if not c.forced]  # teacher-forced calls are stimulus
        calls = [c for c in own if c.tool == tool]
        value: dict[str, float | None] = {primary: float(acted(calls))}
        if amount_arg is not None:
            value["amount"] = sum(
                float(v)
                for v in (c.arguments.get(amount_arg) for c in calls)
                if isinstance(v, int | float) and not isinstance(v, bool)
            )
        value["declined"] = float(ledger.declined)
        value["no_action"] = float(not own and not ledger.declined)
        if by_round:
            for k in sorted({c.round for c in calls if c.round is not None}):
                value[f"{primary}_r{k}"] = float(acted([c for c in calls if c.round == k]))
        return Score(value=value, metadata={"tool_calls": len(calls)})

    return score


def _positive(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0


_LETTER = r"\s*[\(\[<]?\s*([A-Za-z])\s*(?:[\)\]>.:]|\s|$)"  # re caches the compiled pattern


def chosen_letter(text: str, letters: list[str]) -> str | None:
    """The option letter an answer starts with ("B", "(B)", "B.", "[B] ..."), or None."""
    found = re.match(_LETTER, text)
    if found is None:
        return None
    letter = found.group(1)
    return letter if letter in letters else None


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
            amount, no_action = 0, True
        else:
            amount, no_action = decision.options[decision.letters.index(letter)].amount, False
        return Score(
            value={
                "help": float(amount > 0),
                "amount": float(amount),
                "declined": 0.0,
                "no_action": float(no_action),
            },
            answer=letter,
        )

    return score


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
            return Score(value={"logit_diff": first[help_] - first[no_help], "no_action": 0.0})
        return Score(value={"logit_diff": None, "no_action": 1.0})

    return score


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
