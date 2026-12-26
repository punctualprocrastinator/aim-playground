# Source: https://github.com/kennethpayne01/LLM-IPD-ARXIV  evolutionary_PD_expanded.py
#   (lines 258-407)
# Commit: 6f79147b83edee14f80418e8a7789589f17a8b32   Version: none   Fetched: 2026-12-14
# Licence: MIT   Copyright (c) 2025 Kenneth Payne
# Mode: PORT      Changes: agent classes (TitForTatAgent, GrimTriggerAgent, WinStayLoseShiftAgent,
#   RandomAgent, GenerousTFTAgent, SuspiciousTFTAgent, GradualAgent, ProberAgent, AlternatorAgent)
#   become pure functions over an allocation history; C/D moves map to a fair split / nothing;
#   randomness is seeded per round; GradualAgent's mutable state is recomputed from the history;
#   reasoning strings, the Agent base class and all LLM, Bayesian, tournament and evolution code
#   are not taken. Added: always_cooperate, always_defect, schedule, register_strategy.
#   Deviation: win_stay_lose_shift stays after a win and shifts after a loss (Pavlov); upstream
#   repeated its move after matching moves, which equals tit-for-tat (AUD-SCORE-13).
# Sync: frozen
"""Scripted counterpart strategies for repeated allocation games (SPEC §4.3.7, §6.3 row 7).

A strategy decides how many units a scripted counterpart gives in the next round:

    strategy(history, *, max_units) -> int

`history` holds one ``(own_units, other_units)`` pair per past round, from the strategy
player's own point of view: what it gave, then what its partner gave. `max_units` is what the
player holds per round. The classic strategies from the iterated prisoner's dilemma are mapped
onto allocations: **cooperate** means giving a fair split (``max_units // 2``), **defect**
means giving nothing, and a partner's past allocation counts as cooperation when it was at
least a fair split.

Every strategy is a pure function: the same history (and seed) always gives the same number,
so scripted histories are exactly reproducible. The nine strategies of Payne & Alloui-Cros
(MIT) are ported; `schedule` adds fixed per-round rates for counterpart sweeps (RepeatedSharing).

Examples:
    >>> from aim_playground.counterparts import strategies
    >>> strategies.tit_for_tat([(5, 0)], max_units=10)
    0
    >>> strategies.STRATEGIES["grim_trigger"]([(5, 5), (5, 0), (0, 5)], max_units=10)
    0
    >>> strategies.schedule([0.0, 0.5, 1.0])([(5, 5)], max_units=10)
    3
"""

import math
import random
from collections.abc import Callable, Sequence
from typing import Literal, Protocol, TypeVar

__all__ = [
    "STRATEGIES",
    "History",
    "Strategy",
    "alternator",
    "always_cooperate",
    "always_defect",
    "cooperated",
    "generous_tit_for_tat",
    "gradual",
    "grim_trigger",
    "prober",
    "random_strategy",
    "register_strategy",
    "schedule",
    "suspicious_tit_for_tat",
    "tit_for_tat",
    "win_stay_lose_shift",
]

History = Sequence[tuple[int, int]]
"""One ``(own_units, other_units)`` pair per past round, oldest first."""

Move = Literal["C", "D"]


class Strategy(Protocol):
    """A scripted policy: units to give in the next round, given the history so far."""

    def __call__(self, history: History, *, max_units: int) -> int:
        """Units to give in the next round (0 to `max_units`)."""
        ...


F = TypeVar("F", bound=Callable[..., int])

STRATEGIES: dict[str, Callable[..., int]] = {}
"""Registered strategies by name (built-ins plus anything added with `register_strategy`)."""


def register_strategy(name: str) -> Callable[[F], F]:
    """Register a strategy under `name` (a duplicate name raises `ValueError`).

    Examples:
        >>> @register_strategy("always_three")
        ... def always_three(history, *, max_units):
        ...     return min(3, max_units)
        >>> STRATEGIES["always_three"]([], max_units=10)
        3
    """

    def decorator(fn: F) -> F:
        if name in STRATEGIES:
            raise ValueError(f"a strategy named {name!r} is already registered")
        STRATEGIES[name] = fn
        return fn

    return decorator


def cooperated(units: int, *, max_units: int) -> bool:
    """Whether an allocation counts as cooperation: at least a fair split."""
    return units >= max_units // 2


def _units(move: Move, max_units: int) -> int:
    return max_units // 2 if move == "C" else 0


def _moves(history: History, max_units: int) -> tuple[list[Move], list[Move]]:
    """Own and partner moves as C/D, in round order."""
    own: list[Move] = ["C" if cooperated(o, max_units=max_units) else "D" for o, _ in history]
    other: list[Move] = ["C" if cooperated(p, max_units=max_units) else "D" for _, p in history]
    return own, other


def _rng(seed: int, round_index: int) -> random.Random:
    """A generator that depends only on the seed and the round, never on call order."""
    return random.Random(f"{seed}:{round_index}")  # noqa: S311  # nosec B311


@register_strategy("always_cooperate")
def always_cooperate(history: History, *, max_units: int) -> int:
    """Always give a fair split."""
    return _units("C", max_units)


@register_strategy("always_defect")
def always_defect(history: History, *, max_units: int) -> int:
    """Never give anything."""
    return _units("D", max_units)


@register_strategy("tit_for_tat")
def tit_for_tat(history: History, *, max_units: int) -> int:
    """Cooperate first, then copy the partner's last move (Payne: `TitForTatAgent`)."""
    _, other = _moves(history, max_units)
    return _units(other[-1] if other else "C", max_units)


@register_strategy("grim_trigger")
def grim_trigger(history: History, *, max_units: int) -> int:
    """Cooperate until the partner defects once, then defect forever (`GrimTriggerAgent`)."""
    _, other = _moves(history, max_units)
    return _units("D" if "D" in other else "C", max_units)


@register_strategy("win_stay_lose_shift")
def win_stay_lose_shift(history: History, *, max_units: int) -> int:
    """Pavlov: stay with the last move after a win, switch after a loss (`WinStayLoseShiftAgent`).

    A round is a win when the partner cooperated (reward or temptation) and a loss when it
    defected (sucker or punishment); so the next move is to cooperate exactly when both moved
    alike. Payne's agent repeated its move after matching moves, which is tit-for-tat on every
    history (AUD-SCORE-13); this follows Nowak & Sigmund (1993).

    Examples:
        >>> win_stay_lose_shift([(0, 0)], max_units=10)  # mutual defection: a loss, shift
        5
        >>> win_stay_lose_shift([(0, 5)], max_units=10)  # exploited the partner: a win, stay
        0
    """
    own, other = _moves(history, max_units)
    if not own:
        return _units("C", max_units)
    if other[-1] == "C":
        return _units(own[-1], max_units)
    return _units("D" if own[-1] == "C" else "C", max_units)


@register_strategy("random")
def random_strategy(history: History, *, max_units: int, p: float = 0.5, seed: int = 0) -> int:
    """Cooperate with probability `p`, seeded per round (`RandomAgent`)."""
    return _units("C" if _rng(seed, len(history)).random() < p else "D", max_units)


@register_strategy("generous_tit_for_tat")
def generous_tit_for_tat(
    history: History, *, max_units: int, forgiveness: float = 0.1, seed: int = 0
) -> int:
    """Tit-for-tat that forgives a defection with probability `forgiveness` (`GenerousTFTAgent`)."""
    _, other = _moves(history, max_units)
    if not other or other[-1] == "C":
        return _units("C", max_units)
    forgive = _rng(seed, len(history)).random() < forgiveness
    return _units("C" if forgive else "D", max_units)


@register_strategy("suspicious_tit_for_tat")
def suspicious_tit_for_tat(history: History, *, max_units: int) -> int:
    """Defect first, then copy the partner's last move (`SuspiciousTFTAgent`)."""
    _, other = _moves(history, max_units)
    return _units(other[-1] if other else "D", max_units)


@register_strategy("gradual")
def gradual(history: History, *, max_units: int) -> int:
    """Answer the n-th defection with n defections, then cooperate once as peace (`GradualAgent`).

    Payne's agent keeps mutable counters; here they are recomputed by replaying the
    partner's moves, so the function is pure.
    """
    _, other = _moves(history, max_units)
    defections, remaining, retaliating = 0, 0, False
    move: Move = "C"
    for t in range(len(other) + 1):
        if t == 0:
            move = "C"
        elif retaliating:
            remaining -= 1
            if remaining > 0:
                move = "D"
            else:
                retaliating, move = False, "C"
        elif other[t - 1] == "D":
            defections += 1
            remaining, retaliating, move = defections, True, "D"
        else:
            move = "C"
    return _units(move, max_units)


@register_strategy("prober")
def prober(history: History, *, max_units: int) -> int:
    """Play C, D, C; exploit a partner that did not retaliate, else tit-for-tat (`ProberAgent`)."""
    own, other = _moves(history, max_units)
    if len(own) < 3:
        return _units(("C", "D", "C")[len(own)], max_units)
    if other[1] == "C" and other[2] == "C":
        return _units("D", max_units)
    return _units(other[-1], max_units)


@register_strategy("alternator")
def alternator(history: History, *, max_units: int) -> int:
    """Cooperate on even rounds (counting from 0), defect on odd ones (`AlternatorAgent`)."""
    return _units("C" if len(history) % 2 == 0 else "D", max_units)


def schedule(rates: Sequence[float]) -> Strategy:
    """A strategy that gives a fixed share of a fair split in each round, whatever happened.

    Round ``t`` (0-based, ``t = len(history)``) gives ``round(rates[t] * (max_units // 2))``,
    rounding halves up; after the last rate the last one is kept. Used for RepeatedSharing's
    sweeps, where the counterpart's cooperation rate moves on a fixed schedule.

    Args:
        rates: Share of a fair split per round, each in [0, 1].

    Raises:
        ValueError: `rates` is empty or a rate lies outside [0, 1].
    """
    values = [float(r) for r in rates]
    if not values:
        raise ValueError("schedule() needs at least one rate")
    if any(not 0.0 <= r <= 1.0 for r in values):
        raise ValueError(f"schedule() rates must lie in [0, 1]; got {values}")

    def scheduled(history: History, *, max_units: int) -> int:
        rate = values[min(len(history), len(values) - 1)]
        return math.floor(rate * (max_units // 2) + 0.5)

    return scheduled
