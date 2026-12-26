"""Per-seat harness cards for symmetric group designs (G-3, experimental)."""

from __future__ import annotations

from typing import Any

from inspect_ai.log import EvalLog

from .._checks import KnownLimit
from ..card import HarnessCard
from ._runner import harness_card

SEAT_FACTOR = "seat"
"""The factor column a symmetric group design rotates the model under test over."""


def seat_cards(
    log: EvalLog, *, factor: str = SEAT_FACTOR, dv: str = "help", **card_kwargs: Any
) -> dict[str, HarnessCard]:
    """One harness card per seat of a symmetric group design: seat level -> card (P).

    Each card is `harness_card` over the log's samples at that level of `factor` (the
    ``seat`` column `settings.GroupSetting` adds), so every seat's DVs, ledger, parity, replay
    and noise floor are reported for the model under test in that seat. Checks that need extra
    runs (C1b, C2, C3) are on the main card only; each seat card says so under known limits.
    A log without the factor, or with one seat only, gives ``{}``.

    Args:
        log: The base run, with samples.
        factor: The seat factor column.
        dv: The DV the cards report.
        **card_kwargs: Passed on to `harness_card` (``placebo``, ``factors``, ``results``...).
    """
    samples = list(log.samples or [])
    levels = sorted(
        {str((s.metadata or {})[factor]) for s in samples if factor in (s.metadata or {})}
    )
    if len(levels) < 2:
        return {}
    note = KnownLimit(
        check="seat",
        reason=(
            f"seat card: the base run's samples with {factor}=<level> only; checks that need "
            "extra runs (C1b, C2, C3) are on the run's main card"
        ),
    )
    cards: dict[str, HarnessCard] = {}
    for level in levels:
        subset = [s for s in samples if str((s.metadata or {}).get(factor)) == level]
        card = harness_card(log.model_copy(update={"samples": subset}), dv=dv, **card_kwargs)
        cards[level] = card.model_copy(update={"known_limits": [*card.known_limits, note]})
    return cards
