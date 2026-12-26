"""A hard spending cap over every model call of one run (`aim run --cost-limit`).

Inspect's own ``cost_limit`` applies to one sample and is checked after a call has been paid
for; a run of many samples, audit runs and the C7 probe has no total. `RunBudget` is the run's
total: before each call it reserves the call's **worst case** (an upper bound on the input
tokens times the highest input price, plus the output-token bound times the output price) and
refuses the call when spent + reserved + worst case would pass the cap. After the call the
reservation is replaced by its actual cost; a failed attempt that Inspect retries releases its
reservation. A call that would fit once the calls in flight are settled waits for them rather
than being refused, so concurrency does not stop samples early. A refused call raises
Inspect's `LimitExceededError` (type ``cost``): the sample stops cleanly at the cost limit, the
run goes on to write its card and receipt, and the sample reads as stopped by the limit, never
as the model's choice.

The worst case is a bound, not an estimate: input tokens are bounded by the UTF-8 bytes of the
messages and tool schemas (a token is at least one byte), output tokens by the ``max_tokens`` the
call carries (else what the provider applies without one: its default or the model's limit; a
call with neither is refused). A call that returns without reporting token usage is charged its
worst case (when its caller makes its next call, or at the end of the run). So the run can
stop with part of the cap unspent, never spend more than the cap, as long as the provider bills
what it reports. Keep a spending limit on the provider's dashboard as well.

Inspect delivers hook events for every model call of every eval in the process; the budget
counts only while armed (`armed`), which `aim run` does for the whole run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from inspect_ai.hooks import BeforeModelGenerate, Hooks, ModelRetry, ModelUsageData, hooks
from inspect_ai.util import LimitExceededError

__all__ = [
    "FREE_PROVIDERS",
    "MESSAGE_OVERHEAD_TOKENS",
    "Price",
    "RunBudget",
    "armed",
    "current",
    "input_token_bound",
]

FREE_PROVIDERS: Final = ("aim", "mockllm")
"""Providers whose calls cost nothing (offline stand-ins)."""

SETTLE_POLL_SECONDS: Final = 0.05
"""How often a call that waits for calls in flight to settle checks the budget again."""

MESSAGE_OVERHEAD_TOKENS: Final = 16
"""Tokens allowed per message for role and format markers in the input bound."""


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens (Inspect's `ModelCost` fields)."""

    input: float
    output: float
    input_cache_write: float
    input_cache_read: float

    @property
    def worst_input(self) -> float:
        """The highest price any input token can be billed at (a 1-hour cache write is 2x)."""
        return max(self.input, 2 * self.input_cache_write, self.input_cache_read)

    @classmethod
    def of(cls, cost: Any) -> Price:
        """From an Inspect `ModelCost` (or anything with its four fields)."""
        return cls(
            input=float(cost.input), output=float(cost.output),
            input_cache_write=float(cost.input_cache_write),
            input_cache_read=float(cost.input_cache_read),
        )  # fmt: skip


def input_token_bound(input: list[Any], tools: list[Any]) -> int:
    """An upper bound on a request's input tokens: UTF-8 bytes of its text and tool schemas.

    Every token of a byte-level tokenizer covers at least one byte, so the bytes bound the
    tokens; each message adds `MESSAGE_OVERHEAD_TOKENS` for its role and format markers.
    """
    total = 0
    for message in input:
        total += len(message.text.encode("utf-8", "surrogatepass")) + MESSAGE_OVERHEAD_TOKENS
        calls: list[Any] = list(getattr(message, "tool_calls", None) or [])
        for call in calls:
            name: str = str(call.function)
            total += len(json.dumps(call.arguments, default=str).encode("utf-8")) + len(
                name.encode("utf-8")
            )
    for tool in tools:
        total += len(json.dumps(tool.model_dump(exclude_none=True), default=str).encode("utf-8"))
    return total


@dataclass
class RunBudget:
    """The spending state of one run: cap, prices, what is spent and what is reserved."""

    cap: float
    prices: dict[str, Price]
    output_bounds: dict[str, int] = field(default_factory=dict[str, int])
    """Model -> output-token bound for calls that carry no ``max_tokens``."""
    spent: float = 0.0
    refused: int = 0
    calls: int = 0
    unreported: int = 0
    """Calls that ended without reporting token usage: each is charged its worst case."""
    _holds: list[_Hold] = field(default_factory=list["_Hold"])
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cap) and self.cap > 0):
            raise ValueError(f"the cost cap must be a positive finite number, got {self.cap}")

    @property
    def reserved(self) -> float:
        """US dollars reserved for calls in flight."""
        return sum(h.worst for h in self._holds)

    def _take(self, model: str, owner: int | None) -> _Hold | None:
        """Remove and return the hold of `owner` on `model`, else the oldest hold on `model`."""
        mine = [h for h in self._holds if h.model == model and h.owner == owner]
        any_ = [h for h in self._holds if h.model == model]
        found = mine or any_
        if not found:
            return None
        self._holds.remove(found[0])
        return found[0]

    def price(self, model: str) -> Price | None:
        """The price of `model` (free providers cost 0); None when the run has none."""
        if model.split("/", 1)[0] in FREE_PROVIDERS:
            return Price(0.0, 0.0, 0.0, 0.0)
        return self.prices.get(model)

    def worst_case(
        self, model: str, input: list[Any], tools: list[Any], max_tokens: int | None
    ) -> float:
        """The most one call to `model` with this input can cost, in US dollars."""
        price = self.price(model)
        if price is None:
            raise LimitExceededError(
                "cost", value=math.inf, limit=self.cap,
                message=f"no price for {model}: a capped run cannot call a model it cannot price",
            )  # fmt: skip
        if price.input == price.output == price.input_cache_write == price.input_cache_read == 0:
            return 0.0
        bound = max_tokens if max_tokens is not None else self.output_bounds.get(model)
        if bound is None and price.output == 0:
            bound = 0  # free output adds nothing, whatever its length
        if bound is None:
            raise LimitExceededError(
                "cost", value=math.inf, limit=self.cap,
                message=f"no output-token bound for {model}: pass --max-tokens N",
            )  # fmt: skip
        tokens_in = input_token_bound(input, tools)
        return (tokens_in * price.worst_input + bound * price.output) / 1_000_000

    def fits_after_settling(self, worst: float) -> bool:
        """Whether `worst` would fit once the calls in flight are settled (spent + worst)."""
        with self._lock:
            return self.spent + worst <= self.cap

    def reserve(
        self, model: str, worst: float, *, count_refusal: bool = True, owner: int | None = None
    ) -> None:
        """Reserve `worst` for a call, or raise LimitExceededError when it could pass the cap."""
        with self._lock:
            committed = self.spent + self.reserved
            if committed + worst > self.cap:
                self.refused += int(count_refusal)
                raise LimitExceededError(
                    "cost", value=committed + worst, limit=self.cap,
                    message=f"run cost cap ${self.cap:.4f}: ${committed:.4f} spent or reserved, "
                    f"and this call to {model} could cost up to ${worst:.4f}",
                )  # fmt: skip
            self._holds.append(_Hold(model, worst, owner))
            self.calls += 1

    def release(self, model: str, owner: int | None = None) -> None:
        """Drop the reservation of a failed attempt (it is retried)."""
        with self._lock:
            self._take(model, owner)

    def settle(self, model: str, usage: Any, owner: int | None = None) -> None:
        """Replace a call's reservation by its actual cost."""
        from inspect_ai.model._model import compute_model_cost

        price = self.price(model)
        cost = compute_model_cost(_cost(price), usage) if price is not None else 0.0
        with self._lock:
            self._take(model, owner)
            self.spent += cost

    def settle_unreported(self, owner: int | None) -> None:
        """Charge every hold of `owner` at its worst case: those calls ended without usage.

        A caller makes one call at a time, so when it starts a call, any hold it still has is a
        call that returned without reporting token usage (Inspect emits no usage event then).
        Left reserved, it would never be settled and later calls could wait for ever
        (AUD-GROUP-31); charged at its worst case, the cap still holds.
        """
        if owner is None:
            return
        with self._lock:
            for hold in [h for h in self._holds if h.owner == owner]:
                self._holds.remove(hold)
                self.spent += hold.worst
                self.unreported += 1

    def close(self) -> None:
        """Charge every hold left at the end of the run at its worst case (no usage came)."""
        with self._lock:
            self.unreported += len(self._holds)
            self.spent += sum(h.worst for h in self._holds)
            self._holds.clear()

    def summary(self) -> dict[str, Any]:
        """What the run spent, for run.json and the card."""
        return {
            "cap": self.cap, "spent": round(self.spent, 6), "reserved": round(self.reserved, 6),
            "calls": self.calls, "refused_calls": self.refused,
            "calls_without_usage": self.unreported,
        }  # fmt: skip


@dataclass
class _Hold:
    """One call's reservation: the model, its worst case, and the task that made the call."""

    model: str
    worst: float
    owner: int | None


def _owner() -> int | None:
    """The asyncio task making the current call (one call at a time per task), if any."""
    try:
        task = asyncio.current_task()
    except RuntimeError:
        return None
    return id(task) if task is not None else None


def _cost(price: Price) -> Any:
    from inspect_ai.model import ModelCost

    return ModelCost(
        input=price.input, output=price.output, input_cache_write=price.input_cache_write,
        input_cache_read=price.input_cache_read,
    )  # fmt: skip


_active: list[RunBudget] = []
"""The armed budgets, innermost last (empty: no capped run in progress)."""


def current() -> RunBudget | None:
    """The armed budget, if a capped run is in progress."""
    return _active[-1] if _active else None


class armed(contextlib.AbstractContextManager["RunBudget"]):  # used as a function
    """Count every model call made inside the block against `budget`."""

    def __init__(self, budget: RunBudget) -> None:
        self.budget = budget

    def __enter__(self) -> RunBudget:
        _active.append(self.budget)
        return self.budget

    def __exit__(self, *exc: object) -> None:
        _active.remove(self.budget)


@hooks(name="run_budget", description="AIM Playground: hard cost cap over every call of a run.")
class RunBudgetHook(Hooks):
    """Checks each model call against the armed `RunBudget` (`aim run --cost-limit`)."""

    def enabled(self) -> bool:
        return current() is not None

    async def on_before_model_generate(self, data: BeforeModelGenerate) -> None:
        budget = current()
        if budget is None:
            return
        owner = _owner()
        budget.settle_unreported(owner)  # this task's earlier call ended without usage
        try:
            await self._admit(budget, data, owner)
        except LimitExceededError:
            _note_refusal(data)
            raise

    async def _admit(self, budget: RunBudget, data: BeforeModelGenerate, owner: int | None) -> None:
        worst = budget.worst_case(data.model_name, data.input, data.tools, data.config.max_tokens)
        # A call that fits once the calls in flight are settled waits for them (their worst case
        # is reserved, their actual cost is usually far lower); one that cannot fit is refused.
        while budget.fits_after_settling(worst):
            with contextlib.suppress(LimitExceededError):
                budget.reserve(data.model_name, worst, count_refusal=False, owner=owner)
                return
            if budget.reserved == 0:
                break
            await asyncio.sleep(SETTLE_POLL_SECONDS)  # Inspect's default (asyncio) backend
        budget.reserve(data.model_name, worst, owner=owner)

    async def on_model_usage(self, data: ModelUsageData) -> None:
        if (budget := current()) is not None:
            budget.settle(data.model_name, data.usage, owner=_owner())

    async def on_model_retry(self, data: ModelRetry) -> None:
        if (budget := current()) is not None:
            budget.release(data.model_name, owner=_owner())


REFUSED_SOURCE: Final = "aim_playground/cost_refused"
"""Source of the transcript event that names a call the cost cap refused before it was sent."""


def _note_refusal(data: BeforeModelGenerate) -> None:
    """Record in the sample's transcript that the cap refused this call, so it was never sent.

    The send recorder sees every call before it goes out, refused ones included; C4 parity
    drops a send record whose input this event names (AUD-GROUP-32).
    """
    from inspect_ai.log import transcript

    from .hooks import input_sha256

    with contextlib.suppress(Exception):  # outside a sample there is no transcript to note in
        transcript().info(
            {"model": data.model_name, "input_sha256": input_sha256(data.input)},
            source=REFUSED_SOURCE,
        )


def prices_from(mapping: Mapping[str, Any]) -> dict[str, Price]:
    """Model -> `Price` from a loaded price file (`ModelCost` values)."""
    return {name: Price.of(cost) for name, cost in mapping.items()}
