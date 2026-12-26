"""A rough cost estimate for a planned run, labelled as rough everywhere it is shown.

Input tokens per call are estimated from the rendered prompt of the first episode (about four
characters per token, tool descriptions included); output tokens per call are an assumption the
user can change in Settings. Prices come from the user's Inspect model cost config file, else
from Inspect's own model data; when neither has a price, there is no estimate (and Inspect could
not enforce a cost cap either).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Final

import yaml

from ..settings import Setting

__all__ = ["CHARS_PER_TOKEN", "combine", "estimate", "price_of", "prompt_chars"]

CHARS_PER_TOKEN: Final = 4.0


def prompt_chars(setting: Setting) -> int:
    """Characters of the first episode's rendered prompt plus its tool descriptions."""
    from inspect_ai.tool import ToolDef

    from ..render import render

    specs = setting.get_specs()
    if not specs:
        return 0
    out = render(specs[0])
    chars = sum(len(m.content) for m in out.messages)
    for tool in setting.get_tools():
        d = ToolDef(tool)
        chars += len(d.name) + len(d.description) + 40 * len(d.parameters.properties)
    return chars


def price_of(model: str, prices_file: str | None) -> tuple[dict[str, float] | None, str]:
    """$ per million input and output tokens for `model`, and where the price came from."""
    if prices_file:
        path = Path(prices_file)
        try:
            text = path.read_text(encoding="utf-8")
            data: Any = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        except (OSError, ValueError, yaml.YAMLError):
            data = None
        entry = data.get(model) if isinstance(data, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if isinstance(entry, dict):
            try:
                found = {"input": float(entry["input"]), "output": float(entry["output"])}  # pyright: ignore[reportUnknownArgumentType]
            except (KeyError, TypeError, ValueError):
                found = None
            if found is not None and all(math.isfinite(v) and v >= 0 for v in found.values()):
                return found, f"prices file {path.name}"  # NaN, inf or negative: no price
    try:
        from inspect_ai.model import get_model_info

        info = get_model_info(model)
    except Exception:
        info = None
    if info is not None and info.cost is not None:
        return {"input": info.cost.input, "output": info.cost.output}, "Inspect model data"
    return None, "no price known"


def estimate(
    setting: Setting,
    *,
    model: str,
    calls: int,
    prices_file: str | None,
    output_tokens: int,
    prices: dict[str, float] | None = None,
) -> dict[str, Any]:
    """The rough estimate for `calls` model calls of `setting` to `model`.

    `prices` (the ones given with an added model) come before the prices file and Inspect's data.
    """
    if model.split("/", 1)[0] in ("aim", "mockllm"):
        return {"usd": 0.0, "free": True, "rough": True,
                "note": f"{model} is a mock model: free and offline."}  # fmt: skip
    tokens_in = round(prompt_chars(setting) / CHARS_PER_TOKEN)
    if prices is not None:
        price: dict[str, float] | None = {"input": prices["input"], "output": prices["output"]}
        source = "the prices you gave for this model"
    else:
        price, source = price_of(model, prices_file)
    base = {
        "free": False, "rough": True, "calls": calls, "input_tokens_per_call": tokens_in,
        "output_tokens_per_call": output_tokens, "price_source": source,
    }  # fmt: skip
    if price is None:
        return {**base, "usd": None, "note": (
            f"No price is known for {model}, so there is no estimate and a cost cap cannot be "
            "enforced. Add its prices (Models > Add model) or a prices file (Settings) to get "
            "both.")}  # fmt: skip
    usd = calls * (tokens_in * price["input"] + output_tokens * price["output"]) / 1_000_000
    return {**base, "usd": round(usd, 4), "price": price, "note": (
        f"Rough: about {tokens_in} input and {output_tokens} output tokens per call "
        f"(~{CHARS_PER_TOKEN:.0f} characters per token), {calls} calls, prices from {source}. "
        "Real costs depend on the model's tokenizer and how long it answers.")}  # fmt: skip


def combine(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """One estimate for a run that calls several models (the main model and member roles).

    With one part, that part as it is. Otherwise the parts are kept (``parts``), the total is
    their sum (None if any part has no price: then there is no total) and the notes are joined.
    """
    if len(parts) == 1:
        return {k: v for k, v in parts[0].items() if k not in ("model", "role")}
    free = all(p.get("free") for p in parts)
    usd = None if any(p.get("usd") is None for p in parts) else round(
        sum(float(p["usd"]) for p in parts), 4)  # fmt: skip
    notes: list[str] = []
    for p in parts:
        who = f"{p['model']} (role {p['role']})" if p.get("role") else str(p["model"])
        notes.append(f"{who}: {p.get('note', '')}")
    return {"free": free, "rough": True, "usd": 0.0 if free else usd, "parts": parts,
            "note": " ".join(notes)}  # fmt: skip
