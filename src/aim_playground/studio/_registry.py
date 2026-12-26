"""Models added on the Models screen ("Add model"), held for this studio process only.

An added model is an Inspect model id with what a run of it needs: the provider, an optional base
URL (OpenAI-compatible gateways), optional prices so ``--cost-limit`` can be enforced, and where
its API key comes from.

The key is the one secret here, and it is handled strictly:

- it is held in this process's memory (`ModelRegistry`), or read from an environment variable the
  user names; it is never written to disk (settings file, run folders, logs, cards, receipts,
  exports) and never sent back to the browser: `ModelRegistry.public` gives at most its last four
  characters;
- it reaches the run through the subprocess environment, in the variable the provider reads
  (`provider_env`), never through model arguments (which Inspect writes into the log);
- every line of the job's output is scrubbed of it (`job_env` returns it as a secret).

Prices are not secret. For a run they are written to a temporary Inspect cost-config file outside
the run folder (`prices_file`), which the job deletes when it ends.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from ._scenarios import StudioInputError

__all__ = [
    "KINDS",
    "AddedModel",
    "ModelRegistry",
    "ProviderKind",
    "provider_problem",
]


@dataclass(frozen=True)
class ProviderKind:
    """A kind of provider the Add model form offers."""

    id: str
    label: str
    key_env: str | None
    """The variable Inspect's provider reads its key from (None: no key, or derived per model)."""
    paid: bool
    hint: str


KINDS: Final[tuple[ProviderKind, ...]] = (
    ProviderKind("openai", "OpenAI", "OPENAI_API_KEY", True, "e.g. gpt-4o-mini"),
    ProviderKind("anthropic", "Anthropic", "ANTHROPIC_API_KEY", True, "e.g. claude-haiku-5-5"),
    ProviderKind("google", "Google", "GOOGLE_API_KEY", True, "e.g. gemini-2.0-flash"),
    ProviderKind("openai-api", "OpenAI-compatible gateway", None, True,
                 "service/model, e.g. together/meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    ProviderKind("hf", "Local Hugging Face model", None, False,
                 "a repo id in your cache, e.g. HuggingFaceTB/SmolLM2-135M-Instruct"),
    ProviderKind("aim", "Mock model (aim/mock)", None, False, "mock"),
    ProviderKind("other", "Other Inspect provider", None, True,
                 "the full Inspect model id, provider/name"),
)  # fmt: skip
_KINDS = {k.id: k for k in KINDS}

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@+-]*(?:/[A-Za-z0-9._:@+-]+)*")
_ENV = re.compile(r"[A-Z_][A-Z0-9_]{0,63}")
_PRICE_FIELDS: Final = ("input", "output", "input_cache_write", "input_cache_read")
_SDK: Final = {"openai": "openai", "openai-api": "openai", "anthropic": "anthropic",
               "google": "google.genai"}  # fmt: skip


def provider_problem(model: str) -> str | None:
    """Why `model`'s Inspect provider cannot load here (its SDK missing), or None.

    Uses ``aim doctor``'s own check when this version of the CLI has it, else looks for the
    provider's package.
    """
    from importlib.util import find_spec

    from .. import cli

    check = getattr(cli, "_provider_problem", None)
    if callable(check):
        found = check(model)
        return found if isinstance(found, str) else None
    prefix = model.split("/", 1)[0]
    module = _SDK.get(prefix)
    if module is None:
        return None
    try:
        present = find_spec(module) is not None
    except ModuleNotFoundError:
        present = False
    if present:
        return None
    extra = "google" if prefix == "google" else "openai" if prefix.startswith("openai") else prefix
    return (f"{model} needs the {module.split('.')[0]} package (Inspect's provider for "
            f"{prefix}/ models), which is not installed: pip install "
            f"\"aim-playground[{extra}]\"")  # fmt: skip


@dataclass
class AddedModel:
    """One added model (no key: keys live in `ModelRegistry._keys`)."""

    model: str
    provider: str
    label: str
    base_url: str | None = None
    prices: dict[str, float] | None = None
    key_from_env: str | None = None
    """Read the key from this environment variable of the studio process (instead of memory)."""
    provider_env: str | None = None
    """The variable the run's provider reads the key from."""
    extra: dict[str, str] = field(default_factory=dict[str, str])
    """More environment for the run (not secret), e.g. the gateway's base URL variable."""
    kept: list[str] = field(default_factory=list[str])
    """What the last `ModelRegistry.add` of this model kept from before ("prices", "key")."""
    max_tokens: int | None = None
    """Output tokens per call for runs of this model (``--max-tokens``), unless Run sets one."""

    @property
    def paid(self) -> bool:
        return _KINDS[self.provider].paid


MAX_TOKENS_LIMIT = 1_000_000
"""The largest ``--max-tokens`` the studio passes on."""


def max_tokens_of(value: Any) -> int | None:
    """A ``max_tokens`` from the page: None when empty, else a whole number of tokens.

    Raises:
        StudioInputError: Not a whole number from 1 to `MAX_TOKENS_LIMIT`.
    """
    if value in (None, ""):
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value != int(value):
        raise StudioInputError("max tokens is a whole number of output tokens per call")
    if not 1 <= value <= MAX_TOKENS_LIMIT:
        raise StudioInputError(f"max tokens is from 1 to {MAX_TOKENS_LIMIT:,} tokens per call")
    return int(value)


def _model_id(kind: ProviderKind, name: str, service: str | None) -> str:
    if kind.id == "aim":
        if name != "mock":
            raise StudioInputError("the mock model is aim/mock (its organism is set on Run)")
        return "aim/mock"
    if kind.id == "other":
        if "/" not in name:
            raise StudioInputError("give the full Inspect model id, provider/name")
        return name
    if kind.id == "openai-api":
        if not service or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}", service):
            raise StudioInputError(
                "a gateway needs a service name: lowercase letters, digits and -, e.g. together"
            )
        return f"openai-api/{service}/{name}"
    return f"{kind.id}/{name}"


def _prices(data: Any) -> dict[str, float] | None:
    if data in (None, "", {}):
        return None
    if not isinstance(data, dict):
        raise StudioInputError("prices are US dollars per million tokens: input, output, ...")
    given: dict[str, float] = {}
    for key in _PRICE_FIELDS:
        value = data.get(key)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if value in (None, ""):
            continue
        if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value < 1e6:
            raise StudioInputError(f"price {key} must be a number of US dollars per million tokens")
        given[key] = float(value)
    if not given:
        return None
    if "input" not in given or "output" not in given:
        raise StudioInputError("give at least the input and output prices ($ per million tokens)")
    # Inspect's cost config needs all four; cache prices default to the input price, which can only
    # overestimate the cost (cached tokens are never dearer), so a cap stays safe.
    given.setdefault("input_cache_write", given["input"])
    given.setdefault("input_cache_read", given["input"])
    return given


class ModelRegistry:
    """The added models of this studio process, and their keys, in memory only."""

    def __init__(self) -> None:
        self._models: dict[str, AddedModel] = {}
        self._keys: dict[str, str] = {}
        self._lock = threading.Lock()

    # --- adding and removing ---------------------------------------------------------------
    def add(self, data: dict[str, Any]) -> AddedModel:
        """Add (or replace) a model from the form's fields.

        Raises:
            StudioInputError: A field the run could not use.
        """
        kind = _KINDS.get(str(data.get("provider") or ""))
        if kind is None:
            raise StudioInputError(f"pick a provider: {', '.join(_KINDS)}")
        name = str(data.get("name") or "").strip()
        if not name or len(name) > 200 or not _NAME.fullmatch(name):
            raise StudioInputError(f"model name: {kind.hint}")
        service = str(data.get("service") or "").strip() or None
        model = _model_id(kind, name, service)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9_./:@+-]+", model):
            raise StudioInputError("the model id is provider/name")
        base_url = str(data.get("base_url") or "").strip() or None
        if base_url is not None:
            if kind.id != "openai-api":
                raise StudioInputError("a base URL is only for an OpenAI-compatible gateway")
            if not re.fullmatch(r"https?://[^\s\"'<>]{1,500}", base_url):
                raise StudioInputError("the base URL starts with http:// or https://")
        elif kind.id == "openai-api":
            raise StudioInputError("a gateway needs its base URL, e.g. https://api.together.xyz/v1")
        key = data.get("api_key")
        key = key.strip() if isinstance(key, str) else ""
        if key and ("\n" in key or len(key) > 4096):
            raise StudioInputError("the key must be one line")
        key_from_env = str(data.get("key_env") or "").strip() or None
        if key_from_env is not None and not _ENV.fullmatch(key_from_env):
            raise StudioInputError("the environment variable is UPPER_CASE letters, digits and _")
        if key and key_from_env:
            raise StudioInputError("give the key or the variable that holds it, not both")
        if (key or key_from_env) and not kind.paid:
            raise StudioInputError(f"{kind.label} needs no API key")
        provider_env = kind.key_env
        extra: dict[str, str] = {}
        if kind.id == "openai-api" and service is not None and base_url is not None:
            stem = service.upper().replace("-", "_")
            provider_env = f"{stem}_API_KEY"
            extra[f"{stem}_BASE_URL"] = base_url
        elif kind.id == "other":
            provider_env = str(data.get("provider_env") or "").strip() or None
            if provider_env is not None and not _ENV.fullmatch(provider_env):
                raise StudioInputError("the key variable is UPPER_CASE letters, digits and _")
            if (key or key_from_env) and provider_env is None:
                raise StudioInputError(
                    "say which variable the provider reads its key from, e.g. MYPROVIDER_API_KEY"
                )
        prices = _prices(data.get("prices"))
        max_tokens = max_tokens_of(data.get("max_tokens"))
        with self._lock:
            before = self._models.get(model)
        kept: list[str] = []
        forget_key = bool(data.get("forget_key"))
        if before is not None:  # adding a model again updates it: what is not given is kept
            if prices is None and before.prices is not None and not data.get("forget_prices"):
                prices = before.prices
                kept.append("prices")
            if (
                max_tokens is None
                and before.max_tokens is not None
                and not data.get("forget_prices")
            ):
                max_tokens = before.max_tokens
            if not key and key_from_env is None and before.key_from_env and not forget_key:
                key_from_env = before.key_from_env
                kept.append("key")
        entry = AddedModel(
            model=model, provider=kind.id, label=str(data.get("label") or "").strip()[:80] or model,
            base_url=base_url, prices=prices, key_from_env=key_from_env,
            provider_env=provider_env, extra=extra, max_tokens=max_tokens,
        )  # fmt: skip
        with self._lock:
            if before is not None and not key and model in self._keys and not forget_key:
                kept.append("key")
            entry.kept = kept
            self._models[model] = entry
            if key:
                self._keys[model] = key
            elif key_from_env or data.get("forget_key"):
                self._keys.pop(model, None)
        return entry

    def remove(self, model: str) -> bool:
        """Forget a model and its key; False if it was not added."""
        with self._lock:
            self._keys.pop(model, None)
            return self._models.pop(model, None) is not None

    def get(self, model: str) -> AddedModel | None:
        with self._lock:
            return self._models.get(model)

    # --- what the page sees ----------------------------------------------------------------
    def _key(self, entry: AddedModel) -> str | None:
        if entry.key_from_env:
            return os.environ.get(entry.key_from_env) or None
        return self._keys.get(entry.model)

    def public(self) -> list[dict[str, Any]]:
        """Every added model as the page may see it: no key, at most its last four characters."""
        out: list[dict[str, Any]] = []
        with self._lock:
            entries = list(self._models.values())
        for e in entries:
            key = self._key(e)
            if e.key_from_env:
                source = f"environment variable {e.key_from_env}" + ("" if key else " (not set)")
            elif key:
                source = "kept in memory until Studio stops"
            elif e.paid and e.provider_env and os.environ.get(e.provider_env):
                source = f"environment variable {e.provider_env}"
            else:
                source = None
            out.append({
                "model": e.model, "provider": e.provider, "label": e.label, "base_url": e.base_url,
                "prices": e.prices, "paid": e.paid, "key_env": e.key_from_env,
                "max_tokens": e.max_tokens,
                "provider_env": e.provider_env,
                # a named variable that is not set is no key (the source says "(not set)")
                "key": {"present": bool(key) or (source is not None and not e.key_from_env),
                        "source": source,
                        "ends_in": key[-4:] if key and len(key) >= 12 else None},
                "problem": provider_problem(e.model),
            })  # fmt: skip
        return out

    # --- what a run gets -------------------------------------------------------------------
    def run_env(self, model: str) -> tuple[dict[str, str], list[str]]:
        """Environment additions for a run of `model`, and the secrets among them."""
        entry = self.get(model)
        if entry is None:
            return {}, []
        env = dict(entry.extra)
        key = self._key(entry)
        if key and entry.provider_env:
            env[entry.provider_env] = key
            return env, [key]
        # no key of its own: the provider reads its variable from the environment the run
        # inherits, and that key must be scrubbed from the output too (AUD-STUDIO-07)
        inherited = os.environ.get(entry.provider_env) if entry.provider_env else None
        return env, [inherited] if inherited else []

    def prices_file(self, model: str, folder: Path | None = None) -> Path | None:
        """A temporary Inspect cost-config file with `model`'s prices (None: no prices given).

        Written outside the run folder; the caller deletes it when the run ends.
        """
        entry = self.get(model)
        if entry is None or entry.prices is None:
            return None
        handle, name = tempfile.mkstemp(prefix="aim-studio-prices-", suffix=".json", dir=folder)
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump({model: entry.prices}, out)
        return Path(name)
