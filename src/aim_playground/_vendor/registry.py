# Source: https://github.com/UKGovernmentBEIS/control-arena  control_arena/_control_arena_registry.py  (lines 1-73); control_arena/eval/_control_eval_def.py  (lines 31-41, 116-149)  # noqa: E501
# Commit: none (PyPI wheel, no VCS reference)   Version: 20.1.1   Fetched: 2026-12-14
# Licence: MIT   Copyright (c) 2025 UK AI Security Institute
# Mode: PORT      Changes: a name clash raises `ValueError` instead of warning and overwriting;
#   only classes that define `get_name` themselves register (subclasses that inherit a name
#   no longer overwrite their parent); re-executing the same class definition (same module
#   and qualified name) replaces the entry; `names()` added, `is_registered_base` dropped;
#   `_hashable` generalised to any pydantic model; the task-name hash takes an explicit
#   payload (setting args, spec hashes, harness version) and uses stdlib `json` with sorted
#   keys instead of `control_arena.serde.dumps`; type annotations for mypy --strict.
# Sync: frozen
"""Name registry for pydantic classes and the hashed, resumable task name (internal).

Ported from ControlArena (SPEC §6.3 row 1). `HasRegistry` keeps one registry per direct
subclass (for us: `Setting`); every class below it that defines `get_name` is registered
under that name when the class is created.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any, ClassVar, TypeVar, cast

from pydantic import BaseModel

T = TypeVar("T", bound="HasRegistry")


class HasRegistry(ABC, BaseModel):
    """Base for classes that register themselves by `get_name()` when they are defined."""

    __registry: ClassVar[dict[str, dict[str, type[HasRegistry]]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register subclasses automatically when they are defined.

        Raises:
            ValueError: another class is already registered under the same name.
        """
        super().__init_subclass__(**kwargs)
        if HasRegistry in cls.__bases__:
            # A direct subclass of HasRegistry: it roots its own registry.
            HasRegistry.__registry.setdefault(cls.__name__, {})
            return
        if "get_name" not in cls.__dict__:
            return  # inherits its parent's name: a variant, not a new entry
        name = cls.get_name()
        for base in cls.__mro__:
            if base.__name__ not in HasRegistry.__registry or not hasattr(base, "get_name"):
                continue
            class_registry = HasRegistry.__registry[base.__name__]
            existing = class_registry.get(name)
            if existing is not None and not _same_definition(existing, cls):
                raise ValueError(
                    f"{name!r} is already registered by "
                    f"{existing.__module__}.{existing.__qualname__}; pick another name"
                )
            class_registry[name] = cls

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Get the name of the HasRegistry thing."""

    @classmethod
    def get(cls: type[T], name: str) -> type[T]:
        """Get a registered class by name.

        Raises:
            ValueError: no class with this name is registered.
        """
        class_registry = HasRegistry.__registry.get(cls.__name__)
        if class_registry is None:
            raise ValueError(f"No registry found for {cls.__name__}")
        if name not in class_registry:
            raise ValueError(
                f"{name!r} not found in registry. Registry contains: {sorted(class_registry)}"
            )
        return cast(type[T], class_registry[name])

    @classmethod
    def names(cls) -> list[str]:
        """Names registered under this class's registry, sorted."""
        return sorted(HasRegistry.__registry.get(cls.__name__, {}))


def _same_definition(a: type, b: type) -> bool:
    return (a.__module__, a.__qualname__) == (b.__module__, b.__qualname__)


def hashable(args: dict[str, Any]) -> dict[str, Any]:
    """Normalise arguments into a form whose serialisation does not drift between releases.

    A pydantic model dumps every field its installed version defines, most of them `None`, so
    a new upstream field would change every hash. Only the fields actually set carry meaning.
    """
    return {
        key: value.model_dump(mode="json", exclude_none=True)
        if isinstance(value, BaseModel)
        else value
        for key, value in args.items()
    }


def task_hash(payload: dict[str, Any]) -> str:
    """First 8 hex digits of the SHA-256 of `payload` as canonical JSON (sorted keys)."""
    text = json.dumps(hashable(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
