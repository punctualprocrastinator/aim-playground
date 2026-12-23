"""Deprecation helper for the semver policy in SPEC §9.3.

A deprecated public name keeps working and warns with `AimDeprecationWarning`, naming the
release in which it was deprecated, the release that removes it, and its replacement. The
test suite and CI turn this warning into an error (`pyproject.toml`, `filterwarnings`), so
our own code can never call a deprecated path.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

__all__ = ["AimDeprecationWarning", "deprecated"]

P = ParamSpec("P")
R = TypeVar("R")


class AimDeprecationWarning(DeprecationWarning):
    """Warning for a public AIM Playground name that is scheduled for removal.

    A subclass of `DeprecationWarning`, so `-W error::DeprecationWarning` also catches it,
    and a distinct class, so users can filter ours without hiding Inspect's.
    """


def deprecated(
    *, since: str, removed_in: str, use: str | None = None
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Mark a function or method as deprecated.

    Args:
        since: Release that deprecated it, e.g. ``"0.2"``.
        removed_in: Release that removes it, e.g. ``"0.4"``. Named in the warning.
        use: Name of the replacement, if there is one.

    Returns:
        A decorator. The wrapped callable behaves as before and emits
        `AimDeprecationWarning` on every call, attributed to the caller's line.

    Examples:
        >>> @deprecated(since="0.2", removed_in="0.4", use="new_fn")
        ... def old_fn() -> int:
        ...     return 1
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        name = getattr(func, "__qualname__", repr(func))
        message = f"{name} is deprecated since {since} and will be removed in {removed_in}."
        if use:
            message += f" Use {use} instead."

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            warnings.warn(message, AimDeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)

        doc = func.__doc__ or ""
        wrapper.__doc__ = f"{doc.rstrip()}\n\n.. deprecated:: {since}\n   {message}".lstrip()
        return wrapper

    return decorate
