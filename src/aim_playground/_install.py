"""The ``pip install`` line that error messages and ``aim doctor`` print for an extra."""

from __future__ import annotations

import re

from ._version import __version__

__all__ = ["pip_install"]


def pip_install(extras: str = "", *, version: str = __version__) -> str:
    """The pip command that installs this version of the package, with `extras`.

    A pre-release (``0.1.0a1``) is pinned exactly: pip then installs it without ``--pre``, and
    ``--pre`` must not be suggested, because it also pulls pre-release dependencies (a
    development httpx broke Inspect's import). A final release is named without a version.

    Examples:
        >>> pip_install("studio", version="0.1.0a1")
        'pip install "aim-playground[studio]==0.1.0a1"'
        >>> pip_install(version="0.1.0")
        'pip install "aim-playground"'
    """
    name = f"aim-playground[{extras}]" if extras else "aim-playground"
    pin = f"=={version}" if re.search(r"(a|b|rc|\.dev)\d+$", version) else ""
    return f'pip install "{name}{pin}"'
