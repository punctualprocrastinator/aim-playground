"""AIM Studio: a local, no-code window onto the harness (``aim studio``, the ``[studio]`` extra).

``aim studio`` serves a small web app on 127.0.0.1 and opens it in the browser. Researchers write
and check scenario files, preview exactly what a model sees, plan and start runs (as ``aim run``
jobs), read harness cards, compare models, read transcripts, verify run folders and, with the
``[mech]`` extra, look inside open models, without the command line or Python.

The studio uses the same public functions as the ``aim`` command and starts the ``aim`` command
itself for runs, so a run started here is identical to one started in a terminal.

Importing this package needs no extra; `serve` and `create_app` need ``[studio]``
(``pip install "aim-playground[studio]"``). Provisional (P) until 1.0.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Final

from .._install import pip_install

if TYPE_CHECKING:
    from starlette.applications import Starlette

    from ._app import StudioConfig

__all__ = ["MISSING_EXTRA", "available", "create_app", "serve"]

MISSING_EXTRA: Final = f"aim studio needs the [studio] extra: {pip_install('studio')}"

_NEEDS: Final = ("starlette", "uvicorn", "keyring", "psutil")


def available() -> bool:
    """Whether the ``[studio]`` extra is installed."""
    return all(find_spec(name) is not None for name in _NEEDS)


def create_app(config: StudioConfig) -> Starlette:
    """The studio's ASGI application (see `aim_playground.studio._app.create_app`)."""
    from ._app import create_app as make

    return make(config)


def serve(**kwargs: Any) -> None:
    """Run the studio (see `aim_playground.studio._server.serve`)."""
    from ._server import serve as run

    run(**kwargs)
