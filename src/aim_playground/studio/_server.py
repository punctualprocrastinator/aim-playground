"""Start the studio: pick a port, print the session URL, open the browser, serve until Ctrl-C."""

from __future__ import annotations

import socket
import threading
import webbrowser
from collections.abc import Callable, Sequence
from pathlib import Path

from ._security import Gate, is_loopback, new_token
from ._settings import config_dir

__all__ = ["free_port", "serve", "session_url", "shown_host"]

GRACEFUL_SHUTDOWN_SECONDS = 2
"""How long a stopping server waits for open responses before it cancels them."""


def free_port(host: str = "127.0.0.1") -> int:
    """A port the OS says is free on `host` right now."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        port: int = sock.getsockname()[1]
        return port


def shown_host(host: str) -> str:
    """The host name the printed link uses for a server bound to `host` (IPv6 in brackets).

    Every interface (``0.0.0.0``, ``::``) is shown as the loopback address of its family.
    """
    shown = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)  # noqa: S104
    if ":" in shown and not shown.startswith("["):
        shown = f"[{shown}]"
    return shown


def session_url(host: str, port: int, token: str) -> str:
    """The URL that opens the studio with this session's token."""
    return f"http://{shown_host(host)}:{port}/?token={token}"


def serve(
    *,
    workspace: Path,
    runs_root: Path,
    host: str = "127.0.0.1",
    port: int | None = None,
    allow_remote: bool = False,
    extra_hosts: Sequence[str] = (),
    open_browser: bool = True,
    say: Callable[[str], None] = print,
) -> None:
    """Run the studio until interrupted.

    Args:
        workspace: Folder for scenario files and mech configs; jobs run from here.
        runs_root: Folder of run folders.
        host: Address to bind. Anything but loopback needs `allow_remote`.
        port: Port to bind (default: a free one).
        allow_remote: Allow a non-loopback `host` (anyone who can reach it and has the token
            can run models with the keys of this machine).
        extra_hosts: More host names the browser may use to reach the server.
        open_browser: Open the session URL in the default browser.
        say: Where to print messages.

    Raises:
        ValueError: A non-loopback host without `allow_remote`.
    """
    import uvicorn

    from ._app import StudioConfig, create_app

    if not is_loopback(host) and not allow_remote:
        raise ValueError(
            f"{host} is not a loopback address; the studio would be reachable from other "
            "machines. Pass --allow-remote to do this on purpose."
        )
    chosen = port or free_port(host if is_loopback(host) else "127.0.0.1")
    token = new_token()
    # the printed link must open: its host is always one the gate accepts (AUD-STUDIO-08)
    names = [*extra_hosts, shown_host(host)]
    gate = Gate(token=token, port=chosen, extra_hosts=tuple(names))
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "scenarios").mkdir(exist_ok=True)
    config = StudioConfig(workspace=workspace, runs_root=runs_root, gate=gate,
                          settings_path=config_dir() / "studio.json")  # fmt: skip
    app = create_app(config)
    url = session_url(host, chosen, token)
    if not is_loopback(host):
        say("!" * 78)
        say(f"WARNING: the studio listens on {host}, not only on this machine. Anyone who can "
            "reach it\nand has the link can run models, with the API keys of this machine. "
            "Use only on a\nnetwork you trust; prefer an SSH tunnel to 127.0.0.1.")  # fmt: skip
        say("!" * 78)
    say(f"AIM Studio is running. Open this link (it holds this session's key):\n\n  {url}\n")
    say(f"Workspace: {workspace}\nRuns:      {runs_root}\nStop with Ctrl-C.")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    # Open responses get two seconds to end once Ctrl-C or SIGTERM arrives (event streams end
    # at once, see `_app._on_stop_signal`); then uvicorn cancels them and the jobs are stopped.
    uvicorn.run(app, host=host, port=chosen, log_level="warning", access_log=False,
                timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS)  # fmt: skip
