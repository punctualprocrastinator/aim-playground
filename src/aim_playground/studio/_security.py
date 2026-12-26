"""Who may talk to the studio server: a per-session token, and Host and Origin checks.

The studio binds to 127.0.0.1 by default, but a loopback port is reachable by every web page the
user opens. Three rules keep other pages out:

- **Token.** Every session draws a fresh random token. The URL printed in the terminal carries
  it once (``/?token=...``); the server swaps it for a ``SameSite=Strict``, ``HttpOnly`` cookie
  and redirects to ``/#t=<token>``: the fragment is never sent to a server, the page stores the
  token for its tab (``sessionStorage``) and clears the address bar. No page the server sends
  contains the token, so the cookie alone reads but never writes (AUD-REV-004).
  The cookie's name and value are this session's own, derived from
  the token (`Gate.cookie_name`, `Gate.cookie_value`): cookies are not scoped by port, so a second
  studio must not overwrite the first one's, and a local web server the browser visits on
  127.0.0.1 gets a value that does not work as the token header. API calls that change anything
  must also send the token in the `TOKEN_HEADER` header, which a page on another origin cannot
  add without a CORS preflight the server never answers (so a cookie alone never starts a run:
  no cross-site request forgery).
- **Host.** Requests whose ``Host`` header is not one of the names the server was started on are
  refused. This stops DNS rebinding, where an attacker's domain is re-pointed to 127.0.0.1.
- **Origin.** A request that carries an ``Origin`` (every browser ``fetch``/form POST does) must
  come from the studio's own origin.

These functions are pure (no web framework), so they are tested on their own.
"""

from __future__ import annotations

import hmac
import ipaddress
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

__all__ = [
    "COOKIE_NAME",
    "LOOPBACK_HOSTS",
    "SAFE_METHODS",
    "TOKEN_HEADER",
    "Gate",
    "Verdict",
    "is_loopback",
    "new_token",
    "own_file",
]

TOKEN_HEADER: Final = "x-aim-studio-token"  # noqa: S105 - a header name, not a secret
COOKIE_NAME: Final = "aim_studio_token"
"""The prefix of each session's cookie name (`Gate.cookie_name`)."""
SAFE_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS"})
LOOPBACK_HOSTS: Final = ("127.0.0.1", "localhost", "[::1]")


def new_token() -> str:
    """A fresh session token: 32 random bytes, URL-safe text."""
    return secrets.token_urlsafe(32)


def is_loopback(host: str) -> bool:
    """True for ``localhost`` and loopback IP addresses (``127.0.0.0/8``, ``::1``)."""
    name = host.strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Verdict:
    """The gate's answer for one request: allowed, or refused with an HTTP status and reason."""

    allowed: bool
    status: int = 200
    reason: str = ""
    via_query: bool = False
    """The token came in the ``?token=`` query (first page load): set the cookie, redirect."""


@dataclass(frozen=True)
class Gate:
    """The access rules for one studio session.

    Args:
        token: The session token.
        port: The port the server listens on.
        extra_hosts: More host names (without port) to accept, for a non-loopback binding.
    """

    token: str
    port: int
    extra_hosts: tuple[str, ...] = ()
    hosts: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        names = [*LOOPBACK_HOSTS, *self.extra_hosts]
        hosts = {f"{n.lower()}:{self.port}" for n in names}
        object.__setattr__(self, "hosts", frozenset(hosts))

    @property
    def origins(self) -> frozenset[str]:
        """The origins the studio's own pages have (``http://<host>:<port>``)."""
        return frozenset(f"http://{h}" for h in self.hosts)

    def host_ok(self, host: str | None) -> bool:
        """Whether a ``Host`` header names this server (DNS-rebinding guard)."""
        return host is not None and host.strip().lower() in self.hosts

    def origin_ok(self, origin: str | None) -> bool:
        """Whether an ``Origin`` header is absent or the studio's own origin."""
        if origin is None:
            return True
        parts = urlsplit(origin.strip().lower())
        return f"{parts.scheme}://{parts.netloc}" in self.origins

    @property
    def cookie_name(self) -> str:
        """This session's cookie name: two studios on one machine keep their own cookies."""
        tag = hmac.new(self.token.encode("utf-8"), b"aim-studio cookie name", "sha256")
        return f"{COOKIE_NAME}_{tag.hexdigest()[:12]}"

    @property
    def cookie_value(self) -> str:
        """This session's cookie value: proves the session, but is not the token itself."""
        tag = hmac.new(self.token.encode("utf-8"), b"aim-studio cookie value", "sha256")
        return tag.hexdigest()

    def cookie_ok(self, cookies: Mapping[str, str]) -> bool:
        """Whether the request carries this session's cookie (constant-time comparison)."""
        candidate = cookies.get(self.cookie_name)
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self.cookie_value.encode("utf-8"))

    def token_ok(self, candidate: str | None) -> bool:
        """Constant-time comparison with the session token."""
        if not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self.token.encode("utf-8"))

    def check(
        self,
        *,
        method: str,
        path: str,
        headers: Mapping[str, str],
        cookies: Mapping[str, str],
        query: Mapping[str, str],
        public_paths: Iterable[str] = (),
    ) -> Verdict:
        """Decide one request.

        Args:
            method: HTTP method.
            path: URL path.
            headers: Request headers (lower-case names).
            cookies: Request cookies.
            query: Query parameters.
            public_paths: Path prefixes that need no token (static assets, the sign-in page).
        """
        if not self.host_ok(headers.get("host")):
            return Verdict(False, 403, "unknown Host header (the studio answers only its own URL)")
        if not self.origin_ok(headers.get("origin")):
            return Verdict(False, 403, "cross-origin request refused")
        if method.upper() not in SAFE_METHODS:
            if not self.token_ok(headers.get(TOKEN_HEADER)):
                return Verdict(
                    False, 403,
                    "missing or wrong session token header: open the studio with the URL "
                    "printed in the terminal",
                )  # fmt: skip
            return Verdict(True)
        if any(path.startswith(p) for p in public_paths):
            return Verdict(True)
        if self.token_ok(query.get("token")):
            return Verdict(True, via_query=True)
        if self.token_ok(headers.get(TOKEN_HEADER)) or self.cookie_ok(cookies):
            return Verdict(True)
        return Verdict(False, 401, "open the studio with the URL printed in the terminal")


def own_file(path: Path) -> bool:
    """Whether `path` is a file the run folder holds itself: neither it nor its folder a symlink.

    A symlink in a run folder (from an imported archive, say) could point at any file the user can
    read; the studio serves only what the folder holds (AUD-STUDIO-05). The run folder itself is
    checked by `run_folder`; files sit at most one folder deep.
    """
    return not (path.is_symlink() or path.parent.is_symlink()) and path.is_file()
