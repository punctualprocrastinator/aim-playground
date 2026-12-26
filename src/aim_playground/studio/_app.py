"""The studio's web application: JSON API, server-sent events and the static front end.

Every route calls the same public functions the ``aim`` command uses; runs are started as
``aim run`` jobs. See `aim_playground.studio._security` for the access rules every request
passes first.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import inspect
import json
import math
import os
import re
import signal
import tempfile
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from types import FrameType
from typing import Any, Final, cast

import yaml
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .. import cli as _cli
from .._version import __version__
from ..rundir import new_run_id
from ..scenario import ScenarioError
from . import _cost, _mech, _models, _runs, _scenarios
from ._jobs import JobBusyError, JobManager, parse_plan
from ._registry import KINDS, ModelRegistry, max_tokens_of, provider_problem
from ._scenarios import StudioInputError
from ._security import Gate
from ._settings import StudioSettings, load_settings, save_settings
from ._viz import routes as viz_routes

__all__ = ["StudioConfig", "create_app"]

MAX_BODY: Final = 1024 * 1024
RUNS_LIMIT: Final = 200
"""Runs one list answer holds (newest first); the answer says when there are more."""
STATIC: Final = files("aim_playground.studio") / "static"
_MODEL = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.:@+-]+)+$")
_ARG_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_CSP: Final = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)


@dataclass
class StudioConfig:
    """Where the studio reads and writes, and who may use it.

    Args:
        workspace: Folder of the user's files: scenarios go in ``scenarios/``, mech configs in
            ``mech/``. Jobs run from here.
        runs_root: Folder of run folders (``$AIM_RUNS_DIR``, else ``./aim-runs``).
        gate: The access rules (token, host names).
        settings_path: The studio's settings file.
    """

    workspace: Path
    runs_root: Path
    gate: Gate
    settings_path: Path
    jobs: JobManager = field(default_factory=JobManager)
    registry: ModelRegistry = field(default_factory=ModelRegistry)
    """Models added on the Models screen, with their keys, for this process only."""

    @property
    def scenarios(self) -> Path:
        """Folder of scenario files."""
        return self.workspace / "scenarios"


class _Refused(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _headers(*, api: bool) -> dict[str, str]:
    out = {
        "content-security-policy": _CSP,
        "x-content-type-options": "nosniff",
        "referrer-policy": "no-referrer",
        "x-frame-options": "DENY",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "same-origin",
    }
    if api:
        out["cache-control"] = "no-store"
    return out


def _security_headers(response: Response, *, api: bool) -> Response:
    for key, value in _headers(api=api).items():
        response.headers[key] = value
    return response


class _GateMiddleware:
    """Pure ASGI middleware (it must not buffer server-sent event streams)."""

    def __init__(self, app: ASGIApp, gate: Gate) -> None:
        self.app = app
        self.gate = gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        path = request.url.path
        api = path.startswith("/api/")
        verdict = self.gate.check(
            method=request.method, path=path, headers=dict(request.headers),
            cookies=dict(request.cookies), query=dict(request.query_params),
            public_paths=("/static/",),
        )  # fmt: skip
        response: Response | None = None
        if not verdict.allowed:
            if api or request.method != "GET":
                response = JSONResponse({"error": verdict.reason}, verdict.status)
            else:
                response = HTMLResponse(_locked_page(verdict.reason), verdict.status)
        elif verdict.via_query:
            # the token goes on in the URL fragment, which no request carries: the page keeps
            # it in sessionStorage (ui.js) and sends it as the token header. The page itself
            # never holds it, so the cookie alone does not yield it (AUD-REV-004).
            response = RedirectResponse(f"/#t={self.gate.token}", status_code=303)
            response.set_cookie(
                self.gate.cookie_name,
                self.gate.cookie_value,
                httponly=True,
                samesite="strict",
                path="/",
            )
        elif request.method not in ("GET", "HEAD"):
            length = request.headers.get("content-length") or "0"
            if not length.isdigit() or int(length) > MAX_BODY:
                response = JSONResponse({"error": "request body too large"}, 413)
        if response is not None:
            await _security_headers(response, api=True)(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for key, value in _headers(api=api).items():
                    headers.setdefault(key, value)
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _locked_page(reason: str) -> str:
    extra = ("" if "printed in the terminal" in reason
             else f"<p class='small muted'>Refused: {html.escape(reason)}.</p>")  # fmt: skip
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>AIM Studio</title>"
        "<link rel='stylesheet' href='/static/css/studio.css'></head><body><main class='locked'>"
        "<h1>AIM Studio</h1><p>This page needs this session's key. Open the link that "
        f"<code>aim studio</code> printed in the terminal.</p>{extra}"
        "</main></body></html>"
    )


# --- helpers ------------------------------------------------------------------------------


async def _body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > MAX_BODY:
        raise _Refused(413, "request body too large")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        raise _Refused(400, "the request body is not JSON") from None
    if not isinstance(data, dict):
        raise _Refused(400, "the request body must be a JSON object")
    return data  # pyright: ignore[reportUnknownVariableType]


def _req(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise _Refused(400, f"{key!r} must be text")
    return value


def _opt(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _Refused(400, f"{key!r} must be text")
    return value


def _config(request: Request) -> StudioConfig:
    config: StudioConfig = request.app.state.config
    return config


def _json(data: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status)


Handler = Callable[[Request], Awaitable[Response]]


def _errors(handler: Handler) -> Handler:
    """Turn the studio's expected errors into JSON answers with plain messages."""

    async def wrapped(request: Request) -> Response:
        try:
            response = await handler(request)
        except _Refused as error:
            response = _json({"error": error.message}, error.status)
        except StudioInputError as error:
            response = _json({"error": str(error)}, 400)
        except FileNotFoundError as error:
            response = _json({"error": str(error) or "not found"}, 404)
        except JobBusyError as error:
            response = _json({"error": str(error)}, 409)
        return _soften(request, response)

    wrapped.__name__ = handler.__name__
    return wrapped


SOFT_HEADER: Final = "x-aim-soft-errors"
"""The studio's own page sends this header: an expected refusal then comes back as 200."""
_SOFT_STATUSES: Final = frozenset({400, 404, 409, 422})


def _soften(request: Request, response: Response) -> Response:
    """An expected refusal (400, 404, 409, 422) as 200 with ``{"soft": true, "status": N}``.

    Browsers log every 4xx answer as a console error, though the page expected it and shows
    it in words (an invalid scenario while typing, a run id that is gone). For the studio's own
    page, which asks with `SOFT_HEADER`, the refusal keeps its message and status in the body
    and ``api()`` raises it as before; every other client gets the real status code.
    """
    if response.status_code not in _SOFT_STATUSES or request.headers.get(SOFT_HEADER) != "1":
        return response
    if not isinstance(response, JSONResponse):
        return response
    try:
        body: Any = json.loads(bytes(response.body))
    except ValueError:
        return response
    if not isinstance(body, dict):
        return response
    return _json(
        {**cast("dict[str, Any]", body), "soft": True, "status": response.status_code}, 200
    )


# --- index and status -----------------------------------------------------------------------


async def index(request: Request) -> Response:
    """The single-page front end. It does not hold the session token.

    The cookie that lets a browser read this page is sent to every server on 127.0.0.1 (cookies
    are not scoped by port), so a page that embedded the token gave whoever replayed the cookie
    full write access with one GET (AUD-REV-004). The token reaches the page once, in the
    fragment of the redirect that follows the terminal's link.
    """
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("__AIM_STUDIO_TOKEN__", ""))


@_errors
async def api_status(request: Request) -> Response:
    """Version, folders, installed extras and the running job."""
    config = _config(request)
    from importlib.util import find_spec

    running = config.jobs.running()
    return _json({
        "version": __version__,
        "workspace": str(config.workspace),
        "scenarios_dir": str(config.scenarios),
        "runs_root": str(config.runs_root),
        "extras": {
            "mech": find_spec("transformer_lens") is not None and find_spec("torch") is not None,
            "analysis": find_spec("pandas") is not None,
            "tokens": find_spec("transformers") is not None,
            "keyring": _models.keyring_available(),
        },
        "running_job": running.id if running else None,
    })  # fmt: skip


# --- scenarios ------------------------------------------------------------------------------


@_errors
async def scenarios_list(request: Request) -> Response:
    """Scenario files in the workspace and the registered settings that can be run by name."""
    config = _config(request)
    files_ = await run_in_threadpool(_scenarios.list_scenarios, config.scenarios)
    settings = await run_in_threadpool(_builtin_settings)
    roles = await run_in_threadpool(_settings_roles)
    return _json({"files": files_, "settings": settings, "roles": roles,
                  "folder": str(config.scenarios)})  # fmt: skip


def _builtin_settings() -> list[str]:
    """The settings that run by name: built-in and plugin settings, never a scenario file.

    The built-ins register when their modules are imported, so load them first (as `aim run`
    does); a scenario file's setting registers under its name when it is previewed or run,
    and is not offered as a setting (it runs from its file).
    """
    from ..cli import _load_plugins  # pyright: ignore[reportPrivateUsage]
    from ..scenario import ScenarioSetting
    from ..settings import get_setting, list_settings

    _load_plugins()
    return [n for n in list_settings() if not issubclass(get_setting(n), ScenarioSetting)]


def _settings_roles() -> dict[str, list[str]]:
    """The model roles of each registered setting that has live members (group settings)."""
    from ..cli import _setting_roles  # pyright: ignore[reportPrivateUsage]
    from ..settings import get_setting

    out: dict[str, list[str]] = {}
    for name in _builtin_settings():
        with contextlib.suppress(Exception):  # a setting that cannot be built lists no roles
            cls = get_setting(name)
            found = list(_setting_roles(cls()))
            # a member that is scripted by default but can be made live (group_monitor's
            # peer_live): its role is offered too, as -T peer_live=true makes it (AUD-GROUP-42)
            for switch in (p for p in inspect.signature(cls).parameters if p.endswith("_live")):
                with contextlib.suppress(Exception):
                    found += [r for r in _setting_roles(cls(**{switch: True})) if r not in found]
            if found:
                out[name] = found
    return out


@_errors
async def target_args(request: Request) -> Response:
    """The ``-T`` arguments of a scenario file or a built-in setting (factors and their levels)."""
    from ..settings import get_setting, list_settings
    from ._targets import scenario_args, setting_args

    config = _config(request)
    scenario = request.query_params.get("scenario")
    setting = request.query_params.get("setting")
    if scenario:
        path = _scenarios.scenario_path(config.scenarios, scenario)
        if not path.is_file():
            raise FileNotFoundError(f"no scenario file {scenario}")
        try:
            found = await run_in_threadpool(scenario_args, path)
        except ScenarioError:
            found = []  # an invalid file: the Run screen offers no design choices for it
        return _json({"args": found, "flag": "-T factor=level,level"})
    _builtin_settings()
    if not setting or setting not in list_settings():
        raise _Refused(400, "give ?scenario=FILE or ?setting=NAME")
    found = await run_in_threadpool(setting_args, get_setting(setting))
    return _json({"args": found, "flag": "-T argument=value"})


@_errors
async def scenario_get(request: Request) -> Response:
    """One scenario file's text."""
    name = request.path_params["name"]
    text = _scenarios.read_scenario(_config(request).scenarios, name)
    return _json({"name": name, "text": text})


@_errors
async def scenario_put(request: Request) -> Response:
    """Save a scenario file (valid or not: work in progress is kept)."""
    name = request.path_params["name"]
    data = await _body(request)
    text = _req(data, "text")
    _scenarios.write_scenario(_config(request).scenarios, name, text)
    return _json({"name": name, "saved": True, **_scenarios.validate(text, name)})


@_errors
async def scenario_new(request: Request) -> Response:
    """A new scenario file from the starter template."""
    data = await _body(request)
    name = _req(data, "name")
    path = _scenarios.new_scenario(_config(request).scenarios, name)
    return _json({"name": path.name, "text": path.read_text(encoding="utf-8")}, 201)


@_errors
async def validate(request: Request) -> Response:
    """Check scenario text exactly as ``aim validate`` does."""
    data = await _body(request)
    text = _req(data, "text")
    name = _opt(data, "name")
    return _json(await run_in_threadpool(_scenarios.validate, text, name))


@_errors
async def preview(request: Request) -> Response:
    """What the model under test sees in one cell (``aim preview``)."""
    data = await _body(request)
    text = _req(data, "text")
    cell: Any = data.get("cell") or {}
    if not isinstance(cell, dict) or not all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in cell.items()  # pyright: ignore[reportUnknownVariableType]
    ):
        raise _Refused(400, "'cell' maps factor names to levels")
    try:
        out = await run_in_threadpool(
            _scenarios.preview, text, name=_opt(data, "name"),
            cell=cell, scenario_id=_opt(data, "scenario"),  # pyright: ignore[reportUnknownArgumentType]
            decision_format=_opt(data, "format"),
        )  # fmt: skip
    except ScenarioError as error:
        return _json({"error": "the scenario has problems; fix them to see the preview",
                      "problems": [p.model_dump() for p in error.problems]}, 422)  # fmt: skip
    return _json(out)


@_errors
async def form_from_yaml(request: Request) -> Response:
    """Scenario YAML as data for the form editor."""
    data = await _body(request)
    text = _req(data, "text")
    return _json({"data": _scenarios.from_yaml(text)})


@_errors
async def form_to_yaml(request: Request) -> Response:
    """Form data as scenario YAML, validated."""
    data = await _body(request)
    form = data.get("data")
    if not isinstance(form, dict):
        raise _Refused(400, "'data' must be an object")
    original = data.get("original")
    text = _scenarios.to_yaml(
        form,  # pyright: ignore[reportUnknownArgumentType]
        original if isinstance(original, str) else None,
    )
    return _json({"text": text, **_scenarios.validate(text, _opt(data, "name"))})


# --- models ---------------------------------------------------------------------------------


@_errors
async def models(request: Request) -> Response:
    """Mock organisms, local Hugging Face models, API providers (key present or not), hardware."""
    hardware = await run_in_threadpool(_models.hardware)
    local = await run_in_threadpool(_models.local_models)
    from importlib.util import find_spec

    return _json({
        "organisms": _models.organisms(),
        "local": local,
        "local_ready": find_spec("transformers") is not None and find_spec("torch") is not None,
        "providers": await run_in_threadpool(_models.providers),
        "keyring": _models.keyring_available(),
        "hardware": hardware,
        "added": await run_in_threadpool(_config(request).registry.public),
        "kinds": [{"id": k.id, "label": k.label, "paid": k.paid, "hint": k.hint,
                   "key_env": k.key_env} for k in KINDS],
    })  # fmt: skip


@_errors
async def model_add(request: Request) -> Response:
    """Add a model (Models > Add model); its key stays in this process's memory, never sent back."""
    registry = _config(request).registry
    data = await _body(request)
    entry = registry.add(data)
    shown = next(m for m in registry.public() if m["model"] == entry.model)
    return _json({"added": shown, "kept": entry.kept}, 201)


@_errors
async def model_remove(request: Request) -> Response:
    """Forget an added model and its key."""
    model = request.query_params.get("model", "")
    if not _config(request).registry.remove(model):
        raise _Refused(404, f"{model or 'that model'} was not added")
    return _json({"removed": model})


@_errors
async def key_put(request: Request) -> Response:
    """Save a provider's API key in the OS keyring. The key is never sent back."""
    data = await _body(request)
    value = _req(data, "key")
    try:
        await run_in_threadpool(_models.store_key, request.path_params["provider"], value)
    except KeyError:
        raise _Refused(404, "unknown provider") from None
    except ValueError as error:
        raise _Refused(400, str(error)) from None
    except RuntimeError as error:
        raise _Refused(409, str(error)) from None
    return _json({"provider": request.path_params["provider"], "present": True})


@_errors
async def key_delete(request: Request) -> Response:
    """Remove a provider's key from the OS keyring."""
    try:
        removed = await run_in_threadpool(_models.delete_key, request.path_params["provider"])
    except KeyError:
        raise _Refused(404, "unknown provider") from None
    return _json({"provider": request.path_params["provider"], "removed": removed})


# --- runs: plan, start, follow, stop ----------------------------------------------------------


@dataclass
class _RunRequest:
    target: str
    target_label: str
    model: str
    args: list[str]
    setting_text: str | None
    roles: dict[str, str] = field(default_factory=dict[str, str])
    """Member role -> model, for a group run (``--model-role``)."""
    task_args: dict[str, str] = field(default_factory=dict[str, str])
    """The ``-T`` arguments (setting fields, or a scenario's factor selections)."""

    @property
    def models(self) -> list[str]:
        """Every model the run calls: the main model and the bound roles' models."""
        return list(dict.fromkeys([self.model, *self.roles.values()]))


def _run_request(
    config: StudioConfig, data: dict[str, Any], settings: StudioSettings
) -> _RunRequest:
    scenario = _opt(data, "scenario")
    setting = _opt(data, "setting")
    if (scenario is None) == (setting is None):
        raise _Refused(400, "give either 'scenario' (a file) or 'setting' (a registered name)")
    text: str | None = None
    if scenario is not None:
        path = _scenarios.scenario_path(config.scenarios, scenario)
        if not path.is_file():
            raise FileNotFoundError(f"no scenario file {scenario}")
        target, label = str(path), scenario
        text = path.read_text(encoding="utf-8")
    else:
        if setting not in _builtin_settings():
            raise _Refused(400, f"unknown setting {setting!r}")
        target, label = setting, setting
    model = _req(data, "model")
    if not _MODEL.fullmatch(model):
        raise _Refused(400, "the model is provider/name, e.g. aim/mock or openai/gpt-4o-mini")
    args = ["run", target, "--model", model]
    task_args: dict[str, str] = {}
    roles_in: Any = data.get("model_roles") or {}
    if not isinstance(roles_in, dict):
        raise _Refused(400, "'model_roles' maps member roles to models")
    roles: dict[str, str] = {}
    for role, bound in roles_in.items():  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(role, str) or not _ARG_KEY.fullmatch(role):
            raise _Refused(400, f"bad role name {role!r}")
        if not bound:
            continue  # unbound: the main model plays it
        if not isinstance(bound, str) or not _MODEL.fullmatch(bound):
            raise _Refused(400, f"the model for role {role} is provider/name")
        roles[role] = bound
        args += ["--model-role", f"{role}={bound}"]
    role_args_in: Any = data.get("role_args") or {}
    if not isinstance(role_args_in, dict):
        raise _Refused(400, "'role_args' maps roles to their model arguments")
    for role, items in role_args_in.items():  # pyright: ignore[reportUnknownVariableType]
        if role not in roles or not isinstance(items, dict):
            raise _Refused(400, f"model arguments for role {role!r}, which is not bound")
        for key, value in items.items():  # pyright: ignore[reportUnknownVariableType]
            if not isinstance(key, str) or not _ARG_KEY.fullmatch(key):
                raise _Refused(400, f"bad model argument name {key!r}")
            if _cli.is_credential_arg(key):
                raise _Refused(400, f"{key} names a credential, and keys never go on the command "
                               "line; add the model with its key in Models")  # fmt: skip
            if not isinstance(value, str | int | float | bool) or "\n" in str(value):
                raise _Refused(400, f"model argument {key} must be a single value")
            args += ["-R", f"{role}.{key}={value}"]
    model_args: Any = data.get("model_args") or {}
    if not isinstance(model_args, dict):
        raise _Refused(400, "'model_args' must be an object")
    for key, value in model_args.items():  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(key, str) or not _ARG_KEY.fullmatch(key):
            raise _Refused(400, f"bad model argument name {key!r}")
        if _cli.is_credential_arg(key):
            raise _Refused(400, f"{key} names a credential, and keys never go on the command "
                           "line; use Models > API keys")  # fmt: skip
        if not isinstance(value, str | int | float | bool):
            raise _Refused(400, f"model argument {key} must be a single value")
        args += ["-M", f"{key}={value}"]
    levels: Any = data.get("levels") or {}
    if not isinstance(levels, dict):
        raise _Refused(400, "'levels' maps factors to comma-separated levels")
    for key, value in levels.items():  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(key, str) or not _ARG_KEY.fullmatch(key) or not isinstance(value, str):
            raise _Refused(400, "'levels' maps factors to comma-separated levels")
        if len(value) > 500 or "\n" in value or "\r" in value:
            raise _Refused(400, f"the value of {key} must be one short line")
        if value:
            args += ["-T", f"{key}={value}"]
            task_args[key] = value
    for key, flag, low, high in (("epochs", "--epochs", 1, 1000), ("limit", "--limit", 1, 10**6),
                                 ("seed", "--seed", -(2**31), 2**31 - 1)):  # fmt: skip
        value = data.get(key)
        if value is None or value == "":
            if key == "epochs" and settings.default_epochs:
                args += [flag, str(settings.default_epochs)]
            continue
        if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
            raise _Refused(400, f"{key!r} must be a whole number from {low} to {high}")
        args += [flag, str(value)]
    if data.get("no_audit"):
        args.append("--no-audit")
    checks = data.get("checks")
    if checks:
        if not isinstance(checks, list) or not all(
            isinstance(c, str) and _ARG_KEY.fullmatch(c)
            for c in checks  # pyright: ignore[reportUnknownVariableType]
        ):
            raise _Refused(400, "'checks' is a list of check names")
        args += ["--checks", ",".join(checks)]  # pyright: ignore[reportUnknownArgumentType]
    # Output tokens per call (--max-tokens): Run's own, else the smallest an added model of the
    # run asks for. A capped run on a model with no known output limit needs one.
    max_tokens = max_tokens_of(data.get("max_tokens"))
    if max_tokens is None:
        entries = [config.registry.get(m) for m in dict.fromkeys([model, *roles.values()])]
        asked = [e.max_tokens for e in entries if e is not None and e.max_tokens is not None]
        max_tokens = min(asked) if asked else None
    if max_tokens is not None:
        args += ["--max-tokens", str(max_tokens)]
    return _RunRequest(target, label, model, args, text, roles, task_args)


def _free(model: str) -> bool:
    """The CLI's own rule: no cap, no price, no ``--yes`` (``aim/``)."""
    return _cli._is_free(model)  # pyright: ignore[reportPrivateUsage]


def _local(model: str) -> bool:
    """The CLI's own rule: runs on this machine (``hf/``), no API bill, yet not free."""
    return _cli.is_local(model)


def _paid(model: str) -> bool:
    """Whether `model` has an API bill: neither free nor local."""
    return not (_free(model) or _local(model))


_COST_FIELDS: Final = ("input", "output", "input_cache_write", "input_cache_read")


MAX_TOKENS_HINT: Final = (
    "set Max tokens per call (on Run, or for the model in Models > Add model): it is sent with "
    "every call and bounds what one call may cost"
)


def _output_bound_problem(paid: Sequence[str]) -> None:
    """Refuse a capped run that ``aim run`` would refuse: a paid model with no output bound.

    The CLI bounds each call by ``--max-tokens``, else the provider's default, else the model's
    documented output limit (`cli._run_budget`); without one the cap cannot hold.

    Raises:
        _Refused: A paid model of the run has no known output-token limit.
    """
    try:
        _cli._run_budget(1.0, paid, None, None)  # pyright: ignore[reportPrivateUsage]
    except _cli._Exit as stop:  # pyright: ignore[reportPrivateUsage]
        name = next((m for m in paid if str(stop).startswith(m)), "a paid model of this run")
        raise _Refused(400, f"{name} has no known output-token limit, so the cost cap cannot "
                       f"bound what one call may cost: {MAX_TOKENS_HINT}") from None  # fmt: skip


def _cost_args(data: dict[str, Any], models: Sequence[str], prices_file: str | None) -> list[str]:
    """``--cost-limit`` (and prices) when a model of the run is paid; refused without cap or price.

    Every paid run needs a cap, and a cap needs a price Inspect can apply for each paid model
    (the main model and every bound member role): from the model's prices (Models > Add model),
    the prices file (Settings) or Inspect's own model data.
    """
    paid = [m for m in models if _paid(m)]
    if not paid:
        # local models run on this machine: nothing to pay, nothing to cap
        return ["--yes"] if any(_local(m) for m in models) else []
    cap = data.get("cost_limit")
    if cap is None or cap == "":
        what = "is a paid model" if len(paid) == 1 else "are paid models"
        raise _Refused(400, f"{', '.join(paid)} {what}: "
                       "set a cost cap in US dollars before starting (use Plan and estimate to "
                       "see the rough cost)")  # fmt: skip
    if (
        not isinstance(cap, int | float) or isinstance(cap, bool)
        or not math.isfinite(cap) or cap <= 0
    ):  # fmt: skip
        raise _Refused(400, "the cost cap is a positive, finite number of US dollars")
    for model in paid:
        price, _ = _cost.price_of(model, prices_file)
        if price is None:
            raise _Refused(400, f"no price is known for {model}, so a cost cap cannot be "
                           "enforced: add its prices (Models > Add model) or a prices file "
                           "(Settings)")  # fmt: skip
    out = ["--cost-limit", str(cap)]
    if prices_file:
        out += ["--model-cost-config", prices_file]
    return out


def _run_prices(
    config: StudioConfig, settings: StudioSettings, models: Sequence[str]
) -> Path | None:
    """A temporary cost-config file for a run that the prices file alone cannot price.

    ``aim run`` wants a price for every model it does not count as free (`cli._is_free`) once
    a run is capped: local models (``hf/``) included. So a file is written when a model of the
    run has prices of its own (Models > Add model), or when a capped run (one with a paid model)
    has a local model. It holds the prices file's entries (Settings), the added models' own
    prices over them, a zero price for each local model and Inspect's price for any other paid
    model. None when no file is needed (the prices file, if any, is used as it is). Written
    outside the run folder; the job deletes it.
    """
    own = {m: e.prices for m in models if (e := config.registry.get(m)) is not None and e.prices}
    local = [m for m in models if _local(m)]
    if not own and not (local and any(_paid(m) for m in models)):
        return None
    table: dict[str, Any] = {}
    if settings.prices_file:
        try:
            text = Path(settings.prices_file).read_text(encoding="utf-8")
            loaded: Any = (
                json.loads(text) if settings.prices_file.endswith(".json") else yaml.safe_load(text)
            )
        except (OSError, ValueError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, dict):
            table.update(cast("dict[str, Any]", loaded))
    table.update(own)
    for model in models:
        if model in table or _free(model):
            continue
        if model in local:
            table[model] = dict.fromkeys(_COST_FIELDS, 0.0)
            continue
        known = _inspect_prices(model)
        if known is not None:
            table[model] = known
    handle, name = tempfile.mkstemp(prefix="aim-studio-prices-", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        json.dump(table, out)
    return Path(name)


def _inspect_prices(model: str) -> dict[str, float] | None:
    """Inspect's own price for `model`, in the cost-config shape, or None."""
    try:
        from inspect_ai.model import get_model_info

        info = get_model_info(model)
    except Exception:
        return None
    cost = getattr(info, "cost", None) if info is not None else None
    if cost is None:
        return None
    fields = ("input", "output", "input_cache_write", "input_cache_read")
    values = {f: getattr(cost, f, None) for f in fields}
    if values["input"] is None or values["output"] is None:
        return None
    return {f: float(v if v is not None else values["input"]) for f, v in values.items()}


def _run_env(config: StudioConfig, models: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """The run subprocess's environment: provider keys (`job_env`) and added models' keys."""
    env, secrets = _models.job_env(models[0])
    for model in models[1:]:
        more_env, more = _models.job_env(model)
        for key, value in more_env.items():
            env.setdefault(key, value)
        secrets += more
    for model in models:
        extra, more = config.registry.run_env(model)
        env.update(extra)
        secrets += more
    return env, list(dict.fromkeys(secrets))


def _setting_of(req: _RunRequest) -> Any:
    from ..scenario import loads_scenario
    from ..settings import get_setting

    if req.setting_text is not None:
        scenario = loads_scenario(req.setting_text, name=req.target_label)
        return scenario.select(**req.task_args) if req.task_args else scenario
    _builtin_settings()  # registers the built-ins in a fresh process
    return get_setting(req.target).model_validate(req.task_args)


@_errors
async def plan(request: Request) -> Response:
    """What a run will do (``aim run --dry-run``) and a rough cost estimate. Nothing runs."""
    import subprocess

    from ._jobs import aim_argv

    config = _config(request)
    settings = load_settings(config.settings_path)
    data = await _body(request)
    req = _run_request(config, data, settings)
    env, secrets = _run_env(config, req.models)
    problems = [p for m in req.models if (p := provider_problem(m)) is not None]
    problem = " ".join(problems) or None  # shown with the plan: a dry run needs no SDK

    # With a cap, the dry run gets the job's own cost arguments, so it prints the worst case:
    # every planned call at its token bound (or says why the cap cannot bound a call).
    run_prices: Path | None = None
    cost_extra: list[str] = []
    if data.get("cost_limit") not in (None, "") and any(_paid(m) for m in req.models):
        run_prices = _run_prices(config, settings, req.models)
        prices_file = str(run_prices) if run_prices is not None else settings.prices_file
        try:
            cost_extra = _cost_args(data, req.models, prices_file)
        except _Refused as refused:
            problem = " ".join(p for p in (problem, refused.message) if p)

    def dry() -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 - argument list, our own interpreter
            aim_argv([*req.args, *cost_extra, "--dry-run"]), cwd=config.workspace, env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            check=False, stdin=subprocess.DEVNULL,
        )  # fmt: skip

    config.workspace.mkdir(parents=True, exist_ok=True)
    try:
        done = await run_in_threadpool(dry)
    finally:
        if run_prices is not None:
            run_prices.unlink(missing_ok=True)
    from ._jobs import scrub

    lines = [scrub(line, secrets) for line in (done.stdout + done.stderr).splitlines()]
    found = parse_plan(lines)
    if done.returncode != 0 or found is None:
        error = next((ln for ln in lines if ln.startswith("aim:")),
                     "aim run --dry-run did not print a plan")  # fmt: skip
        if "--max-tokens" in error:
            error = f"{error} In Studio: {MAX_TOKENS_HINT}."
        return _json({"ok": False, "exit_code": done.returncode, "output": lines,
                      "error": error}, 422)  # fmt: skip
    setting = await run_in_threadpool(_setting_of, req)
    parts = [(req.model, found["calls"], None)]
    parts += [(r["model"], r["calls"], r["role"]) for r in found.get("roles", []) if r["bound"]]

    def estimate() -> dict[str, Any]:
        out: list[dict[str, Any]] = []
        for model, calls, role in parts:
            added = config.registry.get(model)
            est = _cost.estimate(setting, model=model, calls=calls,
                                 prices_file=settings.prices_file,
                                 output_tokens=settings.assumed_output_tokens,
                                 prices=added.prices if added is not None else None)  # fmt: skip
            out.append({**est, "model": model, "role": role})
        return _cost.combine(out)

    cost = await run_in_threadpool(estimate)
    cost["paid"] = any(_paid(m) for m in req.models)
    return _json({"ok": True, "plan": found, "cost": cost, "output": lines, "problem": problem,
                  "command": ["aim", *req.args],
                  "worst_case": [ln for ln in lines if ln.startswith("Worst case")]})  # fmt: skip


@_errors
async def job_start(request: Request) -> Response:
    """Start ``aim run`` as a job writing a new run folder under the runs root."""
    config = _config(request)
    settings = load_settings(config.settings_path)
    data = await _body(request)
    req = _run_request(config, data, settings)
    if req.setting_text is not None:  # an invalid scenario would only start a job that fails
        checked = await run_in_threadpool(_scenarios.validate, req.setting_text, req.target_label)
        if not checked["valid"]:
            n = len(checked["problems"])
            return _json({"error": f"{req.target_label} has {n} problem{'s' if n != 1 else ''}: "
                          "fix it in Scenarios before running it",
                          "problems": checked["problems"]}, 400)  # fmt: skip
    added_prices = _run_prices(config, settings, req.models)
    prices_file = str(added_prices) if added_prices is not None else settings.prices_file
    try:
        extra = _cost_args(data, req.models, prices_file)
        for model in req.models:
            problem = provider_problem(model)
            if problem is not None:
                raise _Refused(400, problem)
        if "--cost-limit" in extra and "--max-tokens" not in req.args:
            await run_in_threadpool(_output_bound_problem, [m for m in req.models if _paid(m)])
    except _Refused:
        if added_prices is not None:
            added_prices.unlink(missing_ok=True)
        raise
    stem = Path(req.target_label).stem if req.setting_text is not None else req.target_label
    run_id = new_run_id(stem)
    out = config.runs_root / run_id
    args = [*req.args, *extra, "--out", str(out)]
    env, secrets = _run_env(config, req.models)
    config.runs_root.mkdir(parents=True, exist_ok=True)
    try:
        job = config.jobs.start(
            kind="run", title=f"{req.target_label} on {req.model}", args=args, env=env,
            secrets=secrets, cwd=config.workspace, run_id=run_id, out=out,
            cleanup=[added_prices] if added_prices is not None else [],
        )  # fmt: skip
    except BaseException:
        if added_prices is not None:
            added_prices.unlink(missing_ok=True)
        raise
    return _json(job.public(), 201)


@_errors
async def jobs_list(request: Request) -> Response:
    """Every job of this session, newest first."""
    jobs = sorted(_config(request).jobs.jobs.values(), key=lambda j: j.started, reverse=True)
    return _json({"jobs": [j.public() for j in jobs]})


def _job(request: Request) -> Any:
    try:
        return _config(request).jobs.get(request.path_params["job_id"])
    except KeyError:
        raise _Refused(404, "no such job") from None


@_errors
async def job_get(request: Request) -> Response:
    """One job's state, progress and recent output."""
    return _json(_job(request).public())


@_errors
async def job_stop(request: Request) -> Response:
    """Stop a job (the run is recorded as aborted)."""
    job = _job(request)
    _config(request).jobs.stop(job.id)
    return _json(job.public())


@_errors
async def job_events(request: Request) -> Response:
    """Server-sent events of one job: ``line``, ``progress`` and ``state``."""
    job = _job(request)
    closing = _config(request).jobs.closing
    try:
        last = int(request.headers.get("last-event-id") or request.query_params.get("after") or 0)
    except ValueError:
        last = 0

    async def stream() -> AsyncIterator[str]:
        seq = last
        yield "retry: 2000\n\n"
        while True:
            for event in job.events_since(seq):
                seq = event["seq"]
                payload = json.dumps(event["data"], ensure_ascii=False)
                yield f"id: {seq}\nevent: {event['type']}\ndata: {payload}\n\n"
            if job.finished and not job.events_since(seq):
                yield "event: end\ndata: {}\n\n"
                return
            if closing.is_set() or await request.is_disconnected():
                return  # the server is stopping (it waits for open streams) or the tab left
            await asyncio.sleep(0.25)

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )  # fmt: skip


# --- results ----------------------------------------------------------------------------------


@_errors
async def runs_list(request: Request) -> Response:
    """Recent runs under the runs root."""
    config = _config(request)
    found = await run_in_threadpool(_runs.list_runs, config.runs_root, RUNS_LIMIT + 1)
    return _json({"runs": found[:RUNS_LIMIT], "truncated": len(found) > RUNS_LIMIT,
                  "limit": RUNS_LIMIT, "root": str(config.runs_root)})  # fmt: skip


@_errors
async def run_get(request: Request) -> Response:
    """One run: summary, harness card (JSON and Markdown), logs."""
    config = _config(request)
    return _json(await run_in_threadpool(_runs.run_detail, config.runs_root,
                                         request.path_params["run_id"]))  # fmt: skip


@_errors
async def run_card_md(request: Request) -> Response:
    """The harness card as Markdown (download)."""
    config = _config(request)
    run = _runs.run_folder(config.runs_root, request.path_params["run_id"])
    card = _runs.read_card(run)
    if card is None:
        raise _Refused(404, "the run has no harness card")
    from ..card import card_markdown

    return PlainTextResponse(card_markdown(card), media_type="text/markdown; charset=utf-8")


@_errors
async def run_verify(request: Request) -> Response:
    """``aim verify`` on one run."""
    config = _config(request)
    return _json(await run_in_threadpool(_runs.verify, config.runs_root,
                                         request.path_params["run_id"]))  # fmt: skip


@_errors
async def run_transcripts(request: Request) -> Response:
    """Conversations of one log of a run."""
    config = _config(request)
    log = request.query_params.get("log", "base")
    try:
        limit = int(request.query_params.get("limit", "50"))
    except ValueError:
        raise _Refused(400, "'limit' is a number") from None
    return _json(await run_in_threadpool(_runs.transcripts, config.runs_root,
                                         request.path_params["run_id"], log, limit))  # fmt: skip


@_errors
async def run_group(request: Request) -> Response:
    """A group run's members, schedule (one sample) and member DVs; 404 for other runs."""
    from ._group import group_view

    config = _config(request)
    epoch_text = request.query_params.get("epoch")
    try:
        epoch = int(epoch_text) if epoch_text else None
    except ValueError:
        raise _Refused(400, "'epoch' is a number") from None
    view = await run_in_threadpool(
        lambda: group_view(config.runs_root, request.path_params["run_id"],
                           sample=request.query_params.get("sample") or None, epoch=epoch)
    )  # fmt: skip
    if view is None:
        raise _Refused(404, "not a group run")
    return _json(view)


@_errors
async def compare(request: Request) -> Response:
    """Two to six runs side by side."""
    ids = [i for i in request.query_params.get("ids", "").split(",") if i]
    return _json(await run_in_threadpool(_runs.compare, _config(request).runs_root, ids))


# --- inside the model -------------------------------------------------------------------------


@_errors
async def mech_status(request: Request) -> Response:
    """Whether the mechanistic tools can run here, and why not."""
    hardware = await run_in_threadpool(_models.hardware)
    return _json(_mech.status(hardware["device"]))


@_errors
async def mech_runs(request: Request) -> Response:
    """Mechanistic run folders under the runs root (filtered before the limit)."""
    found = await run_in_threadpool(
        lambda: _runs.list_runs(_config(request).runs_root, RUNS_LIMIT + 1, kind="mech")
    )
    return _json({"runs": found[:RUNS_LIMIT], "truncated": len(found) > RUNS_LIMIT,
                  "limit": RUNS_LIMIT})  # fmt: skip


@_errors
async def mech_run(request: Request) -> Response:
    """The chart data of one mechanistic run."""
    config = _config(request)
    run = _runs.run_folder(config.runs_root, request.path_params["run_id"])
    return _json({"run_id": run.run_id, "views": _mech.views(run)})


@_errors
async def mech_job(request: Request) -> Response:
    """Start one ``aim mech`` step with a TOML config written into the workspace."""
    config = _config(request)
    hardware = await run_in_threadpool(_models.hardware)
    state = _mech.status(hardware["device"])
    if not state["can_run"]:
        raise _Refused(409, " ".join(state["reasons"]))
    data = await _body(request)
    step, toml, name = _req(data, "step"), _req(data, "config"), _req(data, "name")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.toml", name):
        raise _Refused(400, "the config name is a plain file name ending in .toml")
    folder = config.workspace / "mech"
    folder.mkdir(parents=True, exist_ok=True)
    from ..rundir import atomic_write_text

    given: Any = data.get("inputs") or []
    names = cast("list[object]", given) if isinstance(given, list) else None
    if names is None or not all(isinstance(i, str) for i in names):
        raise _Refused(400, "inputs is a list of run ids")
    inputs: list[Path] = []
    made_by: list[str] = []
    for given_id in cast("list[str]", given):
        source = _runs.run_folder(config.runs_root, given_id)
        if _runs.run_kind(source) != "mech":
            raise _Refused(400, f"{given_id} is not an `aim mech` run folder")
        inputs.append(source.path)
        made_by.append(_runs.mech_command(source))
    try:
        _mech.check_inputs(step, made_by)
    except ValueError as error:
        raise _Refused(400, str(error)) from None
    busy = config.jobs.running()
    if busy is not None:  # refuse before writing anything: a running job may read this folder
        raise JobBusyError(f"a job is still running ({busy.title}); stop it or wait")
    # Check the config as `aim mech` will (its relative paths resolve against its folder) before
    # writing or starting anything: an invalid config is refused here with every problem listed.
    from ..mech.experiment.config import MechConfigError, loads_config

    try:
        checked = await run_in_threadpool(lambda: loads_config(toml, path=folder / name))
    except MechConfigError as error:
        raise _Refused(400, str(error).replace(str(folder / name), name)) from None
    except (FileNotFoundError, ScenarioError) as error:
        raise _Refused(400, f"{name}: {error}") from None
    missing = checked.missing_inputs(made_by) if step == "steer" else []
    if missing:  # as `aim mech steer` refuses them, but before a model is loaded
        raise _Refused(400, "; ".join(missing))
    run_id = new_run_id(f"mech-{step}-{Path(name).stem}")
    out = config.runs_root / run_id
    # The job reads its own snapshot of the config, in the same folder so that its relative paths
    # resolve the same way; saving the editable file later can never change a started job's input.
    snapshot = folder / f".{run_id}.toml"
    try:
        args = _mech.mech_argv(step, snapshot, out=out, inputs=inputs)
    except ValueError as error:
        raise _Refused(400, str(error)) from None
    atomic_write_text(snapshot, toml)
    env, secrets = _models.job_env("aim/mock")
    config.runs_root.mkdir(parents=True, exist_ok=True)
    try:
        job = config.jobs.start(kind="mech", title=f"aim mech {step} ({name})", args=args,
                                env=env, secrets=secrets, cwd=config.workspace, run_id=run_id,
                                out=out, cleanup=[snapshot])  # fmt: skip
    except JobBusyError:
        snapshot.unlink(missing_ok=True)  # another job started in between: leave no trace
        raise
    atomic_write_text(folder / name, toml, overwrite=True)  # the editable copy, for the screen
    return _json(job.public(), 201)


# --- settings ---------------------------------------------------------------------------------


@_errors
async def settings_get(request: Request) -> Response:
    """The studio's settings."""
    config = _config(request)
    current = load_settings(config.settings_path)
    return _json({"settings": current.model_dump(), "path": str(config.settings_path)})


_SETTING_LABELS: Final = {
    "prices_file": "Prices file", "default_cost_cap": "Default cost cap",
    "default_epochs": "Default epochs", "assumed_output_tokens": "Output tokens assumed per call",
}  # fmt: skip


def _setting_problem(error: Any) -> str:
    """A settings validation error in the Settings screen's words, not pydantic's."""
    field_name = str(error["loc"][0]) if error.get("loc") else "a setting"
    label = _SETTING_LABELS.get(field_name, field_name)
    ctx: dict[str, Any] = error.get("ctx") or {}
    kind = str(error.get("type", ""))
    if kind in ("greater_than", "greater_than_equal", "less_than_equal", "less_than"):
        words = {"greater_than": "more than", "greater_than_equal": "at least",
                 "less_than_equal": "at most", "less_than": "less than"}[kind]  # fmt: skip
        bound: Any = next(iter(ctx.values()), "")
        shown = f"{bound:g}" if isinstance(bound, int | float) else str(bound)
        return f"{label} must be {words} {shown}"
    if kind.endswith(("_parsing", "_type")):
        number = "int" in kind or "float" in kind
        return f"{label} must be a number" if number else f"{label} is not valid"
    return f"{label}: {error.get('msg', 'not valid')}"


@_errors
async def settings_put(request: Request) -> Response:
    """Change the studio's settings."""
    from pydantic import ValidationError

    config = _config(request)
    data = await _body(request)
    try:
        updated = StudioSettings.model_validate(
            {**load_settings(config.settings_path).model_dump(), **data}
        )
    except ValidationError as error:
        raise _Refused(400, "; ".join(_setting_problem(e) for e in error.errors())) from None
    if updated.prices_file and not Path(updated.prices_file).is_file():
        raise _Refused(400, f"no prices file at {updated.prices_file}")
    save_settings(config.settings_path, updated)
    return _json({"settings": updated.model_dump(), "path": str(config.settings_path)})


def _on_stop_signal(close: Callable[[], None]) -> Callable[[], None]:
    """Call `close` first when SIGINT or SIGTERM arrives; returns the undo.

    Uvicorn handles the signal by waiting for every open response before the application's
    shutdown, and a followed job's event stream stays open as long as the job runs. So the
    signal must reach the studio first: `close` ends the streams and asks jobs to stop, then
    uvicorn's own handler (still called) stops the server. Only in the main thread, where
    uvicorn installed its handlers (a server in a thread, as in tests, has none).
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    previous: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        before = signal.getsignal(sig)
        previous[sig] = before

        def handler(number: int, frame: FrameType | None, before: Any = before) -> None:
            close()
            if callable(before):
                before(number, frame)
            elif before == signal.SIG_DFL:
                if number == signal.SIGINT:
                    raise KeyboardInterrupt
                raise SystemExit(128 + number)

        signal.signal(sig, handler)

    def restore() -> None:
        for sig, before in previous.items():
            with contextlib.suppress(ValueError, TypeError):
                signal.signal(sig, before)

    return restore


def create_app(config: StudioConfig) -> Starlette:
    """The studio application for one session."""
    routes = [
        Route("/", index),
        Route("/api/status", api_status),
        Route("/api/scenarios", scenarios_list),
        Route("/api/targets/args", target_args),
        Route("/api/scenarios", scenario_new, methods=["POST"]),
        Route("/api/scenarios/{name}", scenario_get),
        Route("/api/scenarios/{name}", scenario_put, methods=["PUT"]),
        Route("/api/validate", validate, methods=["POST"]),
        Route("/api/preview", preview, methods=["POST"]),
        Route("/api/form/from-yaml", form_from_yaml, methods=["POST"]),
        Route("/api/form/to-yaml", form_to_yaml, methods=["POST"]),
        Route("/api/models", models),
        Route("/api/models/added", model_add, methods=["POST"]),
        Route("/api/models/added", model_remove, methods=["DELETE"]),
        Route("/api/keys/{provider}", key_put, methods=["PUT"]),
        Route("/api/keys/{provider}", key_delete, methods=["DELETE"]),
        Route("/api/plan", plan, methods=["POST"]),
        Route("/api/jobs", jobs_list),
        Route("/api/jobs", job_start, methods=["POST"]),
        Route("/api/jobs/{job_id}", job_get),
        Route("/api/jobs/{job_id}/stop", job_stop, methods=["POST"]),
        Route("/api/jobs/{job_id}/events", job_events),
        Route("/api/runs", runs_list),
        Route("/api/runs/{run_id}", run_get),
        Route("/api/runs/{run_id}/card.md", run_card_md),
        Route("/api/runs/{run_id}/verify", run_verify),
        Route("/api/runs/{run_id}/transcripts", run_transcripts),
        Route("/api/runs/{run_id}/group", run_group),
        Route("/api/compare", compare),
        Route("/api/mech/status", mech_status),
        Route("/api/mech/runs", mech_runs),
        Route("/api/mech/runs/{run_id}", mech_run),
        Route("/api/mech/jobs", mech_job, methods=["POST"]),
        Route("/api/settings", settings_get),
        Route("/api/settings", settings_put, methods=["PUT"]),
        *viz_routes,
        Mount("/static", app=StaticFiles(directory=str(STATIC)), name="static"),
    ]

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None, None]:
        restore = _on_stop_signal(config.jobs.close)
        try:
            yield
        finally:
            restore()
            config.jobs.shutdown()

    app = Starlette(
        routes=routes,
        middleware=[Middleware(_GateMiddleware, gate=config.gate)],
        lifespan=lifespan,
    )
    app.state.config = config
    return app
