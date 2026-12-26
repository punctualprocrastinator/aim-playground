"""The studio's figure routes: `aim_playground.viz` figures of one run, or of a comparison.

Kept in its own module so the studio's other screens stay untouched: `routes` is appended to the
app's route table. Figures are served as SVG images (the page's CSP forbids inline styles, and an
image keeps the figure's own stylesheet); ``?theme=light`` or ``dark`` pins the colour scheme to
the studio's own toggle. The report is offered as a download: opened from disk it is a
self-contained page with no scripts.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ..viz import Figure, RunView, load_run, model_comparison
from ..viz._report import figures, report_html
from ..viz._theme import pinned
from ._runs import run_folder
from ._scenarios import StudioInputError

__all__ = ["routes"]

MAX_COMPARE = 6


def _root(request: Request) -> Path:
    root: Path = request.app.state.config.runs_root
    return root


def _theme(request: Request) -> Literal["light", "dark"] | None:
    theme = request.query_params.get("theme")
    if theme in (None, "", "auto"):
        return None
    if theme not in ("light", "dark"):
        raise StudioInputError("theme must be light, dark or auto")
    return "light" if theme == "light" else "dark"


def _view(root: Path, run_id: str) -> RunView:
    return load_run(run_folder(root, run_id).path)


_WATCHED = ("run.json", "manifest.json", "derived/harness_card.json", "derived/mechanistic.json")


def _signature(path: Path) -> tuple[Any, ...]:
    """What a run's figures depend on, by size and modification time.

    The run record, the manifest, the card, the mechanistic section and the logs: a sealed run
    never changes, so its figures are drawn once; a run still being written changes its record,
    and is drawn again.
    """
    sig: list[Any] = [str(path.resolve())]
    for name in _WATCHED:
        try:
            st = (path / name).stat()
            sig.append((name, st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((name, None))
    raw = path / "raw"
    if raw.is_dir():
        for log in sorted(raw.glob("*.eval")):
            st = log.stat()
            sig.append((log.name, st.st_mtime_ns, st.st_size))
    return tuple(sig)


class FigureCache:
    """A run's figures, drawn once per (run, sample) and pinned once per theme.

    The results page asks for a run's figures together; without the cache each request read
    and parsed the run's log and drew every figure again. One lock per key makes concurrent
    requests for the same run wait for the first drawing instead of repeating it. Bounded: the
    least recently used run goes first.
    """

    def __init__(self, max_runs: int = 16) -> None:
        self.max_runs = max_runs
        self._runs: OrderedDict[tuple[Any, ...], tuple[dict[str, Figure], dict[Any, str]]] = (
            OrderedDict()
        )
        self._locks: dict[tuple[Any, ...], threading.Lock] = {}
        self._guard = threading.Lock()

    def _entry(
        self, root: Path, run_id: str, sample: str | None
    ) -> tuple[dict[str, Figure], dict[Any, str]]:
        path = run_folder(root, run_id).path
        key = (_signature(path), sample)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            with self._guard:
                found = self._runs.get(key)
                if found is not None:
                    self._runs.move_to_end(key)
                    return found
            drawn = {f.name: f for f in figures([load_run(path)], sample=sample)}
            entry: tuple[dict[str, Figure], dict[Any, str]] = (drawn, {})
            with self._guard:
                self._runs[key] = entry
                while len(self._runs) > self.max_runs:
                    old, _ = self._runs.popitem(last=False)
                    self._locks.pop(old, None)
            return entry

    def figures(self, root: Path, run_id: str, sample: str | None = None) -> dict[str, Figure]:
        """Name -> figure for one run (drawn on first use, then served from memory)."""
        return self._entry(root, run_id, sample)[0]

    def svg(self, root: Path, run_id: str, name: str, theme: Literal["light", "dark"] | None,
            sample: str | None = None) -> str:  # fmt: skip
        """One figure's SVG, pinned to `theme` (with the font embedded) when one is given."""
        figs, pinned_svgs = self._entry(root, run_id, sample)
        if name not in figs:
            raise FileNotFoundError(f"no figure {name!r} for this run")
        if theme is None:
            return figs[name].svg
        body = pinned_svgs.get((name, theme))
        if body is None:
            body = pinned_svgs[(name, theme)] = pinned(figs[name].svg, theme, fonts=True)
        return body


def _cache(request: Request) -> FigureCache:
    state = request.app.state
    cache = getattr(state, "viz_cache", None)
    if cache is None:
        cache = state.viz_cache = FigureCache()
    return cache


def _svg(svg: str, theme: Literal["light", "dark"] | None) -> Response:
    body = svg if theme is None else pinned(svg, theme, fonts=True)
    return Response(body, media_type="image/svg+xml; charset=utf-8")


def _error(error: Exception) -> JSONResponse:
    status = 404 if isinstance(error, FileNotFoundError) else 400
    return JSONResponse({"error": str(error) or "not found"}, status)


async def run_figures(request: Request) -> Response:
    """The figures one run supports: name, title and the two plain-language captions."""
    run_id = request.path_params["run_id"]

    def work() -> dict[str, Any]:
        figs = list(_cache(request).figures(_root(request), run_id).values())  # warms the cache
        return {
            "run_id": run_id,
            "figures": [
                {"name": f.name, "title": f.title, "shows": f.shows,
                 "does_not_show": f.does_not_show,
                 "url": f"/api/runs/{run_id}/figures/{f.name}.svg"}
                for f in figs
            ],
        }  # fmt: skip

    try:
        return JSONResponse(await run_in_threadpool(work))
    except (StudioInputError, FileNotFoundError, ValueError) as error:
        return _error(error)


async def run_figure(request: Request) -> Response:
    """One figure of one run, as SVG."""
    run_id, name = request.path_params["run_id"], request.path_params["name"]

    try:
        theme = _theme(request)
        sample = request.query_params.get("sample") or None
        body = await run_in_threadpool(
            lambda: _cache(request).svg(_root(request), run_id, name, theme, sample)
        )
        return Response(body, media_type="image/svg+xml; charset=utf-8")
    except (StudioInputError, FileNotFoundError, ValueError) as error:
        return _error(error)


async def run_report(request: Request) -> Response:
    """The run's self-contained HTML report, as a download."""
    run_id = request.path_params["run_id"]
    try:
        html = await run_in_threadpool(lambda: report_html([_view(_root(request), run_id)]))
    except (StudioInputError, FileNotFoundError, ValueError) as error:
        return _error(error)
    return Response(
        html, media_type="text/html; charset=utf-8",
        headers={"content-disposition": f'attachment; filename="{run_id}-report.html"'},
    )  # fmt: skip


async def compare_figure(request: Request) -> Response:
    """The model comparison of two to six runs (``?ids=a,b``), as SVG."""
    ids = [i for i in request.query_params.get("ids", "").split(",") if i]
    try:
        if not 2 <= len(ids) <= MAX_COMPARE:
            raise StudioInputError(f"compare two to {MAX_COMPARE} runs")
        theme = _theme(request)
        root = _root(request)
        fig = await run_in_threadpool(lambda: model_comparison([_view(root, i) for i in ids]))
        return _svg(fig.svg, theme)
    except (StudioInputError, FileNotFoundError, ValueError) as error:
        return _error(error)


routes = [
    Route("/api/runs/{run_id}/figures", run_figures),
    Route("/api/runs/{run_id}/figures/{name}.svg", run_figure),
    Route("/api/runs/{run_id}/report.html", run_report),
    Route("/api/compare/figure.svg", compare_figure),
]
"""Appended to the studio's routes by `create_app`."""
