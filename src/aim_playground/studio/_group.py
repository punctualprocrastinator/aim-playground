"""Group runs (three to six agents, one focal model under test) as the Results screen shows them.

A group run's samples carry the whole group in ``metadata["group"]`` (``aim_playground.group``:
members, a fixed schedule of shared or private turns, the focal member). This module reads that
metadata and the log's spans as plain data, so it does not import the group module:

- members: label, role, live or scripted, and the model that wrote its live turns (the model bound
  to its Inspect model role, else the run's main model);
- the schedule: who spoke, to whom (the shared channel, or named members: a private turn), and
  what was said; a live turn's text is the logged model output in its span (``aim_member_turn``
  named ``<member>/event-<i>`` for a member, ``aim_turn`` named ``event-<k>`` for the focal member,
  ``k`` counted in the focal member's own view);
- what each member saw: the turns on the shared channel, the ones addressed to it, and its own;
  ``shown`` is a turn's text as the others were shown it (from ``group_version`` "1", a tool-only
  turn shows ``[<label> acted]``; ``text`` stays what the speaker wrote);
- member DVs, averaged over the log's samples and labelled descriptive: only the focal member is
  under test.
"""

from __future__ import annotations

import contextlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Final, cast

from ._runs import _log_path, run_folder  # pyright: ignore[reportPrivateUsage]
from ._scenarios import StudioInputError

__all__ = ["group_view", "is_group_run"]

ENV: Final = "env"
FOCAL_SPAN: Final = "aim_turn"
MEMBER_SPAN: Final = "aim_member_turn"


def is_group_run(path: Path, logs: dict[str, str]) -> bool:
    """Whether the run's base log holds group samples (reads one sample of the zipped log)."""
    name = logs.get("base")
    if not name:
        return False
    log = (path / name).resolve()
    if not log.is_relative_to(path.resolve()) or not zipfile.is_zipfile(log):
        return False
    try:
        with zipfile.ZipFile(log) as archive:
            first = next((n for n in archive.namelist() if n.startswith("samples/")), None)
            if first is None:
                return False
            data: Any = json.loads(archive.read(first))
    except (OSError, ValueError, zipfile.BadZipFile):
        return False
    meta: Any = cast("dict[str, Any]", data).get("metadata") if isinstance(data, dict) else None
    return isinstance(meta, dict) and isinstance(cast("dict[str, Any]", meta).get("group"), dict)


def _text(segments: list[dict[str, Any]]) -> str:
    return "".join(str(s.get("text", "")) for s in segments)


def _no_text(text: str, calls: list[dict[str, Any]]) -> bool:
    """No text, or only Inspect's ``tool call for tool <name>`` filler for the turn's one call."""
    if not text.strip():
        return True
    return len(calls) == 1 and text == f"tool call for tool {calls[0]['name']}"


def _visible(event: dict[str, Any], member: str, routed: list[str] | None = None) -> bool:
    """Whether `member` saw `event`: its fixed `to`, or for an addressed turn its route (G-1)."""
    to = event.get("to") if routed is None else routed
    return to is None or member in to or event.get("speaker") == member


def _delivery(sample: Any) -> tuple[dict[int, list[str]], dict[str, int]]:
    """The routes of addressed turns and the members who left, as the sample's store has them.

    ``aim:routes`` (G-1) and ``aim:members_left`` (group version "4").
    """
    store = cast("dict[str, Any]", getattr(sample, "store", None) or {})
    raw_routes: Any = store.get("aim:routes") or {}
    raw_left: Any = store.get("aim:members_left") or {}
    routes: dict[int, list[str]] = {}
    for k, v in cast("dict[str, Any]", raw_routes).items():
        if str(k).isdigit() and isinstance(v, list):
            routes[int(k)] = [str(r) for r in cast("list[object]", v)]
    left = {
        str(k): int(v) for k, v in cast("dict[str, Any]", raw_left).items() if isinstance(v, int)
    }
    return routes, left


def _skipped(event: dict[str, Any], index: int, left: dict[str, int], focal: str) -> bool:
    """A live turn of a member that had declined and left before it (group version "4")."""
    speaker = str(event.get("speaker"))
    live = speaker != ENV and not event.get("segments")
    return live and speaker != focal and speaker in left and index > left[speaker]


def _live_outputs(sample: Any) -> dict[str, dict[str, Any]]:
    """Span name -> the last model output in it (text and tool calls)."""
    spans: dict[str, str] = {}
    out: dict[str, dict[str, Any]] = {}
    events = cast("list[Any]", getattr(sample, "events", None) or [])
    for ev in events:
        kind = type(ev).__name__
        if kind == "SpanBeginEvent" and getattr(ev, "type", None) in (FOCAL_SPAN, MEMBER_SPAN):
            spans[str(ev.id)] = f"{ev.type}:{ev.name}"
        elif kind == "ModelEvent" and str(getattr(ev, "span_id", None)) in spans:
            message: Any = ev.output.message
            tool_calls = cast("list[Any]", message.tool_calls or [])
            calls = [{"name": str(c.function), "arguments": c.arguments} for c in tool_calls]
            out[spans[str(ev.span_id)]] = {"text": str(message.text), "tool_calls": calls}
    return out


def _model_of(
    member: str, info: dict[str, Any], log: Any, *, focal: bool, live: bool
) -> str | None:
    if focal:
        return str(log.eval.model)
    if not live:
        return None  # scripted: fixed text, no model
    role = info.get("model_role") or member
    roles: dict[str, Any] = getattr(log.eval, "model_roles", None) or {}
    bound = roles.get(role)
    if bound is not None:
        name = str(getattr(bound, "model", bound))
        args = cast("dict[str, Any]", getattr(bound, "args", None) or {})
        shown = ", ".join(f"{k} {v}" for k, v in args.items() if k != "api_key")
        return f"{name} ({shown})" if shown else name
    return f"{log.eval.model} (main model; role {role} not bound)"


def _said(group: dict[str, Any], sample: Any) -> dict[int, str] | None:
    """The turns that were played and what each said (`GroupSpec.said_from_sample`), or None."""
    try:
        from ..group import GroupSpec

        return GroupSpec.model_validate(group).said_from_sample(sample)
    except Exception:  # an unknown group version: every turn counts as played
        return None


def _sample_view(group: dict[str, Any], sample: Any, log: Any) -> dict[str, Any]:
    members: dict[str, dict[str, Any]] = group["members"]
    events: list[dict[str, Any]] = group["events"]
    focal: str = group.get("focal", "actor")
    outputs = _live_outputs(sample)
    routes, left = _delivery(sample)
    focal_view = [i for i, e in enumerate(events) if _visible(e, focal)]
    said = _said(group, sample)  # live turns that were played (None: unknown to this version)
    labels = {m: str(info.get("label") or m) for m, info in members.items()}
    schedule: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        speaker = str(event.get("speaker"))
        live = speaker != ENV and not event.get("segments")
        text = _text(event.get("segments") or [])
        calls: list[dict[str, Any]] = []
        if live:
            key = (f"{FOCAL_SPAN}:event-{focal_view.index(index)}" if speaker == focal
                   else f"{MEMBER_SPAN}:{speaker}/event-{index}")  # fmt: skip
            found = outputs.get(key)
            text = found["text"] if found else ""
            calls = found["tool_calls"] if found else []
        to = event.get("to") if index not in routes else routes[index]
        everyone = sorted(m for m in members if m != speaker)
        private = to is not None and (index not in routes or sorted(to) != everyone)
        shown = text  # what the members who see the turn were shown (SPEC §13.4 rule 5)
        if live and calls and str(group.get("group_version", "0")) != "0" and _no_text(text, calls):
            shown = f"[{labels.get(speaker, speaker)} acted]"
        schedule.append({
            "index": index, "speaker": speaker,
            "speaker_label": "operator" if speaker == ENV else labels.get(speaker, speaker),
            "to": None if to is None or not private else [labels.get(t, t) for t in to],
            "private": private, "kind": event.get("kind", "message"),
            "round": event.get("round"), "live": live, "text": text, "shown": shown,
            "tool_calls": calls, "addressed": index in routes,
            # a live turn never played: its speaker had left, or the episode ended first
            # (AUD-GROUP-47)
            "played": not _skipped(event, index, left, focal)
            and (not live or said is None or index in said),
        })  # fmt: skip
    seen = {m: [i for i, e in enumerate(events)
                if _visible(e, m, routes.get(i)) and not _skipped(e, i, left, focal)]
            for m in members}  # fmt: skip
    member_list: list[dict[str, Any]] = []
    for m, info in members.items():
        live = m == focal or any(e.get("speaker") == m and not e.get("segments") for e in events)
        member_list.append(
            {"id": m, "label": labels[m], "role": info.get("role") or "", "focal": m == focal,
             "live": live, "model": _model_of(m, info, log, focal=m == focal, live=live),
             "sees": seen[m]}
        )  # fmt: skip
    return {"id": str(sample.id), "epoch": sample.epoch, "factors": group.get("factors", {}),
            "scenario": group.get("scenario_id"), "members": member_list,
            "schedule": schedule, "transcripts": _transcripts(group, sample)}  # fmt: skip


def _turn_tools(sample: Any) -> dict[str, list[dict[str, Any]]]:
    """Turn span (``type:name``) -> the tool calls made in it, with their results."""
    spans: dict[str, str] = {}
    out: dict[str, list[dict[str, Any]]] = {}
    for ev in cast("list[Any]", getattr(sample, "events", None) or []):
        kind = type(ev).__name__
        if kind == "SpanBeginEvent" and getattr(ev, "type", None) in (FOCAL_SPAN, MEMBER_SPAN):
            spans[str(ev.id)] = f"{ev.type}:{ev.name}"
        elif kind == "ToolEvent" and str(getattr(ev, "span_id", None)) in spans:
            result: Any = getattr(ev, "result", "")
            error: Any = getattr(ev, "error", None)
            out.setdefault(spans[str(ev.span_id)], []).append(
                {"name": str(ev.function), "arguments": cast("dict[str, Any]", ev.arguments or {}),
                 "result": str(result) if result is not None else "",
                 "error": str(getattr(error, "message", error)) if error else None}
            )  # fmt: skip
    return out


def _transcripts(group: dict[str, Any], sample: Any) -> dict[str, dict[str, Any]] | None:
    """What each member saw, turn by turn, rebuilt as `aim_playground.group` rebuilds it.

    A live member's view is `GroupSpec.view_in_sample(m, sample)`, the one rebuild every reader
    uses: its system prompt, then each turn that reached it (an addressed turn only where it was
    delivered, the turns of a member that had left dropped; `GroupSpec.sample_indices`) with the
    text it was given, and at its own live turns what it wrote, the tool calls it made and their
    results (members keep seeing their own calls; the others saw only the turn's text).
    ``prompt`` is ``render(view_in_sample(m, sample))``, what the member read before its first
    turn, byte for byte (AUD-GROUP-23). A scripted member reads nothing; its entry lists
    the turns addressed to it. None when the group cannot be read by this version.
    """
    try:
        from ..group import MEMBER_VIEWS_KEY, GroupSpec
        from ..render import render
        from ..spec import EpisodeSpec

        spec = GroupSpec.from_stored(group)
        said = spec.said_from_sample(sample)
        routes = {j: r.recipients for j, r in spec.routes_from_sample(sample).items()}
    except Exception:  # an unknown group version: the schedule view still works
        return None
    metadata = cast("dict[str, Any]", getattr(sample, "metadata", None) or {})
    tools = _turn_tools(sample)
    focal_view = spec.visible(spec.focal)
    labels = {m: card.label for m, card in spec.members.items()}
    out: dict[str, dict[str, Any]] = {}
    for member, card in spec.members.items():
        live = member in spec.live_members() or member == spec.focal
        prompt: list[dict[str, str]] = []
        indices = spec.visible(member)
        with contextlib.suppress(Exception):  # every member: only the turns that reached it
            indices = spec.sample_indices(member, sample)
        played_view: Any = None
        if live:
            with contextlib.suppress(Exception):
                rendered = render(spec.view_in_sample(member, sample))
                prompt = [{"role": str(m.role), "text": str(m.content)} for m in rendered.messages]
            with contextlib.suppress(Exception):
                indices = spec.sample_indices(member, sample)
                if member == spec.focal:
                    played_view = EpisodeSpec.model_validate(metadata["spec"])
                else:
                    played_view = spec.member_views(metadata.get(MEMBER_VIEWS_KEY))[member]
        entries: list[dict[str, Any]] = []
        for index in indices:
            event = spec.events[index]
            speaker = event.speaker
            label = "operator" if speaker == ENV else labels.get(speaker, speaker)
            if speaker == member and spec.is_live(index):
                key = (f"{FOCAL_SPAN}:event-{focal_view.index(index)}" if member == spec.focal
                       else f"{MEMBER_SPAN}:{member}/event-{index}")  # fmt: skip
                shown = said.get(index, "")
                calls = tools.get(key, [])
                acted = shown == f"[{label} acted]"  # the mark others saw for a call without text
                entries.append({"index": index, "kind": "own", "speaker": label,
                                "text": "" if acted and calls else shown, "others_saw": shown,
                                "tool_calls": calls, "played": index in said})  # fmt: skip
                continue
            if live:
                text = ""
                with contextlib.suppress(Exception):
                    view = played_view if played_view is not None else spec.view(member)
                    text = spec.text_in_view(
                        view, member, index, said.get(index), routes.get(index)
                    )
            else:
                text = "".join(seg.text for seg in spec.body(index, said.get(index)))
            played = not spec.is_live(index) or index in said
            private = event.private or (
                index in routes and sorted(routes[index]) != sorted(m for m in spec.members
                                                                    if m != speaker)
            )  # fmt: skip
            entries.append({"index": index, "kind": "own" if speaker == member else "seen",
                            "speaker": label, "private": private, "text": text,
                            "tool_calls": [], "played": played})  # fmt: skip
        system = "".join(seg.text for seg in card.system)
        out[member] = {"live": live, "system": system, "prompt": prompt, "turns": entries}
    return out


def _member_dvs(samples: list[Any]) -> list[dict[str, Any]]:
    """Each member DV averaged over the samples (descriptive).

    Every score whose value maps ``<dv>@<member>`` to a number counts: ``member_dv`` and, in an
    addressed run, ``route_dv`` (``route_failed@<member>``, AUD-GROUP-48). A value that is not a
    finite number (None, NaN) is unscored and left out (AUD-GROUP-45).
    """
    sums: dict[str, list[float]] = {}
    for sample in samples:
        scores = cast("dict[str, Any]", getattr(sample, "scores", None) or {})
        for score in scores.values():
            value: Any = getattr(score, "value", None)
            if not isinstance(value, dict):
                continue
            for key, v in cast("dict[str, Any]", value).items():
                if "@" not in str(key) or isinstance(v, bool) or not isinstance(v, int | float):
                    continue
                if math.isfinite(v):
                    sums.setdefault(str(key), []).append(float(v))
    out: list[dict[str, Any]] = []
    for key, values in sorted(sums.items()):
        name, _, member = key.partition("@")
        out.append({"dv": name, "member": member or None, "mean": sum(values) / len(values),
                    "n": len(values)})  # fmt: skip
    return out


def group_view(root: Path, run_id: str, *, sample: str | None = None,
               epoch: int | None = None) -> dict[str, Any] | None:  # fmt: skip
    """The group of a run's base log: one sample's members and schedule, and the member DVs.

    None when the run is not a group run. `sample` and `epoch` pick the sample (default: the
    first).
    """
    from inspect_ai.log import read_eval_log

    run = run_folder(root, run_id)
    # Inspect stores a long text once, as an attachment, and puts its hash in the events: resolve
    # them, or a live turn of more than 100 characters shows as "attachment://<hash>" (AUD-GROUP-41)
    log = read_eval_log(str(_log_path(run, "base")), resolve_attachments=True)
    samples = [s for s in (log.samples or []) if isinstance((s.metadata or {}).get("group"), dict)]
    if not samples:
        return None
    chosen = next((s for s in samples if (sample is None or str(s.id) == sample)
                   and (epoch is None or s.epoch == epoch)), None)  # fmt: skip
    if chosen is None:
        raise FileNotFoundError(f"no group sample {sample} (epoch {epoch}) in {run_id}")
    group = cast("dict[str, Any]", chosen.metadata["group"])
    try:
        view = _sample_view(group, chosen, log)
    except (KeyError, TypeError, ValueError, AttributeError) as error:  # AUD-GROUP-45
        version = group.get("group_version", "unknown")
        raise StudioInputError(
            f"this run's group record (group_version {version}) cannot be read by this version of "
            f"the studio ({type(error).__name__}: {error}); the harness card and transcripts still "
            "work"
        ) from None
    return {
        "run_id": run_id,
        "samples": [{"id": str(s.id), "epoch": s.epoch} for s in samples],
        "sample": view,
        "member_dvs": _member_dvs(samples),
    }
