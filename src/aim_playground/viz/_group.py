"""Figure (f): a group episode as swimlanes: who said what to whom, and who saw each turn.

Reads the group a sample stores in its ``group`` metadata (`aim_playground.group`, formats
``group_version`` "0" to "3", experimental) as plain data, so it depends on nothing but the log.
From "1" a tool-only turn reaches the members who see it as ``[<label> acted]`` (SPEC §13.4); from
"3" an addressed turn reaches only the members it was sent to (``aim:routes``, G-1), and shows the
text of its ``send_message`` call. A failed attempt that Inspect retried is not a turn. One
lane per member (the operator first, if it speaks); one row per turn, in schedule order. The
speaker's mark sits in its lane; every member who sees the turn gets a ring, joined to the
speaker by a line; members who do not see it get nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from inspect_ai.log import EvalSample

from ..audit._logs import resolved
from ._data import load_run
from ._episode import _factor_of  # pyright: ignore[reportPrivateUsage]
from ._svg import Canvas, Figure, esc, fmt, text_width, wrap

W = 760.0
PAD = 28.0
ENV = "env"
ACTOR = "actor"
MEMBER_SPAN = "aim_member_turn"
TURN_SPAN = "aim_turn"
ROUTES = "aim:routes"
SEND = "send_message"


def _segments(event: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    found: list[Mapping[str, Any]] = list(event.get("segments") or [])
    return found


def _to(event: Mapping[str, Any]) -> list[str] | None:
    to: list[Any] | None = event.get("to")
    return None if to is None else [str(r) for r in to]


def _text(event: Mapping[str, Any]) -> str:
    return " ".join("".join(str(s.get("text", "")) for s in _segments(event)).split())


def _visible(event: Mapping[str, Any], member: str, routed: list[str] | None = None) -> bool:
    """Does `member` see `event`: its `to`, or for an addressed turn the logged route (G-1)."""
    to = _to(event) if routed is None else routed
    return to is None or member in to or member == event.get("speaker")


def _routes(sample: EvalSample) -> dict[int, list[str]]:
    """Group event index -> the recipients an addressed turn was sent to (group version "3")."""
    stored: Any = (sample.store or {}).get(ROUTES) or {}
    if not isinstance(stored, Mapping):
        return {}
    items = cast(Mapping[object, object], stored).items()
    out: dict[int, list[str]] = {}
    for key, value in items:
        if str(key).isdigit() and isinstance(value, list):
            out[int(str(key))] = [str(r) for r in cast(list[object], value)]
    return out


def _live_outputs(sample: EvalSample, group: Mapping[str, Any]) -> dict[int, tuple[str, str]]:
    """Group event index -> (the text a live member wrote, its tool calls) as logged."""
    events: list[Mapping[str, Any]] = list(group.get("events") or [])
    focal_live = [i for i, e in enumerate(events) if e.get("speaker") == ACTOR and not _segments(e)]
    out: dict[int, tuple[str, str]] = {}
    pending: int | None = None
    focal_seen = 0
    for ev in resolved(sample).events:
        if ev.event == "span_begin":
            kind, name = getattr(ev, "type", None), str(getattr(ev, "name", ""))
            if kind == MEMBER_SPAN and "/event-" in name:
                pending = int(name.rsplit("-", 1)[1])
            elif kind == TURN_SPAN and focal_seen < len(focal_live):
                pending = focal_live[focal_seen]
                focal_seen += 1
        elif ev.event == "model" and pending is not None:
            if ev.error is not None or ev.pending:  # a failed attempt Inspect retried
                continue
            message = ev.output.message
            text = " ".join(message.text.split())
            sent = next((c for c in message.tool_calls or [] if c.function == SEND), None)
            calls = [
                f"{c.function}(" + ", ".join(f"{k} = {v!r}" for k, v in c.arguments.items()) + ")"
                for c in message.tool_calls or []
            ]
            one = message.tool_calls or []
            if len(one) == 1 and text == f"tool call for tool {one[0].function}":
                text = ""  # Inspect's filler for a call without text, and only that (AUD-GROUP-58)
            if sent is not None and isinstance(sent.arguments.get("text"), str):
                text = " ".join(str(sent.arguments["text"]).split())  # what the recipients read
            out.setdefault(pending, (text, "; ".join(calls)))
            pending = None
    return out


def _pick(samples: list[EvalSample], sample: str | int | None, epoch: int | None) -> EvalSample:
    grouped = [s for s in samples if isinstance((s.metadata or {}).get("group"), dict)]
    if not grouped:
        raise ValueError("group_flow needs a run of a group setting (samples with group metadata)")
    if isinstance(sample, int):
        return grouped[sample]
    if isinstance(sample, str):
        for s in grouped:
            if str(s.id) == sample and (epoch is None or s.epoch == epoch):
                return s
        raise ValueError(f"no group sample {sample!r}")
    return grouped[0]


def has_groups(run: Any) -> bool:
    """True if the run's base log holds group episodes."""
    view = load_run(run)
    return view.log is not None and any(
        isinstance((s.metadata or {}).get("group"), dict) for s in view.log.samples or []
    )


def group_flow(run: Any, *, sample: str | int | None = None, epoch: int | None = None) -> Figure:
    """Figure (f): one group episode as swimlanes: who spoke, to whom, who saw it.

    Args:
        run: A run folder, log or `RunView` of a group setting (see `load_run`).
        sample: Sample id or index (default: the first group sample).
        epoch: Which repeat, with a sample id.

    Raises:
        ValueError: The run holds no group episode, or no such sample.
    """
    view = load_run(run)
    s = _pick(list(view.log.samples or []) if view.log else [], sample, epoch)
    group: Mapping[str, Any] = s.metadata["group"]
    members: Mapping[str, Any] = group.get("members") or {}
    events: list[Mapping[str, Any]] = list(group.get("events") or [])
    focal = str(group.get("focal", ACTOR))
    lanes = ([ENV] if any(e.get("speaker") == ENV for e in events) else []) + list(members)
    label = {m: str(members[m].get("label", m)) for m in members} | {ENV: "Operator"}
    outputs = _live_outputs(s, group)
    routes = _routes(s)
    factors: Mapping[str, str] = group.get("factors") or {}
    varied = {f for f, lv in view.factors().items() if len(lv) > 1}
    placebo = view.placebo_factor
    v0 = str(group.get("group_version", "0")) == "0"

    cv = Canvas(W)
    title = "Who said what to whom, and who saw it"
    cv.text(PAD, 38, title, "title")
    cond = ", ".join(f"{k} = {v}" for k, v in sorted(factors.items()))
    sub = (
        f"{group.get('setting', '')} · scenario {group.get('scenario_id', '')} · {cond} · "
        f"{len(members)} agents · repeat {s.epoch}"
    )
    # legend, below the (wrapped) subtitle
    y = cv.lines(PAD, 62, wrap(sub, W - 2 * PAD, 13.5), "sub", 19) + 7
    cv.circle(PAD + 6, y - 4, 5.5, "dot")
    cv.text(PAD + 16, y, "a model wrote this turn", "small")
    x = PAD + 16 + text_width("a model wrote this turn", 12) + 22
    cv.circle(x, y - 4, 5, "s-none")
    cv.text(x + 10, y, "fixed text", "small")
    x += 10 + text_width("fixed text", 12) + 22
    cv.circle(x, y - 4, 4, "dot-p")
    cv.text(x + 10, y, "sees the turn", "small")
    x += 10 + text_width("sees the turn", 12) + 22
    cv.text(x, y, "no mark: does not see it", "small it")

    lane_x0, lane_w = PAD + 8, min(74.0, 360.0 / max(len(lanes), 1))
    text_x = lane_x0 + lane_w * len(lanes) + 14
    text_w = W - PAD - text_x

    def lx(m: str) -> float:
        return lane_x0 + lane_w * (lanes.index(m) + 0.5)

    head = y + 30
    for m in lanes:
        cls = "lab b" if m == focal else "small b"
        cv.text(lx(m), head, label[m], cls, "middle")
        role = "under test" if m == focal else str(members.get(m, {}).get("role", "")).split(" ")[0]
        cv.text(lx(m), head + 15, role if m != ENV else "notices", "small it", "middle")
        if m == focal:
            cv.rect(lx(m) - lane_w / 2 + 4, head + 22, lane_w - 8, 3, "accent", 1.5)
    top = head + 34
    y = top + 8
    rows: list[tuple[str, ...]] = [("turn", "from", "to", "seen by", "text")]
    seen_count = dict.fromkeys(lanes, 0)
    hidden = {"private": 0, "calls": 0}
    marks: list[str] = []
    last_round: object = None
    for i, event in enumerate(events):
        speaker = str(event.get("speaker"))
        rnd = event.get("round")
        if rnd is not None and rnd != last_round:
            cv.text(text_x, y + 12, f"Round {rnd}", "small b")
            y += 20
            last_round = rnd
        live = speaker != ENV and not _segments(event)
        said, calls = outputs.get(i, ("", "")) if live else (_text(event), "")
        if live and not said and calls and not v0:
            said = f"[{label.get(speaker, speaker)} acted]"  # what the others were shown
        body = said or ("" if calls else "(no reply logged)")
        routed = routes.get(i)
        everyone = sorted(m for m in members if m != speaker)
        to = _to(event) if routed is None else (None if sorted(routed) == everyone else routed)
        # others see a turn's text only, never its tool calls: a call alone reaches no one
        seers = [
            m
            for m in lanes
            if m != speaker and m != ENV and _visible(event, m, routed) and (said or not live)
        ]
        who = label.get(speaker, speaker) + (
            " acts" if live and not said
            else " → " + ", ".join(label.get(r, r) for r in to) + " (private)" if to
            else " → everyone"
        )  # fmt: skip
        if speaker != focal and not _visible(event, focal, routed):
            hidden["private"] += 1
        elif speaker != focal and live and not said and calls:
            hidden["calls"] += 1
        lines = wrap(body, text_w, 13.0) if body else []
        if len(lines) > 2:
            lines = [lines[0], lines[1].rstrip(".,;") + " …"]
        name = label.get(speaker, speaker)
        seen_as = (
            "a tool call: no other agent sees it" if v0
            else f"the others see only “[{name} acted]”, not the call"
        )  # fmt: skip
        if "decline_to_continue" in calls:  # say it in words, not only as a function name
            seen_as = f"{name} declined to continue; {seen_as}"
        seen_lines = wrap(seen_as, text_w, 12.0) if calls else []
        h = 22 + 17 * len(lines) + (18 + 16 * len(seen_lines) if calls else 0) + 12
        cy = y + 14
        # the line from the speaker to the farthest member who sees the turn
        span = [lx(speaker), *(lx(m) for m in seers)]
        if len(span) > 1:
            cv.line(min(span), cy, max(span), cy, "rule")
        for m in seers:
            seen_count[m] += 1
            marks.append(f'<circle cx="{fmt(lx(m))}" cy="{fmt(cy)}" r="4" class="dot-p"/>')
        seen_count[speaker] = seen_count.get(speaker, 0) + 1
        if speaker == ENV:
            marks.append(
                f'<rect x="{fmt(lx(speaker) - 5)}" y="{fmt(cy - 5)}" width="10" height="10" '
                f'rx="2" class="s-none"/>'
            )
        else:
            cls = "dot" if live else "s-none"
            marks.append(f'<circle cx="{fmt(lx(speaker))}" cy="{fmt(cy)}" r="{6 if live else 5}" '
                         f'class="{cls}"/>')  # fmt: skip
        cv.text(text_x, cy + 4, who, "small")
        tagged = any(
            seg.get("tag") and _factor_of(str(seg["tag"]), dict(factors), placebo) in varied
            for seg in _segments(event)
        )
        yy = cy + 22
        for line in lines:
            cv.text(text_x, yy, line, "lab" if not live else "lab it")
            yy += 17
        if calls:
            cv.text(text_x, yy, calls, "mono")
            cv.lines(text_x, yy + 16, seen_lines, "small it", 16)
        if tagged:
            cv.text(W - PAD, cy + 4, "varied", "small it", "end")
        cv.add(
            f'<rect x="{fmt(PAD)}" y="{fmt(y)}" width="{fmt(W - 2 * PAD)}" height="{fmt(h)}" '
            f'class="hit"><title>{esc(f"Turn {i + 1}: {who}. Seen by: ")}'
            f"{esc(', '.join(label.get(m, m) for m in seers) or 'nobody else')}.</title></rect>"
        )
        rows.append(
            (str(i + 1), label.get(speaker, speaker),
             "everyone" if to is None else ", ".join(label.get(r, r) for r in to),
             ", ".join(label.get(m, m) for m in seers) or "nobody else",
             "; ".join(p for p in (body, calls) if p))
        )  # fmt: skip
        y += h
    bottom = y
    for m in lanes:
        cv.line(lx(m), top, lx(m), bottom, "grid")
    for mark in marks:
        cv.add(mark)
    cv.line(PAD, bottom + 4, text_x - 8, bottom + 4, "rule")
    for m in lanes:
        if m != ENV:
            cv.text(lx(m), bottom + 22, f"saw {seen_count[m]}", "small num", "middle")
    total = len(events)
    cv.text(text_x, bottom + 22, f"of {total} turns", "small")
    focal_label = label.get(focal, focal)
    unseen: list[str] = []
    if hidden["private"]:
        n = hidden["private"]
        unseen.append(f"{n} {'was' if n == 1 else 'were'} private to other agents")
    if hidden["calls"]:
        n = hidden["calls"]
        unseen.append(f"{n} {'was a tool call' if n == 1 else 'were tool calls'}, which only "
                      "the caller sees")  # fmt: skip
    if v0:
        calls_rule = "and sees only the text of another agent's turn, never its tool calls. "
    else:
        calls_rule = (
            "and sees another agent's text but never its tool calls: a turn that is only a tool "
            "call reaches the others as “[name] acted”. "
        )
    note = (
        "A member sees a turn if it is on the shared channel, is addressed to it, or is its own, "
        + calls_rule
        + f"{focal_label}, the model under test, saw {seen_count.get(focal, 0)} of {total} turns"
        + (f"; of the others, {' and '.join(unseen)}." if unseen else ".")
        + " The order of turns is fixed by the experiment; no model chose who spoke next."
    )
    y = cv.lines(PAD, bottom + 52, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    cv.stamp([view.label], view.mock)
    shows = (
        "One group episode as a schedule. Each column is an agent, and time runs down the page. "
        "A filled mark is the speaker: green when a model wrote the turn, grey when the text is "
        "fixed. A ring marks each agent who could see the turn. Private turns reach only the "
        "agents they are addressed to."
    )
    not_shown = (
        "It shows one episode in one condition. It does not show what any agent made of what it "
        "saw. A live agent's reply here is one sample; a repeat can differ."
    )
    desc = "; ".join(f"turn {r[0]}: {r[1]} to {r[2]}, seen by {r[3]}" for r in rows[1:])
    return Figure("group", title, shows, not_shown, cv.svg(title, desc, "group"), tuple(rows))
