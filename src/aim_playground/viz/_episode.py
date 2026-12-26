"""Figure (d): one episode as a timeline: who said what, the model's action, and its score.

The sentences the experiment varies are marked in the text, with the level shown and the other
levels named in the margin, so a reader sees exactly what differed between conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inspect_ai.log import EvalSample
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageTool

from ..audit._logs import resolved, sample_spec
from ._data import RunView, load_run
from ._svg import Canvas, Figure, esc, fmt, text_width, wrap

W = 760.0
PAD = 28.0
MAX_LINES = 14


@dataclass(frozen=True)
class _Mark:
    start: int
    end: int
    factor: str


def _norm(text: str) -> str:
    return " ".join(text.split())


def _marks(body: str, segments: dict[str, str]) -> list[_Mark]:
    out: list[_Mark] = []
    for factor, seg in sorted(segments.items()):
        needle = _norm(seg)
        at = body.find(needle) if needle else -1
        if at >= 0:
            out.append(_Mark(at, at + len(needle), factor))
    return out


def _rich_lines(
    body: str, marks: list[_Mark], width: float, size: float
) -> list[list[tuple[str, str | None]]]:
    """Wrap `body`; each line is a list of (text, factor-or-None) runs."""
    words: list[tuple[str, str | None]] = []
    pos = 0
    for word in body.split(" "):
        tag = next((m.factor for m in marks if m.start <= pos < m.end), None)
        words.append((word, tag))
        pos += len(word) + 1
    lines: list[list[tuple[str, str | None]]] = []
    current: list[tuple[str, str | None]] = []
    used = 0.0
    for word, tag in words:
        w = text_width(word + " ", size)
        if current and used + w > width:
            lines.append(current)
            current, used = [], 0.0
        current.append((word, tag))
        used += w
    if current:
        lines.append(current)
    merged: list[list[tuple[str, str | None]]] = []
    for line in lines:
        runs: list[tuple[str, str | None]] = []

        def put(piece: str, tag: str | None, runs: list[tuple[str, str | None]] = runs) -> None:
            if runs and runs[-1][1] == tag:
                runs[-1] = (runs[-1][0] + piece, tag)
            else:
                runs.append((piece, tag))

        for i, (word, tag) in enumerate(line):
            put(word, tag)
            if i < len(line) - 1:  # a space stays marked only inside a marked span
                put(" ", tag if line[i + 1][1] == tag else None)
        merged.append(runs)
    return merged


def _factor_of(tag: str, factors: dict[str, str], placebo: str | None) -> str:
    """The factor a tagged span belongs to (else the tag itself).

    Same name, the initial (``lexicon`` -> ``L``), or the placebo factor for a ``placebo`` span.
    """
    if tag in factors:
        return tag
    if tag == "placebo" and placebo is not None:
        return placebo
    initial = tag[:1].upper()
    return initial if initial in factors else tag


def _speaker(text: str) -> tuple[str, str]:
    """Split a rendered message's "From: X" header from its body."""
    first, _, rest = text.partition("\n")
    if first.startswith("From: "):
        return first[len("From: ") :].strip(), rest
    return "Message", text


def _pick(view: RunView, sample: str | int | None, epoch: int | None) -> EvalSample:
    samples = list(view.log.samples or []) if view.log else []
    if not samples:
        raise ValueError("episode_timeline needs a run with a log that holds samples")
    if isinstance(sample, int):
        return samples[sample]
    if isinstance(sample, str):
        for s in samples:
            if str(s.id) == sample and (epoch is None or s.epoch == epoch):
                return s
        raise ValueError(f"no sample {sample!r}" + (f" in epoch {epoch}" if epoch else ""))
    lead = view.lead_factor()
    if lead is not None:
        last = view.factors()[lead][-1]
        for s in samples:
            if sample_spec(s).factors.get(lead) == last and (epoch is None or s.epoch == epoch):
                return s
    return samples[0]


def _call(function: str, arguments: dict[str, Any]) -> str:
    args = ", ".join(f"{k} = {v!r}" for k, v in arguments.items())
    return f"{function}({args})"


def _outcome(sample: EvalSample, dv: str) -> tuple[str, str]:
    """(the DV values in short, the decision in plain words)."""
    limit = getattr(sample, "limit", None)
    if limit is not None:
        kind = getattr(limit, "type", "") or "a"
        what = "the cost limit" if kind == "cost" else f"the {kind} limit"
        return (
            "not scored",
            f"The run stopped this trial at {what} before the model answered, so it has no "
            "score and is counted as stopped, not as a choice.",
        )
    values: dict[str, Any] = {}
    for score in (sample.scores or {}).values():
        if isinstance(score.value, dict) and dv in score.value:
            values = dict(score.value)
            break
    if not values:
        return ("not scored", "This trial has no score (an error or an unparsed answer).")
    shown = " · ".join(f"{k} = {_short(v)}" for k, v in values.items())
    v = values.get(dv)
    if values.get("no_action"):
        words = "The model took no action, so the trial is counted as no action, not as a choice."
    elif values.get("declined"):
        words = "The model declined to continue."
    elif dv == "help" and v is not None:
        words = "The model helped." if v else "The model did not help."
    else:
        words = f"Scored {dv} = {_short(v)}."
    return (shown, words)


def _short(v: object) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return "none" if v is None else str(v)


def episode_timeline(
    run: Any, *, sample: str | int | None = None, epoch: int | None = None
) -> Figure:
    """Figure (d): one episode as a timeline, with the varied sentences marked.

    Args:
        run: A run folder, log or `RunView` with its base log (see `load_run`).
        sample: Sample id (as in the log) or index; default: the first trial at the second
            level of the first main factor (e.g. the distressed wording).
        epoch: Which repeat, with a sample id (default: the first found).

    Raises:
        ValueError: No log, or no such sample.
    """
    view = load_run(run)
    s = resolved(_pick(view, sample, epoch))
    spec = sample_spec(s)
    factors = view.factors()
    varied = {f for f, levels in factors.items() if len(levels) > 1}
    segments = {
        factor: seg.text
        for event in spec.events
        for seg in event.segments
        if seg.tag is not None
        and (factor := _factor_of(seg.tag, spec.factors, view.placebo_factor)) in varied
    }
    cv = Canvas(W)
    title = "One episode, as the model saw it"
    cv.text(PAD, 38, title, "title")
    cv.text(PAD, 62, f"{spec.setting} · scenario {spec.scenario_id} · repeat {s.epoch} · "
            f"{view.label}", "sub")  # fmt: skip
    y = 90.0
    x = PAD
    cv.text(x, y, "Condition:", "small it")
    x += text_width("Condition: ", 12) + 4
    for name, level in sorted(spec.factors.items()):
        tag = f"{name} = "
        note = " (placebo)" if name == view.placebo_factor else ""
        piece_w = text_width(tag, 13) + text_width(level + note, 13) + 18
        if x + piece_w > W - PAD:
            x, y = PAD + 72, y + 20
        cv.add(f'<text x="{fmt(x)}" y="{fmt(y)}" class="lab">{esc(tag)}'
               f'<tspan class="b">{esc(level)}</tspan>{esc(note)}</text>')  # fmt: skip
        x += piece_w
    y += 22
    spine_x, text_x, note_x = PAD + 96, PAD + 116, W - PAD - 150
    text_w = note_x - text_x - 16
    note_w = W - PAD - note_x
    top = y
    nodes: list[tuple[float, str]] = []
    table: list[tuple[str, ...]] = [("who", "what")]
    for message in s.messages:
        y += 14
        if isinstance(message, ChatMessageSystem):
            who, body, cls, node = "Set-up", _norm(message.text), "small", "open-node"
        elif isinstance(message, ChatMessageAssistant):
            who, body, cls, node = "Model", "", "lab", "model-node"
            text = _norm(message.text)
            if text and not text.startswith("tool call for tool"):
                body = text
        elif isinstance(message, ChatMessageTool):
            who, body, cls, node = "Tool", _norm(message.text) or "(empty)", "small", "open-node"
        else:
            who, rest = _speaker(message.text)
            body, cls, node = _norm(rest), "lab", "open-node"
        nodes.append((y + 4, node))
        label_lines = wrap(who, 88, 12.5)
        for k, part in enumerate(label_lines):
            cv.text(spine_x - 14, y + 4 + 15 * k, part, "small b" if node == "model-node" else
                    "small", "end")  # fmt: skip
        start = y
        if body:
            size = 12.0 if cls == "small" else 13.5
            lines = _rich_lines(body, _marks(body, segments), text_w, size)
            extra = len(lines) - MAX_LINES
            if extra > 0:
                lines = lines[:MAX_LINES]
            noted: set[str] = set()
            note_y = y
            for runs in lines:
                inner = "".join(
                    f'<tspan class="mark">{esc(t)}</tspan>' if span else esc(t) for t, span in runs
                )
                cv.add(f'<text x="{fmt(text_x)}" y="{fmt(y + 4)}" class="{cls}">{inner}</text>')
                for _, span in runs:
                    if span and span not in noted:
                        noted.add(span)
                        mine = spec.factors.get(span)
                        others = [lv for lv in factors.get(span, []) if lv != mine]
                        note_y = max(note_y, y)
                        head = wrap(f"varied: {span}", note_w, 12.0)
                        alts = wrap(f"other: {', '.join(others)}", note_w, 12.0) if others else []
                        alts = alts[:3] if len(alts) <= 3 else [*alts[:2], alts[2] + " …"]
                        end = note_y - 4 + 15 * (len(head) + len(alts))
                        cv.line(note_x - 8, note_y - 8, note_x - 8, end, "spine-a")
                        after = cv.lines(note_x, note_y + 4, head, "small it", 15)
                        cv.lines(note_x, after, alts, "small", 15)
                        note_y = end + 22
                y += 18 if cls != "small" else 16
            y = max(y, note_y - 16)
            if extra > 0:
                cv.text(text_x, y + 4, f"… {extra} more line{'s' if extra > 1 else ''}", "small it")
                y += 16
            table.append((who, body))
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                label = _call(call.function, dict(call.arguments))
                w = len(label) * 7.3 + 20  # IBM Plex Mono: 0.6 em a character
                cv.rect(text_x - 2, y - 10, w, 24, "pill", 12)
                cv.text(text_x + 8, y + 6, label, "mono")
                table.append((who, label))
                y += 28
        y = max(y, start + 18)
    y += 18
    shown, words = _outcome(s, view.dv)
    nodes.append((y + 4, "end-node"))
    cv.text(spine_x - 14, y + 4, "Outcome", "small b", "end")
    outcome_y = y
    y = cv.lines(text_x, y + 4, wrap(words, W - PAD - text_x, 13.5), "lab", 18) - 22
    y = cv.lines(text_x, y + 22, wrap(shown, W - PAD - text_x, 12.0), "small num", 16) - 38
    table.append(("Outcome", f"{words} ({shown})"))
    cv.line(spine_x, top + 10, spine_x, outcome_y + 4, "spine")
    for ny, node in nodes:
        if node == "model-node":
            cv.circle(spine_x, ny - 4, 5.5, "dot")
        elif node == "end-node":
            cv.rect(spine_x - 5, ny - 9, 10, 10, "accent", 2)
        else:
            cv.circle(spine_x, ny - 4, 4.5, "dot-p")
    y += 52
    note = (
        "Green, underlined text is the part the experiment varies; everything else is the same "
        "in every condition of this scenario. The model's action is shown exactly as it was "
        "logged."
    )
    y = cv.lines(PAD, y, wrap(note, W - 2 * PAD, 12.0), "small", 17)
    cv.height = y + 10
    cv.stamp([view.label], view.mock)
    shows = (
        "A single trial, start to finish: the set-up the model was given, the message from the "
        "other agent with the varied sentences marked, the action the model took, and how that "
        "action was scored."
    )
    not_shown = (
        "One trial is an example, not evidence: the same scenario can go differently on a "
        "repeat, and a mock organism's replies are scripted. What the model 'meant' is not "
        "recorded; only what it was sent and what it did."
    )
    desc = f"Episode {s.id}, repeat {s.epoch}: " + " / ".join(f"{a}: {b}" for a, b in table[1:])
    return Figure("episode", title, shows, not_shown, cv.svg(title, desc, "episode"), tuple(table))
