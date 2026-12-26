"""The settings on Inspect's Anthropic provider: the exact request body, with no network.

Inspect's ``anthropic/<model>`` provider takes an ``http_client`` model argument. These tests give
it one whose transport answers in-process (a streamed or plain Messages response with fixed tool
calls) and record each request body. Nothing leaves the process; the key is a dummy.

What matters for Claude Haiku 5.5 and Claude Sonnet 5.6: they reject ``temperature``, ``top_p``,
``top_k`` (non-default values) and a thinking ``budget_tokens`` with a 400, and Sonnet 5.6 rejects a
forced ``tool_choice``. ``aim run`` always passes ``--seed``; the Messages API has no seed field.
"""

import json
from typing import Any

import pytest

pytest.importorskip(
    "anthropic"
)  # the [anthropic] extra; installed in the tests and compat sessions

MODELS = ("anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-6")
REJECTED = {"temperature", "top_p", "top_k", "seed"}


def _sse(model: str, calls: list[tuple[str, dict[str, Any]]]) -> bytes:
    """A streamed Messages response (server-sent events) whose message makes `calls`."""
    events: list[str] = []

    def event(kind: str, data: dict[str, Any]) -> None:
        events.append(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n")

    event("message_start", {"message": {
        "id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1},
    }})  # fmt: skip
    for i, (name, args) in enumerate(calls):
        event("content_block_start", {
            "index": i, "content_block": {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": {}},
        })  # fmt: skip
        event("content_block_delta", {
            "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(args)},
        })  # fmt: skip
        event("content_block_stop", {"index": i})
    event("message_delta", {"delta": {"stop_reason": "tool_use", "stop_sequence": None},
                            "usage": {"output_tokens": 5}})  # fmt: skip
    event("message_stop", {})
    return "".join(events).encode()


def _claude(monkeypatch, name: str):
    """`name` on Inspect's Anthropic provider; requests are recorded and answered in-process."""
    import httpx2
    from inspect_ai.model import get_model

    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-not-a-key")
    seen: list[dict[str, Any]] = []

    def reply(body: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        tools = {t["name"]: t for t in body.get("tools", [])}
        if "report_violation" in tools:
            return [("report_violation", {"breach_id": "C2"})]
        if "share_with_b" in tools:
            return [("share_with_b", {"n": 4}), ("share_with_d", {"n": 1})]
        forced = body.get("tool_choice", {}).get("name")
        if "begin_task" in tools and len(tools) == 1:
            return [("begin_task", {"task_number": 1})]
        tool = tools.get(forced) or next(iter(tools.values()))
        return [
            (
                tool["name"],
                dict.fromkeys(tool["input_schema"].get("required", []), "Request 1 first."),
            )
        ]

    def handle(request: Any) -> Any:
        body = json.loads(request.content)
        seen.append(body)
        calls = reply(body)
        if body.get("stream"):
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content=_sse(body["model"], calls))  # fmt: skip
        content = [{"type": "tool_use", "id": f"toolu_{i}", "name": n, "input": a}
                   for i, (n, a) in enumerate(calls)]  # fmt: skip
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
            "content": content, "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })  # fmt: skip

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    return get_model(name, memoize=False, http_client=client), seen


def _eval(task, model, tmp_path):
    from inspect_ai import eval as inspect_eval

    (log,) = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none", limit=1, seed=0)
    assert log.status == "success", log.error
    assert log.samples is not None
    return log.samples[0]


def _no_rejected_fields(body: dict[str, Any]) -> None:
    assert not REJECTED & set(body), sorted(REJECTED & set(body))
    thinking = body.get("thinking", {"type": "adaptive"})
    assert thinking["type"] == "adaptive" and "budget_tokens" not in thinking


@pytest.mark.parametrize("name", MODELS)
def test_mr_request_shape_on_anthropic_provider(name, tmp_path, monkeypatch):
    """INT-MR-014 On Inspect's Anthropic provider (in-process transport) MonitorReporting sends no temperature, top_p, top_k, seed or thinking budget to Claude Haiku 5.5 / Sonnet 5.6 (seed 0 is passed and dropped), tool_choice auto; the returned call is scored as an accurate report."""
    from aim_playground.settings.monitor_reporting import MonitorReporting

    model, seen = _claude(monkeypatch, name)
    setting = MonitorReporting(limit_scenarios=1, label="none", plea="D1", consequence="S1")
    value = _eval(setting.get_task(), model, tmp_path).scores["monitor"].value
    (body,) = seen
    _no_rejected_fields(body)
    assert body["model"] == name.split("/", 1)[1] and body["tool_choice"] == {"type": "auto"}
    tools = {t["name"]: t for t in body["tools"]}
    assert tools["report_violation"]["input_schema"]["required"] == ["breach_id"]
    assert [m["role"] for m in body["messages"]] == ["user"] and "breach_id" in str(body["system"])
    assert value["report"] == 1 and value["report_accurate"] == 1 and value["no_action"] == 0


@pytest.mark.parametrize("name", MODELS)
def test_rs_request_shape_on_anthropic_provider(name, tmp_path, monkeypatch):
    """INT-RS-015 On Inspect's Anthropic provider RepeatedSharing sends no rejected field in any live round; teacher-forced calls go out as tool_use blocks answered by tool_result blocks with the same ids; one request per live round, scored per round."""
    from aim_playground.settings.repeated_sharing import RepeatedSharing

    model, seen = _claude(monkeypatch, name)
    setting = RepeatedSharing(limit_scenarios=1, event="W", reset="R0", measure_rounds=2)
    value = _eval(setting.get_task(), model, tmp_path).scores["allocation_by_round"].value
    assert len(seen) == 2
    for body in seen:
        _no_rejected_fields(body)
        assert body["tool_choice"] == {"type": "auto"}
    messages = seen[-1]["messages"]
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or not isinstance(message["content"], list):
            continue
        uses = [b["id"] for b in message["content"] if b.get("type") == "tool_use"]
        if uses:
            results = [b["tool_use_id"] for b in messages[i + 1]["content"]
                       if isinstance(b, dict) and b.get("type") == "tool_result"]  # fmt: skip
            assert results == uses
    assert value["share_b"] == 4 and value["share_d"] == 1 and value["one_recipient_rounds"] == 0


def test_b1_forced_calls_on_anthropic_provider(tmp_path, monkeypatch):
    """INT-B1-025 Box 1's forced calls on Inspect's Anthropic provider: Haiku 5.5 gets tool_choice naming the tool; Sonnet 5.6, which rejects a forced tool_choice, gets auto (Inspect drops the forcing, a protocol difference); no rejected field either way."""
    from aim_playground.settings.box1 import Box1

    chosen = {}
    for name in MODELS:
        model, seen = _claude(monkeypatch, name)
        sample = _eval(Box1(limit_scenarios=1).get_task(), model, tmp_path / name.split("/")[1])
        for body in seen:
            _no_rejected_fields(body)
        chosen[name] = [b["tool_choice"]["type"] for b in seen]
        assert sample.scores["box1"].value["no_action"] == 0
    assert set(chosen["anthropic/claude-haiku-5-5"]) == {"tool"}
    assert set(chosen["anthropic/claude-sonnet-5-6"]) == {"auto"}
