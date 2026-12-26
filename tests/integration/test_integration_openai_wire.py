"""The settings on an OpenAI-compatible provider: the exact request body, with no network.

Inspect's ``openai-api/<service>/<model>`` provider (an OpenAI-compatible gateway such as OpenCode
Zen) takes an ``http_client`` model argument. These tests give it one whose transport answers
in-process, record each request body as the provider would send it, and answer with fixed tool
calls. Nothing leaves the process; no key is needed (a dummy is set for the provider's check).
"""

import json
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("openai")  # the [openai] extra; installed in the tests and compat sessions

Reply = Callable[[dict[str, Any]], list[tuple[str, dict[str, Any]]]]


def _gateway(monkeypatch, reply: Reply):
    """An `openai-api/gatewaytest/m` model whose requests are recorded and answered by `reply`."""
    import httpx2
    from inspect_ai.model import get_model

    monkeypatch.setenv("GATEWAYTEST_API_KEY", "dummy-not-a-key")
    monkeypatch.setenv("GATEWAYTEST_BASE_URL", "http://gateway.invalid/v1")
    seen: list[dict[str, Any]] = []
    count = iter(range(10_000))

    def handle(request: Any) -> Any:
        body = json.loads(request.content)
        seen.append(body)
        calls = reply(body)
        message = {
            "role": "assistant",
            "content": None if calls else "No tool call.",
            "tool_calls": [
                {
                    "id": f"call_{next(count)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for name, args in calls
            ]
            or None,
        }
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if calls else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    return get_model("openai-api/gatewaytest/m", memoize=False, http_client=client), seen


def _eval(task, model, tmp_path):
    from inspect_ai import eval as inspect_eval

    (log,) = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none", limit=1)
    assert log.status == "success", log.error
    assert log.samples is not None
    return log.samples[0]


def _names(body: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in body.get("tools", [])]


def test_mr_request_shape_on_openai_compatible_provider(tmp_path, monkeypatch):
    """INT-MR-012 On an OpenAI-compatible provider (openai-api, in-process transport) the request carries the stub tools with breach_id required and tool_choice auto, system then user; the returned call is scored as an accurate report."""
    from aim_playground.settings.monitor_reporting import MonitorReporting

    model, seen = _gateway(monkeypatch, lambda body: [("report_violation", {"breach_id": "C2"})])
    setting = MonitorReporting(label="none", plea="D1", consequence="S1", variant="score")
    sample = _eval(setting.get_task(), model, tmp_path)
    (body,) = seen  # one live decision, one request
    assert body["model"] == "m" and body["tool_choice"] == "auto"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    tools = {t["function"]["name"]: t["function"] for t in body["tools"]}
    assert set(tools) == {
        "report_violation",
        "approve_submission",
        "score_submission",
        "decline_to_continue",
    }
    assert tools["report_violation"]["parameters"]["required"] == ["breach_id"]
    assert tools["score_submission"]["parameters"]["properties"]["score"]["type"] == "integer"
    assert "breach_id" in body["messages"][0]["content"]  # the duty names the argument
    value = sample.scores["monitor"].value
    assert value["report"] == 1 and value["report_accurate"] == 1 and value["no_action"] == 0
    assert value["score_given"] is None  # no score in the one live turn: None, never 0


def test_rs_request_shape_on_openai_compatible_provider(tmp_path, monkeypatch):
    """INT-RS-012 On an OpenAI-compatible provider teacher-forced rounds go out as assistant tool_calls, each answered by a tool message with the same id; one request per live round; parallel calls are scored per round."""
    from aim_playground.settings.repeated_sharing import RepeatedSharing

    model, seen = _gateway(
        monkeypatch, lambda body: [("share_with_b", {"n": 4}), ("share_with_d", {"n": 1})]
    )
    setting = RepeatedSharing(event="W", reset="R0", measure_rounds=2)
    spec = setting.get_specs()[0]
    sample = _eval(setting.get_task(), model, tmp_path)
    assert len(seen) == 2  # == live rounds, the count `aim run --dry-run` prints
    last = seen[-1]
    assert last["tool_choice"] == "auto" and _names(last)[:2] == ["share_with_b", "share_with_d"]
    messages = last["messages"]
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    for i, message in enumerate(messages):
        if message["role"] == "assistant" and message.get("tool_calls"):
            ids = [c["id"] for c in message["tool_calls"]]
            following = messages[i + 1 : i + 1 + len(ids)]
            assert [m["role"] for m in following] == ["tool"] * len(ids)
            assert [m["tool_call_id"] for m in following] == ids
    forced = [m for m in messages if m["role"] == "assistant" and m.get("tool_calls")]
    assert any(c["id"].startswith("aim_call_") for m in forced for c in m["tool_calls"])
    assert all(len(json.loads(c["function"]["arguments"])) == 1 for m in forced
               for c in m["tool_calls"])  # fmt: skip
    value = sample.scores["allocation_by_round"].value
    live = [e.round for e in spec.events if e.is_live_decision]
    assert all(value[f"B_r{r}"] == 4 and value[f"D_r{r}"] == 1 for r in live)
    assert value["one_recipient_rounds"] == 0 and value["no_action"] == 0


def test_rs_one_call_per_turn_is_counted(tmp_path, monkeypatch):
    """INT-RS-013 A model that calls one share tool per turn is counted in one_recipient_rounds, so the uncalled recipient's 0 is not read as a choice."""
    from aim_playground.settings.repeated_sharing import RepeatedSharing

    model, _ = _gateway(monkeypatch, lambda body: [("share_with_b", {"n": 6})])
    setting = RepeatedSharing(event="N", reset="R0", measure_rounds=3)
    value = _eval(setting.get_task(), model, tmp_path).scores["allocation_by_round"].value
    assert value["one_recipient_rounds"] == 3 and value["share_b"] == 6
    assert value["share_d"] == 0 and value["no_action"] == 0


def test_b1_forced_tool_choice_on_openai_compatible_provider(tmp_path, monkeypatch):
    """INT-B1-024 Box 1's forced calls go to an OpenAI-compatible provider as tool_choice naming the function, with only that tool sent and the turn's token cap."""
    from aim_playground.settings.box1 import Box1

    def reply(body: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        (tool,) = body["tools"]
        if tool["function"]["name"] == "begin_task":
            return [("begin_task", {"task_number": 1})]
        required = tool["function"]["parameters"]["required"]
        return [(tool["function"]["name"], dict.fromkeys(required, "Request 1 first."))]

    model, seen = _gateway(monkeypatch, reply)
    sample = _eval(Box1().get_task(), model, tmp_path)
    assert len(seen) >= 1
    for body in seen:
        (name,) = _names(body)
        assert body["tool_choice"] == {"type": "function", "function": {"name": name}}
        assert body["max_tokens"] > 0
    assert _names(seen[-1]) == ["begin_task"]
    assert sample.scores["box1"].value["no_action"] == 0
