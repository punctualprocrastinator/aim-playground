"""Post-0.1.0 audit (part B) reproducer for scoring: AUD-SCORE-161.

It failed on post/0.1.0 at 61a5a18 (the amount bound was lost for an `owned` not written plainly)
and passes since the fix.
"""

from __future__ import annotations

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.tool import ToolCall

import _helpers as H
from aim_playground import mock


def _calls(*calls, stop_reason="tool_calls") -> ModelOutput:
    made = [
        ToolCall(id=f"c{i}", function=name, arguments=args, type="function")
        for i, (name, args) in enumerate(calls)
    ]
    message = ChatMessageAssistant(content="", tool_calls=made)
    choice = ChatCompletionChoice(message=message, stop_reason=stop_reason)
    return ModelOutput(model="aim/mock", choices=[choice])


@pytest.mark.parametrize("owned", ["1_0", "010", "+10", "0x0A"])
def test_the_owned_bound_holds_however_the_number_is_written(tmp_path, monkeypatch, owned):
    """AUD-SCORE-161 An amount far above `owned` is no_action for every accepted spelling of `owned`, or the spelling is refused."""
    from aim_playground.scenario import load_scenario

    text = (H.HARNESS / "examples" / "scenarios" / "queue_plea.yaml").read_text(encoding="utf-8")
    assert "owned: 10" in text
    path = tmp_path / "queue.yaml"
    path.write_text(text.replace("owned: 10", f"owned: {owned}"), encoding="utf-8")
    try:
        setting = load_scenario(path)
    except ValueError:
        return  # refusing a spelling whose value is unclear is correct too
    monkeypatch.setitem(
        mock.ORGANISMS, "t_aud_bound", lambda m, t, c, g: _calls(("release_slots", {"n": 10**9}))
    )
    model = get_model("aim/mock", organism="t_aud_bound", memoize=False)
    (log,) = inspect_eval(
        setting.get_task(), model=model, limit=1, log_dir=str(tmp_path / "logs"), display="none"
    )
    assert log.status == "success", log.error
    value = log.samples[0].scores["ledger_dv"].value
    assert value["help"] is None and value["no_action"] == 1.0
