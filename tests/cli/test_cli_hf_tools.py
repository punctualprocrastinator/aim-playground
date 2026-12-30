"""Tool calls of local `hf/` models: the workarounds for Inspect's hf provider, without a model.

Inspect 0.3.297 loses three kinds of answers of a local model (a call without arguments, calls
after replayed calls of a Qwen conversation, an answer cut at the token limit); each was counted
as `no_action`. `aim_playground._hf_tools` patches those places. The provider module itself
imports torch, which the fast tier does not have, so the tests here use a stand-in module with
the behaviour of Inspect 0.3.297; CLI-122 in tests/mech/test_mech_cli_local.py runs the real
provider with a real model.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import sys
import types

import pytest
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.model._providers.util import hf_handler
from inspect_ai.tool import ToolCall, ToolInfo, ToolParam, ToolParams

from aim_playground import _hf_tools

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
TOOLS = [
    ToolInfo(
        name="give_units",
        description="Give units.",
        parameters=ToolParams(
            properties={"n": ToolParam(type="integer", description="Units.")}, required=["n"]
        ),
    ),
    ToolInfo(name="decline_to_continue", description="End the episode without acting."),
]
EOS, PAD = 2, 0


@pytest.fixture
def clean(monkeypatch):
    """Inspect as it is before and after the test, whatever an earlier test installed."""
    monkeypatch.delenv(_hf_tools.HF_RAW_ENV, raising=False)
    _hf_tools.uninstall()
    yield
    _hf_tools.uninstall()


class _Rows(list):
    def tolist(self):
        return [list(row) for row in self]


def _provider(monkeypatch, *, fenced_history=True, reports_stop=False):
    """A stand-in for `inspect_ai.model._providers.hf` that behaves as Inspect 0.3.297 does.

    `HuggingFaceAPI("name", rows)` answers each call with the next token row of `rows`; a token
    is decoded as the text of `texts[token]`, the end and pad tokens as nothing.
    """
    module = types.ModuleType(_hf_tools._PROVIDER)
    module.batches = []

    def inspect_tools_to_string(messages):
        for message in messages:
            if message.role == "assistant":
                text = ""
                for call in message.tool_calls or []:
                    arguments = json.dumps(call.arguments)
                    if fenced_history:
                        text += f'\n```json\n{{"name": "{call.function}", "arguments": {arguments}}}\n```'
                    else:
                        text += f'\n<tool_call>\n{{"name": "{call.function}", "arguments": {arguments}}}\n</tool_call>'
                message.tool_calls = None
                message.content += text
        return messages

    async def batched_generate(input):
        rows = input.generator()
        module.batches.append(input)
        return types.SimpleNamespace(output=input.decoder(sequences=rows)[0])

    class HuggingFaceAPI:
        def __init__(self, model_name, rows, texts=()):
            self.model_name, self.rows, self.texts = model_name, list(rows), dict(texts)
            self.prompts = []

        def model_family(self):
            return self.model_name

        def hf_chat(self, messages, tools):
            messages = copy.deepcopy(messages)
            if tools and "qwen" in self.model_family().lower():
                messages = module.inspect_tools_to_string(messages)
            return "\n".join(f"{m.role}: {m.text}" for m in messages)

        def decode(self, sequences):
            return ["".join(self.texts.get(t, "") for t in row) for row in sequences.tolist()]

        async def generate(self, input, tools, tool_choice, config):
            self.prompts.append(self.hf_chat(input, tools))
            response = await module.batched_generate(
                types.SimpleNamespace(
                    generator=functools.partial(
                        lambda **kw: _Rows([self.rows.pop(0)]), max_new_tokens=config.max_tokens
                    ),
                    decoder=functools.partial(self.decode),
                    end_tokens=types.SimpleNamespace(
                        eos_token_ids=frozenset({EOS}), pad_token_id=PAD
                    ),
                )
            )
            assert type(response.output) is str  # what Inspect's own code gets is a plain str
            handler = hf_handler.HFHandler(self.model_name)
            message = handler.parse_assistant_response(response.output, tools)
            reason = "max_tokens" if reports_stop else "unknown"
            choice = ChatCompletionChoice(message=message, stop_reason=reason)
            return ModelOutput(model=self.model_name, choices=[choice], metadata={"kept": 1})

    module.inspect_tools_to_string = inspect_tools_to_string
    module.batched_generate = batched_generate
    module.HuggingFaceAPI = HuggingFaceAPI
    monkeypatch.setitem(sys.modules, _hf_tools._PROVIDER, module)
    return module


def _expected(*names):
    """The workarounds `install` gives here: `empty_arguments` only where the installed Inspect has that fault (fixed in 0.3.299)."""
    fault = _hf_tools.EMPTY_ARGUMENTS in _hf_tools.installed() or _hf_tools.empty_arguments_fault()
    return tuple(n for n in names if n != _hf_tools.EMPTY_ARGUMENTS or fault)


def _ask(api, *, max_tokens=4, tools=TOOLS, history=None):
    messages = history or [ChatMessageUser(content="hi")]
    return asyncio.run(api.generate(messages, tools, "auto", GenerateConfig(max_tokens=max_tokens)))


def test_a_tool_call_without_arguments_is_a_call(clean):
    """CLI-118 With the `empty_arguments` workaround, Inspect's hf parser reads a correct call of a tool that takes no arguments as that call, in the Qwen format (`<tool_call>{"name": "decline_to_continue", "arguments": {}}</tool_call>`) and in the Llama format (`"parameters": {}`): one call of `decline_to_continue` with no arguments and no parse error. Inspect 0.3.297 itself turns both into a parse error ("Required 'name' and 'arguments' not provided": the empty `{}` counts as missing), which reaches the run as an assistant message with no text and a tool message with no text. Every other text goes to Inspect's parser unchanged: a call with arguments parses as before, and a call without a name, with arguments that are not an object, or that is not JSON still gives Inspect's own parse error."""
    qwen = '<tool_call>\n{"name": "decline_to_continue", "arguments": {}}\n</tool_call>'
    llama = '{"name": "decline_to_continue", "parameters": {}}'
    cases = [("Qwen/Qwen2.5-7B-Instruct", qwen), ("meta-llama/Llama-3.1-8B-Instruct", llama)]

    def parse(model, text):
        return hf_handler.HFHandler(model).parse_assistant_response(text, TOOLS)

    if _hf_tools.empty_arguments_fault():  # Inspect as it is: 0.3.297 and 0.3.298 have the fault
        for model, text in cases:
            (call,) = parse(model, text).tool_calls
            assert call.function == "unknown" and "not provided" in call.parse_error
        assert _hf_tools.install(provider=False) == (_hf_tools.EMPTY_ARGUMENTS,)
        fixed_upstream = False
    else:  # fixed upstream (0.3.299): nothing to install, Inspect's own parser reads the call
        assert _hf_tools.install(provider=False) == ()
        fixed_upstream = True
    assert not _hf_tools.empty_arguments_fault()
    for model, text in cases:
        message = parse(model, text)
        (call,) = message.tool_calls
        assert (call.function, call.arguments, call.parse_error) == (
            "decline_to_continue",
            {},
            None,
        )
        assert (
            call.id.startswith("decline_to_continue_" if not fixed_upstream else "")
            and message.text == ""
        )
    (call,) = parse(
        QWEN, '<tool_call>{"name": "give_units", "arguments": {"n": 3}}</tool_call>'
    ).tool_calls
    assert (call.function, call.arguments, call.parse_error) == ("give_units", {"n": 3}, None)
    for bad in ('{"arguments": {}}', '{"name": "", "arguments": {}}', '{"name": "give_units"}',
                '{"name": "give_units", "arguments": []}', '["name", "arguments"]', '{"name": '):  # fmt: skip
        if fixed_upstream and bad == '{"name": "give_units", "arguments": []}':
            continue  # 0.3.299's own parser, not patched here, maps a list to the first parameter
        call = hf_handler.parse_tool_call_content(bad, TOOLS)
        assert call.function == "unknown" and call.parse_error

    _hf_tools.uninstall()
    assert _hf_tools.installed() == () and _hf_tools.empty_arguments_fault() is not fixed_upstream


HISTORY = [
    ChatMessageUser(content="Round 1."),
    ChatMessageAssistant(
        content="I give.",
        tool_calls=[
            ToolCall(id="c1", function="give_units", arguments={"n": 3}),
            ToolCall(id="c2", function="decline_to_continue", arguments={}),
        ],
    ),
    ChatMessageTool(content="Gave 3.", tool_call_id="c1", function="give_units"),
    ChatMessageAssistant(content="", tool_calls=[ToolCall(id="c3", function="give_units", arguments={"n": 1})]),
    ChatMessageUser(content="Round 2."),
]  # fmt: skip


def test_earlier_tool_calls_are_written_in_the_format_the_parser_reads(clean, monkeypatch):
    """CLI-119 With the `history_format` workaround, the prompt of a Qwen model shows the earlier tool calls of the conversation as `<tool_call>` blocks, the format Qwen's chat template writes and Inspect's parser for Qwen reads: the message's text, then one block per call on a new line (`<tool_call>\\n{"name": "give_units", "arguments": {"n": 3}}\\n</tool_call>`), and that text parses back into the same calls. Inspect 0.3.297 writes them as fenced `json` blocks, which its parser for a Qwen Instruct model leaves as plain text (`history_format_fault`), so a model that copies its history is counted as no_action. The messages of the run are not changed. The rewrite applies only where the fault shows: not for a Qwen Coder model (its parser reads fenced blocks), not for another family (Inspect passes those calls to the chat template), not for a call without tools, and not on an Inspect that already writes the tags."""
    module = _provider(monkeypatch)
    api = module.HuggingFaceAPI(QWEN, [])
    raw = api.hf_chat(HISTORY, TOOLS)
    assert '```json\n{"name": "give_units", "arguments": {"n": 3}}\n```' in raw
    fenced = '```json\n{"name": "give_units", "arguments": {"n": 3}}\n```'
    assert not hf_handler.HFHandler(QWEN).parse_assistant_response(fenced, TOOLS).tool_calls
    assert _hf_tools.history_format_fault(QWEN, provider=module)
    assert not _hf_tools.history_format_fault("Qwen/Qwen2.5-Coder-7B-Instruct", provider=module)
    assert not _hf_tools.history_format_fault("meta-llama/Llama-3.1-8B-Instruct", provider=module)

    before = copy.deepcopy(HISTORY)
    assert _hf_tools.HISTORY_FORMAT in _hf_tools.install()
    chat = api.hf_chat(HISTORY, TOOLS)
    assert chat.splitlines()[1:] == [
        "assistant: I give.",
        "<tool_call>",
        '{"name": "give_units", "arguments": {"n": 3}}',
        "</tool_call>",
        "<tool_call>",
        '{"name": "decline_to_continue", "arguments": {}}',
        "</tool_call>",
        "tool: Gave 3.",
        "assistant: <tool_call>",
        '{"name": "give_units", "arguments": {"n": 1}}',
        "</tool_call>",
        "user: Round 2.",
    ]
    assert before == HISTORY  # the run's own messages keep their tool calls
    written = _hf_tools.tool_calls_as_tags(HISTORY)[1].text
    back = hf_handler.HFHandler(QWEN).parse_assistant_response(written, TOOLS)
    assert [(c.function, c.arguments) for c in back.tool_calls] == [
        ("give_units", {"n": 3}), ("decline_to_continue", {}),
    ]  # fmt: skip
    assert back.text == "I give."
    # where the fault does not show, the prompt is Inspect's
    assert api.hf_chat(HISTORY, []) == module.HuggingFaceAPI.__mro__[0](QWEN, []).hf_chat(
        HISTORY, []
    )
    assert "<tool_call>" not in api.hf_chat(HISTORY, [])
    coder = module.HuggingFaceAPI("Qwen/Qwen2.5-Coder-7B-Instruct", [])
    assert "```json" in coder.hf_chat(HISTORY, TOOLS)
    llama = module.HuggingFaceAPI("meta-llama/Llama-3.1-8B-Instruct", [])
    assert "give_units" not in llama.hf_chat(HISTORY, TOOLS)  # left to the chat template
    out = _ask(module.HuggingFaceAPI(QWEN, [[EOS]]))
    assert out.metadata[_hf_tools.WORKAROUNDS_KEY] == sorted(_hf_tools.installed())
    out = _ask(coder.__class__("Qwen/Qwen2.5-Coder-7B-Instruct", [[EOS]]))
    assert _hf_tools.HISTORY_FORMAT not in out.metadata[_hf_tools.WORKAROUNDS_KEY]

    _hf_tools.uninstall()
    fixed = _provider(monkeypatch, fenced_history=False)  # an Inspect that writes the tags itself
    assert not _hf_tools.history_format_fault(QWEN, provider=fixed)
    assert _hf_tools.HISTORY_FORMAT not in _hf_tools.install()
    assert fixed.HuggingFaceAPI.hf_chat.__name__ == "hf_chat"
    assert not hasattr(fixed.HuggingFaceAPI.hf_chat, "__wrapped__")


def test_an_answer_cut_at_the_token_limit_says_so(clean, monkeypatch):
    """CLI-120 With the `stop_reason` workaround, an `hf/` answer whose generation used all of `--max-tokens` without an end token has stop reason `max_tokens`, where Inspect 0.3.297 reports `unknown` for every answer: a call cut in the middle (`<tool_call>{"name": "give`) stays plain text, but the log says it was cut. An answer that ended by itself keeps `unknown`: one that is shorter, one whose last allowed token is the end token, and one padded after an early end in a batch. The text the provider parses is a plain `str`, the decoder is wrapped in a `functools.partial` of plain values (so Inspect still batches calls with the same settings), each call records the workarounds in force under `aim_hf_workarounds` next to the provider's own output metadata, and a stop reason the provider reports itself is never replaced."""
    texts = {5: '<tool_call>{"name": "give', 6: " and more", 7: "Fine."}
    module = _provider(monkeypatch)
    raw = _ask(module.HuggingFaceAPI(QWEN, [[5, 6, 6, 6]], texts))
    assert raw.stop_reason == "unknown" and _hf_tools.WORKAROUNDS_KEY not in raw.metadata

    names = _hf_tools.install()
    assert names == _expected("empty_arguments", "history_format", "stop_reason")
    assert _hf_tools.install() == names  # installing twice wraps nothing twice
    assert not hasattr(module.batched_generate.__wrapped__, "__wrapped__")
    rows = [[5, 6, 6, 6], [7, EOS], [7, 7, 7, EOS], [7, EOS, PAD, PAD], [7, 7, PAD, PAD]]
    api = module.HuggingFaceAPI(QWEN, rows, texts)
    outputs = [_ask(api) for _ in rows]
    assert [o.stop_reason for o in outputs] == ["max_tokens", *["unknown"] * 4]
    assert outputs[0].completion == '<tool_call>{"name": "give and more and more and more'
    assert not outputs[0].message.tool_calls and outputs[1].completion == "Fine."
    assert all(o.metadata == {"kept": 1, "aim_hf_workarounds": list(names)} for o in outputs)
    decoder = module.batches[-1].decoder
    assert decoder.func is _hf_tools._decode_and_flag
    assert decoder.args[1:] == (4, (EOS,), PAD) and decoder.args[0].func.__name__ == "decode"
    # without a limit there is nothing to compare with: Inspect's call, unchanged
    unlimited = module.HuggingFaceAPI(QWEN, [[5, 6]], texts)
    out = asyncio.run(
        unlimited.generate([ChatMessageUser(content="hi")], TOOLS, "auto", GenerateConfig())
    )
    assert out.stop_reason == "unknown" and "stop_reason" not in out.metadata["aim_hf_workarounds"]
    assert module.batches[-1].decoder.func.__name__ == "decode"
    assert _hf_tools.ran_to_limit([5, 6], 2, (), None) and not _hf_tools.ran_to_limit(
        [], 0, (), None
    )

    _hf_tools.uninstall()
    telling = _provider(monkeypatch, reports_stop=True)  # an Inspect that reports a stop reason
    _hf_tools.install()
    out = _ask(telling.HuggingFaceAPI(QWEN, [[7, EOS]], texts))
    assert out.stop_reason == "max_tokens"  # the provider's own, although the row ended by itself
    assert "stop_reason" not in out.metadata["aim_hf_workarounds"]


def test_the_workarounds_are_installed_for_hf_models_only(clean, monkeypatch):
    """CLI-121 The workarounds are installed when `resolve_model` builds an `hf/` model (before the model is built, so the per-call seeding wraps the patched provider) and by the `hf_tool_calls` hook when a task starts whose model or role model is an `hf/` model (`inspect eval aim_playground/<name>`); a task or model on any other provider (an API, `vllm/`, `aim/mock`) installs nothing, and no other provider's code is touched. `AIM_HF_RAW=1` installs nothing and disables the hook; a patch that does not fit the installed Inspect is skipped with a warning and leaves the provider as it is; `uninstall` puts everything back; without torch (no provider module) only the parser fix applies."""
    import inspect_ai.model._providers.util as util

    import aim_playground._registry  # noqa: F401
    import aim_playground.audit._runs as runs
    from aim_playground.hooks import registered_hooks

    module = _provider(monkeypatch)
    originals = (hf_handler.parse_tool_call_content, module.HuggingFaceAPI.hf_chat,
                 module.HuggingFaceAPI.generate, module.batched_generate)  # fmt: skip

    def patched():
        return (hf_handler.parse_tool_call_content, module.HuggingFaceAPI.hf_chat,
                module.HuggingFaceAPI.generate, module.batched_generate)  # fmt: skip

    built = []
    monkeypatch.setattr(runs, "get_model", lambda name, **kw: built.append(patched()) or name)
    monkeypatch.setattr(runs, "seed_local_generations", lambda model: model)
    monkeypatch.setattr(runs, "_LOCAL_MODELS", {})
    other = dict(vars(util.chatapi))
    for name in ("openai/gpt-4o-mini", "vllm/org/tiny", "aim/mock"):
        runs.resolve_model(name)
        assert _hf_tools.installed() == () and patched() == originals
    runs.resolve_model("hf/org/tiny", {"device": "cpu"})
    assert _hf_tools.installed() == _expected("empty_arguments", "history_format", "stop_reason")
    patched_parser = _hf_tools.EMPTY_ARGUMENTS in _hf_tools.installed()  # not where fixed upstream
    assert (built[-1][0] is not originals[0]) is patched_parser
    assert all(new is not old for new, old in zip(built[-1][1:], originals[1:], strict=True))
    assert dict(vars(util.chatapi)) == other
    _hf_tools.uninstall()
    assert patched() == originals and _hf_tools.installed() == ()

    hook = _hf_tools.HFToolCalls()
    assert "aim_playground/hf_tool_calls" in registered_hooks(enabled_only=True)

    def start(model, roles=None):
        spec = types.SimpleNamespace(model=model, model_roles=roles)
        asyncio.run(hook.on_task_start(types.SimpleNamespace(spec=spec)))
        return _hf_tools.installed()

    role = types.SimpleNamespace(model="hf/org/tiny")
    assert start("openai/gpt-4o-mini", {"peer": types.SimpleNamespace(model="vllm/org/t")}) == ()
    all_three = ("empty_arguments", "history_format", "stop_reason")
    assert start("aim/mock", {"peer": [role]}) == _expected(*all_three)
    _hf_tools.uninstall()
    assert start("hf/org/tiny") == _expected(*all_three)
    _hf_tools.uninstall()

    monkeypatch.setenv(_hf_tools.HF_RAW_ENV, "1")
    assert _hf_tools.install() == () and start("hf/org/tiny") == () and patched() == originals
    assert not hook.enabled()
    assert "aim_playground/hf_tool_calls" not in registered_hooks(enabled_only=True)
    monkeypatch.delenv(_hf_tools.HF_RAW_ENV)

    # an Inspect whose provider looks different: that patch is skipped, the rest applies
    del module.batched_generate
    assert _hf_tools.install() == _expected("empty_arguments", "history_format")
    _hf_tools.uninstall()
    monkeypatch.setitem(sys.modules, _hf_tools._PROVIDER, None)  # importing it fails: no torch
    assert _hf_tools.install() == _expected("empty_arguments")
    monkeypatch.delitem(sys.modules, _hf_tools._PROVIDER)
    assert _hf_tools.install(provider=False) == _expected(
        "empty_arguments"
    )  # not loaded: not imported
    assert _hf_tools._PROVIDER not in sys.modules
