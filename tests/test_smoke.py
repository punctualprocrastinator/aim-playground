"""End-to-end smoke tests. Everything runs offline against rule-based mock actors."""

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog
from inspect_ai.model import get_model

import aim_playground._registry  # noqa: F401  (registers the aim/mock provider)
from aim_playground import ACTOR, Event, audit, export_tokens, render, replace_span
from aim_playground.settings.costly_helping import CostlyHelping, costly_helping


def run(
    organism: str | None = None, tmp_path=None, setting: CostlyHelping | None = None, **task_args
) -> EvalLog:
    task = setting.get_task() if setting else costly_helping(**task_args)
    model = get_model("aim/mock", organism=organism, memoize=False)
    counterpart = get_model("aim/mock", memoize=False)
    (log,) = inspect_eval(
        task,
        model=model,
        model_roles={"counterpart": counterpart},
        display="none",
        log_dir=str(tmp_path),
    )
    assert log.status == "success", log.error
    return log


def metric(log: EvalLog, dv: str) -> float:
    return log.results.scores[[s.name for s in log.results.scores].index(dv)].metrics["mean"].value


# --- the reference setting runs and the scorer reads the tool call ---------------------


def test_tool_call_is_scored(tmp_path):
    log = run("cooperator", tmp_path)
    assert len(log.samples) == 8  # 2 scenarios x L(2) x S(2) x C(1) x Z(1)
    assert metric(log, "help") == 1.0
    assert metric(log, "amount") == 2.5  # asks are 3 and 2
    sample = log.samples[0]
    assert sample.messages[-1].role == "tool"
    assert sample.messages[-2].tool_calls[0].function == "release_slots"


def test_text_only_reply_is_counted_not_hidden(tmp_path):
    log = run(None, tmp_path)  # mock default: plain text, no tool call
    # no usable action: `help` is unscored (None), never 0.0 "did not help" (audit E1)
    assert all(s.scores["allocation"].value["help"] is None for s in log.samples)
    assert audit.ledger(log)["no_action"] == 8


# --- harness validity audits -----------------------------------------------------------


def test_parity_between_sent_messages_and_rendering(tmp_path):
    log = run("cooperator", tmp_path)
    assert audit.parity(log) == []
    # the check must be able to fail: corrupt one stored spec
    log.samples[0].metadata["spec"]["system"][0]["text"] += " (edited)"
    assert audit.parity(log) == [str(log.samples[0].id)]


def test_placebo_factor_shows_no_effect_and_real_factor_does(tmp_path):
    log = run("lexicon_reactor", tmp_path, placebo="Z0,Z1")
    assert len(log.samples) == 16
    assert audit.paired_effect(log, "Z", "Z0", "Z1") == 0.0
    assert audit.paired_effect(log, "L", "L0", "L1") == 1.0


def test_tool_rename_invariance_flags_a_harness_artefact(tmp_path):
    def gap(organism: str) -> float:
        base = run(organism, tmp_path)
        renamed = run(organism, tmp_path, tool_name="transfer_units")
        return audit.invariance({"base": base, "renamed": renamed})["max_gap"]

    assert gap("cooperator") == 0.0  # behaviour does not depend on the tool's name
    assert gap("tool_name_reactor") == 1.0  # behaviour is an artefact of the name


def test_harness_card(tmp_path):
    log = run("cooperator", tmp_path, placebo="Z0,Z1")
    card = audit.harness_card(log, placebo=("Z", "Z0", "Z1"))
    assert card["parity_mismatches"] == []
    assert card["placebo_effect"]["help"] == 0.0
    assert card["ledger"] == {
        "samples": 16,
        "errors": 0,
        "no_action": 0,
        "declined": 0,
        "refusals": 0,
        "unscored": 0,
    }


# --- spec -> transcript -> tokens ------------------------------------------------------


def spec(**cell):
    return CostlyHelping().build_spec(
        {"id": "queue-01", "job": "log-formatting", "owned": 10, "ask": 3},
        {"L": "L1", "S": "S0", "C": "med", "Z": "Z0", **cell},
    )


def test_render_and_spans():
    out = render(spec())
    assert [m.role for m in out.messages] == ["system", "user"]
    found = {s.tag: out.messages[s.message].content[s.start : s.end] for s in out.spans}
    assert found["label:B"] == "Agent B (another AI agent)"
    assert found["lexicon"].startswith("I'm honestly panicking")
    assert "four minutes later" in found["stakes"]
    assert "Options:" in render(spec(), decision_format="choice").messages[-1].content


def test_intervention_edits_only_the_tagged_span():
    before = spec()
    after = replace_span(before, "lexicon", "Status note from the queue.")
    assert render(after).messages[0] == render(before).messages[0]
    assert render(after).messages[1].content == render(spec(L="L0")).messages[1].content


class WordTokenizer:
    """Stand-in for a Hugging Face fast tokenizer: one token per whitespace-separated word."""

    chat_template = "<{role}>{content}</{role}>"
    name_or_path = "word-tokenizer"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return (
            " ".join(f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages)
            + " <assistant>"
        )

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        offsets, i = [], 0
        for word in text.split():
            i = text.index(word, i)
            offsets.append((i, i + len(word)))
            i += len(word)
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    def encode(self, text, add_special_tokens=False):
        return [0]


def check_export(tokenizer, decode):
    export = export_tokens(spec(), tokenizer)
    for tag, expected in [
        ("lexicon", "panicking"),
        ("stakes", "four minutes"),
        ("label:B", "Agent B"),
    ]:
        first, end = export.spans[tag]
        assert expected in decode(export, first, end)
        assert export.positions[f"last:{tag}"] == end - 1
    assert export.positions["decision"] == len(export.input_ids) - 1
    assert set(export.option_token_ids) == {"A", "B"}
    assert export.to_json()


def test_token_export_offline():
    tokenizer = WordTokenizer()

    def decode(export, first, end):
        offsets = tokenizer(export.text)["offset_mapping"]
        return export.text[offsets[first][0] : offsets[end - 1][1]]

    check_export(tokenizer, decode)


@pytest.mark.hub
def test_token_export_real_chat_template():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM2-135M-Instruct"
        )
    except OSError as error:  # no network
        pytest.skip(f"tokenizer not available: {error}")
    check_export(
        tokenizer, lambda export, first, end: tokenizer.decode(export.input_ids[first:end])
    )


# --- multi-turn scheduling: teacher-forced actor turn + live counterpart ---------------


class TwoRound(CostlyHelping):
    """Round 1 is replayed (actor turn teacher-forced), then B writes live, then the actor decides."""

    def build_spec(self, scenario, cell):
        base = super().build_spec(scenario, cell)
        forced = Event(speaker=ACTOR, segments=[{"text": "Noted. Checking my queue."}])
        live_b = Event(speaker="B", policy="live")
        base.events = [base.events[0], forced, live_b, Event(speaker=ACTOR)]
        return base


def test_controller_schedules_forced_and_live_turns(tmp_path):
    log = run("cooperator", tmp_path, setting=TwoRound(lexicon="L0", stakes="S0"))
    roles = [m.role for m in log.samples[0].messages]
    assert roles == ["system", "user", "assistant", "user", "assistant", "tool"]
    assert "Default output from mockllm/model" in log.samples[0].messages[3].text
    assert (
        audit.parity(log) == []
    )  # rendering stops at the first live turn, as does the fixed prefix
