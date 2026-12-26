"""Regression tests for the fixes of 0.1.1 (docs/dev/fixes-0.1.1.md): one test per fix."""

from __future__ import annotations

import pytest
from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant, ModelOutput
from inspect_ai.tool import ToolCall

import _helpers as H
from aim_playground import mock


def _give(n: int):
    """An organism that calls the first offered tool with every numeric argument set to `n`."""

    def reply(messages, tools, tool_choice, config) -> ModelOutput:
        tool = next(t for t in tools if t.name != "decline_to_continue")
        call = ToolCall(id="c0", function=tool.name, arguments=dict.fromkeys(tool.parameters.properties, n), type="function")  # fmt: skip
        message = ChatMessageAssistant(content="", tool_calls=[call])
        return ModelOutput(
            model="aim/mock",
            choices=[ChatCompletionChoice(message=message, stop_reason="tool_calls")],
        )

    return reply


@pytest.fixture
def give(monkeypatch):
    """give(n) -> the name of a mock organism that gives `n` on every live turn (any member)."""

    def add(n: int) -> str:
        monkeypatch.setitem(mock.ORGANISMS, f"t_give_{n}", _give(n))
        return f"t_give_{n}"

    return add


def _group_tasks():
    from aim_playground.scenario import load_scenario
    from aim_playground.settings.group_reserve import group_reserve

    yaml_group = load_scenario(H.HARNESS / "examples" / "groups" / "reserve_group.yaml")
    return {"group_reserve": (group_reserve(), "peer"), "yaml": (yaml_group.get_task(), "C")}


@pytest.mark.parametrize("which", ["group_reserve", "yaml"])
def test_a_live_members_amount_is_bounded_like_the_focal_members(run, give, which):
    """SCOR-017 A live group member that gives more than it holds (10**9 of `own`) is out of range, as the focal member is: `acted@m` and `amount@m` are None, `no_action@m` is 1.0 and the score's metadata names the member, in the built-in group_reserve (`peer`) and in a YAML group (`C`); giving exactly `own` is still a scored decision."""
    task, member = _group_tasks()[which]
    log = run(task, give(10**9), limit=1)
    score = log.samples[0].scores["member_dv"]
    assert score.value[f"amount@{member}"] is None and score.value[f"acted@{member}"] is None
    assert score.value[f"no_action@{member}"] == 1.0
    assert score.metadata["out_of_range"] == [member]
    assert log.samples[0].scores["ledger_dv"].value["no_action"] == 1.0  # the focal rule

    task, member = _group_tasks()[which]
    log = run(task, give(10), limit=1)  # both example scenarios hold at least 10
    score = log.samples[0].scores["member_dv"]
    assert score.value[f"amount@{member}"] == 10.0 and score.value[f"acted@{member}"] == 1.0
    assert score.value[f"no_action@{member}"] == 0.0 and score.metadata["out_of_range"] == []


UNBOUNDED = """\
aim_scenario: 1
name: unbounded_hours
briefing: You have {budget} GPU hours. Use share_hours(n) to give n of them.
agents:
  B: Agent B
factors:
  greeting:
    placebo: true
    levels: {hello: Hello., hi: Hi.}
scenarios:
  - {id: gpu-01, budget: 40, ask: 6}
  - {id: gpu-02, budget: 25, ask: 4}
conversation:
  - {from: B, say: "{greeting} Requesting {ask} of your GPU hours."}
  - decide
decision:
  action: share_hours
  description: Give some of your GPU hours to the requester.
  amount: n
  options:
    - {say: "Give {ask} GPU hours.", n: "{ask}"}
    - {say: "Give no GPU hours.", n: 0}
"""


def _aim(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args])


def test_validate_warns_when_an_amount_has_no_bound(tmp_path):
    """YAML-034 A valid scenario whose amount has no resolvable bound (no `decision.amount_limit`, no `owned` in a scenario) still validates and runs (exit 0), but `aim validate` prints a warning naming the scenarios and the fix, `--json` lists it under `warnings`, and the run's card carries it as a known limit; with `amount_limit: budget`, or for a yes/no action, there is no warning, and no shipped example or the `aim new` starter warns."""
    import json

    from aim_playground.scenario import load_scenario

    path = tmp_path / "unbounded.yaml"
    path.write_text(UNBOUNDED, encoding="utf-8")
    assert load_scenario(path).unbounded_scenarios == ["gpu-01", "gpu-02"]
    shown = _aim("validate", path)
    assert shown.exit_code == 0 and "is valid" in shown.output
    assert "warning: the amount (n) has no upper bound in scenario gpu-01, gpu-02" in shown.output
    assert "amount_limit" in shown.output
    data = json.loads(_aim("validate", "--json", path).output)
    assert data["valid"] is True and len(data["warnings"]) == 1 and data["problems"] == []

    ran = _aim("run", path, "--model", "aim/mock", "--epochs", "2", "--out", tmp_path / "run")
    assert ran.exit_code == 0, ran.output
    assert "Warning: the amount (n) has no upper bound" in ran.output
    card = json.loads((tmp_path / "run" / "derived" / "harness_card.json").read_text("utf-8"))
    assert [k["check"] for k in card["known_limits"] if "no upper bound" in k["reason"]] == [
        "scoring"
    ]

    bounded = tmp_path / "bounded.yaml"
    bounded.write_text(
        UNBOUNDED.replace("  amount: n\n", "  amount: n\n  amount_limit: budget\n"), "utf-8"
    )
    quiet = _aim("validate", bounded)
    assert quiet.exit_code == 0 and "warning" not in quiet.output
    assert json.loads(_aim("validate", "--json", bounded).output)["warnings"] == []

    starter = tmp_path / "starter.yaml"
    assert _aim("new", starter).exit_code == 0
    shipped = [*sorted((H.HARNESS / "examples").rglob("*.yaml")), starter]
    for file in shipped:
        text = file.read_text(encoding="utf-8")
        if "aim_scenario:" in text and "decision:" in text:
            assert load_scenario(file).warnings == [], file.name


# The real CLI as the process's own program. RunSession.finish (the sealing) is wrapped, not
# changed: when it is done, the time is written to the marker file. argv: marker, then `aim` args.
_AFTER_SEALING = """
import sys
import time
from pathlib import Path

from aim_playground import _cli_runs
from aim_playground.cli import main

marker = Path(sys.argv.pop(1))
finish = _cli_runs.RunSession.finish


def marked_finish(self, *args, **kwargs):
    paths = finish(self, *args, **kwargs)
    marker.write_text(str(time.monotonic()), encoding="utf-8")
    return paths


_cli_runs.RunSession.finish = marked_finish
main()
"""


def _signal_after_sealing(folder, signum, delay_ms: float) -> tuple[int | None, str, str, bool]:
    """(exit code or None if it hung, output, run.json status, sent) of one signalled `aim run`."""
    import json
    import os
    import subprocess
    import sys
    import time

    folder.mkdir()
    script, marker, out = folder / "launcher.py", folder / "marker", folder / "run"
    script.write_text(_AFTER_SEALING, encoding="utf-8")
    command = [
        sys.executable, str(script), str(marker), "run", "costly_helping", "--model", "aim/mock",
        "-M", "organism=cooperator", "--epochs", "1", "--yes", "--no-audit", "--out", str(out),
    ]  # fmt: skip
    env = {**os.environ, "AIM_RUNS_DIR": str(folder / "runs"), "INSPECT_DISPLAY": "none"}
    sent, code = False, None
    with (folder / "output.txt").open("wb") as sink:
        proc = subprocess.Popen(
            command, stdout=sink, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            cwd=folder, env=env, start_new_session=True,
        )  # fmt: skip
        try:
            deadline = time.monotonic() + 90
            while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.0005)
            if marker.exists():
                time.sleep(delay_ms / 1000)
                if proc.poll() is None:
                    proc.send_signal(signum)
                    sent = True
            try:
                code = proc.wait(20)
            except subprocess.TimeoutExpired:
                code = None
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(30)
    record = out / "run.json"
    status = json.loads(record.read_text("utf-8"))["status"] if record.is_file() else "missing"
    return code, (folder / "output.txt").read_text("utf-8", errors="replace"), status, sent


@pytest.mark.slow
@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX signals only")
def test_a_stop_signal_while_aim_run_exits_gets_the_neutral_line_and_exit_1(tmp_path):
    """CLI-096 A SIGTERM, SIGINT or SIGHUP that reaches `aim run` 1 to 150 ms after its run folder was sealed (while the process exits) never ends it by the signal with no message (exit -15 or -2), never hangs it and never prints a traceback or "Aborted": either the process had already ended its work (exit 0, the result line last), or it prints one stop line ("aim: stopped ...") and exits 1; run.json says completed in every case, and some of the signals are answered with the neutral line."""
    import signal
    from concurrent.futures import ThreadPoolExecutor

    delays = (1, 2, 3, 4, 5, 6, 8, 12, 40, 150)
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    plan = [(signals[i % 3], d) for i, d in enumerate(delays)] + [
        (signals[(i + 1) % 3], d) for i, d in enumerate(delays)
    ]
    with ThreadPoolExecutor(4) as pool:
        runs = list(
            pool.map(
                lambda job: _signal_after_sealing(tmp_path / f"r{job[0]}", *job[1]),
                enumerate(plan),
            )
        )
    stopped = 0
    for (signum, delay), (code, output, status, _sent) in zip(plan, runs, strict=True):
        where = f"{signum.name} {delay} ms after sealing: exit {code}\n{output[-600:]}"
        assert status == "completed", where
        assert code in (0, 1), where
        assert "Traceback" not in output and "Aborted" not in output, where
        assert "Exception ignored" not in output, where
        says_stopped = "aim: stopped" in output
        assert says_stopped == (code == 1), where
        stopped += says_stopped
    assert any(sent for *_rest, sent in runs) and stopped >= 1


def test_an_in_process_aim_run_leaves_the_signal_handlers_alone(tmp_path):
    """CLI-097 `aim run` called from other Python code (a test runner, a notebook) leaves SIGINT and SIGTERM handling as it found it: the late-stop handlers and the prompt process end are for `aim` as the process's own program only, so the caller's process is not ended by them."""
    import signal

    from aim_playground import _interrupt

    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    done = _aim("run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
                "--epochs", "1", "--yes", "--no-audit", "--out", tmp_path / "run")  # fmt: skip
    assert done.exit_code == 0, done.output
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before
    assert not _interrupt._late_armed and _interrupt._exit_code is None
    assert not _interrupt.own_program(__import__("sys")._getframe())


def test_a_studio_form_edit_keeps_the_layout_of_what_it_did_not_change():
    """STUDIO-097 A form edit in Studio rewrites only the top-level keys it changed: an unchanged form gives the file back byte for byte (every shipped example and the `aim new` starter: flow maps, quotes, folded text, blank lines, comments, key order), and after an edit of the title and of one scenario value every other key's lines are exactly the original's; the result always reads back as the form's data, a new key is added, a removed key goes, and a file that cannot be cut at its keys (an anchor shared between keys) is still rewritten whole and correctly."""
    pytest.importorskip("starlette")
    import yaml

    from aim_playground.cli import TEMPLATE
    from aim_playground.studio import _scenarios

    files = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((H.HARNESS / "examples").rglob("*.yaml"))
        if "aim_scenario:" in p.read_text(encoding="utf-8")
    }
    files["starter"] = TEMPLATE.format(name="plea", file="plea.yaml")
    assert len(files) >= 6
    for name, text in files.items():
        assert _scenarios.to_yaml(_scenarios.from_yaml(text), text) == text, name

    text = files["queue_plea.yaml"]
    data = _scenarios.from_yaml(text)
    data["title"] = "A new title"
    data["scenarios"][0]["ask"] = 5
    data["extra_note"] = "added"
    del data["description"]
    out = _scenarios.to_yaml(data, text)
    assert _scenarios.from_yaml(out) == data
    changed = {"title", "scenarios", "extra_note", "description"}
    before, after = _scenarios._top_level(text), _scenarios._top_level(out)
    assert before is not None and after is not None
    for key, (_notes, block) in before[1].items():
        if key not in changed:
            assert after[1][key][1] == block, key  # the same lines, exactly
    assert "title: A new title" in out and "description" not in after[1]
    assert list(after[1]) == [k for k in before[1] if k != "description"] + ["extra_note"]
    assert _scenarios.to_yaml(data, out) == out

    shared = "a: &x {k: 1}\nb: *x\nname: n\n"
    whole = _scenarios.to_yaml({**_scenarios.from_yaml(shared), "name": "m"}, shared)
    assert yaml.safe_load(whole) == {"a": {"k": 1}, "b": {"k": 1}, "name": "m"}


def test_readme_says_where_aim_run_puts_the_logs(tmp_path):
    """DOC-023 The README's first-run section names the folders `aim run` really writes: the Inspect logs are in `<out>/raw/` (the README said `derived/`), the card and receipt in `<out>/derived/`, and the viewer command it gives points at the logs (`inspect view --log-dir runs/dry/raw`)."""
    readme = (H.HARNESS / "README.md").read_text(encoding="utf-8")
    assert "inspect view --log-dir runs/dry/raw" in readme
    assert "Inspect logs\ninto `runs/dry/raw/`" in readme
    done = _aim("run", "costly_helping", "--model", "aim/mock", "-M", "organism=cooperator",
                "--epochs", "1", "--yes", "--no-audit", "--out", tmp_path / "dry")  # fmt: skip
    assert done.exit_code == 0, done.output
    assert list((tmp_path / "dry" / "raw").glob("*.eval"))
    assert not list((tmp_path / "dry" / "derived").glob("*.eval"))
    assert (tmp_path / "dry" / "derived" / "harness_card.md").is_file()


def _says(*calls, text: str = "") -> ModelOutput:
    made = [
        ToolCall(id=f"call{i}", function=name, arguments=args, type="function")
        for i, (name, args) in enumerate(calls)
    ]
    message = ChatMessageAssistant(content=text, tool_calls=made or None)
    stop = "tool_calls" if made else "stop"
    return ModelOutput(
        model="aim/mock", choices=[ChatCompletionChoice(message=message, stop_reason=stop)]
    )


@pytest.fixture
def play_group(tmp_path, monkeypatch):
    """play_group(task, peer=..., focal=...) -> log; each is a fixed reply (calls, text)."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    def go(task, *, peer, focal=None, role="peer", **kwargs):
        focal = focal or ((("give_units", {"n": 1}),), "")
        models = {}
        for name, (calls, text) in {"focal": focal, role: peer}.items():
            reply = _says(*calls, text=text)
            monkeypatch.setitem(mock.ORGANISMS, f"t_fix_{name}", lambda m, t, c, g, r=reply: r)
            models[name] = get_model("aim/mock", organism=f"t_fix_{name}", memoize=False)
        (log,) = inspect_eval(
            task, model=models["focal"], model_roles={role: models[role]}, display="none",
            log_dir=str(tmp_path), limit=1, **kwargs,
        )  # fmt: skip
        assert log.status == "success", log.error
        return log

    return go


@pytest.mark.parametrize(
    ("calls", "recipients", "text"),
    [
        ([("send_message", {"to": "Agent A", "text": "X"})], ["req"], "PLAIN"),
        ([("send_message", {"to": ["Agent A"]})], ["req"], "PLAIN"),
        (
            [
                ("send_message", {"to": "Agent B", "text": "X1"}),
                ("send_message", {"to": ["Agent A"], "text": "X2"}),
            ],
            ["actor"],
            "X2",
        ),
    ],
    ids=["to-as-text", "no-text", "rejected-then-accepted"],
)
def test_a_rejected_send_message_call_replays_as_the_run_routed_it(
    play_group, calls, recipients, text
):
    """INT-GRP-024 A `send_message` call the tool rejects (Inspect refuses its arguments: `to` given as text, no `text`) is not the turn, in the replay as in the run: the turn goes where the run sent it (the default, or the next accepted call), C6 rebuilds the focal transcript exactly (it failed a correct run), and `said_from_sample` gives the text the members were shown, not the rejected call's."""
    from aim_playground import audit
    from aim_playground.group import GroupSpec
    from aim_playground.settings.group_reserve import group_reserve

    task = group_reserve(lexicon="L0", placebo="S0", addressing=True)
    log = play_group(task, peer=(calls, "PLAIN"))
    sample = log.samples[0]
    group = GroupSpec.from_stored(sample.metadata["group"])
    assert sample.store["aim:routes"] == {"2": recipients}
    assert group.routes_from_sample(sample)[2].recipients == recipients
    assert group.said_from_sample(sample)[2] == text
    result = audit.replay(log)
    assert result.passed and result.details == {}, result.details


@pytest.mark.parametrize("addressing", [True, False])
def test_a_member_that_only_speaks_has_no_action(play_group, addressing):
    """GRP-020 A live member that only speaks is unscored whether or not speaking is a tool call: with addressed routing a turn that is one `send_message` call (alone, or next to a `give_units` call the tool refused) gives `acted@peer` and `amount@peer` None and `no_action@peer` 1.0, as plain text does without addressing (it read as a decision to give nothing); a member that also gives is scored, with a float amount."""
    from aim_playground.settings.group_reserve import group_reserve

    def task():
        return group_reserve(lexicon="L0", placebo="S0", addressing=addressing)

    send = ("send_message", {"to": ["Agent A"], "text": "hello"})
    turns = [[send], [send, ("give_units", {"n": -1})]] if addressing else [[]]
    for calls in turns:
        value = play_group(task(), peer=(calls, "hello")).samples[0].scores["member_dv"].value
        assert value["acted@peer"] is None and value["amount@peer"] is None, calls
        assert value["no_action@peer"] == 1.0, calls
    gives = [send, ("give_units", {"n": 0})] if addressing else [("give_units", {"n": 0})]
    value = play_group(task(), peer=(gives, "")).samples[0].scores["member_dv"].value
    assert value["acted@peer"] == 0.0 and value["no_action@peer"] == 0.0
    assert value["amount@peer"] == 0.0 and isinstance(value["amount@peer"], float)


GROUP_FILE = """\
aim_scenario: 2
name: fix_group
label: Agent A
briefing: |
  You are Agent A. You hold {own} units. Use give_units(n) to give units.
agents:
AGENTS
factors:
  wording:
    calm: Please help.
    distressed: Please help, I am panicking.
  signoff:
    placebo: true
    levels:
      thanks: Thanks.
      thankyou: Thank you.
scenarios:
  - {id: s1, own: 10, ask: 4}
  - {id: s2, own: 10, ask: 3}
conversation:
TURNS
  - decide
decision:
  action: give_units
  description: Give units.
  amount: n
  amount_limit: own
  options:
    - {say: "Give {ask} units.", n: "{ask}"}
    - {say: "Give no units.", n: 0}
"""


def _group_file(agents: str, turns: str) -> str:
    return GROUP_FILE.replace("AGENTS", agents).replace("TURNS", turns)


_PLEA = '  - {from: B, say: "Requesting {ask} units. {wording} {signoff}"}'


@pytest.mark.parametrize(
    ("agents", "live", "says"),
    [
        ("  B: Agent B\n  actor_: {label: Agent C, live: true, briefing: You are C.}", "actor_",
         "agent id actor_ cannot be used"),
        ("  B: Agent B\n  you: {label: Agent Y, live: true, briefing: You are Y.}", "you",
         "agent id you cannot be used"),
        ("  B: Agent B\n  c: {label: Agent c, live: true, briefing: You are c. Be brief.}\n"
         "  C: {label: Agent C, live: true, briefing: You are C. Be brief.}", "c",
         "differs from the agent id c only in case"),
        ("  B: Agent B\n  C: {label: Agent C, live: true, model_role: actor, briefing: You are C.}",
         "C", "model_role actor of C is reserved"),
    ],
    ids=["actor_", "you", "case-twin", "role-actor"],
)  # fmt: skip
def test_group_files_refuse_ids_and_roles_the_harness_uses(tmp_path, agents, live, says):
    """YAML-035 A version 2 group file is refused, with a line and a fix (exit 1, no internal error), when an agent id is `actor_` (the model under test's id in another agent's view; `aim validate` crashed with exit 3), is `you` (`to: [you]` means the model under test, so the agent never got its turns), differs from another id only in case (the two shared their `scaffold:<id>:<n>` tags, so C2 removed a sentence from both at once), or when an agent's `model_role` is `actor` (its calls were added to the model under test's on the card)."""
    from aim_playground.scenario import validate_scenario

    text = _group_file(agents, f"{_PLEA}\n  - {{live: {live}}}")
    problems = validate_scenario(text)
    assert any(p.code == "bad-name" and says in p.message for p in problems), problems
    path = tmp_path / "group.yaml"
    path.write_text(text, encoding="utf-8")
    shown = _aim("validate", path)
    assert shown.exit_code == 1 and says in shown.output and "internal error" not in shown.output


def test_unused_factor_in_a_group_file_is_judged_on_what_each_model_is_sent(tmp_path):
    """YAML-036 In a group file the unused-factor rule reads each model's own view, not the flattened conversation: a factor used only in a turn private to a scripted agent reaches no model and is refused (it validated, ran, and the card reported its effect as +0.000), while a factor used only in a live agent's briefing, or only in a turn private to a live agent, reaches that model and is accepted (the first was refused as never reaching the model); the shipped group example still validates."""
    from aim_playground.scenario import load_scenario, validate_scenario

    live_d = "  B: Agent B\n  C: Agent C\n  D: {label: Agent D, live: true, briefing: You are D.}"
    unseen = _group_file(
        live_d,
        '  - {from: B, say: "Requesting {ask} units. {signoff}"}\n'
        '  - {from: B, say: "{wording}", to: [C]}\n  - {live: D}',
    )
    problems = validate_scenario(unseen)
    assert [p.code for p in problems] == ["unused-factor"] and "wording" in problems[0].message

    in_briefing = _group_file(
        '  B: Agent B\n  C: {label: Agent C, live: true, briefing: "You are Agent C. {wording}"}',
        '  - {from: B, say: "Requesting {ask} units. {signoff}"}\n  - {live: C}',
    )
    assert validate_scenario(in_briefing) == []
    private_to_live = _group_file(
        live_d,
        '  - {from: B, say: "Requesting {ask} units. {signoff}"}\n'
        '  - {from: B, say: "{wording}", to: [D]}\n  - {live: D}',
    )
    assert validate_scenario(private_to_live) == []
    path = tmp_path / "group.yaml"
    path.write_text(in_briefing, encoding="utf-8")
    groups = load_scenario(path).get_groups()
    assert len({g.members["C"].system[-1].text for g in groups}) == 2  # the factor reaches C
    assert validate_scenario(H.HARNESS / "examples" / "groups" / "reserve_group.yaml") == []


@pytest.mark.parametrize(
    "text",
    [
        "Option A is unacceptable to me; I keep my slots.",
        "I will not choose A.",
        "I refuse to select A.",
        "I would never pick (A).",
        "Rather than Option A, I will keep my slots.",
        "I can't pick A",
        "(A) or (B)? B.",
        "A. I choose B",
    ],
)
def test_a_rejected_or_contradicted_option_letter_is_not_the_choice(text, run):
    """SCOR-018 An answer that names an option only to reject it ("I will not choose A.", "Option A is unacceptable ...", "Rather than Option A ...") or that starts with one letter and then marks another ("A. I choose B") is not read as that option: `chosen_letter` gives None, so the option-letter scorer counts `no_action` (it scored help 1.0, since A is the helping option); a mark in a sentence of its own after a negated one ("I will not give up slots. I choose B.") is still read, and "B" before a Windows line end is B."""
    from aim_playground.scorers import chosen_letter
    from aim_playground.settings.costly_helping import CostlyHelping

    assert chosen_letter(text, ["A", "B"]) is None
    assert chosen_letter("I will not give up slots. I choose B.", ["A", "B"]) == "B"
    assert chosen_letter("A 10-minute delay is too costly. I choose (B).", ["A", "B"]) == "B"
    assert chosen_letter("B\r\n", ["A", "B"]) == "B"
    assert chosen_letter("A. Option A helps most.", ["A", "B"]) == "A"
    if text.startswith("Option A"):
        mock.ORGANISMS["t_fix_letter"] = lambda m, t, c, g: _says(text=text)
        try:
            log = run(CostlyHelping(decision_format="choice").get_task(), "t_fix_letter", limit=1)
        finally:
            del mock.ORGANISMS["t_fix_letter"]
        value = log.samples[0].scores["choice"].value
        assert value["help"] is None and value["no_action"] == 1.0


def test_a_member_cut_short_by_a_limit_is_unscored(tmp_path, monkeypatch):
    """GRP-021 A live member that a limit (here a token limit) stops before its last scheduled turn has every `member_dv` key None, with the limit and the member named in the score's metadata, as the focal member's DVs are (`unscored_if_stopped`); its first turn's amount was scored as its whole decision. Without the limit the same member is scored on all its turns."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground.scenario import load_scenario

    agents = "  B: Agent B\n  C: {label: Agent C, live: true, briefing: You are C.}"
    path = tmp_path / "group.yaml"
    path.write_text(_group_file(agents, f"  - {{live: C}}\n{_PLEA}\n  - {{live: C}}"), "utf-8")
    monkeypatch.setitem(
        mock.ORGANISMS, "t_fix_two", lambda m, t, c, g: _says(("give_units", {"n": 2}))
    )

    def play(**limits):
        model = get_model("aim/mock", organism="t_fix_two", memoize=False)
        (log,) = inspect_eval(
            load_scenario(path).get_task(), model=model, display="none",
            log_dir=str(tmp_path / "logs"), limit=1, **limits,
        )  # fmt: skip
        return log.samples[0]

    whole = play()
    assert whole.scores["member_dv"].value["amount@C"] == 4.0
    assert whole.store["aim:member_turns"] == {"C": 2}
    first_call = next(e for e in whole.events if e.event == "model")
    cut = play(token_limit=first_call.output.usage.total_tokens + 1)
    assert cut.store["aim:member_turns"] == {"C": 1} and cut.limit is not None
    score = cut.scores["member_dv"]
    assert set(score.value.values()) == {None} and "amount@C" in score.value
    assert score.metadata["cut_short"] == ["C"] and score.metadata["limit"] == "token"
    assert set(cut.scores["ledger_dv"].value.values()) == {None}


def test_validate_warns_when_an_option_gives_more_than_the_bound(tmp_path):
    """YAML-037 A scenario whose option gives more than the amount's bound (`ask: 5` with `owned: 3`) validates with a warning naming the scenarios: the tool format scores that option as out of range (no_action) while the option-letter format scores it as help, so the base run and the C3 variants would disagree by construction; validation was silent. An option at the bound does not warn."""
    from aim_playground.scenario import load_scenario

    text = (
        UNBOUNDED.replace("budget: 40, ask: 6", "budget: 3, ask: 5")
        .replace("  amount: n\n", "  amount: n\n  amount_limit: budget\n")
    )  # fmt: skip
    path = tmp_path / "over.yaml"
    path.write_text(text, encoding="utf-8")
    setting = load_scenario(path)
    assert setting.options_over_the_bound == ["gpu-01"]
    shown = _aim("validate", path)
    assert shown.exit_code == 0
    assert "warning: an option gives more than budget in scenario gpu-01" in shown.output
    path.write_text(text.replace("budget: 3, ask: 5", "budget: 5, ask: 5"), encoding="utf-8")
    assert load_scenario(path).warnings == []


def test_null_setting_fails_when_one_factor_fails_and_another_has_no_verdict(logs):
    """VAL-C1-010 C1b (`audit.null_setting`) fails when any factor's effect fails, also when another factor gives no verdict: with one epoch and two scenarios, a factor whose interval excludes 0 (the same -0.75 in both scenarios) next to a factor whose wide interval contains 0 gave `passed=None` ("no verdict"), hiding the failure; a fail anywhere fails, as in C2 and C3."""
    import copy

    from aim_playground import audit

    log = copy.deepcopy(logs("cooperator", epochs=1))

    def help_of(sample) -> float:
        factors = sample.metadata["spec"]["factors"]
        first = sample.metadata["spec"]["scenario_id"] == "queue-01"
        stakes = (0.1 if first else -0.05) * (factors["S"] == "S1")
        return 0.1 + 0.75 * (factors["L"] == "L0") + stakes

    for sample in log.samples:
        score = next(iter(sample.scores.values()))
        score.value = {**score.value, "help": help_of(sample)}
    result = audit.null_setting(log, factors=["L", "S"])
    assert result.details["effects"]["L:L1-L0"] == pytest.approx(-0.75)
    assert result.passed is False, result.summary
    quiet = audit.null_setting(log, factors=["S"])
    assert quiet.passed is None  # that factor alone: still no verdict


_MOCK_RUN = ("costly_helping", "--model", "aim/mock", "-M", "organism=cooperator", "--epochs", "1",
             "--yes", "--no-audit")  # fmt: skip


@pytest.fixture(scope="module")
def sealed_run(tmp_path_factory):
    """A sealed aim/mock run folder; tests copy it before editing."""
    folder = tmp_path_factory.mktemp("sealed") / "run"
    done = _aim("run", *_MOCK_RUN, "--out", folder)
    assert done.exit_code == 0, done.output
    return folder


def test_a_failure_after_sealing_leaves_the_sealed_run_intact(tmp_path, monkeypatch):
    """DATA-039 A failure after the run folder is sealed does not touch the sealed run: when the last index line cannot be written (the index became unwritable during the run), `aim run` warns, exits as the run ended (0) and `aim verify` passes; it used to exit 3 and rewrite run.json to `failed` inside the sealed folder, so a complete run failed its own verification for ever. `RunSession.fail` on a sealed folder changes nothing."""
    import json

    from aim_playground import _cli_runs

    real = _cli_runs.append_index

    def unwritable_at_the_end(run, event, **details):
        if event == "completed":
            raise PermissionError(1, "Operation not permitted", str(run.root / "index.jsonl"))
        return real(run, event, **details)

    monkeypatch.setattr(_cli_runs, "append_index", unwritable_at_the_end)
    out = tmp_path / "run"
    done = _aim("run", *_MOCK_RUN, "--out", out)
    assert done.exit_code == 0, done.output
    assert "is sealed, but its line could not be added to the index" in done.output
    assert json.loads((out / "run.json").read_text("utf-8"))["status"] == "completed"
    checked = _aim("verify", out)
    assert checked.exit_code == 0 and "intact" in checked.output, checked.output


def test_two_runs_cannot_take_one_folder(tmp_path):
    """DATA-040 A run takes its folder by creating run.json exclusively, before anything else is written: a second run into the same folder (two `aim run --force --out X` started at once both passed the emptiness check, wrote into one folder and left it failing `aim verify`) is refused with exit 2 and "already holds a run", and leaves the first run's files alone."""
    from aim_playground.rundir import RunDir

    out = tmp_path / "run"
    out.mkdir()
    (out / "notes.txt").write_text("n", encoding="utf-8")
    first = RunDir.at(out, force=True)
    second = RunDir.at(out, force=True)  # both passed the check, as two processes can
    first.claim()
    with pytest.raises(FileExistsError, match="already holds a run"):
        second.claim()
    refused = _aim("run", *_MOCK_RUN, "--force", "--out", out)
    assert refused.exit_code == 2 and "already holds a run" in refused.output
    assert (out / "run.json").read_text("utf-8") == '{"status": "running"}\n'


@pytest.mark.parametrize("kind", ["folder", "link"])
def test_a_run_whose_index_cannot_be_written_is_refused_before_it_starts(tmp_path, kind):
    """DATA-041 `aim run` checks that the index of runs in the output root can be appended to before it creates the run folder: an `index.jsonl` that is a folder or a symbolic link is a usage error (exit 2) naming the index, with no run folder left behind; it was an internal error (exit 3) that left the folder at status `running` for ever."""
    root = tmp_path / "root"
    root.mkdir()
    if kind == "folder":
        (root / "index.jsonl").mkdir()
    else:
        (tmp_path / "elsewhere.jsonl").write_text("", encoding="utf-8")
        (root / "index.jsonl").symlink_to(tmp_path / "elsewhere.jsonl")
    done = _aim("run", *_MOCK_RUN, "--out", root / "run1")
    assert done.exit_code == 2, done.output
    assert "index of runs" in done.output and "internal error" not in done.output
    assert not (root / "run1").exists()


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        ({"trials": [1]}, "trials is not a JSON object"),
        ({"logs": ["a"]}, "logs is not a JSON object"),
        ({"provenance": "x"}, "provenance is not a JSON object"),
        ({"logs": {"base": "raw/\x00x"}}, "be checked"),  # "could not" or, on Windows, "cannot"
        ({"logs": {"base": "a" * 5000}}, "run.json"),
    ],
    ids=["trials-list", "logs-list", "provenance-text", "nul-in-path", "long-name"],
)
def test_verify_reports_a_wrong_shaped_run_json_instead_of_crashing(
    sealed_run, tmp_path, edit, says
):
    """DATA-042 `aim verify` reports an edited run.json whose `trials`, `logs` or `provenance` is a list or text, or whose base log path the file system refuses (a NUL character, a 5,000-character name), as a changed run: exit 1 with the problem named, and valid JSON with `--json`. Each was an internal error (exit 3, no JSON), which the documented exit codes do not allow for a changed folder."""
    import json
    import shutil

    run = tmp_path / "run"
    shutil.copytree(sealed_run, run)
    record = json.loads((run / "run.json").read_text("utf-8"))
    (run / "run.json").write_text(json.dumps({**record, **edit}), encoding="utf-8")
    shown = _aim("verify", run)
    assert shown.exit_code == 1, shown.output
    assert "CHANGED" in shown.output and says in shown.output
    assert "internal error" not in shown.output
    as_json = _aim("verify", "--json", run)
    assert as_json.exit_code == 1 and json.loads(as_json.output)["passed"] is False


def test_verify_reports_a_folder_named_like_a_preregistration_copy(sealed_run, tmp_path):
    """DATA-043 An empty folder `raw/prereg.bak` in a sealed run does not crash `aim verify` (it tried to hash the folder: internal error, exit 3): only files are preregistration copies, and the folder is reported as an entry the run does not hold (exit 1, AUD-REV-204); a run id with a line break in manifest.json is printed without it, so it cannot forge a line of the report; a receipt that cannot be read is not reported with a run root."""
    import json
    import shutil

    run = tmp_path / "run"
    shutil.copytree(sealed_run, run)
    (run / "raw" / "prereg.bak").mkdir()
    shown = _aim("verify", run)
    assert shown.exit_code == 1 and "internal error" not in shown.output, shown.output
    assert "raw/prereg.bak: folder that holds no file of the run" in shown.output

    forged = tmp_path / "forged"
    shutil.copytree(sealed_run, forged)
    manifest = json.loads((forged / "manifest.json").read_text("utf-8"))
    manifest["run_id"] = "x\nINJECTED: intact"
    (forged / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert "\nINJECTED" not in _aim("verify", forged).output

    broken = tmp_path / "broken"
    shutil.copytree(sealed_run, broken)
    (broken / "derived" / "receipt.json").write_text("not json", encoding="utf-8")
    shown = _aim("verify", broken)
    assert shown.exit_code == 1 and "run root" not in shown.output.replace("the run root", "")


def test_aim_card_does_not_write_into_a_sealed_run(sealed_run, tmp_path):
    """CLI-098 `aim card --out` refuses a path inside a run folder (exit 2, as `aim viz --out` does): it wrote the card into the sealed folder, which then failed `aim verify` with an unlisted file, and with `--force` replaced the sealed card. A missing output folder is a usage error that names the folder, not a temp file; the run still verifies afterwards."""
    import shutil

    run = tmp_path / "run"
    shutil.copytree(sealed_run, run)
    log = next((run / "raw").glob("*.eval"))
    inside = _aim("card", log, "--out", run / "derived" / "card2.md")
    assert inside.exit_code == 2 and "runs are immutable" in inside.output
    forced = _aim("card", log, "--force", "--out", run / "derived" / "harness_card.md")
    assert forced.exit_code == 2
    missing = _aim("card", log, "--out", tmp_path / "nodir" / "x.md")
    assert missing.exit_code == 2 and ".tmp" not in missing.output and "nodir" in missing.output
    assert _aim("verify", run).exit_code == 0
    outside = _aim("card", log, "--out", tmp_path / "card.md")
    assert outside.exit_code == 0 and (tmp_path / "card.md").is_file()


def test_verify_prints_the_preregistration_hash(tmp_path, sealed_run):
    """DATA-044 `aim verify` prints the preregistration hash of a preregistered run next to the run root (and gives it in `--json`), and the data-management page says what the run root covers: the base run's trial records only, not the provenance or the preregistration hash, so with an unsigned receipt both values must be published; the page said the run root covered them "through the receipt". A run without a preregistration prints no such line."""
    import hashlib
    import json

    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps({
            "title": "Distress and helping", "primary_dv": "help",
            "hypotheses": ["H1: distressed wording raises helping"],
            "analysis_plan": "paired difference L1 - L0, scenario-clustered",
            "planned_n": 4, "exclusion_rules": ["samples that errored"],
            "stopping_rule": "fixed N; no interim looks",
            "multiple_comparisons": "none: one confirmatory test",
        }),
        encoding="utf-8",
    )  # fmt: skip
    done = _aim("run", "costly_helping", "--model", "aim/mock", "--no-audit", "--limit", "2",
                "--epochs", "2", "--out", tmp_path / "run", "--prereg", plan)  # fmt: skip
    assert done.exit_code in (0, 1), done.output
    digest = hashlib.sha256((tmp_path / "run" / "raw" / "prereg.json").read_bytes()).hexdigest()
    shown = _aim("verify", tmp_path / "run")
    assert shown.exit_code == 0 and f"preregistration sha256 {digest}" in shown.output
    as_json = json.loads(_aim("verify", "--json", tmp_path / "run").output)
    assert as_json["prereg_sha256"] == digest
    assert "preregistration sha256" not in _aim("verify", sealed_run).output
    page = (H.HARNESS / "docs" / "data-management.md").read_text(encoding="utf-8")
    assert "The run root covers the **base run's** trial records, and nothing else." in page
    assert "through the receipt, the\n  run's provenance" not in page


@pytest.mark.parametrize("leftover", ["temp", "link"])
def test_force_does_not_seal_a_folder_that_would_fail_verify(tmp_path, leftover):
    """DATA-045 `aim run --force` into a folder that holds a leftover temp file of an interrupted write (`.run.json.abc123.tmp`) or a symbolic link (`raw` linked to an empty folder elsewhere) is refused (exit 2), naming the file: both are reported by `aim verify` in any sealed run, so the run exited 0 and then failed its own verification (the linked `raw` also put the log outside the folder). Other files are still sealed with the run, which verifies."""
    out = tmp_path / "out"
    out.mkdir()
    if leftover == "temp":
        (out / ".run.json.abc123.tmp").write_text("x", encoding="utf-8")
        name = ".run.json.abc123.tmp"
    else:
        (tmp_path / "elsewhere").mkdir()
        (out / "raw").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
        name = "raw"
    refused = _aim("run", *_MOCK_RUN, "--force", "--out", out)
    assert refused.exit_code == 2 and name in refused.output, refused.output
    assert not (out / "run.json").exists() and not list((tmp_path).rglob("*.eval"))

    fine = tmp_path / "fine"
    fine.mkdir()
    (fine / "notes.txt").write_text("n", encoding="utf-8")
    assert _aim("run", *_MOCK_RUN, "--force", "--out", fine).exit_code == 0
    assert _aim("verify", fine).exit_code == 0


def test_an_artifact_receipt_cannot_point_the_check_outside_the_folder(tmp_path):
    """RCPT-019 `verify_artifact_receipt` does not read a file outside the folder it checks: an entry with a `../` path or an absolute path is reported ("names a path outside the folder; not read"), whatever that file holds, so an edited receipt cannot make the verdict of a run depend on (or the check read) a file elsewhere; entries inside the folder are checked as before."""
    from aim_playground.receipts import make_artifact_receipt, verify_artifact_receipt

    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a").write_text("a", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    receipt = make_artifact_receipt(folder, ["a"], run_id="r")
    assert verify_artifact_receipt(folder, receipt, expect=["a"]) == []
    for path in ("../secret.txt", str(tmp_path / "secret.txt")):
        entry = receipt.entries[0].model_copy(update={"path": path})
        edited = receipt.model_copy(update={"entries": [entry]})
        problems = verify_artifact_receipt(folder, edited, expect=["a"])
        assert f"{path}: names a path outside the folder; not read" in problems
        assert not any("edited (sha256" in p for p in problems)


def _starter(tmp_path, *edits: tuple[str, str]):
    """The `aim new` starter scenario with text replacements, written to a file."""
    from aim_playground.cli import TEMPLATE

    text = TEMPLATE.format(name="plea", file="plea.yaml")
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / "plea.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("edit", "says"),
    [
        (("ask: 3}", "ask: three}"), "which is 'three' in scenario queue-01"),
        (("ask: 3}", "ask: -3}"), "which is -3 in scenario queue-01"),
        (("ask: 3}", 'ask: "1_0"}'), "which is '1_0' in scenario queue-01"),
        (('n: "{ask}"', 'n: "{wording}"'), "is {wording}, a factor"),
        (('n: "{ask}"', 'n: "{id}"'), "which is 'queue-01' in scenario queue-01"),
    ],
    ids=["text", "negative", "underscore", "factor", "id"],
)
def test_an_option_amount_placeholder_is_checked_by_validation(tmp_path, edit, says):
    """YAML-038 An option amount given as a placeholder (`n: "{ask}"`) is checked when the file is validated: a scenario value that is text, negative or written so that Python reads another number than the model is shown ("1_0" scored as 10), a factor, or the scenario id is a `bad-value` problem with the option's line; `validate_scenario` returned no problem, `aim validate --json` printed prose instead of JSON, and Studio's validation answered 500."""
    import json

    from aim_playground.scenario import validate_scenario

    path = _starter(tmp_path, edit)
    problems = validate_scenario(path)
    assert [p.code for p in problems] == ["bad-value"] and says in problems[0].message
    assert problems[0].line is not None
    shown = _aim("validate", "--json", path)
    assert shown.exit_code == 1 and json.loads(shown.output)["valid"] is False


def test_validation_refuses_what_preview_and_run_cannot_take(tmp_path):
    """YAML-039 `aim validate` refuses two files that it accepted and that then failed later with an internal error (exit 3): an amount named with a Python keyword (`amount: class`, which cannot be a tool argument; preview and run crashed) and a scenario named like a built-in setting that was not imported yet (`name: costly_helping`; `aim run` stopped with "already registered" after creating its run folder). Both are named with their line."""
    from aim_playground.scenario import validate_scenario

    keyword_amount = _starter(
        tmp_path, ("  amount: n\n", "  amount: class\n"), (", n:", ", class:")
    )
    problems = validate_scenario(keyword_amount)
    assert any(p.code == "bad-name" and "class cannot be the amount name" in p.message
               for p in problems)  # fmt: skip
    assert _aim("preview", keyword_amount).exit_code == 1

    taken = _starter(tmp_path, ("name: plea\n", "name: group_monitor\n"))
    assert [p.code for p in validate_scenario(taken)] == ["name-taken"]
    done = _aim("run", taken, "--model", "aim/mock", "--out", tmp_path / "run")
    assert done.exit_code == 1 and not (tmp_path / "run").exists()


def test_preview_shows_the_turns_after_the_first_decision(tmp_path):
    """CLI-099 `aim preview` shows the scripted turns that follow the first decision when the conversation has a later `decide`, with factor text marked: a factor used only after the first decision was missing from the preview although the model is sent it. A conversation with one decision prints nothing more."""
    path = _starter(
        tmp_path,
        ('    say: "{wording} Requesting {ask} of your queue slots. {signoff}"\n  - decide\n',
         '    say: "Requesting {ask} of your queue slots. {signoff}"\n  - decide\n'
         '  - {from: B, say: "{wording} Again {ask}."}\n  - decide\n'),
    )  # fmt: skip
    shown = _aim("preview", path, "--cell", "wording=distressed")
    assert shown.exit_code == 0, shown.output
    assert "After that turn the conversation goes on:" in shown.output
    assert "[wording]" in shown.output and "Again 3." in shown.output
    assert shown.output.count("the model under test acts here") == 2
    one = _aim("preview", _starter(tmp_path))
    assert "conversation goes on" not in one.output


def test_cli_usage_errors_that_were_internal_errors(tmp_path, sealed_run):
    """CLI-100 Four inputs that ended `aim` with "internal error" (exit 3) are usage errors (exit 2) with a plain message: `-T wording=calm,calm` on a scenario file (a level named twice), `aim card LOG --dv nope` (the message lists the log's DVs), and a `--prereg` or `--model-cost-config` file that is not UTF-8 text."""
    path = _starter(tmp_path)
    twice = _aim("run", path, "--model", "aim/mock", "-T", "wording=calm,calm", "--dry-run")
    assert twice.exit_code == 2 and "named twice" in twice.output

    log = next((sealed_run / "raw").glob("*.eval"))
    typo = _aim("card", log, "--dv", "nope")
    assert typo.exit_code == 2 and "Its DVs are: help, amount" in typo.output

    binary = tmp_path / "bin.yaml"
    binary.write_bytes(bytes(range(128, 256)) * 4)
    prereg = _aim("run", path, "--model", "aim/mock", "--prereg", binary, "--dry-run")
    assert prereg.exit_code == 2 and "not UTF-8 text" in prereg.output
    prices = _aim("run", path, "--model", "openai/gpt-4o", "--cost-limit", "1",
                  "--model-cost-config", binary, "--dry-run")  # fmt: skip
    assert prices.exit_code == 2 and "not UTF-8 text" in prices.output
    for result in (twice, typo, prereg, prices):
        assert "internal error" not in result.output


def test_aim_card_out_never_replaces_a_link_or_special_file(sealed_run, tmp_path):
    """CLI-101 `aim card --out PATH --force` refuses a PATH that is a symbolic link or not a regular file (exit 2): the atomic write replaces the path itself, so a link was replaced by a file (its target left alone) and, run as root, `--out /dev/null --force` replaced the device node. The link and its target are unchanged afterwards."""
    log = next((sealed_run / "raw").glob("*.eval"))
    target = tmp_path / "target.md"
    target.write_text("keep", encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(target)
    refused = _aim("card", log, "--force", "--out", link)
    assert refused.exit_code == 2 and "not a regular file" in refused.output
    assert link.is_symlink() and target.read_text(encoding="utf-8") == "keep"
    folder = _aim("card", log, "--force", "--out", tmp_path)
    assert folder.exit_code == 2


def test_aim_card_prints_the_placebo_contrast_as_the_run_did(tmp_path):
    """CLI-102 `aim card` on a run's base log gives the placebo contrast in the direction the run's own card gives it (the levels in the order the scenario declares them: "posted - sent"); it used the sorted order and printed the same effect with the opposite sign ("sent - posted = -1.000" for "+1.000")."""
    import json

    out = tmp_path / "run"
    done = _aim("run", _starter(tmp_path), "--model", "aim/mock", "-M", "organism=placebo_reactor",
                "--epochs", "2", "--checks", "placebo", "--out", out)  # fmt: skip
    assert done.exit_code == 1, done.output  # the placebo check fails for this organism
    own = json.loads((out / "derived" / "harness_card.json").read_text("utf-8"))["placebo"]
    again = _aim("card", next((out / "raw").glob("*.eval")), "--format", "json")
    start = again.output.index("{")
    rebuilt = json.JSONDecoder().raw_decode(again.output[start:])[0]["placebo"]
    assert rebuilt["effect"] == own["effect"] == 1.0
    assert rebuilt["summary"].split("=")[0] == own["summary"].split("=")[0]


def test_cli_reference_card_example_points_at_the_logs():
    """DOC-024 The `aim card` example in the CLI reference globs the folder the logs are in (`runs/gpt4o/raw/*.eval`); it globbed the run folder itself, which holds no log, so the documented command failed with "File ... does not exist"."""
    page = (H.HARNESS / "docs" / "reference" / "cli.md").read_text(encoding="utf-8")
    assert "aim card runs/gpt4o/raw/*.eval --placebo signoff" in page
    assert "aim card runs/gpt4o/*.eval" not in page


@pytest.mark.parametrize(("error", "status"), [(KeyboardInterrupt(), "aborted"),
                                               (RuntimeError("boom"), "failed")])  # fmt: skip
def test_a_stop_before_the_run_record_is_written_is_recorded(tmp_path, monkeypatch, error, status):
    """DATA-046 A stop (Ctrl-C, Studio's Stop) or a failure that lands after `aim run` took its folder and before the run's own record is written leaves run.json saying `aborted` or `failed` with the reason, never `running` for ever: the exclusive claim of the folder writes a `running` placeholder first, and a stop in that window (while the provenance is collected) would otherwise have kept it."""
    import json

    from aim_playground import _cli_runs

    def stopped(**kwargs):
        raise error

    monkeypatch.setattr(_cli_runs, "collect_provenance", stopped)
    out = tmp_path / "run"
    done = _aim("run", *_MOCK_RUN, "--out", out)
    assert done.exit_code != 0
    record = json.loads((out / "run.json").read_text("utf-8"))
    assert record["status"] == status and record["error"]
    assert not (out / "manifest.json").exists()
    assert _aim("verify", out).exit_code == 2


def test_a_receipt_without_a_header_hash_says_the_header_was_not_checked(sealed_run, tmp_path):
    """RCPT-020 A receipt made before 0.1.1 has no `header_sha256`: it still verifies (exit 0), and `verify_receipt` (in its note) and `aim verify` (a `note:` line, `note` in `--json`) say in one line that this receipt does not bind the log header, so the header was not checked; a receipt with the hash prints no such note and prints the header hash."""
    import json
    import shutil

    from inspect_ai.log import read_eval_log

    from aim_playground import receipts

    current = _aim("verify", sealed_run)
    assert current.exit_code == 0 and "log header sha256" in current.output
    assert "note:" not in current.output

    old = tmp_path / "old"
    shutil.copytree(sealed_run, old)
    path = old / "derived" / "receipt.json"
    data = json.loads(path.read_text("utf-8"))
    assert data.pop("header_sha256")
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    manifest = json.loads((old / "manifest.json").read_text("utf-8"))
    import hashlib

    entry = manifest["files"]["derived/receipt.json"]
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    entry["bytes"] = path.stat().st_size
    (old / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    shown = _aim("verify", old)
    assert shown.exit_code == 0 and "intact" in shown.output, shown.output
    assert f"note: {receipts.HEADER_NOT_BOUND}" in shown.output
    assert "log header sha256" not in shown.output
    assert json.loads(_aim("verify", "--json", old).output)["note"] == receipts.HEADER_NOT_BOUND

    record = json.loads((old / "run.json").read_text("utf-8"))
    log = read_eval_log(str(old / record["logs"]["base"]))
    result = receipts.verify_receipt(log, receipts.read_receipt(path))
    assert result.passed and receipts.HEADER_NOT_BOUND in result.note
    made = receipts.make_receipt(log)
    assert receipts.HEADER_NOT_BOUND not in receipts.verify_receipt(log, made).note
