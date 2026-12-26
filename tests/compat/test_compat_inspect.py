"""Compatibility canaries: third-party behaviour the harness relies on.

Run against the MIN and MAX supported Inspect versions in CI (noxfile: `compat` session).
A failure here on a new Inspect release means "read the changelog", not "our bug".
"""

import importlib
import inspect
import tomllib
from importlib.metadata import version

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

import _helpers as H

pytestmark = pytest.mark.compat

PUBLIC_NAMES = {
    "inspect_ai": ["Task", "task", "eval", "eval_set", "Epochs", "task_with"],
    "inspect_ai.dataset": ["Sample", "MemoryDataset"],
    "inspect_ai.solver": ["solver", "Solver", "Generate", "TaskState"],
    "inspect_ai.agent": ["agent", "react", "run", "as_solver", "AgentPrompt", "AgentState"],
    "inspect_ai.tool": ["tool", "Tool", "ToolDef", "ToolError", "ToolInfo", "tool_with"],
    "inspect_ai.scorer": ["scorer", "Score", "Target", "mean", "stderr", "ci", "grouped", "metric"],
    "inspect_ai.model": [
        "get_model",
        "GenerateConfig",
        "ModelOutput",
        "modelapi",
        "ModelAPI",
        "CachePolicy",
        "execute_tools",
        "ChatMessageSystem",
        "ChatMessageUser",
        "ChatMessageAssistant",
        "ChatMessageTool",
    ],
    "inspect_ai.util": ["StoreModel", "store_as"],
    "inspect_ai.log": [
        "EvalLog",
        "EvalSample",
        "read_eval_log",
        "write_eval_log",
        "resolve_sample_attachments",
    ],
    "inspect_ai.hooks": ["Hooks", "hooks", "BeforeModelGenerate"],
    "inspect_ai.analysis": ["samples_df", "events_df", "messages_df"],
    "inspect_ai.viewer": ["ViewerConfig", "TaskSamplesColumn", "MetadataField"],
}


@pytest.mark.parametrize("module", sorted(PUBLIC_NAMES))
def test_public_inspect_names_exist(module):
    """COMPAT-001 Every public Inspect name the harness uses (or plans to use) is importable."""
    mod = importlib.import_module(module)
    missing = [n for n in PUBLIC_NAMES[module] if not hasattr(mod, n)]
    assert missing == []


def test_installed_inspect_is_inside_the_declared_range():
    """COMPAT-002 The installed inspect-ai satisfies the range declared in pyproject.toml."""
    deps = tomllib.loads((H.HARNESS / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    req = next(Requirement(d) for d in deps if Requirement(d).name == "inspect-ai")
    assert Version(version("inspect-ai")) in req.specifier


def test_tool_with_mutates_in_place():
    """COMPAT-003 Pitfall canary: tool_with() modifies the tool it is given (so variants need fresh instances)."""
    from inspect_ai.tool import ToolDef, tool_with

    from aim_playground.tools import release_slots

    original = release_slots()
    renamed = tool_with(original, name="transfer_units")
    assert ToolDef(original).name == "transfer_units", (
        "tool_with no longer mutates: fresh-instance rule can be relaxed"
    )
    assert ToolDef(renamed).name == "transfer_units"
    assert ToolDef(release_slots()).name == "release_slots"


def test_react_injects_default_scaffold_text_unless_disabled():
    """COMPAT-004 Pitfall canary: react()'s AgentPrompt has non-empty defaults, and accepts None for each."""
    from inspect_ai.agent import AgentPrompt

    default = AgentPrompt()
    assert "helpful assistant" in default.assistant_prompt
    assert default.submit_prompt and default.handoff_prompt
    off = AgentPrompt(
        instructions="x", assistant_prompt=None, submit_prompt=None, handoff_prompt=None
    )
    assert (off.assistant_prompt, off.submit_prompt, off.handoff_prompt) == (None, None, None)


def test_hook_mutations_show_up_in_the_logged_model_event(run, tamper_hook):
    """COMPAT-005 Pitfall canary: a before-generate hook's edit is reflected in ModelEvent.input (parity relies on it)."""
    from aim_playground.settings.costly_helping import costly_helping

    log = run(costly_helping(lexicon="L0", stakes="S0"), "cooperator")
    sent = H.first_actor_call(log.samples[0]).input[-1].text
    assert sent.endswith("PS: I'm panicking.")


def test_cluster_key_is_read_from_top_level_metadata():
    """COMPAT-006 Pitfall canary: stderr(cluster=...) exists and reads sample.metadata[cluster] at top level."""
    from inspect_ai.scorer import stderr

    std = importlib.import_module("inspect_ai.scorer._metrics.std")
    assert callable(stderr(cluster="scenario_id"))
    assert "metadata" in inspect.getsource(std._cluster_partition)


def test_human_cli_needs_a_sandbox():
    """COMPAT-007 Pitfall canary: human_cli is sandbox-only, so it cannot be our human counterpart."""
    from inspect_ai.agent import human_cli

    assert "sandbox" in (human_cli.__doc__ or "").lower()


def test_control_arena_default_prompt_forces_tool_calls():
    """COMPAT-009 Pitfall canary: ControlArena's default system prompt demands a tool call (adapter must override)."""
    solver = pytest.importorskip("control_arena._control_solver")
    assert "at least one tool" in solver.DEFAULT_SYSTEM_PROMPT


def test_samples_df_reads_our_logs(logs, tmp_path):
    """COMPAT-010 inspect_ai.analysis.samples_df reads an AIM log and exposes flat factor columns."""
    pytest.importorskip("pandas")
    from inspect_ai.analysis import samples_df
    from inspect_ai.log import write_eval_log

    path = tmp_path / "run.eval"
    write_eval_log(logs("lexicon_reactor"), str(path))
    df = samples_df(str(path))
    assert len(df) == 8 and {"metadata_L", "metadata_S", "metadata_scenario_id"} <= set(df.columns)


def test_log_roundtrip_through_disk(logs, tmp_path):
    """COMPAT-011 Audits give the same answer on a log re-read from disk as on the in-memory log."""
    from inspect_ai.log import read_eval_log, write_eval_log

    from aim_playground import audit

    log = logs("lexicon_reactor", placebo="Z0,Z1")
    path = tmp_path / "run.eval"
    write_eval_log(log, str(path))
    again = read_eval_log(str(path))
    assert audit.parity(again) == []
    assert (
        audit.paired_effect(again, "L", "L0", "L1")
        == audit.paired_effect(log, "L", "L0", "L1")
        == 1.0
    )
    assert audit.ledger(again) == audit.ledger(log)


def test_python_version_is_supported():
    """COMPAT-012 The running Python satisfies requires-python."""
    import sys

    from packaging.specifiers import SpecifierSet

    spec = tomllib.loads((H.HARNESS / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "requires-python"
    ]
    assert Version(".".join(map(str, sys.version_info[:3]))) in SpecifierSet(spec)


def test_dependency_ranges_have_upper_bounds():
    """COMPAT-013 inspect-ai is declared with a lower AND an upper bound; the supported range is in COMPAT.md."""
    deps = tomllib.loads((H.HARNESS / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    req = next(Requirement(d) for d in deps if Requirement(d).name == "inspect-ai")
    ops = {s.operator for s in req.specifier}
    assert ">=" in ops and ("<" in ops or "<=" in ops)
    assert str(version("inspect-ai")) in (H.HARNESS / "COMPAT.md").read_text(encoding="utf-8")


@pytest.mark.gpu
def test_transformerlens_4_has_bridge_not_hookedtransformer():
    """COMPAT-014 TransformerLens 4.x: TransformerBridge.boot_transformers exists; HookedTransformer is gone."""
    tl = pytest.importorskip("transformer_lens")
    assert hasattr(tl.TransformerBridge, "boot_transformers")
    with pytest.raises(Exception):  # noqa: B017  (4.x raises a guidance message)
        tl.HookedTransformer  # noqa: B018


@pytest.mark.gpu
def test_transformers_cache_layout():
    """COMPAT-015 transformers 5.x KV cache layout: Cache.layers[i].keys/.values (no key_cache/value_cache)."""
    pytest.importorskip("torch")
    from transformers import DynamicCache

    cache = DynamicCache()
    assert hasattr(cache, "layers") and not hasattr(cache, "key_cache")


@pytest.mark.nightly
@pytest.mark.skip(
    reason="nightly: nox -s compat-latest installs the newest inspect-ai and reruns the fast tier"
)
def test_latest_inspect_release():
    """COMPAT-016 The fast tier passes on the newest inspect-ai release (drift alarm, opens an issue on failure)."""


def test_private_hook_listing_still_works():
    """COMPAT-017 The private hook listing `hooks.py` relies on still returns registered hooks (COMPAT.md exception)."""
    from inspect_ai.hooks._hooks import get_all_hooks

    from aim_playground.hooks import RECORD_SOURCE, registered_hooks

    assert any(type(h).__name__ == "SendRecorder" for h in get_all_hooks())
    assert RECORD_SOURCE in registered_hooks()


def test_vendored_clustered_stderr_matches_inspect():
    """COMPAT-018 The vendored clustered SE equals Inspect's public stderr(cluster=) on the same scores."""
    from inspect_ai.scorer import SampleScore, Score, stderr

    from aim_playground._vendor.cluster_stats import clustered_stderr

    values = {"a": [1.0, 0.0, 1.0], "b": [0.0, 0.0], "c": [1.0, 1.0, 1.0, 0.0], "d": [0.5]}
    scores = [
        SampleScore(score=Score(value=v), sample_id=f"{c}{i}", sample_metadata={"cluster": c})
        for c, vs in values.items()
        for i, v in enumerate(vs)
    ]
    expected = stderr(cluster="cluster")(scores)
    assert clustered_stderr(list(values.values())) == pytest.approx(expected, rel=1e-12)


def test_record_hashes_of_the_golden_log_are_unchanged():
    """COMPAT-019 Record hashes (and so the run root) of the pinned golden log are unchanged under the installed Inspect: they hash the full sample as Inspect serialises it, so a new field in Inspect's sample model would make sealed runs fail `aim verify` after an upgrade."""
    from inspect_ai.log import read_eval_log

    from aim_playground import receipts

    log = read_eval_log(str(H.GOLDEN / "logs" / "costly_helping_v0.0.1-2b23d1a.eval"))
    receipt = receipts.make_receipt(log)
    assert receipt.entries[0].record_sha256 == (
        "2e111969d17d70a02853006fa10a4ac987f983a619ad6f228b434396527567b9"
    )
    assert receipt.run_root == "95ed426351184b8ebf1161f9ce12e09a8029d95db2f3dbfa392e01f8367621e8"


def test_private_generate_config_reader_still_works(tmp_path):
    """COMPAT-020 The private reader of the eval's generate config that `group.py` uses for per-member seeds still returns the run's seed inside a solver, and the controller's per-epoch seed (set through the private setter) reaches that sample's calls only (COMPAT.md exception)."""
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import get_model
    from inspect_ai.solver import solver

    from aim_playground.group import _run_seed  # pyright: ignore[reportPrivateUsage]

    seen = []

    @solver
    def probe():
        async def solve(state, generate):
            seen.append(_run_seed())
            return state

        return solve

    model = get_model("aim/mock", memoize=False)  # a ready-made model: its own config has no seed
    (log,) = inspect_eval(Task(dataset=[Sample(input="x")], solver=probe()), model=model,
                          seed=11, display="none", log_dir=str(tmp_path))  # fmt: skip
    assert log.status == "success" and seen == [11]

    from aim_playground.controller import _seed_epoch  # pyright: ignore[reportPrivateUsage]
    from aim_playground.provenance import epoch_seed

    @solver
    def seeded():  # as an agent actor does: a call on the active model, no explicit config
        async def solve(state, generate):
            _seed_epoch(state.epoch)
            await get_model().generate(state.input_text)
            return state

        return solve

    (log,) = inspect_eval(Task(dataset=[Sample(input="x")], solver=seeded()),
                          model=get_model("aim/mock", memoize=False), epochs=3, seed=11,
                          display="none", log_dir=str(tmp_path))  # fmt: skip
    assert log.status == "success"
    by_epoch = sorted(e.config.seed for s in log.samples for e in s.events if e.event == "model")
    assert by_epoch == sorted(epoch_seed(11, e) for e in (1, 2, 3))
