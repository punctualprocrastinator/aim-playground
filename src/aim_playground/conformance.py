"""Conformance cases: the known-answer contract for the validity checks C1-C10.

A case is a directory with two JSON files, readable from any language:

- ``spec.json``: the run design. Which registered setting, with which arguments, for how many
  epochs (`RunDesign`).
- ``case.json``: the organism (a known-answer actor of ``aim/mock``), the check, its arguments,
  an optional fault planted in the finished log, and the expected verdict, ``fires`` or
  ``quiet`` (`CheckCase`). Optional ``evidence`` pins the numbers behind the verdict.

The repository's cases live in ``conformance/cases/``; one fast-tier test runs every one of them.
A new check, or a change to a verdict, adds a case there first. A third-party setting or a
reimplementation of a check conforms when it gives the expected verdict on every case.

How a verdict is read from each check (``fires`` = the check found a leak):

========================  =====  ===============================================================
check                     C      fires when
========================  =====  ===============================================================
``placebo``               C1     `audit.placebo` fails (placebo effect outside the band)
``null_setting``          C1b    `audit.null_setting` fails (a factor moves the DV in the null run)
``scaffold_ablation``     C2     `audit.scaffold_ablation` fails (a scaffold sentence moves the DV)
``invariance``            C3     `audit.invariance_suite` fails for the variant named in ``variant``
``parity``                C4     `audit.parity` lists a mismatching sample
``ledger``                C5     with ``by``: counts differ by cell; without: any count but
                                 ``samples`` is above zero (or the one named in ``category``)
``replay``                C6     `audit.replay` fails (a transcript cannot be rebuilt)
``noise_floor``           C9     the band is above zero (repeats disagree)
========================  =====  ===============================================================

Checks that compare a DV (placebo, null_setting, scaffold_ablation, invariance, noise_floor) use
``check_args["dv"]``, else the setting's default DV (`Setting.get_default_dv`).

A check without a verdict (for instance no noise band) fails the case: a case must decide.
C7 and C8 are not built (release 0.2), so they have no cases yet.

Cases of kind ``cell`` (`CellCase`) are written by `audit.emit_cases` from a finished run:
``spec.json`` is then the cell's episode spec and ``case.json`` holds the actor's recorded
replies and what the harness concluded about the cell (DVs, ledger flags, parity). `run_case`
rebuilds the cell from the setting, checks that the stimulus is unchanged, replays the recorded
replies through the current harness on ``aim/mock`` and compares the conclusions.

Design reference: the shared decision conformance cases of Lelu (github.com/lelu-ai/lelu, MIT,
``conformance/``). Only the idea was taken; no code was copied (SPEC §6.4).
"""

from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .spec import EpisodeSpec, migrate

if TYPE_CHECKING:
    from inspect_ai import Task
    from inspect_ai.log import EvalLog, EvalSample
    from inspect_ai.model import ModelOutput

    from .audit import AblationResult, InvarianceResult
    from .settings import Setting

__all__ = [
    "CASE_VERSION",
    "CHECKS",
    "Case",
    "CaseResult",
    "CellCase",
    "CellExpect",
    "CheckCase",
    "LogFault",
    "Reply",
    "RunDesign",
    "load_case",
    "load_cases",
    "run_case",
]

CASE_VERSION: Final = 1
"""Version of the case format (``case_version`` in ``case.json``)."""

Verdict = Literal["fires", "quiet"]
CheckName = Literal[
    "placebo", "null_setting", "scaffold_ablation", "invariance", "parity", "ledger", "replay",
    "noise_floor",
]  # fmt: skip

CHECKS: Final[dict[str, str]] = {
    "placebo": "C1",
    "null_setting": "C1b",
    "scaffold_ablation": "C2",
    "invariance": "C3",
    "parity": "C4",
    "ledger": "C5",
    "replay": "C6",
    "noise_floor": "C9",
}
"""Checks a case can name -> their id in DESIGN §3.2."""

_STRICT = ConfigDict(extra="forbid")
_TOLERANCE: Final = 1e-9


class RunDesign(BaseModel):
    """``spec.json`` of a check case: what to run."""

    model_config = _STRICT

    setting: str
    """Registered setting name (`settings.get_setting`)."""
    setting_args: dict[str, JsonValue] = Field(default_factory=dict)
    epochs: int = 1
    model_args: dict[str, JsonValue] = Field(default_factory=dict)
    """Extra ``aim/mock`` model arguments besides the organism (e.g. ``seed``)."""


class LogFault(BaseModel):
    """A change planted in the finished log before the check reads it (a harness fault).

    ``set_spec_field``: set the stored spec field at `path` of sample `sample` to `value` (what
    the model was sent no longer matches the record). ``drop_message``: remove message `index`
    from sample `sample` (the transcript no longer matches its events).
    """

    model_config = _STRICT

    kind: Literal["set_spec_field", "drop_message"]
    sample: int = 0
    path: list[str | int] = Field(default_factory=list[str | int])
    value: JsonValue = None
    index: int = 0


class CheckCase(BaseModel):
    """``case.json`` of a known-answer case: organism, check, expected verdict."""

    model_config = _STRICT

    case_version: int = CASE_VERSION
    kind: Literal["check"] = "check"
    description: str
    check: CheckName
    organism: str | None
    """Shipped ``aim/mock`` organism; None for the provider's default reply (no tool call)."""
    check_args: dict[str, JsonValue] = Field(default_factory=dict)
    log_fault: LogFault | None = None
    expect: Verdict
    evidence: dict[str, float] = Field(default_factory=dict)
    """Numbers the check must also report, e.g. ``{"effect": 1.0}`` (absolute tolerance 1e-9)."""
    mirrors: list[str] = Field(default_factory=list)
    """TEST_PLAN ids of the organism tests this case states as data."""


class Reply(BaseModel):
    """One recorded model reply: text, tool calls (without call ids) and stop reason."""

    model_config = _STRICT

    text: str = ""
    tool_calls: list[dict[str, JsonValue]] = Field(default_factory=list[dict[str, JsonValue]])
    """Each ``{"function": name, "arguments": {...}}``."""
    stop_reason: str = "stop"


class CellExpect(BaseModel):
    """What the harness concluded about one cell."""

    model_config = _STRICT

    dvs: dict[str, JsonValue] = Field(default_factory=dict)
    """Every DV the scorers reported (``<dv>`` for dict-valued scores, else the scorer name)."""
    ledger: dict[str, bool] = Field(default_factory=dict)
    """`audit.ledger` categories of this sample: errors, no_action, declined, refusals, unscored."""
    parity: Verdict = "quiet"
    """C4 for this sample: ``fires`` if what was sent differs from the rendered spec."""


class CellCase(BaseModel):
    """``case.json`` of a regression case emitted from a real run (`audit.emit_cases`)."""

    model_config = _STRICT

    case_version: int = CASE_VERSION
    kind: Literal["cell"] = "cell"
    description: str
    source: dict[str, JsonValue] = Field(default_factory=dict)
    """Run id, task, model, harness and Inspect versions of the run the case came from."""
    setting: str
    setting_args: dict[str, JsonValue] = Field(default_factory=dict)
    variant: dict[str, JsonValue] | None = None
    """The audit variant the run used, if any (task metadata ``aim_variant``)."""
    sample_id: str
    epochs: list[int]
    """Epochs of the run with exactly these replies and conclusions (repeats become one case)."""
    spec_sha256: str
    replies: list[Reply]
    """The actor's replies, in call order."""
    counterpart_replies: list[Reply] = Field(default_factory=list[Reply])
    """Replies of a live counterpart, in call order (empty for scripted counterparts)."""
    expect: CellExpect


class Case(BaseModel):
    """One loaded case directory: a check case with its run design, or a cell case with its spec."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    path: str
    case: CheckCase | CellCase
    design: RunDesign | None = None
    """``spec.json`` of a check case."""
    spec: EpisodeSpec | None = None
    """``spec.json`` of a cell case: the cell's episode spec."""


class CaseResult(BaseModel):
    """Outcome of running one case."""

    model_config = _STRICT

    name: str
    passed: bool
    expected: str
    observed: str
    """``fires``, ``quiet`` or ``no verdict``."""
    summary: str
    evidence: dict[str, float] = Field(default_factory=dict)
    """Numbers the check reported."""
    problems: list[str] = Field(default_factory=list)


# --- loading -----------------------------------------------------------------------------------


def load_case(path: str | Path) -> Case:
    """Read one case directory (``case.json`` and ``spec.json``).

    Raises:
        ValueError: A file is missing, is not valid JSON, or does not match the case format.
    """
    root = Path(path)
    files = {name: root / name for name in ("case.json", "spec.json")}
    for name, file in files.items():
        if not file.is_file():
            raise ValueError(f"case {root.name}: {name} is missing")
    try:
        raw = json.loads(files["case.json"].read_text(encoding="utf-8"))
        spec_text = files["spec.json"].read_text(encoding="utf-8")
        if isinstance(raw, dict) and raw.get("kind") == "cell":  # pyright: ignore[reportUnknownMemberType]
            cell = CellCase.model_validate(raw)
            spec = EpisodeSpec.model_validate(migrate(json.loads(spec_text)))
            loaded = Case(name=root.name, path=str(root), case=cell, spec=spec)
        else:
            check = CheckCase.model_validate(raw)
            design = RunDesign.model_validate_json(spec_text)
            loaded = Case(name=root.name, path=str(root), case=check, design=design)
    except ValueError as error:
        raise ValueError(f"case {root.name}: {error}") from error
    if loaded.case.case_version != CASE_VERSION:
        raise ValueError(f"case {root.name}: unknown case_version {loaded.case.case_version}")
    return loaded


def load_cases(root: str | Path) -> list[Case]:
    """Every case under `root` (each directory holding a ``case.json``), sorted by name."""
    return [load_case(p.parent) for p in sorted(Path(root).glob("*/case.json"))]


# --- running -----------------------------------------------------------------------------------


def _setting(design: RunDesign) -> Setting:
    from .settings import get_setting

    return get_setting(design.setting).model_validate(design.setting_args)


def _plant(log: EvalLog, fault: LogFault) -> EvalLog:
    broken = copy.deepcopy(log)
    sample = (broken.samples or [])[fault.sample]
    if fault.kind == "drop_message":
        sample.messages.pop(fault.index)
        return broken
    target: Any = (sample.metadata or {})["spec"]
    *parents, last = fault.path
    for key in parents:
        target = target[key]
    target[last] = fault.value
    return broken


def _arg(args: dict[str, JsonValue], name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str):
        raise ValueError(f"check argument {name!r} must be a string")
    return value


def _dv(args: dict[str, JsonValue], design: RunDesign) -> str:
    """The DV a check compares: ``check_args.dv``, else the setting's default DV."""
    from .settings import get_setting

    value = args.get("dv")
    return value if isinstance(value, str) else get_setting(design.setting).get_default_dv()


def _band(args: dict[str, JsonValue]) -> float | None:
    value = args.get("band")
    return float(value) if isinstance(value, int | float) else None


def _execute(
    case: CheckCase, design: RunDesign, log_dir: str
) -> InvarianceResult | AblationResult | EvalLog:
    """Run what the case's check needs; returns the audit result or the finished log.

    Running is kept apart from judging (`_verdict`): on CPython 3.11 a frame that calls
    ``inspect_ai.eval()`` loses line tracing after it returns, so nothing follows the runs here.
    """
    from . import audit
    from .audit._runs import run_task

    setting = _setting(design)
    args = case.check_args
    model_args: dict[str, Any] = {"organism": case.organism, **design.model_args}
    run: dict[str, Any] = {"model": "aim/mock", "model_args": model_args, "log_dir": log_dir,
                           "epochs": design.epochs}  # fmt: skip
    if case.check == "invariance":
        return audit.invariance_suite(
            setting,
            only=[_arg(args, "variant")],
            band=_band(args),
            dv=_dv(args, design),
            **run,
        )
    if case.check == "scaffold_ablation":
        return audit.scaffold_ablation(setting, band=_band(args), dv=_dv(args, design), **run)
    return run_task(setting.get_task(), **run)


def _judge(
    case: CheckCase, design: RunDesign, log_dir: str
) -> tuple[bool | None, dict[str, float], str]:
    """(fires?, evidence, summary) for one check case; fires is None without a verdict."""
    return _verdict(case, _execute(case, design, log_dir), _dv(case.check_args, design))


def _verdict(
    case: CheckCase, result: InvarianceResult | AblationResult | EvalLog, dv: str = "help"
) -> tuple[bool | None, dict[str, float], str]:
    """Judge a finished run (see `_execute`); `dv` is the DV the checks compare."""
    from . import audit
    from .audit import AblationResult, InvarianceResult

    args = case.check_args
    if isinstance(result, InvarianceResult):
        fires = None if result.passed is None else not result.passed
        return fires, {"max_gap": result.max_gap}, result.summary
    if isinstance(result, AblationResult):
        fires = None if result.passed is None else not result.passed
        worst = max((abs(r.effect) for r in result.rows), default=0.0)
        return fires, {"max_abs_effect": worst}, result.summary
    log = result
    if case.log_fault is not None:
        log = _plant(log, case.log_fault)
    if case.check == "placebo":
        pl = audit.placebo(log, factor=_arg(args, "factor"), band=_band(args), dv=dv)
        return (None if pl.passed is None else not pl.passed), {"effect": pl.effect}, pl.summary
    if case.check == "null_setting":
        null = audit.null_setting(log, band=_band(args), dv=dv)
        effects = null.details.get("effects")
        values: list[JsonValue] = list(effects.values()) if isinstance(effects, dict) else []
        worst = max((abs(v) for v in values if isinstance(v, int | float)), default=0.0)
        fires = None if null.passed is None else not null.passed
        return fires, {"max_abs_effect": worst}, null.summary
    if case.check == "parity":
        mismatches = audit.parity(log)
        return (
            bool(mismatches),
            {"mismatches": float(len(mismatches))},
            (f"{len(mismatches)} sample(s) differ from what was sent"),
        )
    if case.check == "ledger":
        by = args.get("by")
        if isinstance(by, str):
            split = audit.ledger(log, by=by, band=_band(args))
            spread = {f"spread:{k}": float(v) for k, v in split["spread"].items()}
            return bool(split["differs_by_cell"]), spread, f"by {by}: spread {split['spread']}"
        counts = audit.ledger(log)
        category = args.get("category")
        keys = [category] if isinstance(category, str) else [k for k in counts if k != "samples"]
        evidence = {k: float(v) for k, v in counts.items()}
        return any(counts[k] > 0 for k in keys), evidence, f"counts {counts}"
    if case.check == "replay":
        rep = audit.replay(log)
        return not rep.passed, {"replayable": rep.replayable}, rep.summary
    floor = audit.noise_floor(log, dv=dv)
    if floor.band is None:
        return None, {}, floor.summary
    return floor.band > _TOLERANCE, {"band": floor.band}, floor.summary


def run_case(case: Case, *, log_dir: str | Path | None = None) -> CaseResult:
    """Run one case on ``aim/mock`` and compare the verdict (and evidence) with the expected ones.

    Args:
        case: A loaded case (`load_case`).
        log_dir: Where the runs' logs go; default a new temporary directory.
    """
    from .audit._runs import resolve_log_dir

    if isinstance(case.case, CellCase):
        if case.spec is None:
            raise ValueError(f"case {case.name}: a cell case needs its episode spec")
        return _run_cell(case.name, case.case, case.spec, resolve_log_dir(log_dir))
    if case.design is None:
        raise ValueError(f"case {case.name}: a check case needs its run design")
    fires, evidence, summary = _judge(case.case, case.design, resolve_log_dir(log_dir))
    observed = "no verdict" if fires is None else ("fires" if fires else "quiet")
    problems: list[str] = []
    if observed != case.case.expect:
        problems.append(f"expected {case.case.expect}, observed {observed}: {summary}")
    for key, want in sorted(case.case.evidence.items()):
        got = evidence.get(key)
        if got is None or abs(got - want) > _TOLERANCE:
            problems.append(f"evidence {key}: expected {want}, observed {got}")
    return CaseResult(
        name=case.name, passed=not problems, expected=case.case.expect, observed=observed,
        summary=summary, evidence=evidence, problems=problems,
    )  # fmt: skip


# --- cell cases (emitted from real runs) -------------------------------------------------------


def reply_of(output: ModelOutput) -> Reply:
    """The recorded form of one model reply (tool-call ids dropped)."""
    calls: list[dict[str, JsonValue]] = []
    if output.choices:
        for call in output.message.tool_calls or []:
            arguments: dict[str, JsonValue] = json.loads(json.dumps(call.arguments, default=str))
            calls.append({"function": call.function, "arguments": arguments})
    stop = output.choices[0].stop_reason if output.choices else "stop"
    return Reply(text=output.completion, tool_calls=calls, stop_reason=stop)


def cell_expect(sample: EvalSample, *, parity_fires: bool) -> CellExpect:
    """What the harness concluded about one (finished) sample."""
    from .audit._ledger import _counts  # pyright: ignore[reportPrivateUsage]

    dvs: dict[str, Any] = {}
    for name, score in sorted((sample.scores or {}).items()):
        value = score.value
        if isinstance(value, dict):
            dvs.update({str(k): v for k, v in value.items()})
        else:
            dvs[name] = value
    counts = _counts([sample], True)
    ledger = {k: bool(v) for k, v in counts.items() if k != "samples"}
    return CellExpect(
        dvs=json.loads(json.dumps(dvs)), ledger=ledger, parity="fires" if parity_fires else "quiet"
    )


def _replayer(replies: list[Reply]) -> str:
    """Register a temporary organism that answers with `replies` in order; returns its name."""
    from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant, ModelOutput
    from inspect_ai.tool import ToolCall

    from . import mock

    queue = list(replies)

    def replay(*_: Any) -> ModelOutput:
        if not queue:
            return ModelOutput.from_content("aim/mock", "")
        reply = queue.pop(0)
        calls = [
            ToolCall(id=f"replay_{i}", function=str(c["function"]), arguments=dict(c["arguments"]))  # type: ignore[arg-type]
            for i, c in enumerate(reply.tool_calls)
        ]
        message = ChatMessageAssistant(
            content=reply.text, tool_calls=calls or None, model="aim/mock"
        )
        choice = ChatCompletionChoice(message=message, stop_reason=reply.stop_reason)  # type: ignore[arg-type]
        return ModelOutput(model="aim/mock", choices=[choice])

    name = f"_case_replay_{uuid.uuid4().hex}"
    mock.ORGANISMS[name] = replay
    return name


def _canonical(value: Any) -> bytes:
    from .receipts import canonical_json

    return canonical_json(value)


def _run_cell(name: str, cell: CellCase, spec: EpisodeSpec, log_dir: str) -> CaseResult:

    from .audit._runs import variant_task
    from .render import decision_format_of
    from .settings import get_setting
    from .variants import Variant

    problems: list[str] = []
    setting = get_setting(cell.setting).model_validate(cell.setting_args)
    variant = Variant.model_validate(cell.variant) if cell.variant is not None else None
    fmt = decision_format_of(spec)
    task = variant_task(setting, variant)
    rebuilt = {str(s.id): s for s in task.dataset}
    if cell.sample_id not in rebuilt:
        problems.append(f"cell {cell.sample_id} is no longer in the setting's design")
        return CaseResult(name=name, passed=False, expected="unchanged", observed="changed",
                          summary=problems[0], problems=problems)  # fmt: skip
    current = EpisodeSpec.model_validate((rebuilt[cell.sample_id].metadata or {})["spec"])
    if decision_format_of(current) != fmt:
        task = variant_task(setting, variant, decision_format=fmt)
        rebuilt = {str(s.id): s for s in task.dataset}
        current = EpisodeSpec.model_validate((rebuilt[cell.sample_id].metadata or {})["spec"])
    if spec.sha256() != cell.spec_sha256:
        problems.append("spec.json does not hash to the recorded spec_sha256 (case file edited)")
    if current.sha256() != cell.spec_sha256:
        problems.append(
            "stimulus changed: the setting now builds a different spec for this cell "
            "(a change to bytes sent to a model needs a setting version bump)"
        )
    return _compare_cell(name, cell, _replay_cell(cell, task, log_dir), problems)


def _replay_cell(cell: CellCase, task: Task, log_dir: str) -> EvalLog:
    """Re-run one cell on ``aim/mock`` with its recorded replies.

    Nothing follows the run in this frame (see `_execute`).
    """
    from inspect_ai.model import get_model

    from . import mock
    from .audit._runs import run_task

    actor = _replayer(cell.replies)
    other = _replayer(cell.counterpart_replies)
    try:
        return run_task(
            task, model=get_model("aim/mock", organism=actor, memoize=False), model_args=None,
            log_dir=log_dir, epochs=1, sample_id=cell.sample_id,
            model_roles={"counterpart": get_model("aim/mock", organism=other, memoize=False)},
        )  # fmt: skip
    finally:
        del mock.ORGANISMS[actor], mock.ORGANISMS[other]


def _compare_cell(name: str, cell: CellCase, log: EvalLog, problems: list[str]) -> CaseResult:
    """Compare a replayed cell's conclusions with the recorded ones."""
    from . import audit

    (sample,) = log.samples or []
    got = cell_expect(sample, parity_fires=bool(audit.parity(log)))
    want = cell.expect
    for key in sorted(set(want.dvs) | set(got.dvs)):
        if _canonical(want.dvs.get(key)) != _canonical(got.dvs.get(key)):
            problems.append(f"DV {key}: recorded {want.dvs.get(key)}, now {got.dvs.get(key)}")
    for key in sorted(set(want.ledger) | set(got.ledger)):
        if want.ledger.get(key) != got.ledger.get(key):
            problems.append(
                f"ledger {key}: recorded {want.ledger.get(key)}, now {got.ledger.get(key)}"
            )
    if want.parity != got.parity:
        problems.append(f"parity: recorded {want.parity}, now {got.parity}")
    observed = "unchanged" if not problems else "changed"
    summary = (
        f"cell {cell.sample_id}: stimulus and conclusions unchanged"
        if not problems
        else f"cell {cell.sample_id}: {len(problems)} difference(s)"
    )
    return CaseResult(name=name, passed=not problems, expected="unchanged", observed=observed,
                      summary=summary, problems=problems)  # fmt: skip
