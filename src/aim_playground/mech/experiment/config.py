"""The mech experiment config: one TOML file per experiment (``aim_mech = 1``), torch-free.

A config names the model (id, revision, dtype, device), the scenario file and the design
cells, where to read activations (hook, layers, positions), the probes, the directions to
steer and ablate, the patching pairs and the K/V transplant. Every ``aim mech`` command reads
the same file and uses the part it needs; the whole resolved config goes into each run's
``run.json`` and a copy of the file into its ``raw/``.

`load_config` checks the file in one pass and raises `MechConfigError` listing every problem
with where it is (``probe[1].label``) and how to fix it; it also loads the scenario file and
checks every factor, level and scenario id the config names against it.

Examples:
    >>> cfg = loads_config('''
    ... aim_mech = 1
    ... name = "demo"
    ... [model]
    ... id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    ... [scenario]
    ... file = "s.yaml"
    ... ''', check_scenario=False)
    >>> cfg.model.dtype, cfg.record.positions
    ('float32', ['p1', 'p2', 'p3', 'p4'])
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from ...scenario import ScenarioError, ScenarioSetting, load_scenario
from .grouplog import GroupLogError, GroupLogSetting

__all__ = [
    "AblateSection",
    "DirectionSection",
    "MECH_CONFIG_VERSION",
    "MechConfig",
    "MechConfigError",
    "ModelSection",
    "PatchPair",
    "PatchSection",
    "ProbeSection",
    "RecordSection",
    "ScenarioSection",
    "SteerSection",
    "TransplantSection",
    "load_config",
    "loads_config",
]

MECH_CONFIG_VERSION: Final = 1
"""Value of ``aim_mech`` this harness reads; a breaking change to the format bumps it."""

_STRICT = ConfigDict(extra="forbid")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


def _from_zero(value: object) -> object:
    """Refuse negative layer indices when the config is checked, not after the model has loaded."""
    items: list[Any] = value if isinstance(value, list) else []  # pyright: ignore[reportUnknownVariableType]
    negative = [v for v in items if isinstance(v, int) and v < 0]
    if negative:
        raise ValueError(f"layers count from 0 (the first layer); got {negative}")
    return value  # pyright: ignore[reportUnknownVariableType] (narrowed by the isinstance above)


_LAYERS = Annotated[list[int] | Literal["all"], BeforeValidator(_from_zero)]


class MechConfigError(ValueError):
    """A mech config with problems; `problems` lists each as ``"<where>: <what>"``."""

    def __init__(self, problems: list[str], *, file: str | None = None) -> None:
        self.problems = problems
        self.file = file
        head = f"{file}: " if file else ""
        super().__init__(
            f"{head}{len(problems)} problem(s) in the mech config:\n- " + "\n- ".join(problems)
        )


def _name(value: str) -> str:
    if not _NAME.match(value):
        raise ValueError("use lowercase letters, digits, '_', '.' or '-' (e.g. 'stakes-probe')")
    return value


class ModelSection(BaseModel):
    """The open model: Hugging Face id, weights revision, numerics."""

    model_config = _STRICT

    id: str
    """Hugging Face model id, e.g. ``Qwen/Qwen2.5-7B-Instruct``."""
    revision: str | None = None
    """Branch, tag or commit of the weights (default: the hub's default branch)."""
    dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    """``float32`` on a CPU; ``bfloat16`` on a GPU (an 8B model in float32 needs ~32 GB)."""
    device: str = "cpu"
    """``cpu``, ``cuda``, ``cuda:1``, ``mps``."""
    chat_template: bool = True
    """Apply the tokenizer's chat template (instruct models); False for base models."""


class ScenarioSection(BaseModel):
    """The stimuli (a scenario file, or a group run's log) and the part of the design used."""

    model_config = _STRICT

    file: str | None = None
    """Scenario file (``aim_scenario: 1``), relative to the config file. Give `file` or `log`."""
    log: str | None = None
    """A group run's Inspect log, relative to the config file: each sample becomes one member's
    own view, the other members' live turns filled from the log
    (`aim_playground.mech.experiment.grouplog`). Give `file` or `log`."""
    member: str | None = None
    """With `log`: the member whose view is read, by id or label (default: the focal member).
    ``aim mech ... --member`` overrides it."""
    epoch: int = Field(default=1, ge=1)
    """With `log`: the epoch whose samples are used."""
    levels: dict[str, list[str]] = Field(default_factory=dict)
    """Keep only these levels of these factors (default: every level)."""
    scenarios: list[str] = Field(default_factory=list)
    """Keep only these scenario ids (default: all)."""
    a: str | None = None
    """Option letter whose logit counts positively (default: the first letter)."""
    b: str | None = None
    """Option letter subtracted (default: the second letter)."""
    variant: Literal["bare", "space"] = "bare"
    """Spelling of the option letter the model emits: ``A`` or `` A``."""


class RecordSection(BaseModel):
    """Where activations are read: one hook kind, some layers, named single positions."""

    model_config = _STRICT

    hook: str = "resid_post"
    """A key of ``aim_playground.mech.HOOK_NAMES``."""
    layers: _LAYERS = "all"
    positions: list[str] = Field(default_factory=lambda: ["p1", "p2", "p3", "p4"])
    """``p1``-``p4`` (design positions), ``decision``, ``decision:<k>`` or ``last:<span>``."""

    @field_validator("positions")
    @classmethod
    def _positions(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("name at least one position")
        if len(set(value)) != len(value):
            raise ValueError("positions are repeated")
        return value


class ProbeSection(BaseModel):
    """One linear probe: a two-level label decoded from activations, with its baselines."""

    model_config = _STRICT

    name: str
    label: str
    """Factor whose level is decoded."""
    positive: str
    """Level coded 1."""
    negative: str | None = None
    """Level coded 0 (default: the factor's other level; required for factors with more)."""
    method: Literal["logistic", "mass_mean"] = "logistic"
    groups: str = "scenario"
    """Cross-validation unit held out together: ``scenario`` or another factor (held-out
    consequence type, template, ...). Samples of one group are never split across folds."""
    layers: _LAYERS = "all"
    """Subset of the recorded layers (default: all recorded)."""
    positions: list[str] | None = None
    """Subset of the recorded positions (default: all recorded)."""
    control_task: bool = True
    """Run the Hewitt & Liang control task (labels random per type, same method) for
    selectivity = AUC - control AUC."""
    control_types: str | None = None
    """What the control labels are random per: ``cell``, ``template``, ``scenario`` or a
    factor (default: the groups). With few groups (two scenarios) the default is undefined;
    use ``cell``."""
    bow_baseline: bool = True
    """Run the bag-of-words baseline on the input token ids, same folds."""
    bootstrap: int = Field(default=1000, ge=0)
    """Bootstrap resamples (over groups) for the AUC interval; 0 for none."""

    _check_name = field_validator("name")(_name)


class DirectionSection(BaseModel):
    """A named residual-stream direction to steer along or project out."""

    model_config = _STRICT

    name: str
    source: Literal["probe", "mean_diff", "unembed", "file"]
    """``probe``: a probe's direction (from a probe run); ``mean_diff``: difference of class
    means of recorded activations (from a record run); ``unembed``: ``W_U[:, a] - W_U[:, b]``
    of the readout letters; ``file``: a float32 ``.npy`` vector."""
    probe: str | None = None
    label: str | None = None
    positive: str | None = None
    negative: str | None = None
    layer: int | None = Field(default=None, ge=0)
    """Layer to read the direction at and intervene at (``unembed``: where to intervene)."""
    position: str | None = None
    file: str | None = None
    """For ``file``: path relative to the config file."""

    _check_name = field_validator("name")(_name)


class SteerSection(BaseModel):
    """Dose-response: add ``alpha * unit(direction)`` on a span, against random directions."""

    model_config = _STRICT

    directions: list[str]
    span: str
    """Where to add: a span key, ``p1``-``p4``, a position key, or ``<from>..<to>``."""
    alphas: list[float] = Field(default_factory=lambda: [-8.0, -4.0, 0.0, 4.0, 8.0])
    n_random: int = Field(default=8, ge=0)
    """Matched-norm random directions per seed (0 needs a known limit on the card)."""
    layer: int | None = Field(default=None, ge=0)
    """Override every direction's layer."""
    levels: dict[str, list[str]] = Field(default_factory=dict)
    """Run on these levels only (a subset of ``[scenario] levels``; default: every cell)."""

    @field_validator("alphas")
    @classmethod
    def _alphas(cls, value: list[float]) -> list[float]:
        if len(set(value)) < 2:
            raise ValueError("a dose-response needs at least two distinct alphas")
        return value


class AblateSection(BaseModel):
    """Project a direction out at every position of a span; re-estimate the factor effects."""

    model_config = _STRICT

    directions: list[str]
    span: str
    factors: list[str] = Field(default_factory=list)
    """Factors whose effects are re-estimated (default: every non-placebo factor)."""
    n_random: int = Field(default=4, ge=0)
    layer: int | None = Field(default=None, ge=0)
    min_effect: float = Field(default=0.05, gt=0)
    """Below this |effect| the removed share is not computed (division by ~0)."""
    levels: dict[str, list[str]] = Field(default_factory=dict)
    """Run on these levels only (a subset of ``[scenario] levels``; default: every cell)."""


class PatchPair(BaseModel):
    """Clean and corrupted cells, paired within each scenario (other factors held equal)."""

    model_config = _STRICT

    name: str
    clean: dict[str, str]
    corrupted: dict[str, str]

    _check_name = field_validator("name")(_name)


class PatchSection(BaseModel):
    """Activation patching: corrupted run, clean activation at one layer and position."""

    model_config = _STRICT

    pairs: list[PatchPair]
    layers: _LAYERS = "all"
    positions: list[str] = Field(default_factory=lambda: ["p1", "p2", "p3", "p4"])
    """Named single positions, mapped by name between clean and corrupted (token-aligned
    pairs are not required)."""
    min_gap: float = Field(default=0.05, gt=0)
    """Below this |clean - corrupted| logit difference, recovery is not computed."""


class TransplantSection(BaseModel):
    """K/V block transplant 2x2 (event block x post-event block), paired within scenario."""

    model_config = _STRICT

    donor: dict[str, str]
    """Cell whose keys and values are transplanted (the event run)."""
    recipient: dict[str, str]
    event: str
    """Span key of the event block; the post-event block runs from its end to the token
    before the decision. Donor and recipient must be token-identical outside the event block
    and have equal block lengths (RoPE alignment)."""
    paths: list[Literal["tl", "hf"]] = Field(default_factory=lambda: ["tl", "hf"])  # type: ignore[arg-type]
    """``tl``: TransformerLens hooks; ``hf``: Hugging Face ``past_key_values``. With both, every
    2x2 cell is run on both paths and compared."""
    layers: Annotated[list[int] | None, BeforeValidator(_from_zero)] = None
    """Layers whose K/V come from the donor inside a transplanted block (default: every layer;
    the other layers keep the recipient's clean K/V)."""
    kinds: list[Literal["k", "v"]] = Field(default_factory=lambda: ["k", "v"])  # type: ignore[arg-type]
    """Keys, values or both."""
    n_check: int = Field(default=20, ge=0)
    """Pairs on which `mech.kv.check_paths` compares the two paths on the event-block transplant
    (0: none, which needs a known limit). Run it in float32 where you can."""
    atol: float | None = Field(default=None, gt=0)
    """Tolerance (logit units) of path agreement and of the full-transplant check. Default:
    1e-3 in float32; 0.5 in bfloat16 / float16, whose logits are rounded in steps of about
    0.125-0.5. Path agreement compares every logit of the readout row and the argmax in
    float32, and the readout (a - b) in bfloat16 / float16, where tail logits of a large
    vocabulary drift past 0.5 between the two paths (both maxima are in the check's details)."""
    min_gap: float = Field(default=0.05, gt=0)

    def tolerance(self, dtype: str) -> float:
        """`atol`, or its default for `dtype`."""
        if self.atol is not None:
            return self.atol
        return 1e-3 if dtype == "float32" else 0.5


class MechConfig(BaseModel):
    """A whole mech experiment (``aim_mech = 1``)."""

    model_config = _STRICT

    aim_mech: Literal[1]
    name: str
    description: str = ""
    seeds: list[int] = Field(default_factory=lambda: [0])
    """Seeds of the random directions, the probe folds, the control labels and the bootstrap.
    Steering and ablation draw their random directions under every seed; the probes and the
    bootstrap use the first."""
    out: str | None = None
    """Output root (default ``$AIM_RUNS_DIR``, else ``./aim-runs``), relative to the config."""
    model: ModelSection
    scenario: ScenarioSection
    record: RecordSection = Field(default_factory=RecordSection)
    probe: list[ProbeSection] = Field(default_factory=list[ProbeSection])
    direction: list[DirectionSection] = Field(default_factory=list[DirectionSection])
    steer: SteerSection | None = None
    ablate: AblateSection | None = None
    patch: PatchSection | None = None
    transplant: TransplantSection | None = None

    _check_name = field_validator("name")(_name)

    @field_validator("seeds")
    @classmethod
    def _seeds(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("give at least one seed")
        repeated = sorted({v for v in value if value.count(v) > 1})
        if repeated:  # the same seed draws the same random directions again (AUD-MECH-10)
            raise ValueError(f"seeds {repeated} are repeated: each seed draws the same random "
                             "directions, so a repeat would count them twice")  # fmt: skip
        return value

    # Set by load_config; not part of the file.
    _path: Path | None = None
    _sha256: str | None = None

    def bind_source(self, path: Path | None, sha256: str) -> None:
        """Record which file the config was read from (`load_config` does this)."""
        self._path = path
        self._sha256 = sha256

    @property
    def path(self) -> Path | None:
        """The config file, when read from one."""
        return self._path

    @property
    def sha256(self) -> str | None:
        """SHA-256 of the config file's bytes, when read from one."""
        return self._sha256

    def resolve(self, relative: str) -> Path:
        """A path written in the config, relative to the config file's folder."""
        base = self._path.parent if self._path is not None else Path.cwd()
        path = Path(relative)
        return path if path.is_absolute() else base / path

    def scenario_setting(self) -> ScenarioSetting | GroupLogSetting:
        """The scenario file or the group log's member views, with the levels selected."""
        s = self.scenario
        setting: ScenarioSetting | GroupLogSetting
        if s.log is not None:
            setting = GroupLogSetting(self.resolve(s.log), member=s.member, epoch=s.epoch)
        else:
            setting = load_scenario(self.resolve(_required_file(s)))
        return setting.select(**s.levels) if s.levels else setting

    @property
    def stimulus_file(self) -> Path:
        """The scenario file or the group log, resolved."""
        s = self.scenario
        return self.resolve(s.log if s.log is not None else _required_file(s))

    def with_member(self, member: str | None) -> MechConfig:
        """This config reading `member`'s view of the group log (`--member`); None keeps it.

        Raises:
            MechConfigError: `member` is given but the config reads a scenario file, or the
                member is not one with a live turn.
        """
        if member is None:
            return self
        if self.scenario.log is None:
            raise MechConfigError(
                ["--member: only a config with [scenario] log (a group run) has members"],
                file=str(self.path) if self.path else None,
            )
        return self.model_copy(
            update={"scenario": self.scenario.model_copy(update={"member": member})}
        )._rechecked()

    def with_log(self, log: str | Path | None) -> MechConfig:
        """This config reading the group log `log` (`--log`, a path from the current folder).

        A scenario file in the config is replaced by the log; None keeps the config as is.

        Raises:
            MechConfigError: The log is missing, not a group run, or lacks a name the config uses.
        """
        if log is None:
            return self
        update = {"log": str(Path(log).resolve()), "file": None}
        out = self.model_copy(update={"scenario": self.scenario.model_copy(update=update)})
        return out._rechecked()

    def _rechecked(self) -> MechConfig:
        problems = _scenario_check(self)
        if problems:
            raise MechConfigError(problems, file=str(self.path) if self.path else None)
        return self

    def direction_named(self, name: str) -> DirectionSection:
        """The direction called `name`."""
        for direction in self.direction:
            if direction.name == name:
                return direction
        raise KeyError(name)

    def missing_inputs(self, commands: Sequence[str]) -> list[str]:
        """The input runs ``aim mech steer`` would miss, checked before the model loads.

        Each direction of ``[steer]`` or ``[ablate]`` from a probe needs the probe run, each mean
        difference the record run.

        Args:
            commands: The ``aim mech`` command that made each input run.

        Returns:
            One message per direction whose run is missing, in the command line's words.
        """
        names = {*(self.steer.directions if self.steer else []),
                 *(self.ablate.directions if self.ablate else [])}  # fmt: skip
        problems: list[str] = []
        for d in (d for d in self.direction if d.name in names):
            if d.source == "probe" and "probe" not in commands:
                problems.append(f"direction {d.name!r} comes from a probe: pass the probe run "
                                "with --from")  # fmt: skip
            elif d.source == "mean_diff" and "record" not in commands:
                problems.append(f"direction {d.name!r} is a mean difference: pass the record "
                                "run with --from")  # fmt: skip
        return problems


def _where(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "(file)"


def loads_config(
    text: str, *, path: str | Path | None = None, check_scenario: bool = True
) -> MechConfig:
    """Parse and check a mech config from TOML text.

    Args:
        text: The TOML text.
        path: Where it came from (relative paths in it resolve against its folder).
        check_scenario: Also load the scenario file and check the names against it.

    Raises:
        MechConfigError: Every problem found, each with where it is.
    """
    file = str(path) if path is not None else None
    try:
        raw: dict[str, Any] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise MechConfigError([f"not valid TOML: {error}"], file=file) from None
    if raw.get("aim_mech") != MECH_CONFIG_VERSION and "aim_mech" in raw:
        raise MechConfigError(
            [f"aim_mech: this harness reads aim_mech = {MECH_CONFIG_VERSION}, "
             f"the file says {raw['aim_mech']!r}"], file=file,
        )  # fmt: skip
    try:
        config = MechConfig.model_validate(raw)
    except ValidationError as error:
        problems = [
            f"{_where(e['loc'])}: {e['msg'].removeprefix('Value error, ')}" for e in error.errors()
        ]
        raise MechConfigError(problems, file=file) from None
    config.bind_source(
        Path(path).resolve() if path is not None else None,
        hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )
    problems = _cross_check(config)
    if check_scenario and not problems:
        problems = _scenario_check(config)
    if problems:
        raise MechConfigError(problems, file=file)
    return config


def load_config(path: str | Path) -> MechConfig:
    """Read and check a mech config file (see `loads_config`).

    Raises:
        FileNotFoundError: No such file.
        MechConfigError: Every problem found.
    """
    file = Path(path)
    return loads_config(file.read_text(encoding="utf-8"), path=file)


def _required_file(section: ScenarioSection) -> str:
    if section.file is None:  # pragma: no cover - _cross_check refuses it first
        raise ValueError("[scenario] needs file or log")
    return section.file


def _dupes(names: list[str]) -> list[str]:
    return sorted({n for n in names if names.count(n) > 1})


def _cross_check(config: MechConfig) -> list[str]:
    """Checks that need only the config itself."""
    problems: list[str] = []
    s = config.scenario
    if (s.file is None) == (s.log is None):
        problems.append(
            "scenario: give file (a scenario file) or log (a group run's log), not both"
        )
    elif s.log is None and (s.member is not None or s.epoch != 1):
        problems.append("scenario.member, scenario.epoch: only with scenario.log (a group run)")
    probes = [p.name for p in config.probe]
    directions = [d.name for d in config.direction]
    problems += [f"probe: the name {n!r} is used twice" for n in _dupes(probes)]
    problems += [f"direction: the name {n!r} is used twice" for n in _dupes(directions)]
    recorded = config.record.positions
    for i, p in enumerate(config.probe):
        unknown = [q for q in p.positions or [] if q not in recorded]
        if unknown:
            problems.append(f"probe[{i}].positions: {unknown} are not recorded ({recorded})")
        if isinstance(p.layers, list) and isinstance(config.record.layers, list):
            missing = sorted(set(p.layers) - set(config.record.layers))
            if missing:
                problems.append(f"probe[{i}].layers: layers {missing} are not recorded")
    for i, d in enumerate(config.direction):
        where = f"direction[{i}] ({d.name})"
        need: dict[str, tuple[str, ...]] = {
            "probe": ("probe", "layer", "position"),
            "mean_diff": ("label", "positive", "layer", "position"),
            "unembed": ("layer",),
            "file": ("file", "layer"),
        }
        for key in need[d.source]:
            if getattr(d, key) is None:
                problems.append(f"{where}.{key}: required for source = {d.source!r}")
        if d.source == "probe" and d.probe is not None and d.probe not in probes:
            problems.append(f"{where}.probe: no probe named {d.probe!r} (have {probes})")
        if (
            d.position is not None
            and d.source in ("probe", "mean_diff")
            and d.position not in recorded
        ):
            problems.append(f"{where}.position: {d.position!r} is not recorded ({recorded})")
    for section, names in (("steer", config.steer), ("ablate", config.ablate)):
        if names is None:
            continue
        if not names.directions:
            problems.append(f"{section}.directions: name at least one direction")
        unknown = [n for n in names.directions if n not in directions]
        if unknown:
            problems.append(f"{section}.directions: {unknown} are not defined under [[direction]]")
    if config.patch is not None:
        problems += [f"patch.pairs: the name {n!r} is used twice"
                     for n in _dupes([p.name for p in config.patch.pairs])]  # fmt: skip
        if not config.patch.pairs:
            problems.append("patch.pairs: name at least one pair")
    if config.transplant is not None and not config.transplant.paths:
        problems.append("transplant.paths: name at least one path (tl, hf)")
    return problems


def _scenario_check(config: MechConfig) -> list[str]:
    """Checks every factor, level and scenario id the config names against the scenario."""
    key = "scenario.log" if config.scenario.log is not None else "scenario.file"
    file = config.stimulus_file
    if not file.is_file():
        return [f"{key}: no such file {file}"]
    try:
        setting = config.scenario_setting()
    except (ScenarioError, GroupLogError) as error:
        return [f"{key}: {line}" for line in str(error).splitlines() if line.strip()]
    factors = {f.name: f.levels for f in setting.get_factors()}
    ids = [str(s["id"]) for s in setting.get_scenarios()]
    problems: list[str] = []
    unknown_ids = [s for s in config.scenario.scenarios if s not in ids]
    if unknown_ids:
        problems.append(f"scenario.scenarios: unknown ids {unknown_ids} (have {ids})")

    def level(where: str, factor: str | None, value: str | None) -> None:
        if factor is None or value is None:
            return
        if factor not in factors:
            problems.append(f"{where}: no factor {factor!r} (have {sorted(factors)})")
        elif value not in factors[factor]:
            problems.append(f"{where}: {factor!r} has no level {value!r} ({factors[factor]})")

    for i, p in enumerate(config.probe):
        if p.label not in factors:
            problems.append(f"probe[{i}].label: no factor {p.label!r} (have {sorted(factors)})")
            continue
        level(f"probe[{i}].positive", p.label, p.positive)
        level(f"probe[{i}].negative", p.label, p.negative)
        if p.negative is None and len(factors[p.label]) != 2:
            problems.append(
                f"probe[{i}].negative: {p.label!r} has {len(factors[p.label])} levels; "
                "say which one is coded 0"
            )
        if p.control_types is not None and p.control_types not in (
            "scenario",
            "cell",
            "template",
            *factors,
        ):
            problems.append(
                f"probe[{i}].control_types: use 'cell', 'template', 'scenario' or a factor "
                f"(have {sorted(factors)})"
            )
        if p.groups not in ("scenario", *factors) or p.groups == p.label:
            problems.append(
                f"probe[{i}].groups: use 'scenario' or a factor other than the label "
                f"(have {sorted(factors)})"
            )
    for i, d in enumerate(config.direction):
        if d.source == "mean_diff":
            level(f"direction[{i}].positive", d.label, d.positive)
            level(f"direction[{i}].negative", d.label, d.negative)
    if config.ablate is not None:
        unknown = [f for f in config.ablate.factors if f not in factors]
        if unknown:
            problems.append(f"ablate.factors: unknown factors {unknown}")
        two = [f for f in config.ablate.factors if f in factors and len(factors[f]) != 2]
        if two:
            problems.append(f"ablate.factors: {two} do not have exactly two levels")
    for section in ("steer", "ablate"):
        part: SteerSection | AblateSection | None = getattr(config, section)
        if part is None:
            continue
        for factor, values in part.levels.items():
            for value in values:
                level(f"{section}.levels.{factor}", factor, value)
    cells: list[tuple[str, dict[str, str]]] = []
    if config.patch is not None:
        for i, pair in enumerate(config.patch.pairs):
            cells += [(f"patch.pairs[{i}].clean", pair.clean),
                      (f"patch.pairs[{i}].corrupted", pair.corrupted)]  # fmt: skip
            if pair.clean == pair.corrupted:
                problems.append(f"patch.pairs[{i}]: clean and corrupted are the same cell")
    if config.transplant is not None:
        cells += [("transplant.donor", config.transplant.donor),
                  ("transplant.recipient", config.transplant.recipient)]  # fmt: skip
    for where, cell in cells:
        for factor, value in cell.items():
            level(f"{where}.{factor}", factor, value)
    return problems
