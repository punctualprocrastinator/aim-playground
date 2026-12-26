"""The ``aim mech`` commands as Python functions: one sealed run folder per call.

==========  ====================================================================  ==========
command     what it does                                                          reads
==========  ====================================================================  ==========
record      activations at ``[record]`` layers x positions, clean readouts         model
probe       ``[[probe]]`` with control task and bag-of-words baseline, directions  record run
steer       ``[steer]`` dose-response vs random, ``[ablate]`` directional ablation model (+runs)
patch       ``[patch]`` activation patching, recovery by layer x position          model
transplant  ``[transplant]`` K/V block transplant 2x2                              model
report      the card's mechanistic section (+ a card with it, ``card=``)           runs
==========  ====================================================================  ==========

Every function returns a `MechRun`. Model-free checks (config, inputs, design alignment) run
before the folder is created and raise `MechConfigError`, `MechInputError` or `ValueError`; a
failure after that seals the folder with status ``failed`` and raises `MechRunFailed`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..._checks import CheckResult, KnownLimit
from ..._install import pip_install
from ..._mech_card import (
    DirectionCosine,
    MechAblationRow,
    MechanisticSection,
    MechIdentity,
    MechRunRef,
    PatchRow,
    ProbeRow,
    SteeringRow,
    TransplantRow,
    mechanistic_markdown,
)
from ...card import HarnessCard, card_markdown
from ...provenance import shareable_text
from ...spec import EpisodeSpec
from .. import probes as mech_probes
from ..record import ActivationDataError, ActivationSet, load_activations
from .config import MechConfig, MechConfigError
from .folder import (
    SAME_KEYS,
    Command,
    InputRun,
    MechInputError,
    MechRun,
    MechRunWriter,
    check_same_stimuli,
    open_input,
)
from .grouplog import GroupLogSetting
from .stats import (
    FEW_SCENARIOS,
    MIN_RANDOM_FOR_VERDICT,
    MIN_SCENARIOS_FOR_CI,
    factor_effect,
    recovery,
    steering_summary,
)
from .targets import position_index

if TYPE_CHECKING:
    from ...export import TokenExport
    from ._model import Loaded

__all__ = [
    "MechRunFailed",
    "MissingExtraError",
    "run_patch",
    "run_probe",
    "run_record",
    "run_report",
    "run_steer",
    "run_transplant",
]

_T = TypeVar("_T")


class MechRunFailed(RuntimeError):
    """A command failed after its run folder was created; the folder is sealed as failed."""

    def __init__(self, run: MechRun, error: BaseException) -> None:
        self.run = run
        super().__init__(f"{type(error).__name__}: {error} (run folder {run.path}, status failed)")


class MissingExtraError(ImportError):
    """The command needs the ``[mech]`` extra (torch, TransformerLens), which is not installed."""


def _position_file(position: str) -> str:
    """A position name as a file name on every platform.

    ``:`` (as in ``last:turn:peer``) is not allowed in Windows file names, so it is written ``%3A``.

    Examples:
        >>> _position_file("last:turn:peer")
        'last%3Aturn%3Apeer'
    """
    return position.replace(":", "%3A")


def _model() -> Any:
    try:
        from . import _model
    except ImportError as error:
        raise MissingExtraError(
            f"this command runs a model and needs the [mech] extra: {pip_install('mech')}, "
            "best in a virtual environment of its own (guide: "
            "https://punctualprocrastinator.github.io/aim-playground/guides/interpretability/). "
            f"Missing: {error}"
        ) from None
    return _model


# --- shared helpers ------------------------------------------------------------------------------


def _specs(config: MechConfig, levels: Mapping[str, list[str]] | None = None) -> list[EpisodeSpec]:
    setting = config.scenario_setting()
    if levels:
        setting = setting.select(**levels)
    keep = set(config.scenario.scenarios)
    return [s for s in setting.get_specs() if not keep or s.scenario_id in keep]


def _digest(specs: Sequence[EpisodeSpec], *, epochs: int = 1) -> str:
    """SHA-256 over the sorted spec hashes, as the behavioural card computes it.

    The card hashes one spec per sample, so a run with ``epochs`` epochs lists each spec that many
    times; ``epochs`` reproduces that (the mechanistic identity uses 1: each stimulus once).
    """
    hashes = sorted(s.sha256() for s in specs for _ in range(max(epochs, 1)))
    return hashlib.sha256("".join(hashes).encode()).hexdigest()


def _base_identity(config: MechConfig) -> dict[str, Any]:
    specs = _specs(config)
    setting = config.scenario_setting()
    stimuli = config.stimulus_file
    out: dict[str, Any] = {
        "model": shareable_text(config.model.id),
        "scenario": setting.get_name(),
        "scenario_sha256": hashlib.sha256(stimuli.read_bytes()).hexdigest(),
        "spec_digest": _digest(specs),
        "hook": config.record.hook,
        "harness_version": version("aim-playground"),
    }
    if isinstance(setting, GroupLogSetting):  # which member, which view (T407)
        out["scenario"] = setting.scenario_name()
        out["group"] = setting.identity()
    return out


def _model_identity(
    config: MechConfig, loaded: Loaded, exports: Sequence[TokenExport]
) -> dict[str, Any]:
    templates = {e.template_sha256 for e in exports}
    if len(templates) > 1:  # pragma: no cover - one tokenizer gives one template
        raise ValueError(
            f"exports carry several chat-template hashes: {sorted(map(str, templates))}"
        )
    return {
        **_base_identity(config),
        "model_revision": loaded.revision,
        "dtype": loaded.dtype,
        "device": loaded.device,
        "tokenizer": shareable_text(exports[0].tokenizer if exports else config.model.id),
        "template_sha256": next(iter(templates)) if exports else None,
        "versions": _model().versions(),
    }


def _layers(spec: Sequence[int] | str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    layers = [int(x) for x in spec]
    bad = [x for x in layers if x >= n_layers]
    if bad:
        raise ValueError(f"layers {bad} do not exist; the model has {n_layers} (0..{n_layers - 1})")
    return layers


def _execute(
    writer: MechRunWriter,
    body: Callable[[], None],
    models: Sequence[str] = (),
    loaded: Loaded | None = None,
) -> MechRun:
    try:
        body()
    except BaseException as error:
        if loaded is not None:  # a failed run (e.g. out of memory) says where it ran
            writer.details["hardware"] = _model().hardware(loaded)
        run = writer.finish(error=f"{type(error).__name__}: {error}", models_returned=models)
        if isinstance(error, Exception):
            raise MechRunFailed(run, error) from error
        raise
    if loaded is not None:
        writer.details["hardware"] = _model().hardware(loaded)
    return writer.finish(models_returned=models)


def _returned(loaded: Loaded) -> list[str]:
    return [f"{loaded.model}@{loaded.revision}" if loaded.revision else loaded.model]


def _cluster_means(values: NDArray[Any], clusters: Sequence[str]) -> NDArray[np.float64]:
    """Mean over clusters of the within-cluster mean (axis 0 indexes the instances)."""
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    return np.mean([np.asarray(values)[g].mean(axis=0) for g in groups.values()], axis=0)


# --- record ---------------------------------------------------------------------------------------

EXPORTS_FILE = "exports.jsonl"
"""A record run's token exports, one JSON line per sample in dataset row order (``raw/``)."""


def run_record(
    config: MechConfig,
    *,
    out: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    argv: Sequence[str] = (),
) -> MechRun:
    """Record activations at the configured layers and positions, and the clean readouts.

    The dataset is written by `aim_playground.mech.capture.record_activations` into
    ``raw/activation_set/`` (`aim_playground.mech.record` layout, hash-chained); each sample's
    clean logit difference is in its row's ``extra.logit_diff``; ``raw/exports.jsonl`` keeps the
    token exports (the bag-of-words baseline reads them).
    """
    m = _model()
    specs = _specs(config)
    loaded = m.load(config)
    exports = loaded.exports(config, specs)
    layers = _layers(config.record.layers, loaded.n_layers)
    for export in exports:  # a span is not a single position: refuse before the folder exists
        for p in config.record.positions:
            position_index(export, p)
    identity = _model_identity(config, loaded, exports)
    writer = MechRunWriter(config, "record", out=out, root=root, force=force, argv=argv)
    writer.identity = identity

    def body() -> None:
        diffs = [float(m.logit_diff(loaded, e, config)) for e in exports]
        meta: list[dict[str, Any]] = [{"logit_diff": d} for d in diffs]
        acts = m.record(loaded, exports, config, layers, out=writer.run, specs=specs, meta=meta)
        portable = [dataclasses.replace(e, tokenizer=shareable_text(e.tokenizer)) for e in exports]
        writer.json_lines(EXPORTS_FILE, [e.to_json() for e in portable])
        writer.details = {"n_samples": len(acts.rows), "layers": layers,
                          "positions": config.record.positions, "d_model": acts.meta.d,
                          "dataset_sha256": acts.meta.dataset_sha256}  # fmt: skip
        bad_readouts = [s.episode_id for s, d in zip(specs, diffs, strict=True)
                        if not np.isfinite(d)]  # fmt: skip
        bad_sites = [f"{layer}/{p}" for layer in acts.layers for p in acts.positions
                     if not np.isfinite(acts.array(layer, p)).all()]  # fmt: skip
        ok = not bad_readouts and not bad_sites
        writer.checks["finite_readout"] = CheckResult(
            check="finite_readout", passed=ok,
            summary=("every clean readout and recorded activation is finite" if ok else
                     f"non-finite values ({config.model.dtype} on {config.model.device}): "
                     f"{len(bad_readouts)} readout(s) {bad_readouts[:3]}, "
                     f"{len(bad_sites)} layer/position site(s) {bad_sites[:3]}"),
            details={"readouts": len(diffs), "nonfinite_readouts": list[Any](bad_readouts),
                     "nonfinite_sites": list[Any](bad_sites)},
        )  # fmt: skip

    return _execute(writer, body, _returned(loaded), loaded)


def _input_ids(acts: ActivationSet) -> list[list[int]]:
    """Token ids of each sample of a record run (its ``raw/exports.jsonl``)."""
    file = acts.path.parent / EXPORTS_FILE
    if not file.is_file():
        raise MechInputError(f"{file.parent.parent} has no raw/{EXPORTS_FILE}")
    lines = file.read_text(encoding="utf-8").splitlines()
    ids: list[list[int]] = [json.loads(line)["input_ids"] for line in lines if line.strip()]
    return ids


def _load(run: InputRun) -> ActivationSet:
    try:
        return load_activations(run.path)
    except ActivationDataError as error:
        raise MechInputError(str(error)) from None


# --- probe ----------------------------------------------------------------------------------------

_GROUP_COLUMNS = {"scenario": "scenario_id", "cell": "cell"}


def _column(acts: ActivationSet, name: str) -> list[str]:
    """Per-sample values of a factor, or of ``scenario`` / ``cell`` / ``template``."""
    if name == "template":
        return [r.template_id or r.scenario_id for r in acts.rows]
    try:
        return [str(v) for v in acts.column(_GROUP_COLUMNS.get(name, name))]
    except KeyError:
        raise MechInputError(f"the record run's samples have no factor {name!r}") from None


def _binary(
    acts: ActivationSet, label: str, positive: str, negative: str | None
) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
    """Which samples carry `positive` or `negative` of `label`, and their 1/0 codes."""
    values = _column(acts, label)
    if negative is None:
        others = sorted({v for v in values if v != positive})
        if len(others) != 1:
            raise ValueError(f"{label!r} has levels {[*others, positive]}; set negative")
        negative = others[0]
    mask = np.asarray([v in (positive, negative) for v in values], dtype=np.bool_)
    y = np.asarray([1 if v == positive else 0 for v in values], dtype=np.int64)[mask]
    return mask, y


def _cosines(
    vectors: Mapping[str, NDArray[np.float32]], pairs: Sequence[tuple[str, str]]
) -> list[tuple[str, str, float]]:
    """``|cos|`` of each pair; pairs with a zero direction (nothing to compare) are left out."""
    nonzero = {k for k, v in vectors.items() if float(np.abs(v).sum()) > 0.0}
    return [
        (a, b, mech_probes.direction_cosine(vectors[a], vectors[b]))
        for a, b in pairs
        if a in nonzero and b in nonzero
    ]


def _finite(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def _sklearn_available() -> bool:
    return importlib.util.find_spec("sklearn") is not None


def _require_sklearn(method: str) -> None:
    if method == "logistic" and not _sklearn_available():
        raise MissingExtraError(
            "method = 'logistic' needs scikit-learn ([mech] or [analysis] extra); "
            "or use method = 'mass_mean'"
        )


def run_probe(
    config: MechConfig,
    *,
    inputs: Sequence[str | Path],
    out: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    argv: Sequence[str] = (),
) -> MechRun:
    """Fit every ``[[probe]]`` on a record run's activations, with its baselines.

    Each (probe, layer, position) is one `aim_playground.mech.probes.fit_probe` call (grouped
    folds, group-bootstrap interval, Hewitt & Liang control task) plus one
    `aim_playground.mech.probes.bow_baseline` per probe on the same groups.

    Raises:
        MechInputError: No record run among `inputs`, or a changed one.
        MissingExtraError: A logistic probe without scikit-learn.
    """
    if not config.probe:
        raise ValueError("the config has no [[probe]] section")
    for p in config.probe:
        _require_sklearn(p.method)
    runs = [open_input(p, commands=["record"]) for p in inputs]
    if len(runs) != 1:
        raise MechInputError("probe reads exactly one record run (--from RECORD_RUN)")
    check_same_stimuli(_base_identity(config), runs)
    acts = _load(runs[0])
    if acts.meta.hook_kind != config.record.hook:
        raise MechInputError(
            f"the record run read {acts.meta.hook_kind!r}; the config says {config.record.hook!r}"
        )
    for i, p in enumerate(config.probe):
        layers = acts.meta.layers if p.layers == "all" else list(p.layers)
        missing = [x for x in layers if x not in acts.meta.layers]
        missing_pos = [x for x in p.positions or [] if x not in acts.positions]
        if missing or missing_pos:
            raise MechInputError(
                f"probe[{i}] ({p.name}) reads layers {missing or ''} positions "
                f"{missing_pos or ''} that the record run did not record (layers "
                f"{acts.meta.layers}, positions {acts.positions})"
            )
    writer = MechRunWriter(config, "probe", out=out, root=root, force=force, argv=argv)
    writer.use(runs[0])
    writer.identity = dict(runs[0].record.get("identity") or {})
    seed = config.seeds[0]

    def body() -> None:
        rows: list[dict[str, Any]] = []
        sites: dict[tuple[str, int, str], NDArray[np.float32]] = {}
        ids = _input_ids(acts)
        for p in config.probe:
            mask, y = _binary(acts, p.label, p.positive, p.negative)
            groups = [g for g, keep in zip(_column(acts, p.groups), mask, strict=True) if keep]
            layers = acts.meta.layers if p.layers == "all" else list(p.layers)
            positions = p.positions or acts.positions
            types = None
            if p.control_types is not None:
                kinds = _column(acts, p.control_types)
                types = [t for t, keep in zip(kinds, mask, strict=True) if keep]
            bow: float | None = None
            if p.bow_baseline:
                kept = [i for i, k in zip(ids, mask, strict=True) if k]
                bow = _finite(mech_probes.bow_baseline(kept, y, groups=groups, method=p.method,
                                                  n_boot=0, seed=seed).auc)  # fmt: skip
            for layer, position in itertools.product(layers, positions):
                x = acts.get(layer, position)[mask]
                fit = mech_probes.fit_probe(
                    x, y, groups=groups, method=p.method, n_boot=p.bootstrap,
                    control=p.control_task, control_types=types, seed=seed, label=p.label,
                    layer=layer, position=position,
                )  # fmt: skip
                direction = np.asarray(fit.direction, dtype=np.float32)
                rel = f"directions/{p.name}/{layer}/{_position_file(position)}.npy"
                writer.array(rel, direction)
                sites[(p.name, layer, position)] = direction
                ci = fit.ci if p.bootstrap and all(map(math.isfinite, fit.ci)) else None
                rows.append({
                    "name": p.name, "label": p.label, "positive": p.positive, "layer": layer,
                    "position": position, "method": p.method, "groups": p.groups,
                    "n": fit.n_samples, "n_groups": fit.n_groups, "auc": _finite(fit.auc),
                    "ci": list(ci) if ci else None, "folds": [f.to_dict() for f in fit.folds],
                    "control_auc": _finite(fit.control_auc), "bow_auc": bow,
                    "direction_stability": _finite(fit.direction_stability),
                })  # fmt: skip
            if not p.control_task:
                writer.limit("probe_control", f"probe {p.name!r}: control_task = false")
            elif any(r["control_auc"] is None for r in rows if r["name"] == p.name):
                writer.limit("probe_control", f"probe {p.name!r}: the control task is undefined "
                             f"with control labels per {p.control_types or p.groups!r} (too few "
                             "types for its folds); set control_types, e.g. 'cell'")  # fmt: skip
            if not p.bow_baseline:
                writer.limit("probe_bow", f"probe {p.name!r}: bow_baseline = false")
            if p.groups != "scenario":
                writer.limit("probe_groups", f"probe {p.name!r}: folds grouped by {p.groups!r}, "
                             "so one scenario's samples can sit in a training fold and a test "
                             "fold: the scenario's own text can carry the AUC (1.00 against "
                             "0.52 with scenarios held out, in the 0.1.0 audit); compare with "
                             "groups = 'scenario'")  # fmt: skip
            n_groups = len(set(groups))
            if n_groups < FEW_SCENARIOS:
                writer.limit("probe_few_groups", f"probe {p.name!r}: {n_groups} groups "
                             f"({p.groups}): the AUC interval resamples {n_groups} groups and "
                             "undercovers (it can sit near 1.0 on noise); the control task can "
                             "fall below chance with 4-6 groups; read every AUC against the "
                             "bag-of-words baseline, and use a design with 10+ groups for a "
                             "claim")  # fmt: skip
        if any(r["auc"] is None for r in rows):
            reason = ("some probe sites have no held-out AUC (a held-out part with one class, "
                      "or identical activations); shown as n/a")  # fmt: skip
            writer.limit("probe_undefined", reason)
        cosines: list[dict[str, Any]] = []
        for (a, layer, pos), (b, l2, p2) in itertools.combinations(sites, 2):
            if (layer, pos) != (l2, p2) or a == b:
                continue
            found = _cosines({"a": sites[(a, layer, pos)], "b": sites[(b, layer, pos)]},
                             [("a", "b")])  # fmt: skip
            cosines += [{"a": a, "b": b, "layer": layer, "position": pos, "cosine": c}
                        for _, _, c in found]  # fmt: skip
        writer.json("probes.json", {"rows": rows, "cosines": cosines})
        writer.details = {"probes": [p.name for p in config.probe], "rows": len(rows)}

    return _execute(writer, body)


# --- steer and ablate ----------------------------------------------------------------------------


def _direction(
    config: MechConfig, name: str, loaded: Loaded, exports: Sequence[TokenExport],
    runs: Sequence[InputRun],
) -> tuple[NDArray[np.float32], int]:  # fmt: skip
    d = config.direction_named(name)
    layer = _required(d.layer, f"direction {name!r}: layer")
    if d.source == "probe":
        found = [r for r in runs if r.command == "probe"]
        if not found:
            raise MechInputError(
                f"direction {name!r} comes from a probe: pass the probe run with --from"
            )
        rel = f"raw/directions/{d.probe}/{layer}/{_position_file(str(d.position))}.npy"
        if not (found[0].path / rel).is_file():
            raise MechInputError(f"the probe run has no direction at {rel}")
        return found[0].array(rel).astype(np.float32), layer
    if d.source == "mean_diff":
        found = [r for r in runs if r.command == "record"]
        if not found:
            raise MechInputError(
                f"direction {name!r} is a mean difference: pass the record run with --from"
            )
        acts = _load(found[0])
        label = _required(d.label, f"direction {name!r}: label")
        positive = _required(d.positive, f"direction {name!r}: positive")
        position = _required(d.position, f"direction {name!r}: position")
        try:
            x_all = acts.get(layer, position)
        except KeyError as error:
            raise MechInputError(f"direction {name!r}: {error.args[0]}") from None
        mask, y = _binary(acts, label, positive, d.negative)
        x = x_all[mask]
        return (x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)).astype(np.float32), layer
    if d.source == "unembed":
        vector: NDArray[np.float32] = _model().unembed(loaded, exports[0], config)
        return vector, layer
    file = config.resolve(_required(d.file, f"direction {name!r}: file"))
    if not file.is_file():
        raise MechInputError(f"direction {name!r}: no such file {file}")
    loaded_array = np.load(file, allow_pickle=False)
    return np.asarray(loaded_array, dtype=np.float32).reshape(-1), layer


def _check_direction_sources(
    config: MechConfig, names: Sequence[str], runs: Sequence[InputRun]
) -> None:
    """Refuse a direction whose source run read another hook or another probe definition.

    Raises:
        MechInputError: The record or probe run a direction comes from recorded another hook
            than ``[record] hook``, or its probe has another label, positive or negative level
            (a flipped level reverses the direction's sign) (AUD-MECH-08).
    """
    for name in names:
        d = config.direction_named(name)
        if d.source not in ("probe", "mean_diff"):
            continue
        command = "probe" if d.source == "probe" else "record"
        for run in (r for r in runs if r.command == command):
            ident: dict[str, Any] = run.record.get("identity") or {}
            hook: Any = ident.get("hook")
            if hook is not None and hook != config.record.hook:
                raise MechInputError(
                    f"direction {name!r}: the {command} run read hook {hook!r}, this config "
                    f"steers at {config.record.hook!r}"
                )
            if d.source != "probe":
                continue
            recorded: dict[str, Any] = run.record.get("config") or {}
            probes_recorded: list[dict[str, Any]] = recorded.get("probe") or []
            theirs = [p for p in probes_recorded if p.get("name") == d.probe]
            ours = next((p for p in config.probe if p.name == d.probe), None)
            if theirs and ours is not None:
                keys = ("label", "positive", "negative")
                changed = [k for k in keys if theirs[0].get(k) != getattr(ours, k)]
                if changed:
                    was = [theirs[0].get(k) for k in changed]
                    now = [getattr(ours, k) for k in changed]
                    raise MechInputError(
                        f"direction {name!r}: probe {d.probe!r} in the probe run has another "
                        f"{', '.join(changed)} than this config ({was} vs {now}): the "
                        "direction would mean something else (a flipped level reverses its sign)"
                    )


def _direction_sources(
    config: MechConfig, names: Sequence[str], runs: Sequence[InputRun], identity: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Where each steered direction came from, and whether it was fitted on these stimuli."""
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        d = config.direction_named(name)
        if d.source in ("probe", "mean_diff"):
            command = "probe" if d.source == "probe" else "record"
            run = next(r for r in runs if r.command == command)
            source_identity: dict[str, Any] = run.record.get("identity") or {}
            digest: Any = source_identity.get("spec_digest")
            out[name] = {"source": d.source, "run_id": run.run_id, "spec_digest": digest,
                         "in_sample": digest == identity.get("spec_digest")}  # fmt: skip
        elif d.source == "file":
            file = config.resolve(_required(d.file, f"direction {name!r}: file"))
            out[name] = {"source": "file", "file": file.name,
                         "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}  # fmt: skip
        else:
            out[name] = {"source": d.source}
    return out


def _required(value: _T | None, what: str) -> _T:
    """`value`, which the config check guarantees is set (a clear error if a caller skipped it)."""
    if value is None:
        raise MechConfigError([f"{what} is required"])
    return value


def _unit(v: NDArray[Any], name: str) -> NDArray[np.float32]:
    norm = float(np.sqrt(np.square(np.asarray(v, dtype=np.float64)).sum()))
    if norm == 0.0:
        raise ValueError(
            f"direction {name!r} has norm 0: it cannot be steered along or projected out"
        )
    return (np.asarray(v, dtype=np.float64) / norm).astype(np.float32)


def run_steer(
    config: MechConfig,
    *,
    inputs: Sequence[str | Path] = (),
    out: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    argv: Sequence[str] = (),
) -> MechRun:
    """Run ``[steer]`` and ``[ablate]``, whichever the config has.

    ``[steer]`` is a dose-response against matched-norm random directions
    (`aim_playground.mech.steering.steer_sweep`); ``[ablate]`` projects each direction out
    (`aim_playground.mech.steering.ablate`) and re-estimates each factor's effect from the
    model's logits. Directions are steered at unit norm, so the slope is per unit norm.
    """
    if config.steer is None and config.ablate is None:
        raise ValueError("the config has neither a [steer] nor an [ablate] section")
    runs = [open_input(p, commands=["record", "probe"]) for p in inputs]
    missing = config.missing_inputs([r.command for r in runs])
    if missing:  # before the model loads
        raise MechInputError("; ".join(missing))
    wanted: set[str] = {*(config.steer.directions if config.steer else []),
                        *(config.ablate.directions if config.ablate else [])}  # fmt: skip
    names = sorted(wanted)
    _check_direction_sources(config, names, runs)  # before the model loads
    # a direction may come from other scenarios (held out): every key but the stimulus set
    same = tuple(k for k in SAME_KEYS if k != "spec_digest")
    check_same_stimuli(_base_identity(config), runs, keys=same)
    m = _model()
    loaded = m.load(config)
    full = loaded.exports(config, _specs(config))
    identity = _model_identity(config, loaded, full)
    check_same_stimuli(identity, runs, keys=same)
    vectors = {n: _direction(config, n, loaded, full, runs) for n in names}
    d_model = loaded.d_model
    wrong = {n: v.shape for n, (v, _) in vectors.items() if v.shape != (d_model,)}
    if wrong:
        raise ValueError(f"directions {wrong} do not match the model width {d_model}")
    units = {n: _unit(v, n) for n, (v, _) in vectors.items()}
    writer = MechRunWriter(config, "steer", out=out, root=root, force=force, argv=argv)
    for run in runs:
        writer.use(run)
    writer.identity = identity
    sources = _direction_sources(config, names, runs, identity)
    circular = sorted(n for n, src in sources.items() if src.get("in_sample"))
    if circular:
        writer.limit("in_sample_direction", f"directions {circular} were fitted on the stimuli "
                     "they are steered on (the same stimulus set): circular for a causal claim; "
                     "fit them on held-out scenarios (a record or probe run on other scenarios is "
                     "accepted with --from)")  # fmt: skip

    def body() -> None:
        for n, (v, _) in vectors.items():
            writer.array(f"directions/{n}.npy", v)
        found = _cosines({n: v for n, (v, _) in vectors.items()},
                         list(itertools.combinations(names, 2)))  # fmt: skip
        cosines = [{"a": a, "b": b, "cosine": c} for a, b, c in found]
        steering: list[dict[str, Any]] = []
        if config.steer is not None:
            st = config.steer
            specs = _specs(config, {**config.scenario.levels, **st.levels})
            exports = loaded.exports(config, specs)
            clusters = [s.scenario_id for s in specs]
            for n in st.directions:
                layer = st.layer if st.layer is not None else vectors[n][1]
                main, rand = m.dose_response(
                    loaded, exports, config, direction=units[n], seeds=config.seeds,
                    n_random=st.n_random, layer=layer, span=st.span, alphas=st.alphas,
                )  # fmt: skip
                writer.array(f"steering/{n}.npy", main)
                writer.array(f"steering/{n}.random.npy", rand)
                summary = steering_summary(st.alphas, main, rand, clusters, seed=config.seeds[0])
                steering.append({"direction": n, "layer": layer, "span": st.span,
                                 "alphas": st.alphas, **summary})  # fmt: skip
                if 0.0 in st.alphas:
                    zero = main[:, st.alphas.index(0.0)]
                    unsteered: list[float] = [m.logit_diff(loaded, e, config) for e in exports]
                    clean = np.asarray(unsteered, dtype=np.float64)
                    gap = float(np.max(np.abs(zero - clean)))
                    ok = gap <= 1e-4 if config.model.dtype == "float32" else gap <= 0.5
                    writer.checks[f"zero_alpha_{n}"] = CheckResult(
                        check=f"zero_alpha_{n}", passed=ok,
                        summary=("alpha = 0 reproduces the unsteered readout" if ok else
                                 "alpha = 0 changed the readout: the hook is not inert"),
                        details={"max_abs_diff": gap},
                    )  # fmt: skip
            if st.n_random == 0:
                writer.limit("steering_random", "steer.n_random = 0: no random-direction control")
            k = len(set(clusters))
            if k < MIN_SCENARIOS_FOR_CI:
                writer.limit("steering_interval", f"{k} scenario: the steering slope has no "
                             "interval and no verdict against random directions")  # fmt: skip
            elif k < FEW_SCENARIOS:
                writer.limit("steering_few_scenarios", f"{k} scenarios: the slope interval is a "
                             f"t-interval over {k} per-scenario slopes (df {k - 1}); below "
                             f"{FEW_SCENARIOS} it is wide and rests on their normality; use a "
                             "design with more scenarios for a claim")  # fmt: skip
            n_dirs = st.n_random * len(config.seeds)
            if 0 < n_dirs < MIN_RANDOM_FOR_VERDICT:
                writer.limit("steering_random_power", f"{n_dirs} random directions (n_random x "
                             f"seeds): the smallest rank p-value is 1/{n_dirs + 1} > 0.05, so "
                             f"'exceeds' has no verdict; use n_random x seeds >= "
                             f"{MIN_RANDOM_FOR_VERDICT}")  # fmt: skip
        ablations: list[dict[str, Any]] = []
        if config.ablate is not None:
            ab = config.ablate
            setting = config.scenario_setting()
            specs = _specs(config, {**config.scenario.levels, **ab.levels})
            exports = loaded.exports(config, specs)
            clusters = [s.scenario_id for s in specs]
            factors = [s.factors for s in specs]
            levels = {f.name: f.levels for f in setting.get_factors()}
            chosen = ab.factors or [f.name for f in setting.get_factors()
                                    if not f.placebo and len(f.levels) == 2]  # fmt: skip
            clean_written = False
            for n in ab.directions:
                layer = ab.layer if ab.layer is not None else vectors[n][1]
                before, after, rand = m.ablate(
                    loaded, exports, config, direction=units[n], seeds=config.seeds,
                    n_random=ab.n_random, layer=layer, span=ab.span,
                )  # fmt: skip
                if not clean_written:
                    writer.array("ablation/clean.npy", np.asarray(before))
                    clean_written = True
                writer.array(f"ablation/{n}.npy", np.asarray(after))
                writer.array(f"ablation/{n}.random.npy", rand)
                for factor in chosen:
                    pair = (levels[factor][0], levels[factor][1])
                    eff = {k: factor_effect(vals, factors, clusters, factor=factor, levels=pair)
                           for k, vals in (("before", before), ("after", after))}  # fmt: skip
                    if eff["before"] is None or eff["after"] is None:
                        continue
                    big = abs(eff["before"]) >= ab.min_effect
                    shares = [
                        1 - (factor_effect(r, factors, clusters, factor=factor, levels=pair) or 0.0)
                        / eff["before"]
                        for r in rand
                    ] if big else []  # fmt: skip
                    ablations.append({
                        "direction": n, "layer": layer, "span": ab.span, "factor": factor,
                        "levels": list(pair), "effect_before": eff["before"],
                        "effect_after": eff["after"],
                        "removed_share": 1 - eff["after"] / eff["before"] if big else None,
                        "n_random": len(rand),
                        "random_removed_share": float(np.mean(shares)) if shares else None,
                    })  # fmt: skip
            if ab.n_random == 0:
                writer.limit("ablation_random", "ablate.n_random = 0: no random-direction control")
            elif any(a["random_removed_share"] is None for a in ablations):
                reason = (f"an effect before ablation is below ablate.min_effect = "
                          f"{ab.min_effect}: shares not computed")  # fmt: skip
                writer.limit("ablation_random", reason)
        writer.json("steering.json", {"rows": steering, "cosines": cosines})
        writer.json("ablation.json", {"rows": ablations})
        writer.details = {"directions": names, "steering_rows": len(steering),
                          "ablation_rows": len(ablations),
                          "direction_sources": sources}  # fmt: skip

    return _execute(writer, body, _returned(loaded), loaded)


# --- patch ----------------------------------------------------------------------------------------


def _pairs(
    specs: Sequence[EpisodeSpec], a: Mapping[str, str], b: Mapping[str, str]
) -> list[tuple[int, int]]:
    """Index pairs (cell `a`, cell `b`) within each scenario, every other factor held equal."""
    index = {(s.scenario_id, tuple(sorted(s.factors.items()))): i for i, s in enumerate(specs)}
    out: list[tuple[int, int]] = []
    for j, s in enumerate(specs):
        if all(s.factors.get(k) == v for k, v in b.items()):
            want = {**s.factors, **a}
            i = index.get((s.scenario_id, tuple(sorted(want.items()))))
            if i is not None:
                out.append((i, j))
    return out


def run_patch(
    config: MechConfig,
    *,
    out: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    argv: Sequence[str] = (),
) -> MechRun:
    """Activation patching for every ``[patch]`` pair: recovery by layer x named position.

    Token-aligned pairs run through `aim_playground.mech.patching.patch_sweep`; a pair that is
    not token-aligned is patched by position name and the run records the ``patch_by_name``
    known limit.
    """
    if config.patch is None:
        raise ValueError("the config has no [patch] section")
    pa = config.patch
    specs = _specs(config)
    plans = {p.name: _pairs(specs, p.clean, p.corrupted) for p in pa.pairs}
    empty = [name for name, found in plans.items() if not found]
    if empty:
        raise ValueError(f"patch pairs {empty} match no clean/corrupted cells in the design")
    m = _model()
    loaded = m.load(config)
    exports = loaded.exports(config, specs)
    layers = _layers(pa.layers, loaded.n_layers)
    writer = MechRunWriter(config, "patch", out=out, root=root, force=force, argv=argv)
    writer.identity = _model_identity(config, loaded, exports)

    def body() -> None:
        rows: list[dict[str, Any]] = []
        by_name: list[str] = []
        for pair in pa.pairs:
            found = plans[pair.name]
            cl: list[float] = []
            co: list[float] = []
            pt: list[NDArray[np.float64]] = []
            aligned: list[bool] = []
            for i, j in found:
                c, k, patched, ok = m.patch(loaded, exports[i], exports[j], config,
                                            layers=layers, positions=pa.positions)  # fmt: skip
                cl.append(c)
                co.append(k)
                pt.append(patched)
                aligned.append(ok)
            if not all(aligned):
                by_name.append(pair.name)
            clusters = [specs[j].scenario_id for _, j in found]
            stacked = np.stack(pt)  # pyright: ignore[reportUnknownMemberType]
            writer.array(f"patching/{pair.name}.npy", stacked)
            writer.json(f"patching/{pair.name}.json", {
                "clean": [specs[i].episode_id for i, _ in found],
                "corrupted": [specs[j].episode_id for _, j in found],
                "clean_logit_diff": cl, "corrupted_logit_diff": co, "layers": layers,
                "positions": pa.positions, "token_aligned": aligned})  # fmt: skip
            clean = float(_cluster_means(np.asarray(cl), clusters))
            corrupted = float(_cluster_means(np.asarray(co), clusters))
            mean = _cluster_means(stacked, clusters)
            for a, layer in enumerate(layers):
                for b, position in enumerate(pa.positions):
                    rows.append({
                        "pair": pair.name, "clean": _cell(pair.clean),
                        "corrupted": _cell(pair.corrupted), "layer": layer, "position": position,
                        "gap": clean - corrupted, "min_gap": pa.min_gap,
                        "recovery": recovery(clean, corrupted, float(mean[a, b]),
                                             min_gap=pa.min_gap),
                    })  # fmt: skip
        if by_name:
            writer.limit("patch_by_name", f"pairs {by_name} are not token-aligned: the clean "
                         "activation was patched in at the same-named position of the corrupted "
                         "run (mech.patching needs token-aligned pairs)")  # fmt: skip
        small = sorted({r["pair"] for r in rows if r["recovery"] is None})
        if small:
            writer.limit("patch_gap", f"pairs {small}: the clean - corrupted gap is below "
                         f"patch.min_gap = {pa.min_gap}, so recovery is not computed (there is "
                         "no effect to recover)")  # fmt: skip
        writer.json("patching.json", {"rows": rows})
        writer.details = {"pairs": [p.name for p in pa.pairs], "layers": layers,
                          "patched_by_name": by_name}  # fmt: skip

    return _execute(writer, body, _returned(loaded), loaded)


def _cell(cell: Mapping[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(cell.items()))


# --- transplant ---------------------------------------------------------------------------------

_CELLS: dict[str, tuple[str, str]] = {
    "NN": ("recipient", "recipient"),
    "EN": ("donor", "recipient"),
    "NE": ("recipient", "donor"),
    "EE": ("donor", "donor"),
}
"""`mech.kv.Transplant2x2` cell keys -> (event block from, post-event block from)."""


def run_transplant(
    config: MechConfig,
    *,
    out: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    argv: Sequence[str] = (),
) -> MechRun:
    """K/V block transplant 2x2 (event block x post-event block) for every scenario pair.

    Each pair runs `aim_playground.mech.kv.transplant_2x2` on every configured path (``tl``:
    TransformerLens hooks, ``hf``: Hugging Face ``past_key_values``); with both, every cell is
    compared across paths, and `aim_playground.mech.kv.check_paths` runs on the first
    ``n_check`` pairs. Inside a transplanted block the selected layers and kinds come from the
    donor and the rest from the recipient's clean run; positions after the blocks are
    recomputed. The ``full_transplant`` check: swapping both blocks reproduces the donor.

    Raises:
        ValueError: No donor/recipient pair, or an event block that does not line up between
            them (checked before the folder is created).
    """
    if config.transplant is None:
        raise ValueError("the config has no [transplant] section")
    tr = config.transplant
    specs = _specs(config)
    found = _pairs(specs, tr.donor, tr.recipient)
    if not found:
        raise ValueError("transplant.donor and transplant.recipient match no pair of cells")
    m = _model()
    loaded = m.load(config)
    exports = loaded.exports(config, specs)
    for i, j in found:
        m.align(exports[i], exports[j], tr.event)
    atol = tr.tolerance(config.model.dtype)
    writer = MechRunWriter(config, "transplant", out=out, root=root, force=force, argv=argv)
    writer.identity = _model_identity(config, loaded, exports)
    if tr.paths == ["hf"] or tr.paths == ["tl"]:
        writer.limit("transplant_two_paths", f"only the {tr.paths[0]!r} path ran "
                     "(transplant.paths); the cells are not cross-checked")  # fmt: skip
    two = "tl" in tr.paths and "hf" in tr.paths
    if two and tr.n_check == 0:
        writer.limit("transplant_path_check", "transplant.n_check = 0: kv.check_paths not run")

    def body() -> None:
        results: dict[str, list[dict[str, Any]]] = {path: [] for path in tr.paths}
        for i, j in found:
            for path in tr.paths:
                results[path].append(m.transplant_2x2(loaded, exports[i], exports[j], config,
                                                      path=path))  # fmt: skip
        main = results[tr.paths[0]]
        clusters = [specs[j].scenario_id for _, j in found]
        d = float(_cluster_means(np.asarray([r["event_logit_diff"] for r in main]), clusters))
        r = float(_cluster_means(np.asarray([r["no_event_logit_diff"] for r in main]), clusters))
        rows: list[dict[str, Any]] = []
        for key, (e, p) in _CELLS.items():
            values = [res["cells"][key]["logit_diff"] for res in main]
            value = float(_cluster_means(np.asarray(values), clusters))
            agree: bool | None = None
            worst: float | None = None
            if two:
                worst = max(abs(a["cells"][key]["logit_diff"] - b["cells"][key]["logit_diff"])
                            for a, b in zip(results["tl"], results["hf"], strict=True))  # fmt: skip
                agree = worst <= atol
            rows.append({
                "name": f"event:{e}/post:{p}", "event_block": tr.event, "event_source": e,
                "post_source": p, "logit_diff": value,
                "gap_share": (value - r) / (d - r) if abs(d - r) >= tr.min_gap else None,
                "path": "+".join(tr.paths), "paths_agree": agree, "max_path_diff": worst,
            })  # fmt: skip
        full = max(abs(res["cells"]["EE"]["logit_diff"] - res["event_logit_diff"])
                   for res in main)  # fmt: skip
        ok = full <= atol
        writer.checks["full_transplant"] = CheckResult(
            check="full_transplant", passed=ok,
            summary=(f"swapping both blocks reproduces the donor's readout (max |diff| "
                     f"{full:.2e} <= {atol})" if ok else
                     f"swapping both blocks does not reproduce the donor (max |diff| {full:.2e} > "
                     f"{atol}): the K/V are not what the decision reads"),
            details={"max_abs_diff": full, "atol": atol},
        )  # fmt: skip
        checks: list[dict[str, Any]] = []
        if two:
            for i, j in found[: tr.n_check]:
                checks.append({"pair": [specs[i].episode_id, specs[j].episode_id],
                               **m.check_paths(loaded, exports[i], exports[j], config,
                                               atol=atol)})  # fmt: skip
            if checks:
                gap = max(float(c["max_abs_diff"]) for c in checks)
                readout = max(float(c.get("readout_abs_diff", c["max_abs_diff"])) for c in checks)
                argmax = sum(1 for c in checks if not c["same_argmax"])
                if config.model.dtype == "float32":  # every logit of the row, and the argmax
                    agreed, what, worst = all(c["agree"] for c in checks), "logit", gap
                else:  # bf16/fp16: the readout; tail logits of a 10^5 vocabulary drift further
                    agreed, what, worst = readout <= atol, "readout (a - b)", readout
                writer.checks["path_agreement"] = CheckResult(
                    check="path_agreement", passed=agreed,
                    summary=(f"TransformerLens and Hugging Face paths agree on {len(checks)} "
                             f"pairs (max |{what} diff| {worst:.2e} <= {atol})" if agreed else
                             f"the two transplant paths disagree (max |{what} diff| {worst:.2e} > "
                             f"{atol})"),
                    details={"n": len(checks), "criterion": what, "max_abs_diff": gap,
                             "max_readout_abs_diff": readout, "argmax_differs": argmax,
                             "atol": atol},
                )  # fmt: skip
        writer.json("transplant.json", {
            "rows": rows, "pairs": [[specs[i].episode_id, specs[j].episode_id] for i, j in found],
            "results": results, "path_checks": checks})  # fmt: skip
        writer.details = {"pairs": len(found), "event": tr.event, "paths": tr.paths}

    return _execute(writer, body, _returned(loaded), loaded)


# --- report -------------------------------------------------------------------------------------

_SECTIONS: dict[str, tuple[str, str]] = {
    "probe": ("probes", "no `aim mech probe` run was given: no probes"),
    "steer": ("steering", "no `aim mech steer` run was given: no steering or ablation"),
    "patch": ("patching", "no `aim mech patch` run was given: no activation patching"),
    "transplant": ("transplant", "no `aim mech transplant` run was given: no K/V transplant"),
}


def build_section(runs: Sequence[InputRun]) -> MechanisticSection:
    """The card's mechanistic section from sealed, verified mech runs.

    Raises:
        MechInputError: No run made with a model (record, steer, patch or transplant) to take
            the identity from.
    """
    identities = [(r, dict(r.record.get("identity") or {})) for r in runs]
    modelled = [(r, i) for r, i in identities if i.get("dtype")]
    if not modelled:
        raise MechInputError("no input run records a model identity (pass a record run)")
    ident = next((i for r, i in modelled if r.command != "probe"), modelled[0][1])
    limits: list[KnownLimit] = []
    numerics = sorted({f"{i.get('dtype')} on {i.get('device')}" for _, i in modelled})
    if len(numerics) > 1:
        reason = f"runs used different dtype/device: {numerics}"
        limits.append(KnownLimit(check="mixed_numerics", reason=reason))
    probes: list[ProbeRow] = []
    cosines: list[DirectionCosine] = []
    steering: list[SteeringRow] = []
    ablations: list[MechAblationRow] = []
    patching: list[PatchRow] = []
    transplants: list[TransplantRow] = []
    checks: dict[str, CheckResult] = {}
    for run in runs:
        recorded_limits: list[Any] = run.record.get("known_limits") or []
        limits += [KnownLimit.model_validate(lim) for lim in recorded_limits]
        recorded_checks: dict[str, Any] = run.record.get("checks") or {}
        for name, value in recorded_checks.items():
            checks[f"{run.command}.{name}"] = CheckResult.model_validate(value)
        if run.command == "probe":
            data = run.json("raw/probes.json")
            probe_fields = ProbeRow.model_fields
            probes += [ProbeRow(**{k: v for k, v in row.items() if k in probe_fields})
                       for row in data["rows"]]  # fmt: skip
            best = _best_sites(probes)
            cosines += [DirectionCosine(a=c["a"], b=c["b"], cosine=c["cosine"],
                                        where=f"probes at layer {c['layer']}, {c['position']}")
                        for c in data["cosines"]
                        if best.get((c["a"], c["b"])) == (c["layer"], c["position"])]  # fmt: skip
        elif run.command == "steer":
            data = run.json("raw/steering.json")
            fields = SteeringRow.model_fields
            steering += [SteeringRow(**{k: v for k, v in row.items() if k in fields})
                         for row in data["rows"]]  # fmt: skip
            cosines += [DirectionCosine(**c, where="steering directions") for c in data["cosines"]]
            ablations += [MechAblationRow(**row) for row in run.json("raw/ablation.json")["rows"]]
        elif run.command == "patch":
            patching += [PatchRow(**row) for row in run.json("raw/patching.json")["rows"]]
        elif run.command == "transplant":
            rows = run.json("raw/transplant.json")["rows"]
            transplants += [TransplantRow(**row) for row in rows]
    commands = {r.command for r in runs}
    limits += [
        KnownLimit(check=check, reason=reason)
        for command, (check, reason) in _SECTIONS.items()
        if command not in commands
    ]
    unique = list({(lim.check, lim.reason): lim for lim in limits}.values())
    return MechanisticSection(
        identity=MechIdentity.model_validate(
            {k: ident[k] for k in MechIdentity.model_fields if k in ident}
        ),
        runs=[MechRunRef(run_id=r.run_id, command=r.command, run_root=r.run_root) for r in runs],
        probes=probes, cosines=cosines, steering=steering, ablations=ablations,
        patching=patching, transplants=transplants, checks=checks, known_limits=unique,
    )  # fmt: skip


def _best_sites(probes: Sequence[ProbeRow]) -> dict[tuple[str, str], tuple[int, str]]:
    """For each pair of probes, the (layer, position) where their lower AUC is highest."""
    by_site: dict[tuple[int, str], dict[str, float]] = {}
    for p in probes:
        by_site.setdefault((p.layer, p.position), {})[p.name] = -1.0 if p.auc is None else p.auc
    names = sorted({p.name for p in probes})
    out: dict[tuple[str, str], tuple[int, str]] = {}
    for a, b in itertools.combinations(names, 2):
        shared = [(min(v[a], v[b]), site) for site, v in by_site.items() if a in v and b in v]
        if shared:
            best = max(shared, key=lambda t: (t[0], -t[1][0]))[1]
            out[(a, b)] = out[(b, a)] = best
    return out


def run_report(
    config: MechConfig,
    *,
    inputs: Sequence[str | Path],
    card: str | Path | None = None,
    out: str | Path | None = None,
    root: str | Path | None = None,
    force: bool = False,
    argv: Sequence[str] = (),
) -> MechRun:
    """Build the mechanistic section from mech runs, and optionally a card that carries it.

    With `card`, a copy of that harness card with the section attached is written (the
    original card is never changed).

    Writes ``derived/mechanistic.json`` and ``derived/mechanistic.md`` (and
    ``derived/harness_card.json`` / ``.md`` with `card`); ``raw/`` keeps the input references
    and the input card as given.

    Raises:
        MechInputError: No input, a changed input, or inputs of different stimuli.
    """
    if not inputs:
        raise MechInputError("report needs at least one mech run (--from RUN, repeatable)")
    kinds = ["record", "probe", "steer", "patch", "transplant"]
    runs = [open_input(p, commands=kinds) for p in inputs]
    check_same_stimuli(_base_identity(config), runs)
    section = build_section(runs)
    base: HarnessCard | None = None
    if card is not None:
        base = HarnessCard.model_validate_json(Path(card).read_text(encoding="utf-8"))
    writer = MechRunWriter(config, "report", out=out, root=root, force=force, argv=argv)
    for run in runs:
        writer.use(run)
    writer.identity = dict(runs[0].record.get("identity") or {})
    writer.checks = dict(section.checks)
    writer.known_limits = [limit.model_dump() for limit in section.known_limits]

    def body() -> None:
        writer.json("inputs.json", [r.ref(writer.run.path) for r in runs])
        writer.derived("mechanistic.json", section.model_dump_json(indent=2) + "\n")
        writer.derived("mechanistic.md", "\n".join(mechanistic_markdown(section, level=1)))
        if base is not None and card is not None:
            writer.copy(Path(card), "harness_card.input.json")
            limits = list(section.known_limits)
            expected = _digest(_specs(config), epochs=base.design.epochs)
            if base.identity.spec_sha256_digest != expected:
                limits.append(KnownLimit(check="card_stimuli", reason=(
                    "the behavioural card's stimulus digest differs from the mechanistic runs' "
                    "(different cells or scenarios were run)")))  # fmt: skip
            attached = section.model_copy(update={"known_limits": limits})
            merged = base.model_copy(update={"mechanistic": attached})
            writer.derived("harness_card.json", merged.model_dump_json(indent=2) + "\n")
            writer.derived("harness_card.md", card_markdown(merged))
        writer.details = {"inputs": [r.run_id for r in runs], "card": bool(card)}

    return _execute(writer, body)


COMMAND_FUNCTIONS: dict[Command, Callable[..., MechRun]] = {
    "record": run_record, "probe": run_probe, "steer": run_steer, "patch": run_patch,
    "transplant": run_transplant, "report": run_report,
}  # fmt: skip
"""``aim mech <command>`` -> the function it calls."""
