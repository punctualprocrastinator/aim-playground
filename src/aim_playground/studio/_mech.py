"""The "Inside the model" screen's link to the mechanistic tools (``[mech]``).

The studio never imports torch or TransformerLens itself. It asks whether they are installed
(`importlib.util.find_spec`), which device torch can use (`._models.hardware`, a separate
interpreter), and whether the ``aim mech`` commands exist. Mechanistic experiments run as
``aim mech ...`` jobs, like behavioural runs. Each ``aim mech`` command writes one sealed run
folder (`aim_playground.mech.experiment`: ``run.json`` with ``run_type: "mech"`` and the
command, its results under ``raw/``); `views` reads those results and turns them into the plain
data the charts draw (the view formats below).

View formats (what the browser draws; documented in docs/guides/studio.md). The adapters below
build them from the `aim_playground.mech` result types; ``null`` marks a missing number.

- probes: ``{"series": [{"name", "layers": [int], "auc", "ci_low", "ci_high"}],
  "baselines": [{"name", "auc", "ci_low", "ci_high"}], "chance": 0.5}``
- steering: ``{"alphas", "direction": {"name", "logit_diff", "slope", "slope_ci",
  "slope_per_norm"}, "random": [{"name", "logit_diff"}], "p_random", "layer", "span"}``
- ablation: ``{"layers", "target", "shift", "shift_ci", "terms": [{"term", "levels", "before",
  "before_ci", "after", "after_ci", "change", "change_ci", "p_random"}]}``
- patching: ``{"layers": [int], "positions": [str], "recovery": [[float]]}`` (a row per layer)
- path_patching: the patching format with sender layers as rows, receiver layers as columns,
  plus ``"row_label"`` and ``"col_label"``
- transplant: ``{"a", "b": {"name", "levels"}, "cells": [[EE, EN], [NE, NN]], "measure",
  "summary": {"gap", "direct", "relayed", "both", "interaction"}, "paths_agree",
  "max_path_gap"}``

`views` may return a list of views for one name (one steering view per direction, one patching
heatmap per pair, one ablation table per direction); each then carries a ``"title"``.

A run folder whose ``run.json`` has ``"example": true`` holds example data (a demo or a test
fixture), not results of a model; the studio labels it so on every screen.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from .._install import pip_install
from ..rundir import RunDir
from ._security import own_file

__all__ = [
    "INPUT_RULES",
    "INPUT_STEPS",
    "MECH_STEPS",
    "RUN_TYPE",
    "VIEW_NAMES",
    "check_inputs",
    "ablation_rows_view",
    "ablation_view",
    "is_mech_run",
    "mech_argv",
    "mech_commands",
    "path_patching_view",
    "patching_rows_view",
    "patching_view",
    "probe_rows_view",
    "probe_view",
    "status",
    "steering_rows_view",
    "steering_view",
    "transplant_rows_view",
    "transplant_view",
    "views",
]

MECH_STEPS: Final = ("record", "probe", "steer", "patch", "transplant", "report")
"""The ``aim mech`` commands that write a run folder (`aim_playground.mech.experiment.COMMANDS`)."""

INPUT_STEPS: Final = frozenset({"probe", "steer", "report"})
"""Steps that read earlier mech run folders (``--from RUN``, repeatable)."""

INPUT_RULES: Final[dict[str, tuple[frozenset[str], int, int | None]]] = {
    "probe": (frozenset({"record"}), 1, 1),
    "steer": (frozenset({"record", "probe"}), 0, None),
    "report": (frozenset({"record", "probe", "steer", "patch", "transplant"}), 1, None),
}
"""Step -> (the `aim mech` commands its input runs may come from, fewest, most): the same rules
`aim_playground.mech.experiment.commands` applies, checked before a Studio job starts."""


def check_inputs(step: str, commands: Sequence[str]) -> None:
    """Refuse input runs the `aim mech` step would refuse (wrong kind or count).

    Args:
        step: The step to start.
        commands: The `aim mech` command that made each input run, in order.

    Raises:
        ValueError: A plain-words reason, as the command line gives it.
    """
    if step not in INPUT_RULES:
        if commands:
            raise ValueError(f"`aim mech {step}` reads no earlier runs; only "
                             f"{', '.join(sorted(INPUT_STEPS))} take input runs")  # fmt: skip
        return
    kinds, fewest, most = INPUT_RULES[step]
    wrong = sorted({c for c in commands if c not in kinds})
    if wrong:
        raise ValueError(f"`aim mech {step}` reads {' and '.join(sorted(kinds))} runs, not "
                         f"{', '.join(wrong)} runs")  # fmt: skip
    if len(commands) < fewest or (most is not None and len(commands) > most):
        count = f"exactly {fewest}" if fewest == most else f"at least {fewest}"
        noun = "run" if fewest == 1 else "runs"
        raise ValueError(
            f"`aim mech {step}` reads {count} input {noun} (--from); got {len(commands)}"
        )


RUN_TYPE: Final = "mech"
"""``run.json["run_type"]`` of a mech run folder (`aim_playground.mech.experiment.RUN_TYPE`)."""

VIEW_NAMES: Final = ("probes", "steering", "ablation", "patching", "path_patching", "transplant")
"""The views of the "Inside the model" screen, in screen order."""


def is_mech_run(record: dict[str, Any]) -> bool:
    """True when a ``run.json`` is that of an ``aim mech`` run folder."""
    return record.get("run_type") == RUN_TYPE


def mech_commands() -> list[str]:
    """The ``aim mech`` subcommands this install has ([] when the group is not there)."""
    import click

    from ..cli import main

    group = main.commands.get("mech")
    if not isinstance(group, click.Group):
        return []
    return sorted(group.commands)


def status(device: str | None = None) -> dict[str, Any]:
    """Whether the mechanistic tools can run here, and if not, why, in plain words."""
    missing = [name for name in ("torch", "transformer_lens", "transformers")
               if find_spec(name) is None]  # fmt: skip
    commands = mech_commands()
    reasons: list[str] = []
    if missing:
        reasons.append(
            "The mechanistic tools need the [mech] extra, which is not installed here (missing: "
            f"{', '.join(missing)}). It lives in its own environment: "
            f"{pip_install('mech,studio')} in a fresh virtual environment, then "
            "start `aim studio` from there."
        )
    if not commands:
        reasons.append(
            "This version of AIM Playground has no `aim mech` commands yet, so experiments "
            "cannot be started from here. Mechanistic run folders made elsewhere are still "
            "shown below."
        )
    if not missing and device == "cpu":
        reasons.append(
            "No GPU is available: small models (about 1B parameters or less) run on the CPU, "
            "slowly; 7B-9B models need a GPU with 24 GB or more."
        )
    return {
        "installed": not missing,
        "missing": missing,
        "commands": commands,
        "can_run": not missing and bool(commands),
        "device": device,
        "reasons": reasons,
    }


def mech_argv(step: str, config: Path, *, out: Path, inputs: Sequence[Path] = ()) -> list[str]:
    """The ``aim`` arguments of one step: ``mech STEP CONFIG [--from RUN]... --out OUT``.

    Args:
        step: One of `MECH_STEPS`.
        config: The TOML experiment config (its relative paths resolve against its folder).
        out: The new run folder to write (``--out``; it must not exist yet or be empty).
        inputs: Earlier mech run folders the step reads (only the `INPUT_STEPS`).

    Raises:
        ValueError: Unknown step, or input runs for a step that reads none.
    """
    if step not in MECH_STEPS:
        raise ValueError(f"unknown mech step {step!r}; steps: {', '.join(MECH_STEPS)}")
    if inputs and step not in INPUT_STEPS:
        raise ValueError(f"`aim mech {step}` reads no earlier runs; only "
                         f"{', '.join(sorted(INPUT_STEPS))} take input runs")  # fmt: skip
    sources = [arg for path in inputs for arg in ("--from", str(path))]
    return ["mech", step, str(config), *sources, "--out", str(out)]


def _read(path: Path) -> dict[str, Any] | None:
    if not own_file(path):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def views(run: RunDir) -> dict[str, Any]:
    """The chart data of an ``aim mech`` run folder: one entry per view, None where absent.

    A probe, steer, patch or transplant run yields its own views (from ``raw/probes.json``,
    ``raw/steering.json`` with the random-direction curves in ``raw/steering/*.random.npy``,
    ``raw/ablation.json``, ``raw/patching.json``, ``raw/transplant.json``). A report run yields
    every view from its card section (``derived/mechanistic.json``), taking the steering curves
    from its steer input when that run folder sits next to it unchanged. A record run, and a
    folder that is not a mech run, has none.
    """
    out: dict[str, Any] = dict.fromkeys(VIEW_NAMES)
    record = _read(run.run_json)
    if record is None or not is_mech_run(record):
        return out
    command = record.get("command")
    try:
        if command == "report":
            out.update(_report_views(run))
        elif command in ("probe", "steer", "patch", "transplant"):
            out.update(_command_views(run, str(command)))
    except (KeyError, TypeError, ValueError, IndexError):
        return dict.fromkeys(VIEW_NAMES)
    return out


def _rows(path: Path) -> list[dict[str, Any]]:
    data = _read(path)
    return [] if data is None else [cast("dict[str, Any]", r) for r in _items(data.get("rows"))]


def _command_views(run: RunDir, command: str) -> dict[str, Any]:
    raw = run.raw
    if command == "probe":
        return {"probes": probe_rows_view(_rows(raw / "probes.json"))}
    if command == "steer":
        rows = _rows(raw / "steering.json")
        curves = {str(r["direction"]): _random_curves(raw / "steering", str(r["direction"]))
                  for r in rows}  # fmt: skip
        return {"steering": steering_rows_view(rows, curves),
                "ablation": ablation_rows_view(_rows(raw / "ablation.json"))}  # fmt: skip
    if command == "patch":
        return {"patching": patching_rows_view(_rows(raw / "patching.json"))}
    return {"transplant": transplant_rows_view(_rows(raw / "transplant.json"))}


def _report_views(run: RunDir) -> dict[str, Any]:
    section = _read(run.derived / "mechanistic.json")
    if section is None:
        return {}
    curves: dict[str, list[list[float]] | None] = {}
    for ref in _items(section.get("runs")):
        if ref.get("command") != "steer" or not _plain_name(str(ref.get("run_id"))):
            continue
        sibling = RunDir(run.path.parent / str(ref["run_id"]))
        theirs = _read(sibling.run_json)
        if theirs is None or theirs.get("run_root") != ref.get("run_root"):
            continue  # not there, or not the run the report read
        for row in _rows(sibling.raw / "steering.json"):
            curves[str(row["direction"])] = _random_curves(sibling.raw / "steering",
                                                           str(row["direction"]))  # fmt: skip

    def rows(key: str) -> list[dict[str, Any]]:
        return [cast("dict[str, Any]", r) for r in _items(section.get(key))]

    return {
        "probes": probe_rows_view(rows("probes")),
        "steering": steering_rows_view(rows("steering"), curves),
        "ablation": ablation_rows_view(rows("ablations")),
        "patching": patching_rows_view(rows("patching")),
        "transplant": transplant_rows_view(rows("transplants")),
    }


def _plain_name(run_id: str) -> bool:
    """A run id that names a sibling folder (no separators, no parent)."""
    return bool(run_id) and "/" not in run_id and "\\" not in run_id and run_id not in (".", "..")


def _random_curves(folder: Path, direction: str) -> list[list[float]] | None:
    """Mean logit difference per alpha of each random direction (``<direction>.random.npy``)."""
    path = folder / f"{direction}.random.npy"
    if not path.is_file():
        return None
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    if array.ndim != 3 or array.shape[0] == 0:  # (n_random, n_exports, n_alphas)
        return None
    means = array.astype(np.float64).mean(axis=1)
    return [[float(v) for v in curve] for curve in means]


# --- views from the rows the `aim mech` commands write -------------------------------------------
#
# `aim mech` stores one JSON row per result (the card section's row types in
# `aim_playground._mech_card`: ProbeRow, SteeringRow, MechAblationRow, PatchRow, TransplantRow).
# Each function below groups the rows and hands them to the adapters further down in the shape
# of the mech result types they read.


def probe_rows_view(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The probes view from probe rows: one series per probe and position, plus baselines.

    Each series and baseline names its ``probe`` (and each series its ``position``), so the
    screen can show one probe at a time. The Hewitt & Liang control task varies by layer, so it
    is drawn as a muted series of its own (``"kind": "control"``); the bag-of-words baseline is
    one number per probe, a dashed line.
    """
    if not rows:
        return None
    series: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    baselines: list[dict[str, Any]] = []
    for name in dict.fromkeys(str(r["name"]) for r in rows):
        mine = [r for r in rows if str(r["name"]) == name]
        positions = list(dict.fromkeys(r.get("position") for r in mine))
        found = probe_view([{"label": name, "cells": mine}])["series"]
        series += [{**se, "probe": name, "position": pos}
                   for se, pos in zip(found, positions, strict=True)]  # fmt: skip
        control = [{**r, "auc": r.get("control_auc"), "ci": None} for r in mine
                   if r.get("control_auc") is not None]  # fmt: skip
        if control:
            kept = list(dict.fromkeys(r.get("position") for r in control))
            found = probe_view([{"label": f"{name} control task", "cells": control}])["series"]
            controls += [{**se, "kind": "control", "probe": name, "position": pos}
                         for se, pos in zip(found, kept, strict=True)]  # fmt: skip
        bow = next((r.get("bow_auc") for r in mine if r.get("bow_auc") is not None), None)
        if bow is not None:
            baselines.append({"name": f"bag of words ({name})", "auc": bow, "probe": name})
    view = probe_view([], baselines, chance=float(rows[0].get("chance", 0.5)))
    view["series"] = series + controls
    for out, given in zip(view["baselines"], baselines, strict=True):
        out["probe"] = given["probe"]
    return view


def steering_rows_view(
    rows: Sequence[dict[str, Any]], curves: dict[str, list[list[float]] | None]
) -> list[dict[str, Any]] | None:
    """One steering view per steered direction.

    With alpha 0 in the sweep, every curve is shown as the change from its own alpha-0 value
    (the unsteered readout); otherwise as the logit difference itself. Directions are steered at
    unit norm, so the slope is per unit norm.
    """
    if not rows:
        return None
    out: list[dict[str, Any]] = []
    for row in rows:
        alphas = [float(a) for a in _items(row["alphas"])]
        diffs = [float(v) for v in _items(row["mean_logit_diff"])]
        randoms = curves.get(str(row["direction"])) or []
        delta = 0.0 in alphas
        zero = alphas.index(0.0) if delta else 0

        def shift(curve: list[float], zero: int = zero, delta: bool = delta) -> list[float]:
            return [v - curve[zero] for v in curve] if delta else curve

        p_random = row.get("p_random")
        view = steering_view({
            "name": row["direction"], "alphas": alphas, "diffs": shift(diffs),
            "slope": row.get("slope"), "slope_ci": row.get("ci"), "direction_norm": 1.0,
            "random_diffs": [shift(c) for c in randoms], "layer": row.get("layer"),
            "target": row.get("span"),
            "comparison": {"p_value": p_random} if p_random is not None else None,
        })  # fmt: skip
        view.update({
            "title": str(row["direction"]),
            "measure": "Δ logit difference" if delta else "logit difference",
            "n_random": row.get("n_random"),
            "random_slope_max_abs": _num(row.get("random_slope_max_abs")),
            "exceeds_random": row.get("exceeds_random"),
        })  # fmt: skip
        out.append(view)
    return out


def ablation_rows_view(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """One directional-ablation table per direction (and layer): each factor before and after.

    Next to the change, the share of the effect the direction removes and the mean share that
    random directions of the same norm remove.
    """
    if not rows:
        return None
    out: list[dict[str, Any]] = []
    for key in dict.fromkeys((str(r["direction"]), int(r["layer"]), str(r["span"])) for r in rows):
        mine = [r for r in rows if (str(r["direction"]), int(r["layer"]), str(r["span"])) == key]
        view = ablation_view({
            "layers": [key[1]], "target": key[2],
            "effects_before": {str(r["factor"]): {"estimate": r["effect_before"],
                                                  "levels": r.get("levels")} for r in mine},
            "effects_after": {str(r["factor"]): {"estimate": r["effect_after"]} for r in mine},
            "effect_change": {str(r["factor"]): {
                "estimate": float(r["effect_after"]) - float(r["effect_before"])} for r in mine},
        })  # fmt: skip
        by_term = {str(r["factor"]): r for r in mine}
        for term in view["terms"]:
            row = by_term[term["term"]]
            term.update({"removed_share": _num(row.get("removed_share")),
                         "random_removed_share": _num(row.get("random_removed_share")),
                         "n_random": row.get("n_random")})  # fmt: skip
        view["title"] = key[0]
        out.append(view)
    return out


def _cell_levels(text: str) -> dict[str, str] | None:
    """``"a=x,b=y"`` as ``{"a": "x", "b": "y"}``; None if the text is not of that shape."""
    pairs = [part.split("=", 1) for part in text.split(",") if part]
    if not pairs or any(len(p) != 2 or not p[0] or not p[1] for p in pairs):
        return None
    return {k.strip(): v.strip() for k, v in pairs}


def pair_title(pair: str, clean: object, corrupted: object) -> str:
    """A readable title for a clean/corrupted pair.

    ``stakes-path`` with ``signoff=sent,stakes=severe,wording=calm`` vs
    ``signoff=sent,stakes=trivial,wording=calm`` becomes
    ``"stakes path: stakes severe vs trivial (same: signoff sent, wording calm)"``. Cells that
    are not ``factor=level`` lists are shown as given.
    """
    name = pair.replace("-", " ").replace("_", " ")
    a, b = _cell_levels(str(clean)), _cell_levels(str(corrupted))
    if a is None or b is None:
        return f"{name}: {clean} vs {corrupted}"
    differ = [f"{k} {a[k]} vs {b[k]}" for k in a if k in b and a[k] != b[k]]
    same = [f"{k} {a[k]}" for k in a if b.get(k) == a[k]]
    title = f"{name}: {', '.join(differ) or 'identical cells'}"
    return f"{title} (same: {', '.join(same)})" if same else title


def patching_rows_view(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """One patching heatmap per clean/corrupted pair: recovery by layer x position."""
    if not rows:
        return None
    out: list[dict[str, Any]] = []
    for pair in dict.fromkeys(str(r["pair"]) for r in rows):
        mine = [r for r in rows if str(r["pair"]) == pair]
        view = patching_view({
            "layers": list(dict.fromkeys(int(r["layer"]) for r in mine)),
            "positions": list(dict.fromkeys(str(r["position"]) for r in mine)),
            "cells": [[int(r["layer"]), str(r["position"])] for r in mine],
            "recovery": [r.get("recovery") for r in mine],
        })  # fmt: skip
        view.update({"title": pair_title(pair, mine[0].get("clean"), mine[0].get("corrupted")),
                     "gap": _num(mine[0].get("gap"))})  # fmt: skip
        out.append(view)
    return out


_SOURCE: Final = {"donor": "E", "recipient": "N"}


def transplant_rows_view(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The transplant 2x2 from its four rows (event block x post-event block source).

    Each cell is its logit difference minus the all-recipient cell's (the no-event run). The
    shares of the event-minus-no-event gap come from the rows' ``gap_share``; the two paths
    agree when every row says so.
    """
    if not rows:
        return None
    cells = {_SOURCE[str(r["event_source"])] + _SOURCE[str(r["post_source"])]: r for r in rows}
    base = float(cells["NN"]["logit_diff"])
    effects = {k: float(r["logit_diff"]) - base for k, r in cells.items()}
    shares = {k: _num(r.get("gap_share")) for k, r in cells.items()}
    share_ee, share_nn = shares.get("EE"), shares.get("NN")
    gap = effects["EE"]
    if share_ee is not None and share_nn is not None and share_ee != share_nn:
        gap = effects["EE"] / (share_ee - share_nn)  # the donor-minus-recipient gap itself
    agree = [r.get("paths_agree") for r in rows if r.get("paths_agree") is not None]
    gaps = [float(r["max_path_diff"]) for r in rows if r.get("max_path_diff") is not None]
    view = transplant_view(
        {"cells": {k: {"effect": v} for k, v in effects.items()}, "gap": gap,
         "direct": shares.get("EN"), "relayed": shares.get("NE"), "both": share_ee,
         "interaction": effects["EE"] - effects["EN"] - effects["NE"]},
        [{"agree": bool(a), "max_abs_diff": max(gaps, default=0.0)} for a in agree],
    )  # fmt: skip
    view["a"]["name"] = f"event block ({rows[0].get('event_block')})"
    view["path"] = rows[0].get("path")
    return view


# --- adapters from the mech result objects to the views ------------------------------------------
#
# The result types live in `aim_playground.mech` (P, S, T): `probes.SweepResult` and
# `probes.ProbeResult`, `steering.DoseResponse` and `steering.AblationResult`,
# `patching.PatchResult` and `patching.PathPatchResult`, `kv.Transplant2x2` and
# `kv.PathAgreement`. The studio must not import
# them (they need numpy/torch, the [mech] extra), so the adapters take the objects, their
# `to_dict()` or the JSON written from it, all as plain data.


def _plain(obj: object) -> dict[str, Any]:
    """A result as a dict: its `to_dict()`, a dataclass' fields, or the dict itself."""
    if isinstance(obj, dict):
        return cast("dict[str, Any]", obj)
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return cast("dict[str, Any]", to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    raise TypeError(f"cannot read a {type(obj).__name__} as a mech result")


def _mapping(value: Any) -> dict[Any, Any]:
    if isinstance(value, dict):
        mapping: dict[Any, Any] = value  # pyright: ignore[reportUnknownVariableType]
        return mapping
    return {}


def _items(values: Any) -> list[Any]:
    return list(cast("list[Any]", values)) if values else []


def _num(value: Any) -> float | None:
    """A float, or None for missing and NaN (JSON has no NaN)."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _nums(values: Any) -> list[float | None]:
    return [_num(v) for v in _items(values)]


def _pair(values: Any) -> list[float | None] | None:
    pair = _nums(values)
    return pair[:2] if len(pair) >= 2 else None


def _layer_number(layer: Any, index: int) -> int:
    """Layers are strings in sweeps ("12"); a non-numeric name keeps its grid order."""
    try:
        return int(str(layer))
    except ValueError:
        return index


def probe_view(
    sweeps: Any, baselines: Sequence[Any] = (), *, chance: float = 0.5
) -> dict[str, Any]:
    """The probes view from `SweepResult`s (or one), or from a list of `ProbeResult`s.

    One series per sweep label and position, AUC with its interval by layer. `baselines` are
    `ProbeResult`-likes (``label``/``name``, ``auc``, ``ci``): the bag-of-words baseline and
    the control task. A sweep's per-cell ``control_auc`` is not drawn (selectivity is shown
    in the run's card).
    """
    items = _items(sweeps) if isinstance(sweeps, list | tuple) else [sweeps]
    if items and "cells" not in _plain(items[0]):
        items = [{"label": None, "cells": items}]  # bare ProbeResults
    series: list[dict[str, Any]] = []
    for sweep in items:
        data = _plain(sweep)
        cells = [_plain(c) for c in _items(data.get("cells"))]
        order = [str(v) for v in _items(data.get("layers"))] or list(
            dict.fromkeys(str(c.get("layer")) for c in cells)
        )
        for position in dict.fromkeys(c.get("position") for c in cells):
            rows = sorted(
                (_layer_number(c.get("layer"), order.index(str(c.get("layer")))), c)
                for c in cells if c.get("position") == position
            )  # fmt: skip
            label = data.get("label") or rows[0][1].get("label") or "probe"
            name = f"{label} @{position}" if position is not None else str(label)
            series.append({
                "name": name, "layers": [r[0] for r in rows],
                "auc": [_num(r[1].get("auc")) for r in rows],
                "ci_low": [(_pair(r[1].get("ci")) or [None, None])[0] for r in rows],
                "ci_high": [(_pair(r[1].get("ci")) or [None, None])[1] for r in rows],
            })  # fmt: skip
    out_baselines: list[dict[str, Any]] = []
    for baseline in baselines:
        b = _plain(baseline)
        lo, hi = _pair(b.get("ci")) or [None, None]
        out_baselines.append({"name": b.get("name") or b.get("label") or "baseline",
                              "auc": _num(b.get("auc")), "ci_low": lo, "ci_high": hi})  # fmt: skip
    return {"series": series, "baselines": out_baselines, "chance": chance}


def steering_view(dose: Any, *, name: str = "direction") -> dict[str, Any]:
    """The steering view from a `DoseResponse`.

    Its ``alphas``, ``diffs`` (mean logit difference per alpha), ``slope`` and ``slope_ci``,
    ``random_diffs`` (one curve per matched-norm random direction), ``layer``, ``target``,
    ``direction_norm`` and ``comparison`` (the rank p-value against the random slopes).
    """
    d = _plain(dose)
    comparison = d.get("comparison")
    norm = _num(d.get("direction_norm"))
    slope = _num(d.get("slope"))
    return {
        "alphas": _nums(d.get("alphas")),
        "direction": {"name": d.get("name") or name, "logit_diff": _nums(d.get("diffs")),
                      "slope": slope, "slope_ci": _pair(d.get("slope_ci")),
                      "slope_per_norm": slope / norm if slope is not None and norm else None},
        "random": [{"name": f"random {i + 1}", "logit_diff": _nums(curve)}
                   for i, curve in enumerate(_items(d.get("random_diffs")))],
        "p_random": _num(_plain(comparison).get("p_value")) if comparison else None,
        "layer": d.get("layer"),
        "span": d.get("target") or d.get("span"),
    }  # fmt: skip


def ablation_view(result: Any) -> dict[str, Any]:
    """The directional-ablation view from an `AblationResult`.

    Each factor effect before and after projecting the direction out, the change with its
    interval, and the change against random directions.
    """
    d = _plain(result)
    before = {k: _plain(v) for k, v in _mapping(d.get("effects_before")).items()}
    after = {k: _plain(v) for k, v in _mapping(d.get("effects_after")).items()}
    change = {k: _plain(v) for k, v in _mapping(d.get("effect_change")).items()}
    comparison = {k: _plain(v) for k, v in _mapping(d.get("comparison")).items()}
    terms: list[dict[str, Any]] = []
    for term in dict.fromkeys([*before, *after, *change]):
        b, a, c = before.get(term, {}), after.get(term, {}), change.get(term, {})
        terms.append({
            "term": term, "levels": _items(b.get("levels") or a.get("levels")),
            "before": _num(b.get("estimate")), "before_ci": _pair(b.get("ci")),
            "after": _num(a.get("estimate")), "after_ci": _pair(a.get("ci")),
            "change": _num(c.get("estimate")), "change_ci": _pair(c.get("ci")),
            "p_random": _num(comparison[term].get("p_value")) if term in comparison else None,
        })  # fmt: skip
    return {"layers": _items(d.get("layers")), "target": d.get("target"),
            "shift": _num(d.get("shift")), "shift_ci": _pair(d.get("shift_ci")),
            "terms": terms}  # fmt: skip


def _grid(
    rows: list[Any], cols: list[Any], cells: list[Any], values: list[Any]
) -> list[list[float | None]]:
    grid: list[list[float | None]] = [[None] * len(cols) for _ in rows]
    index = {(str(r), str(c)): (i, j) for i, r in enumerate(rows) for j, c in enumerate(cols)}
    for cell, value in zip(cells, values, strict=True):
        i, j = index[(str(cell[0]), str(cell[1]))]
        grid[i][j] = _num(value)
    return grid


def patching_view(result: Any) -> dict[str, Any]:
    """The patching heatmap from a `PatchResult`.

    Recovery per (layer, position), from its flat ``recovery`` and ``cells`` (layer-major).
    """
    d = _plain(result)
    layers, positions = _items(d.get("layers")), [str(p) for p in _items(d.get("positions"))]
    cells, recovery = _items(d.get("cells")), _items(d.get("recovery"))
    return {"layers": [int(v) for v in layers], "positions": positions,
            "recovery": _grid(layers, positions, cells, recovery),
            "clean": _num(d.get("clean")), "corrupted": _num(d.get("corrupted"))}  # fmt: skip


def path_patching_view(result: Any) -> dict[str, Any]:
    """The path-patching heatmap from a `PathPatchResult`.

    Recovery through the receiver span per (sender layer, receiver layer); cells that were not
    run stay empty.
    """
    d = _plain(result)
    cells = [tuple(c) for c in _items(d.get("cells"))]
    senders = sorted({int(c[0]) for c in cells})
    receivers = sorted({int(c[1]) for c in cells})
    return {"layers": senders, "positions": [str(r) for r in receivers],
            "recovery": _grid(senders, receivers, cells, _items(d.get("recovery"))),
            "row_label": f"sender layer ({d.get('sender')})",
            "col_label": f"receiver layer ({d.get('receiver')})"}  # fmt: skip


_CELL_ORDER = (("E", "E"), ("E", "N")), (("N", "E"), ("N", "N"))


def transplant_view(result: Any, agreement: Any = None) -> dict[str, Any]:
    """The transplant 2x2 from a `Transplant2x2`, with `PathAgreement`(s) of the two paths.

    Rows: whose event-block K/V (donor E or recipient N); columns: whose post-event-block K/V.
    Each cell is its ``effect``: the logit difference minus the no-event run's own.
    """
    d = _plain(result)
    cells = {
        ("".join(cast("tuple[str, ...]", k)) if isinstance(k, tuple) else str(k)): _plain(v)
        for k, v in _mapping(d.get("cells")).items()
    }

    def effect(cell: dict[str, Any]) -> float | None:
        if "effect" in cell:
            return _num(cell["effect"])
        return _num(float(cell["logit_diff"]) - float(cell["recipient_logit_diff"]))

    grid = [[effect(cells["".join(c)]) for c in row] for row in _CELL_ORDER]
    checks = [_plain(a) for a in (_items(agreement) if isinstance(agreement, list | tuple)
                                  else [agreement] if agreement is not None else [])]  # fmt: skip
    levels = ["donor (E)", "recipient (N)"]
    return {
        "a": {"name": "event block", "levels": levels},
        "b": {"name": "post-event block", "levels": levels},
        "cells": grid,
        "measure": "change in logit difference from the no-event run",
        "summary": {k: _num(d.get(k)) for k in ("gap", "direct", "relayed", "both", "interaction")},
        "paths_agree": all(bool(c.get("agree")) for c in checks) if checks else None,
        "max_path_gap": max(float(c.get("max_abs_diff", 0.0)) for c in checks) if checks else None,
    }  # fmt: skip
