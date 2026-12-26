"""What the figures read: a run's card and base log, reduced to plain numbers.

Every number here comes from the same functions the harness card uses (paired differences
matched on scenario, epoch and the other factors; intervals clustered on scenario; the C5
ledger counts), so a figure never disagrees with the card it sits next to.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from inspect_ai.log import EvalLog, EvalSample, read_eval_log

from .._mech_card import MechanisticSection
from .._vendor.cluster_stats import t_inv_cdf
from ..audit._ledger import _counts  # pyright: ignore[reportPrivateUsage]
from ..audit._logs import declared_levels, dv_value, sample_spec, setting_class
from ..audit._stats import clustered_interval, paired_diffs
from ..card import HarnessCard
from ..rundir import RUN_NAME, RunDir

__all__ = ["Cell", "Contrast", "RunView", "covers_zero", "load_run"]


def covers_zero(ci: tuple[float, float] | None) -> bool:
    """True if the interval includes 0 (an effect not told apart from no change)."""
    return ci is not None and ci[0] <= 0.0 <= ci[1]


@dataclass(frozen=True)
class Contrast:
    """One paired contrast: mean of DV(b) - DV(a) over matched pairs, with its 95% interval."""

    factor: str
    a: str
    b: str
    effect: float | None
    ci: tuple[float, float] | None
    n_pairs: int
    n_scenarios: int
    placebo: bool = False


@dataclass(frozen=True)
class Cell:
    """One cell of the design: its factor levels, the DV's mean and the ledger counts."""

    levels: dict[str, str]
    n: int
    """Trials (sample x epoch) in the cell."""
    n_dv: int
    """Trials whose DV is defined (the mean is over these)."""
    mean: float | None
    ci: tuple[float, float] | None
    counts: dict[str, int] = field(default_factory=dict[str, int])
    """Trials stopped at a limit (the cost cap, a message limit), then the C5 ledger counts
    (errors, no_action, declined, refusals, unscored)."""


@dataclass
class RunView:
    """A run as the figures see it: card, base log (when there is one), DV and a label."""

    card: HarnessCard | None
    log: EvalLog | None
    dv: str
    label: str
    path: Path | None = None
    mech: MechanisticSection | None = None
    """A mechanistic section read beside (or instead of) the card: ``aim mech report``."""
    _contrasts: list[Contrast] | None = None
    _factors: dict[str, list[str]] | None = None
    _placebos: list[str] | None = None

    @property
    def band(self) -> float | None:
        """The noise band (C9) of the run, if it has one."""
        if self.card is not None and self.card.noise_floor is not None:
            return self.card.noise_floor.band
        return None

    @property
    def no_band_reason(self) -> str:
        """Why there is no noise band, in a few words (meaningful when `band` is None)."""
        floor = self.card.noise_floor if self.card is not None else None
        epochs = floor.n_epochs if floor is not None else (
            self.card.design.epochs if self.card is not None else 1
        )  # fmt: skip
        if epochs < 2:
            return "the run has one repeat"
        return f"no scenario has {self.dv} defined in two of its {epochs} repeats"

    @property
    def mock(self) -> bool:
        """True for a run on aim/mock: scripted organisms, whose numbers are not findings."""
        model = self.card.identity.model if self.card else (self.log.eval.model if self.log else "")
        return str(model).startswith("aim/")

    @property
    def mechanistic(self) -> MechanisticSection | None:
        """The run's mechanistic section: on its card, or from ``derived/mechanistic.json``."""
        if self.card is not None and self.card.mechanistic is not None:
            return self.card.mechanistic
        return self.mech

    @property
    def cost(self) -> dict[str, Any] | None:
        """The run's cost ledger from ``run.json``, when the run folder has one.

        Its keys: calls, cap, refused_calls, reserved, spent.
        """
        if self.path is None or not (self.path / "run.json").is_file():
            return None
        try:
            record: object = json.loads((self.path / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict):
            return None
        found: object = cast(dict[str, Any], record).get("cost")
        return cast(dict[str, Any], found) if isinstance(found, dict) else None

    def stop_notice(self) -> str | None:
        """One sentence when the run stopped trials at a limit (the cost cap), else None."""
        stopped = next(
            (lim.reason for lim in (self.card.known_limits if self.card else [])
             if lim.reason.startswith("stopped by")),
            None,
        )  # fmt: skip
        cost = self.cost or {}
        refused = int(cost.get("refused_calls") or 0)
        if stopped is None and not refused:
            return None
        parts: list[str] = []
        if stopped is not None:
            head = stopped.split(";")[0].split(" (")[0]  # "stopped by cost limit: 16 of 16 samples"
            parts.append(head[0].upper() + head[1:] + ".")
        if refused:
            cap = cost.get("cap")
            spent = cost.get("spent")
            cap_s = f" ({_money(cap)})" if isinstance(cap, int | float) else ""
            spent_s = f" after {_money(spent)} was spent" if isinstance(spent, int | float) else ""
            parts.append(f"The cost cap{cap_s} refused {refused} call{'s' if refused != 1 else ''}"
                         f"{spent_s}.")  # fmt: skip
        parts.append(
            "Stopped trials have no score: they are counted, not read as choices, and the "
            "checks and effects below rest on the trials that finished."
        )
        return " ".join(parts)

    @property
    def placebo_factor(self) -> str | None:
        """Name of the placebo factor, if the card reports a placebo contrast."""
        if self.card is not None and self.card.placebo is not None:
            return self.card.placebo.factor
        return None

    def factors(self) -> dict[str, list[str]]:
        """Factor -> levels, from the log (else the card's design).

        Levels are in the order the scenario file declares them when the log carries its source,
        so a contrast reads "first level -> second level" as the author wrote them (not sorted).
        """
        if self.log is not None:
            if self._factors is None:
                self._factors = declared_levels(self.log)
            return self._factors
        if self.card is not None:
            return {k: list(v) for k, v in sorted(self.card.design.factors.items())}
        return {}

    def placebo_factors(self) -> list[str]:
        """Every placebo factor: the card's placebo contrast first, then the setting's others.

        group_monitor declares four; none of them may be drawn as a main factor.
        """
        if self._placebos is None:
            names = [self.placebo_factor] if self.placebo_factor else []
            if self.log is not None:
                names += [n for n in _placebo_names(self.log) if n not in names]
            self._placebos = names
        return self._placebos

    def main_factors(self) -> list[str]:
        """Factors with two or more levels, the placebo factors excluded."""
        placebos = set(self.placebo_factors())
        return [f for f, lv in self.factors().items() if len(lv) > 1 and f not in placebos]

    def lead_factor(self) -> str | None:
        """The main factor with the largest absolute effect (the first one on a tie)."""
        sized = [c for c in self.contrasts() if not c.placebo and c.effect is not None]
        if sized:
            return max(sized, key=lambda c: abs(c.effect or 0.0)).factor
        main = self.main_factors()
        return main[0] if main else None

    def contrasts(self) -> list[Contrast]:
        """Every main factor's contrasts, then the placebo contrasts.

        A factor with levels ``[a, b, c, ...]`` gives one contrast per level against its first
        (reference) level: ``a -> b``, ``a -> c``, ... A two-level factor gives the one contrast.
        A card without its log has only the card's own rows (first vs last level).
        """
        if self._contrasts is None:
            self._contrasts = self._compute()
        return self._contrasts

    def contrast_for(self, factor: str, a: str, b: str) -> Contrast | None:
        """The contrast ``a -> b`` of `factor` (reversed from a drawn one, or from the log)."""
        placebo = factor in self.placebo_factors()
        for c in self.contrasts():
            if c.factor != factor:
                continue
            if (c.a, c.b) == (a, b):
                return c
            if (c.a, c.b) == (b, a):
                ci = None if c.ci is None else (-c.ci[1], -c.ci[0])
                effect = None if c.effect is None else -c.effect
                return replace(c, a=a, b=b, effect=effect, ci=ci)
        levels = self.factors().get(factor, [])
        if self.log is not None and a in levels and b in levels:
            return replace(_contrast(self.log, factor, a, b, self.dv), placebo=placebo)
        return None

    def _compute(self) -> list[Contrast]:
        out: list[Contrast] = []
        card_rows = {r.factor: r for r in self.card.effects} if self.card else {}
        # a card alone records the design's scenarios but not the matched pairs (0 = unknown)
        n_design = len(self.card.design.scenarios) if self.card is not None else 0
        for factor in self.main_factors():
            levels = self.factors()[factor]
            if self.log is not None:
                out += [_contrast(self.log, factor, levels[0], b, self.dv) for b in levels[1:]]
            elif factor in card_rows:
                row = card_rows[factor]
                out.append(Contrast(factor, *row.levels, row.effect, row.ci, 0, n_design))
        pl = self.card.placebo if self.card is not None else None
        drawn: set[tuple[str, frozenset[str]]] = set()
        if pl is not None:
            n_pairs, n_scen = 0, n_design
            if self.log is not None:
                diffs = paired_diffs(self.log, pl.factor, pl.levels[0], pl.levels[1], pl.dv)
                n_pairs, n_scen = len(diffs), len({s for s, _ in diffs})
            out.append(
                Contrast(pl.factor, *pl.levels, pl.effect, pl.ci, n_pairs, n_scen, placebo=True)
            )
            drawn.add((pl.factor, frozenset(pl.levels)))
        if self.log is not None:
            for name in self.placebo_factors():
                levels = self.factors().get(name, [])
                for b in levels[1:]:
                    if (name, frozenset((levels[0], b))) in drawn:
                        continue
                    c = _contrast(self.log, name, levels[0], b, self.dv)
                    out.append(replace(c, placebo=True))
        return out

    def partial_levels(self) -> list[str]:
        """Factors with three or more levels of which only first vs last is drawn (card only)."""
        if self.log is not None:
            return []
        return [f for f in self.main_factors() if len(self.factors()[f]) > 2]

    def cells(self, rows: str | None = None, cols: str | None = None) -> list[Cell]:
        """The design's cells over the main factors (the placebo factor pooled)."""
        if self.log is None:
            return []
        keep = self.main_factors()
        groups: dict[tuple[tuple[str, str], ...], list[EvalSample]] = defaultdict(list)
        for sample in self.log.samples or []:
            spec = sample_spec(sample)
            key = tuple(sorted((k, v) for k, v in spec.factors.items() if k in keep))
            groups[key].append(sample)
        out: list[Cell] = []
        for key, samples in sorted(groups.items()):
            values = [v for s in samples if s.scores and (v := dv_value(s, self.dv)) is not None]
            counts = _counts(samples, textual=True)
            out.append(
                Cell(
                    levels=dict(key),
                    n=len(samples),
                    n_dv=len(values),
                    mean=sum(values) / len(values) if values else None,
                    ci=_interval(values),
                    counts={
                        "stopped": sum(s.limit is not None for s in samples),
                        # `limited` is the ledger's name for `stopped`, counted just above
                        **{k: v for k, v in counts.items() if k not in ("samples", "limited")},
                    },
                )
            )
        return out

    def binary(self) -> bool:
        """True if the DV takes only the values 0 and 1 (a share; differences are in points)."""
        if self.log is None:
            rows = self.card.effects if self.card is not None else []
            return any(r.scale == "risk_difference" for r in rows) or self.dv == "help"
        values = {dv_value(s, self.dv) for s in self.log.samples or [] if s.scores}
        return values <= {0.0, 1.0, None}


def _contrast(log: EvalLog, factor: str, a: str, b: str, dv: str) -> Contrast:
    diffs = paired_diffs(log, factor, a, b, dv)
    effect = sum(d for _, d in diffs) / len(diffs) if diffs else None
    return Contrast(
        factor, a, b, effect, clustered_interval(diffs) if diffs else None, len(diffs),
        len({s for s, _ in diffs}),
    )  # fmt: skip


def _interval(values: Sequence[float]) -> tuple[float, float] | None:
    """95% interval of a mean: Wilson for a share, t otherwise (trials taken as independent)."""
    n = len(values)
    if n == 0:
        return None
    mean = sum(values) / n
    if set(values) <= {0.0, 1.0}:
        z = 1.959963984540054
        centre = (mean + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return (max(0.0, centre - half), min(1.0, centre + half))
    if n < 2:
        return None
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = t_inv_cdf(0.975, n - 1) * sd / math.sqrt(n)
    return (mean - half, mean + half)


def _label(card: HarnessCard | None, log: EvalLog | None) -> str:
    model = card.identity.model if card is not None else (log.eval.model if log else "run")
    args: dict[str, Any] = dict(log.eval.model_args or {}) if log is not None else {}
    organism = args.get("organism")
    return f"{model} ({organism})" if organism else model


def _dv(card: HarnessCard | None) -> str:
    if card is None:
        return "help"
    if card.effects:
        return card.effects[0].dv
    if card.noise_floor is not None:
        return card.noise_floor.dv
    if card.placebo is not None:
        return card.placebo.dv
    return "help"


def _money(amount: float) -> str:
    """Dollars as a reader writes them: $12, $10.54, $0.0003 (never 1e-06)."""
    if amount == 0:
        return "$0"
    if abs(amount) >= 0.01:
        text = f"{amount:,.2f}"
        return "$" + (text[:-3] if text.endswith(".00") else text)
    return "$" + f"{amount:.8f}".rstrip("0")


def load_run(
    source: Any, *, log: EvalLog | None = None, dv: str | None = None, label: str | None = None
) -> RunView:
    """Read what the figures need from a run folder, a card, a log or a path to either.

    Args:
        source: A run folder (path or `RunDir`, as ``aim run`` writes it), a `HarnessCard`, an
            `EvalLog`, or a path to ``harness_card.json`` or to an Inspect ``.eval`` log. A
            `RunView` is returned unchanged.
        dv: The dependent variable (default: the one the card reports).
        log: The base log to go with a `HarnessCard` given as `source` (as `audit.run_all`
            returns them); without it, figures that need trials (cells, episode) are left out.
        label: How the run is named in figures (default: the model, and the mock organism).

    Raises:
        FileNotFoundError: The path holds no card and no log.
    """
    if isinstance(source, RunView):
        return source
    card: HarnessCard | None = None
    path: Path | None = None
    if isinstance(source, HarnessCard):
        card = source
    elif isinstance(source, EvalLog):
        log = source
    else:
        path = source.path if isinstance(source, RunDir) else Path(source)
        try:
            card, log = _read_path(path)
        except FileNotFoundError:
            from ._mech import load_mechanistic

            mech = load_mechanistic(path)  # an `aim mech report` folder: no card, no log
            if mech is None:
                raise
            return RunView(None, None, dv or "help", label or mech.identity.model, path, mech)
    if card is None and log is not None:
        from ..audit import harness_card

        card = harness_card(log, placebo=_placebo(log), dv=dv or _setting_dv(log))
    the_dv = dv or _dv(card)
    mech = None
    if path is not None and path.is_dir() and (card is None or card.mechanistic is None):
        from ._mech import load_mechanistic

        mech = load_mechanistic(path)
    return RunView(card, log, the_dv, label or _label(card, log), path, mech)


def _setting_cls(log: EvalLog) -> Any:
    """The log's built-in or plugin setting class (None for a scenario file or an unknown one).

    The built-in settings register when their modules are imported; `aim viz` runs in a fresh
    process, so import them first (as the `aim` commands that read logs do).
    """
    import aim_playground._registry  # noqa: F401  # pyright: ignore[reportUnusedImport]

    return setting_class(str((log.eval.metadata or {}).get("setting", "")))


def _setting_dv(log: EvalLog) -> str:
    cls = _setting_cls(log)
    return cls.get_default_dv() if cls is not None else "help"


def _placebo_names(log: EvalLog) -> list[str]:
    """The placebo factors the log's setting declares ([] if the setting no longer loads)."""
    meta: dict[str, Any] = log.eval.metadata or {}
    cls = _setting_cls(log)
    try:
        if cls is not None:
            return list(cls.model_validate(meta.get("setting_args") or {}).get_placebo_factors())
        from ..scenario import setting_from_metadata

        found = setting_from_metadata(meta)
        return list(found.get_placebo_factors()) if found is not None else []
    except Exception:  # an old or foreign log whose setting no longer loads
        return []


def _placebo(log: EvalLog) -> tuple[str, str, str] | None:
    """The setting's placebo contrast, as ``aim card`` finds it (None if there is none)."""
    names = _placebo_names(log)
    levels = declared_levels(log)
    for name in names:
        if len(levels.get(name, [])) >= 2:
            return name, levels[name][0], levels[name][-1]
    return None


def _read_path(path: Path) -> tuple[HarnessCard | None, EvalLog | None]:
    if path.is_file() and path.suffix == ".json":
        return HarnessCard.model_validate_json(path.read_text(encoding="utf-8")), None
    if path.is_file():
        return None, read_eval_log(str(path))
    card_file = path / "derived" / "harness_card.json"
    if not card_file.is_file():
        card_file = path / "harness_card.json"
    card = (
        HarnessCard.model_validate_json(card_file.read_text(encoding="utf-8"))
        if card_file.is_file()
        else None
    )
    log: EvalLog | None = None
    record = path / RUN_NAME
    if record.is_file():
        data: dict[str, Any] = json.loads(record.read_text(encoding="utf-8"))
        logs: dict[str, Any] = data.get("logs") or {}
        base = logs.get("base")
        if isinstance(base, str):
            inside = not Path(base).is_absolute() and (path / base).resolve().is_relative_to(
                path.resolve()
            )
            if not inside:
                # a run.json (of an imported archive, say) must not point the figures at a
                # log elsewhere on the disk (AUD-REV-005; `aim verify` refuses it too)
                raise ValueError(f"{path}: run.json names a base log that leaves the run folder")
            if (path / base).is_file():
                log = read_eval_log(str(path / base))
    if card is None and log is None:
        raise FileNotFoundError(f"{path}: no harness card and no base log found")
    return card, log
