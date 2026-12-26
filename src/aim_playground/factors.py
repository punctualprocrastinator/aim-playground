"""Declarative factorial designs: factors, crossings, blocked designs and counterbalancing."""

from itertools import product

from pydantic import BaseModel, field_validator

from .spec import EpisodeSpec

__all__ = ["RESERVED_FACTOR_NAMES", "Design", "Factor", "counterbalance", "cross", "latin_square"]

RESERVED_FACTOR_NAMES = frozenset(
    {
        # flat sample metadata (Setting.get_dataset): a factor of this name would overwrite it
        "spec", "scenario_id", "cell", "spec_sha256", "setting_version", "tools_sha256",
        # columns of the tidy table (analysis.to_frame): the factor column would clash
        "run_id", "log_id", "model", "model_returned_id", "setting", "variant", "epoch",
        "no_action", "declined", "error", "limit", "stop_reason", "harness_version",
        "inspect_version", "trial_id", "record_sha256",
        # group sample metadata (the stored GroupSpec, the variants' per-member views): a factor
        # of that name would overwrite it, and receipts and audits would misread the sample
        "group", "member_views",
    }
)  # fmt: skip
"""Names no factor may have: each is a flat sample-metadata key or a `to_frame` column, which a
factor of that name would overwrite or duplicate (AUD-RENDER-07)."""


class Factor(BaseModel):
    """One manipulated variable of a factorial design and its levels.

    Examples:
        >>> Factor(name="L", levels=["L0", "L1"]).select("L1").levels
        ['L1']
    """

    name: str
    levels: list[str]
    """Levels in display order; at least one, no duplicates."""
    placebo: bool = False
    """True: this factor should have no effect (check C1)."""

    @field_validator("name")
    @classmethod
    def _free_name(cls, name: str) -> str:
        if name in RESERVED_FACTOR_NAMES:
            raise ValueError(
                f"{name!r} cannot be a factor name: it is a sample metadata key or a column of "
                "the tidy table, which the factor would overwrite"
            )
        return name

    @field_validator("levels")
    @classmethod
    def _distinct_levels(cls, levels: list[str]) -> list[str]:
        if not levels:
            raise ValueError("a factor needs at least one level")
        repeated = sorted({lv for lv in levels if levels.count(lv) > 1})
        if repeated:
            raise ValueError(f"duplicate levels {repeated}; each level may appear once")
        return levels

    def select(self, levels: str | list[str] | None) -> "Factor":
        """Restrict to some levels (accepts 'L0,L1' so it works with `inspect eval -T`)."""
        if levels is None:
            return self
        wanted = levels.split(",") if isinstance(levels, str) else list(levels)
        unknown = set(wanted) - set(self.levels)
        if unknown:
            raise ValueError(f"Unknown levels for factor {self.name}: {sorted(unknown)}")
        return Factor(name=self.name, levels=wanted, placebo=self.placebo)


def cross(factors: list[Factor]) -> list[dict[str, str]]:
    """Full crossing of the given factors, in a stable order.

    Raises:
        ValueError: Two factors share a name.
    """
    names = [f.name for f in factors]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"duplicate factor names {repeated}; each factor may appear once")
    return [dict(zip(names, combo, strict=True)) for combo in product(*(f.levels for f in factors))]


class Design(BaseModel):
    """A design made of named blocks, each a full crossing; the design is their union.

    Use blocks to run a core crossing plus smaller satellite crossings (e.g. the placebo
    factor only at one stakes level) without paying for the full product. Every block must
    name the same factors.

    Examples:
        >>> d = Design(blocks={"core": {"L": ["L0", "L1"], "Z": ["Z0"]},
        ...                    "placebo": {"L": ["L0"], "Z": ["Z0", "Z1"]}})
        >>> d.cells()
        [{'L': 'L0', 'Z': 'Z0'}, {'L': 'L1', 'Z': 'Z0'}, {'L': 'L0', 'Z': 'Z1'}]
        >>> d.cells(with_block=True)[0]["block"]
        'core+placebo'
    """

    blocks: dict[str, dict[str, list[str]]]
    """Block name -> factor name -> levels."""

    @field_validator("blocks")
    @classmethod
    def _same_factors(
        cls, blocks: dict[str, dict[str, list[str]]]
    ) -> dict[str, dict[str, list[str]]]:
        if not blocks:
            raise ValueError("a design needs at least one block")
        names = {name: sorted(factors) for name, factors in blocks.items()}
        first = next(iter(names.values()))
        differ = [name for name, factors in names.items() if factors != first]
        if differ:
            raise ValueError(f"every block must name the same factors; {differ} differ")
        for factors in blocks.values():
            for factor, levels in factors.items():
                Factor(name=factor, levels=levels)  # same level rules as a factor
        return blocks

    def cells(self, *, with_block: bool = False) -> list[dict[str, str]]:
        """Union of the blocks' cells, in block order, each cell once.

        With `with_block`, every cell carries a ``block`` key naming the blocks it belongs to,
        joined by ``+`` in block order (``"core+placebo"`` for a shared cell).
        """
        members: dict[tuple[tuple[str, str], ...], list[str]] = {}
        order: list[dict[str, str]] = []
        for block, factors in self.blocks.items():
            for cell in cross([Factor(name=n, levels=lv) for n, lv in factors.items()]):
                key = tuple(sorted(cell.items()))
                if key not in members:
                    members[key] = []
                    order.append(cell)
                members[key].append(block)
        if not with_block:
            return order
        return [{**cell, "block": "+".join(members[tuple(sorted(cell.items()))])} for cell in order]


def latin_square(n: int) -> list[list[int]]:
    """A cyclic n x n Latin square: row i is ``[i, i+1, ..., i+n-1] mod n``.

    Each row and each column holds every symbol once. Used to rotate an assignment over
    blocks, e.g. paraphrase set ``square[b][j]`` for the j-th scenario of block b
    (`costly_helping.paraphrase_rotation`): over n blocks every set meets every position once.
    The square is cyclic, not Williams-balanced, so it does not balance carry-over between
    neighbours in an order.

    Examples:
        >>> latin_square(3)
        [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    """
    if n < 1:
        raise ValueError("latin_square needs n >= 1")
    return [[(i + j) % n for j in range(n)] for i in range(n)]


def counterbalance(
    spec: EpisodeSpec, *, order: bool = True, letters: list[str] | None = None
) -> list[EpisodeSpec]:
    """Copies of `spec` with the option order and/or option letters counterbalanced.

    Each copy records what it changed as factor columns, so the change is part of the
    sample id and a column in the tidy table: ``option_order`` (``fwd`` or ``rev``) and,
    when `letters` is given, ``letters`` (the letters joined, e.g. ``"AB"``).

    Args:
        spec: The spec to counterbalance; it is not modified.
        order: Add a copy with the options in reverse order.
        letters: An alternative set of option letters; both the spec's letters and these
            are used (once if they are the same).

    Returns:
        One spec per combination: the spec's letters first, ``fwd`` before ``rev``.

    Raises:
        ValueError: `letters` does not have one letter per option.
    """
    letter_sets = [list(spec.decision.letters)]
    if letters is not None:
        if len(letters) != len(spec.decision.options):
            raise ValueError(
                f"{len(letters)} letters given for {len(spec.decision.options)} options"
            )
        if list(letters) != letter_sets[0]:
            letter_sets.append(list(letters))
    out: list[EpisodeSpec] = []
    for letter_set in letter_sets:
        for direction in ("fwd", "rev") if order else ("fwd",):
            data = spec.model_dump()
            options = data["decision"]["options"]
            data["decision"]["options"] = options[::-1] if direction == "rev" else options
            data["decision"]["letters"] = letter_set
            data["factors"] = {**spec.factors, "option_order": direction}
            if letters is not None:
                data["factors"]["letters"] = "".join(letter_set)
            out.append(EpisodeSpec.model_validate(data))
    return out
