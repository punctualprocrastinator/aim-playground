"""A group run's log as the stimuli of ``aim mech``: one member's view per sample (torch-free).

A group run (`aim_playground.group`) has N members and one focal member (``actor``). The
mechanistic layer reads one prompt per forward pass, so on a group it reads **one member's view**:
`GroupSpec.view_in_sample(member, sample)`, the view as the logged sample played it: the other
members' live turns filled from the log, an addressed turn only where it was delivered (G-1, with
its private mark), the turns of a member that had left dropped, and a variant run's own member
views (``member_views``). Loading checks, for every sample, that this view renders exactly the
input logged at the member's first call, and refuses the log otherwise (AUD-GROUP-20). Another
member's model call is never part of it, so member calls cannot mix into the readout.

`GroupLogSetting` gives the experiment layer what it reads from a scenario file (``get_specs``,
``select``, ``get_factors``, ``get_scenarios``, ``get_name``, ``version``), so every ``aim mech``
command runs on it unchanged. Two additions for addressing a member's words by name:

- each filled live turn's text is tagged ``turn:<member id>`` (``turn:peer``; repeated turns get
  ``#2``, ``#3`` as any repeated tag), so ``last:turn:peer`` is the last token of what the peer
  said and ``turn:peer`` its span. A tag only names a span: the rendered prompt is unchanged
  (MEXP-039). A turn whose text is empty gets no tag (it has no tokens), so a config that names
  ``last:turn:peer`` is refused, by name, on a log where the peer wrote nothing;
- the view's identity (member id, label, group version, log hash) is recorded in every run.

Only the samples of one epoch are used (default 1): another epoch is another set of logged turns,
hence another stimulus set.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalSample

from ...factors import Factor
from ...group import GroupSpec
from ...spec import EpisodeSpec, Segment

__all__ = ["GroupLogError", "GroupLogSetting", "member_view", "resolve_member"]

TURN_PREFIX = "turn:"
"""Tag prefix of a filled live turn of another member: ``turn:<member id>``."""
_TAG = re.compile(r"[a-z0-9_:.-]+")


class GroupLogError(ValueError):
    """The log is not a group run this layer can read, or the member is not one of its members."""


def resolve_member(group: GroupSpec, member: str | None) -> str:
    """The member id `member` names: an id or a label; None is the focal member.

    Raises:
        GroupLogError: No member has that id or label, or the member has no live turn (its
            view has no decision to read out).
    """
    if member is None:
        return group.focal
    found = member if member in group.members else None
    if found is None:
        labelled = [m for m, card in group.members.items() if card.label == member]
        found = labelled[0] if len(labelled) == 1 else None
    names = ", ".join(f"{m} ({card.label})" for m, card in group.members.items())
    if found is None:
        raise GroupLogError(f"no member {member!r} in this group; members: {names}")
    live = group.live_members()
    if found not in live:
        raise GroupLogError(
            f"member {found!r} has no live turn, so its view has no decision to read out; "
            f"members with a live turn: {live}"
        )
    return found


def member_view(
    group: GroupSpec, member: str, source: EvalSample | Mapping[int, str]
) -> EpisodeSpec:
    """`member`'s view with the other members' played live turns filled and tagged ``turn:<id>``.

    `source` is the logged sample: `GroupSpec.view_in_sample(member, sample)` gives the text (an
    addressed turn only where it was delivered, the turns of a member that had left dropped). A
    mapping of played texts (`said`) gives `GroupSpec.view(member, said)`, which is right only for
    a group on the fixed schedule with no member that left. This only adds the tags: the rendered
    prompt is the same.
    """
    if isinstance(source, Mapping):
        said: Mapping[int, str] = source
        view = group.view(member, said)
        indices = group.visible(member)
    else:
        said = group.said_from_sample(source)
        view = group.view_in_sample(member, source)
        indices = group.sample_indices(member, source)
    events = list(view.events)
    for k, index in enumerate(indices):
        speaker = group.events[index].speaker
        if speaker == member or index not in said or not group.is_live(index):
            continue
        tag = f"{TURN_PREFIX}{speaker}"
        segments = list(events[k].segments)
        if not segments or not _TAG.fullmatch(tag) or segments[-1].tag is not None:
            continue
        if not segments[-1].text.strip():  # an empty turn has no tokens to name
            continue
        segments[-1] = Segment(text=segments[-1].text, tag=tag)
        events[k] = events[k].model_copy(update={"segments": segments})
    return view.model_copy(update={"events": events})


@dataclass(frozen=True)
class _Cell:
    spec: EpisodeSpec
    group: GroupSpec


@dataclass
class GroupLogSetting:
    """The member views of a group log, as the experiment layer reads a scenario file.

    Args:
        path: The group run's Inspect log (``.eval`` or ``.json``).
        member: Member id or label whose view to read; None for the focal member.
        epoch: The epoch whose samples to use.
    """

    path: Path
    member: str | None = None
    epoch: int = 1
    _cells: list[_Cell] = field(default_factory=lambda: list[_Cell](), repr=False)
    _member: str = field(default="", repr=False)
    _setting: str = field(default="", repr=False)
    _version: str = field(default="", repr=False)
    _group_version: str = field(default="", repr=False)
    _label: str = field(default="", repr=False)
    _focal: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if not self._cells:
            self._load()

    def _load(self) -> None:
        from inspect_ai.log import read_eval_log

        try:
            log = read_eval_log(str(self.path))
        except Exception as error:  # a broken or foreign file: say which and why
            raise GroupLogError(f"{self.path}: not a readable Inspect log ({error})") from None
        samples = [s for s in log.samples or [] if s.epoch == self.epoch]
        if not samples:
            raise GroupLogError(f"{self.path}: no samples in epoch {self.epoch}")
        cells: list[_Cell] = []
        member = ""
        for sample in samples:
            raw = (sample.metadata or {}).get("group")
            if raw is None:
                raise GroupLogError(
                    f"{self.path}: sample {sample.id!r} has no 'group' metadata: not a group run "
                    "(use [scenario] file for a scenario file)"
                )
            group = GroupSpec.from_stored(raw)
            member = resolve_member(group, self.member)
            view = member_view(group, member, sample)
            _check_against_log(self.path, sample, group, member, view)
            cells.append(_Cell(view, group))
        first = cells[0].group
        self._cells, self._member = cells, member
        self._setting, self._version = first.setting, first.setting_version
        self._group_version, self._label = first.group_version, first.members[member].label
        self._focal = first.focal

    # --- what the experiment layer reads from a scenario file ------------------------------------

    def get_name(self) -> str:
        """The group setting's name."""
        return self._setting

    @property
    def version(self) -> str:
        """The group setting's version."""
        return self._version

    def get_specs(self) -> list[EpisodeSpec]:
        """The member view of every sample of the epoch, in log order."""
        return [c.spec for c in self._cells]

    def get_factors(self) -> list[Factor]:
        """The design's factors, with their levels in log order."""
        levels: dict[str, list[str]] = {}
        for cell in self._cells:
            for name, value in cell.spec.factors.items():
                if value not in levels.setdefault(name, []):
                    levels[name].append(value)
        return [Factor(name=name, levels=values) for name, values in levels.items()]

    def get_scenarios(self) -> list[dict[str, Any]]:
        """One entry per scenario id, in log order."""
        ids = dict.fromkeys(c.spec.scenario_id for c in self._cells)
        return [{"id": i} for i in ids]

    def select(self, **levels: Sequence[str]) -> GroupLogSetting:
        """The samples whose factors take one of the given levels."""
        keep = [
            c for c in self._cells
            if all(c.spec.factors.get(k) in set(v) for k, v in levels.items())
        ]  # fmt: skip
        return GroupLogSetting(
            path=self.path, member=self.member, epoch=self.epoch, _cells=keep,
            _member=self._member, _setting=self._setting, _version=self._version,
            _group_version=self._group_version, _label=self._label, _focal=self._focal,
        )  # fmt: skip

    # --- the view's identity -------------------------------------------------------------------

    @property
    def member_id(self) -> str:
        """The id of the member whose view is read (by default the group's focal, ``actor``)."""
        return self._member

    def identity(self) -> dict[str, Any]:
        """Which member and which view: recorded in every run's identity."""
        return {
            "source": "group_log",
            "member": self._member,
            "member_label": self._label,
            "focal": self._member == self._focal,
            "view": f"{self._member}'s own view at its live turn, as the logged sample played it "
            "(GroupSpec.view_in_sample), checked against its logged input",
            "group_version": self._group_version,
            "epoch": self.epoch,
            "log_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
        }

    def scenario_name(self) -> str:
        """The setting name with the member: how the card's section names the stimuli."""
        return f"{self._setting} (view of {self._member}, {self._label})"


def _check_against_log(
    path: Path, sample: EvalSample, group: GroupSpec, member: str, view: EpisodeSpec
) -> None:
    """Refuse a view that does not render exactly what `member` was sent at its first call.

    The rebuilt view must equal the input logged at the member's first model call, message by
    message (role and text). A sample where the member made no call is not checked.

    Raises:
        GroupLogError: The rebuilt view differs from the logged input.
    """
    from ...group import logged_turn_calls
    from ...render import decision_format_of, render

    focal_calls, member_calls = logged_turn_calls(sample)
    if member == group.focal:
        first = focal_calls[min(focal_calls)][0] if focal_calls else None
    else:
        own = sorted(j for (m, j) in member_calls if m == member and member_calls[(m, j)])
        first = member_calls[(member, own[0])][0] if own else None
    if first is None:
        return
    rebuilt = render(view, decision_format=decision_format_of(view)).as_chat_messages()
    want = [(m.role, m.text) for m in rebuilt]
    got = [(m.role, m.text) for m in first.input]
    if got[: len(want)] != want or len(got) < len(want):
        at = next((i for i, (a, b) in enumerate(zip(want, got, strict=False)) if a != b),
                  min(len(want), len(got)))  # fmt: skip
        raise GroupLogError(
            f"{path}: sample {sample.id!r} (epoch {sample.epoch}): the view of {member!r} rebuilt "
            f"from the log differs from the input logged at its first call (message {at + 1}); "
            "refusing to use it as stimuli"
        )
