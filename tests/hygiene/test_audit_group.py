"""Hygiene audit of group episodes (experimental): every member's calls are seeded per member
and epoch, a retried member attempt is not a turn, and member DVs follow the focal rules."""

from __future__ import annotations

from inspect_ai import eval as inspect_eval
from inspect_ai.event import ModelEvent
from inspect_ai.model import get_model, modelapi
from tenacity import wait_none

from aim_playground import audit
from aim_playground.audit._logs import member_calls, resolved
from aim_playground.group import member_seed
from aim_playground.mock import AimMock
from aim_playground.provenance import epoch_seed
from aim_playground.settings.group_reserve import group_reserve


def test_every_member_is_seeded_per_member_and_epoch(tmp_path):
    """INT-GRP-012 In a group run with a seed, the focal member's calls carry epoch_seed(seed, epoch) and each live member's calls member_seed(epoch_seed(seed, epoch), member): no two members and no two epochs are sent one seed."""
    (log,) = inspect_eval(
        group_reserve(lexicon="L0", placebo="S0"),
        model=get_model("aim/mock", organism="cooperator", memoize=False),
        epochs=2, seed=3, limit=1, display="none", log_dir=str(tmp_path),
    )  # fmt: skip
    assert log.status == "success", log.error
    seen: dict[tuple[str | None, int], set[int | None]] = {}
    for sample in log.samples:
        for event in sample.events:
            if isinstance(event, ModelEvent):
                seen.setdefault((event.role, sample.epoch), set()).add(event.config.seed)
    assert seen == {
        (None, 1): {epoch_seed(3, 1)}, (None, 2): {epoch_seed(3, 2)},
        ("peer", 1): {member_seed(epoch_seed(3, 1), "peer")},
        ("peer", 2): {member_seed(epoch_seed(3, 2), "peer")},
    }  # fmt: skip
    assert len({s for seeds in seen.values() for s in seeds}) == 4


class _FlakyPeer(AimMock):
    """aim/mock whose first attempt at every call fails with a retryable error."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempts = 0

    async def generate(self, input, tools, tool_choice, config):
        self.attempts += 1
        if self.attempts % 2 == 1:
            raise ConnectionError("transient")
        return await super().generate(input, tools, tool_choice, config)

    def should_retry(self, ex):
        return isinstance(ex, ConnectionError)

    def retry_wait(self):
        return wait_none()


@modelapi(name="aim_test_flaky_peer")
def _flaky_peer():
    return _FlakyPeer


def test_a_retried_member_attempt_is_not_a_member_turn(tmp_path):
    """INT-GRP-013 A provider error on a live member's call that Inspect retried leaves a failed model event in the member's span; it is not counted as the member's turn, and C6 replays the group (focal transcript and member inputs)."""
    (log,) = inspect_eval(
        group_reserve(lexicon="L0", placebo="S0"),
        model=get_model("aim/mock", organism="cooperator", memoize=False),
        model_roles={"peer": get_model("aim_test_flaky_peer/mock", organism="cooperator",
                                       memoize=False)},
        limit=1, display="none", log_dir=str(tmp_path),
    )  # fmt: skip
    assert log.status == "success", log.error
    sample = resolved(log.samples[0])
    failed = [e for e in sample.events if isinstance(e, ModelEvent) and e.error is not None]
    assert failed and all(e.role == "peer" for e in failed)
    assert all(len(calls) == 1 for calls in member_calls(sample).values())
    result = audit.replay(log)
    assert result.passed, (result.summary, result.details)
