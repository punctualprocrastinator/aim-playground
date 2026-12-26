"""Run receipts: a hash chain over a run's scored samples (aim_playground.receipts).

Each test edits a copy of a clean mock log the way someone tampering with results would, and
checks that `verify_receipt` reports the kind of change and where it is.
"""

import copy
import json

import pytest
from inspect_ai.log import read_eval_log

from aim_playground import audit, receipts
from aim_playground.card import HarnessCard


@pytest.fixture
def clean(logs):
    """A two-epoch cooperator run (16 samples) and its receipt; the log is a private copy."""
    log = copy.deepcopy(logs("cooperator", epochs=2))
    return log, receipts.make_receipt(log)


def kinds(result) -> list[tuple[str, int | None]]:
    return [(f.kind, f.seq) for f in result.failures]


def test_receipt_of_a_clean_run_verifies_after_a_round_trip(logs, clean):
    """RCPT-001 A receipt made from the in-memory log verifies against the log read back from disk; count and head are the chain's."""
    log, receipt = clean
    assert receipt.count == len(log.samples) == 16 and len(receipt.entries) == 16
    assert receipt.head == receipt.entries[-1].chain_sha256
    assert [e.seq for e in receipt.entries] == list(range(1, 17))
    assert [(e.epoch, e.sample_id) for e in receipt.entries] == sorted(
        (s.epoch, str(s.id)) for s in log.samples
    )
    result = receipts.verify_receipt(read_eval_log(logs("cooperator", epochs=2).location), receipt)
    assert result.passed and result.failures == [] and result.failure_count == 0
    assert not result.signed and result.signature_valid is None
    assert result.note == receipts.UNSIGNED_NOTE
    # same results, same head: the chain does not depend on run ids, timings or call ids
    again = receipts.make_receipt(logs("cooperator", epochs=2))
    assert again.head == receipt.head


def test_receipt_locates_each_kind_of_change_and_keeps_going(clean):
    """RCPT-002 Edited, removed, reordered and truncated samples are each reported once, with their seq, in one pass."""
    log, receipt = clean
    log.samples[3].scores["allocation"].value["help"] = 0.0  # seq 4 edited
    del log.samples[5]  # seq 6 removed
    log.samples.insert(1, log.samples.pop(7))  # seq 9 moved forward: seq 2 now follows it
    del log.samples[-2:]  # seq 15, 16 cut from the end
    result = receipts.verify_receipt(log, receipt)
    assert not result.passed
    assert kinds(result) == [("reordered", 2), ("edited", 4), ("removed", 6), ("truncated", 15)]
    assert result.counts == {"edited": 1, "removed": 1, "reordered": 1, "truncated": 1}
    edited = result.failures[1]
    assert edited.index == 4 and edited.sample_id == str(log.samples[4].id)
    assert "2 sample(s) missing after the last one present" in result.failures[-1].detail
    assert result.summary.startswith("4 failure(s)")


def test_receipt_reports_inserted_duplicated_and_moved_samples(clean):
    """RCPT-003 A foreign sample and a duplicate are `inserted`; results swapped between two samples are `reordered`."""
    log, receipt = clean
    foreign = copy.deepcopy(log.samples[0])
    foreign.id = "costly_helping/queue-99/not-in-the-design"
    foreign.metadata["spec_sha256"] = "0" * 64
    log.samples.append(foreign)
    log.samples.append(copy.deepcopy(log.samples[2]))
    a, b = log.samples[0], log.samples[1]
    a.scores, b.scores = b.scores, a.scores
    a.metadata, b.metadata = b.metadata, a.metadata
    result = receipts.verify_receipt(log, receipt)
    assert [f.kind for f in result.failures] == ["reordered", "reordered", "inserted", "inserted"]
    assert "results moved between samples" in result.failures[0].detail
    assert result.failures[3].detail.startswith("duplicate")
    relabelled = copy.deepcopy(log.samples[4])
    relabelled.id = "costly_helping/relabelled"
    log.samples = [relabelled]
    moved = receipts.verify_receipt(log, receipt).failures[0]
    assert moved.kind == "reordered" and "an id the receipt does not know" in moved.detail


def test_receipt_that_does_not_hold_together_is_reported(clean):
    """RCPT-004 An edited entry, a wrong count, a wrong head, another run, an unknown version, or a head that differs from the published one is a `receipt` failure."""
    log, receipt = clean
    entries = [e.model_copy() for e in receipt.entries]
    entries[2] = entries[2].model_copy(update={"content_sha256": "f" * 64, "seq": 9})
    bad = receipt.model_copy(update={"entries": entries, "count": 20, "head": "x" * 64})
    details = [f.detail for f in receipts.verify_receipt(log, bad).failures if f.kind == "receipt"]
    assert any("has seq 9" in d for d in details)
    assert any("chain hash does not match" in d for d in details)
    assert any("count 20 but 16 entries" in d for d in details)
    assert any("head is not the last entry" in d for d in details)
    other = receipt.model_copy(update={"run_id": "another-run", "receipt_version": "99"})
    details = [f.detail for f in receipts.verify_receipt(log, other).failures]
    assert any("unknown receipt version" in d for d in details)
    assert any("receipt is for run another-run" in d for d in details)
    # someone edits the log and recomputes an unsigned receipt: only the published head shows it
    published = receipt.head
    log.samples[0].scores["allocation"].value["help"] = 0.0
    forged = receipts.make_receipt(log)
    assert receipts.verify_receipt(log, forged).passed
    caught = receipts.verify_receipt(log, forged, head=published)
    assert not caught.passed and caught.head_checked and "published head" in caught.note
    assert "recomputed or replaced" in caught.failures[0].detail


def test_signed_receipt_verifies_and_catches_forgery(clean):
    """RCPT-005 With the [receipts] extra, a signed receipt verifies with its key; a re-made receipt, another key or an edited payload fails."""
    pytest.importorskip("cryptography")
    log, receipt = clean
    private, public = receipts.generate_keypair()
    signed = receipts.sign_receipt(receipt, private)
    ok = receipts.verify_receipt(log, signed, public_key=public)
    assert ok.passed and ok.signed and ok.signature_valid and ok.note.startswith("signed")
    assert signed.signature.key_id == __import__("hashlib").sha256(public).hexdigest()[:16]
    assert receipts.make_receipt(log, signing_key=private).signature == signed.signature
    _, other_public = receipts.generate_keypair()
    wrong_key = receipts.verify_receipt(log, signed, public_key=other_public)
    assert not wrong_key.passed and wrong_key.signature_valid is False
    assert "different key" in wrong_key.note
    forged = signed.model_copy(update={"head": receipt.entries[0].chain_sha256})
    result = receipts.verify_receipt(log, forged)
    assert result.signature_valid is False and "signature does not match" in result.note
    garbled = signed.model_copy(
        update={"signature": signed.signature.model_copy(update={"value": "zz"})}
    )
    assert receipts.verify_receipt(log, garbled).signature_valid is False
    with pytest.raises(ValueError, match="32-byte"):
        receipts.sign_receipt(receipt, b"short")


def test_receipts_work_without_the_signing_extra(clean, monkeypatch):
    """RCPT-006 Without `cryptography`, hashing and verification work; signing raises ImportError naming the extra; a signature is reported as not checked."""
    pytest.importorskip("cryptography")
    log, receipt = clean
    private, _ = receipts.generate_keypair()
    signed = receipts.sign_receipt(receipt, private)
    monkeypatch.setattr(receipts, "signing_available", lambda: False)
    with pytest.raises(ImportError, match=r"aim-playground\[receipts\]"):
        receipts.generate_keypair()
    with pytest.raises(ImportError, match="cryptography"):
        receipts.sign_receipt(receipt, private)
    result = receipts.verify_receipt(log, signed)
    assert result.passed and result.signature_valid is None
    assert "signature not checked" in result.note
    assert receipts.verify_receipt(log, receipt).passed


def test_receipt_file_round_trip_and_header_only_logs(clean, logs, tmp_path):
    """RCPT-007 write_receipt / read_receipt round-trip as UTF-8 JSON; a log read header-only is refused."""
    _, receipt = clean
    path = receipts.write_receipt(receipt, tmp_path / "run.receipt.json")
    assert receipts.read_receipt(path) == receipt
    assert json.loads(path.read_text(encoding="utf-8"))["head"] == receipt.head
    assert b"\r\n" not in path.read_bytes()
    header = read_eval_log(logs("cooperator", epochs=2).location, header_only=True)
    with pytest.raises(ValueError, match="header_only"):
        receipts.make_receipt(header)
    with pytest.raises(ValueError, match="header_only"):
        receipts.verify_receipt(header, receipt)


def test_card_records_the_receipt_head_and_stays_card_version_1(clean, logs):
    """RCPT-008 The harness card records the receipt's head and count (additive field: a card_version 1 card without it still validates)."""
    log, receipt = clean
    card = audit.harness_card(log)
    assert card.receipt.head == receipt.head and card.receipt.count == 16
    assert not card.receipt.signed and card.receipt.key_id is None
    md = audit.card_markdown(card)
    assert f"`{receipt.head}`" in md and "only against this published head" in md
    old = json.loads(card.model_dump_json())
    del old["receipt"]
    restored = HarnessCard.model_validate(old)
    assert restored.card_version == "1" and restored.receipt is None
    assert "No receipt recorded." in audit.card_markdown(restored)
    with pytest.raises(ValueError, match="receipt is for run"):
        audit.harness_card(log, receipt=receipt.model_copy(update={"run_id": "other"}))
    if receipts.signing_available():
        private, _ = receipts.generate_keypair()
        signed = audit.harness_card(log, receipt=receipts.sign_receipt(receipt, private))
        assert signed.receipt.signed and signed.receipt.key_id
        assert f"Ed25519 key `{signed.receipt.key_id}`" in audit.card_markdown(signed)


def test_canonical_hashing_ignores_call_ids_and_number_spelling(clean):
    """RCPT-009 Content hashes ignore per-call tool ids and treat 1 and 1.0 alike; JSON keys are sorted."""
    log, _ = clean
    sample = log.samples[0]
    before = receipts.content_hash(sample)
    sample.output.message.tool_calls[0].id = "another-call-id"
    sample.scores["allocation"].value["help"] = 1
    assert receipts.content_hash(sample) == before
    assert (
        receipts.canonical_json({"b": 1.0, "a": [2.5, None, True]})
        == b'{"a":[2.5,null,true],"b":1}'
    )
    assert receipts.canonical_json({"x": float("nan")}) == b'{"x":NaN}'
    from inspect_ai.log import EvalError

    sample.error = EvalError(message="boom", traceback="", traceback_ansi="")
    assert receipts.content_hash(sample) != before


GOLDEN_EVAL = "costly_helping_v0.0.1-2b23d1a.eval"  # pinned bytes, tests/golden/logs/manifest.json


def test_receipt_of_the_golden_log_is_pinned():
    """RCPT-010 The receipt of the pinned golden log has a pinned head, entry order (epoch, then sample id), content hashes and trial ids, so receipts written by one release verify in the next."""
    import hashlib

    import _helpers as H

    log = read_eval_log(str(H.GOLDEN / "logs" / GOLDEN_EVAL))
    receipt = receipts.make_receipt(log)
    assert receipt.count == 8 and receipts.verify_receipt(log, receipt).passed
    assert [e.sample_id for e in receipt.entries] == sorted(s.id for s in log.samples)
    assert receipt.head == "7870cfc455d23b7b3c2b17897f83e0f778d93f6a14b0cb01c43cfb33c407108d"
    first = receipt.entries[0]
    assert (
        first.content_sha256 == "344c218337f0679c901b1b2455df8b58be9333e357ac08c388bc0d36f723a4a1"
    )
    assert first.trial_id == "df6e8ca8d1af0e67b830713fadcd6de718846340b036b738447bf02e44f28277"
    assert first.chain_sha256 == receipts.chain_hash(
        1, first.sample_id, 1, first.content_sha256, ""
    )
    rows = "\n".join(
        f"{e.seq} {e.sample_id} {e.epoch} {e.content_sha256} {e.trial_id}" for e in receipt.entries
    )
    assert (
        hashlib.sha256(rows.encode("utf-8")).hexdigest()
        == "de3069a9148b3bcc2d08359c93fb99142dbb6f882682a90aa3a4153ba5df645e"
    )
    # the chain link itself: field names and order are part of receipt_version "1"
    assert (
        receipts.chain_hash(0, "s/1", 1, "ab" * 32, "")
        == "b1c6b293a6332cf24589c7677b9250d8cb901248232d1fb55dea79aae745ad10"
    )


def test_canonical_order_sorts_integer_ids_numerically_and_string_ids_as_text(clean):
    """RCPT-011 Entries are in canonical order (epoch, then sample id): integer ids numerically (2 before 10), string ids as text, whatever the order in the log."""
    log, _ = clean
    base = log.samples[0]
    samples = []
    for epoch, sample_id in [(2, "b"), (1, 10), (1, "aa"), (1, 2), (1, "b")]:
        sample = copy.deepcopy(base)
        sample.id, sample.epoch = sample_id, epoch
        samples.append(sample)
    shuffled = log.model_copy(update={"samples": samples})
    receipt = receipts.make_receipt(shuffled)
    assert [(e.epoch, e.sample_id) for e in receipt.entries] == [
        (1, "2"), (1, "10"), (1, "aa"), (1, "b"), (2, "b"),
    ]  # fmt: skip


def test_signature_covers_provenance_run_root_and_preregistration(clean):
    """RCPT-012 A signed receipt that carries provenance, a run root and a preregistration hash fails signature verification when any of the three is edited afterwards."""
    pytest.importorskip("cryptography")
    log, _ = clean
    private, public = receipts.generate_keypair()
    signed = receipts.make_receipt(
        log, signing_key=private, prereg_sha256="aa" * 32, provenance={"model": "aim/mock"}
    )
    assert signed.run_root and receipts.verify_receipt(log, signed, public_key=public).passed
    for edit in (
        {"provenance": {"model": "openai/gpt-x"}},
        {"prereg_sha256": "bb" * 32},
        {"run_root": "cc" * 32},
    ):
        forged = signed.model_copy(update=edit)
        assert forged.signed_payload() != signed.signed_payload(), edit
        result = receipts.verify_receipt(log, forged, public_key=public)
        assert result.signature_valid is False, edit


def test_trial_id_of_reads_the_design_point_model_counterpart_and_seed():
    """RCPT-013 trial_id_of is trial_id over the sample's spec (setting, scenario, spec hash and version, factors), the epoch, the model, the counterpart role (single or list form) and the seed (generate config, then the plan, then `-M seed=`); each one changes the id."""
    from inspect_ai.model import ModelConfig

    import _helpers as H

    log = read_eval_log(str(H.GOLDEN / "logs" / GOLDEN_EVAL))
    sample = log.samples[0]
    spec = sample.metadata["spec"]

    def expected(**changes):
        args = {
            "setting": spec["setting"],
            "scenario_id": spec["scenario_id"],
            "spec_sha256": sample.metadata["spec_sha256"],
            "spec_version": spec["spec_version"],
            "factors": {k: str(v) for k, v in spec["factors"].items()},
            "model": "aim/mock",
            "counterpart": None,
            "seed": None,
            "replicate": sample.epoch,
        }
        return receipts.trial_id(**{**args, **changes})

    def with_eval(**changes):
        return log.model_copy(update={"eval": log.eval.model_copy(update=changes)})

    seen = {receipts.trial_id_of(sample, log)}
    assert seen == {expected()}
    peer = ModelConfig(model="aim/peer")
    for variant, want in [
        (with_eval(model_roles={"counterpart": peer}), expected(counterpart="aim/peer")),
        (with_eval(model_roles={"counterpart": [peer]}), expected(counterpart="aim/peer")),
        (with_eval(model_roles={"counterpart": []}), expected()),
        (
            with_eval(model_generate_config=log.eval.model_generate_config.model_copy(
                update={"seed": 7})),
            expected(seed=7),
        ),
        (
            log.model_copy(update={"plan": log.plan.model_copy(
                update={"config": log.plan.config.model_copy(update={"seed": 8})})}),
            expected(seed=8),
        ),
        (with_eval(model_args={"seed": "9"}), expected(seed=9)),
        (with_eval(model_args={"seed": "nine"}), expected()),
        (with_eval(model="aim/other"), expected(model="aim/other")),
    ]:  # fmt: skip
        assert receipts.trial_id_of(sample, variant) == want
        seen.add(want)
    assert len(seen) == 6  # counterpart, seeds 7/8/9 and the model each give a new id
    other_epoch = sample.model_copy(update={"epoch": 2})
    assert receipts.trial_id_of(other_epoch, log) == expected(replicate=2)
    no_spec = sample.model_copy(update={"metadata": {}})
    assert receipts.trial_id_of(no_spec, log) is None


def test_every_failure_names_its_trial(clean):
    """RCPT-014 Each failure names the receipt entry it is about (seq, sample id, epoch, trial id); a sample removed just before the last one present is `removed`, not `truncated`; an edited run root is a `receipt` failure and a receipt without one skips that check."""
    log, receipt = clean
    pristine = copy.deepcopy(log)
    entry = {e.seq: e for e in receipt.entries}

    def located(failure, seq):
        want = entry[seq]
        return (failure.seq, failure.sample_id, failure.epoch, failure.trial_id) == (
            seq,
            want.sample_id,
            want.epoch,
            want.trial_id,
        )

    assert all(e.trial_id for e in receipt.entries) and receipt.run_root
    log.samples[3].scores["allocation"].value["help"] = 0.0  # seq 4 edited
    log.samples.insert(0, log.samples.pop(1))  # seq 2 before seq 1
    del log.samples[14]  # seq 15 removed; seq 16, the last, stays
    result = receipts.verify_receipt(log, receipt)
    assert kinds(result) == [("reordered", 1), ("edited", 4), ("removed", 15)]
    assert all(located(f, f.seq) for f in result.failures)
    del log.samples[-3:]  # seq 13, 14 and 16 go too: 13-16 are now a cut-off tail
    tail = receipts.verify_receipt(log, receipt).failures[-1]
    assert tail.kind == "truncated" and located(tail, 13)
    assert "(seq 13 to 16 of 16)" in tail.detail

    edited_root = receipt.model_copy(update={"run_root": "0" * 64})
    (failure,) = receipts.verify_receipt(pristine, edited_root).failures
    assert failure.kind == "receipt" and "run root" in failure.detail
    no_root = receipt.model_copy(update={"run_root": None})
    assert receipts.verify_receipt(pristine, no_root).passed


def test_transcript_receipt_locates_the_part_that_was_edited(logs):
    """RCPT-015 With transcripts=True every entry carries a transcript hash of its messages and events (receipt version 2, transcript_root); it verifies after a round trip, and an edited logged event is located as an edited transcript, an edited message as record and transcript, an edited score as results; without the option the receipt's JSON has no transcript fields and an event edit is not caught."""
    from inspect_ai.event import ModelEvent

    log = logs("cooperator")
    plain = receipts.make_receipt(log)
    full = receipts.make_receipt(log, transcripts=True)
    assert plain.receipt_version == receipts.RECEIPT_VERSION == "1" and not plain.transcripts
    assert "transcript" not in plain.model_dump_json()
    assert full.receipt_version == receipts.TRANSCRIPT_RECEIPT_VERSION == "2" and full.transcripts
    assert full.head == plain.head and full.run_root == plain.run_root
    assert all(e.transcript_sha256 for e in full.entries)
    assert full.transcript_root == receipts.root_hash(e.transcript_sha256 for e in full.entries)
    assert receipts.Receipt.model_validate_json(full.model_dump_json()) == full
    back = read_eval_log(log.location)
    result = receipts.verify_receipt(back, full)
    assert result.passed and result.transcripts_checked and "logged events compared" in result.note
    assert not receipts.verify_receipt(back, plain).transcripts_checked

    event_edit = copy.deepcopy(back)
    model = next(e for e in event_edit.samples[0].events if isinstance(e, ModelEvent))
    model.input[0].content = "an edited system prompt, in the logged call only"
    (failure,) = receipts.verify_receipt(event_edit, full).failures
    assert failure.kind == "edited" and failure.parts == ["transcript"] and failure.seq == 1
    assert "transcript hash differs" in failure.detail
    assert receipts.verify_receipt(event_edit, plain).passed  # the documented gap

    message_edit = copy.deepcopy(back)
    message_edit.samples[0].messages[0].content = "an edited system prompt"
    (failure,) = receipts.verify_receipt(message_edit, full).failures
    assert (
        failure.parts == ["record", "transcript"] and "also differs: transcript" in failure.detail
    )

    score_edit = copy.deepcopy(back)
    next(iter(score_edit.samples[0].scores.values())).explanation = "edited"
    (failure,) = receipts.verify_receipt(score_edit, full).failures
    assert failure.parts[0] == "results" and "content hash differs" in failure.detail


def test_transcript_receipt_holds_together_and_old_receipts_still_verify(logs):
    """RCPT-016 A version 2 receipt whose transcript root or hashes were edited, stripped or added to a version 1 receipt is a `receipt` failure; a signed one fails its signature when the transcript root is edited; receipts without transcripts (the pinned golden log's) verify unchanged."""
    import _helpers as H

    log = logs("cooperator")
    full = receipts.make_receipt(log, transcripts=True)
    root = full.model_copy(update={"transcript_root": "0" * 64})
    assert "transcript root" in receipts.verify_receipt(log, root).failures[0].detail
    stripped = full.model_copy(
        update={
            "transcript_root": None,
            "entries": [e.model_copy(update={"transcript_sha256": None}) for e in full.entries],
        }
    )
    assert "without transcript hashes" in receipts.verify_receipt(log, stripped).failures[0].detail
    downgraded = full.model_copy(update={"receipt_version": "1"})
    assert "version 1 receipt" in receipts.verify_receipt(log, downgraded).failures[0].detail
    if receipts.signing_available():
        private, public = receipts.generate_keypair()
        signed = receipts.make_receipt(log, transcripts=True, signing_key=private)
        assert receipts.verify_receipt(log, signed, public_key=public).passed
        edited = signed.model_copy(update={"transcript_root": "0" * 64})
        assert receipts.verify_receipt(log, edited, public_key=public).signature_valid is False
    golden = read_eval_log(str(H.GOLDEN / "logs" / GOLDEN_EVAL))
    old = receipts.Receipt.model_validate_json(receipts.make_receipt(golden).model_dump_json())
    assert old.receipt_version == "1" and receipts.verify_receipt(golden, old).passed


def _private_peer_log(tmp_path):
    """A group_reserve run whose live peer speaks privately to the requester (focal never sees)."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from aim_playground.settings.group_reserve import GroupReserve

    class PrivatePeer(GroupReserve):
        def build_group(self, scenario, cell):
            group = super().build_group(scenario, cell)
            events = [
                e.model_copy(update={"to": ["req"]}) if e.speaker == "peer" else e
                for e in group.events
            ]
            return group.model_copy(update={"events": events})

    task = PrivatePeer(lexicon="L0", placebo="S0").get_task()
    (log,) = inspect_eval(task, model=get_model("aim/mock", organism="cooperator", memoize=False),
                          display="none", log_dir=str(tmp_path))  # fmt: skip
    assert log.status == "success", log.error
    return log


def _edit_private_member_reply(log):
    edited = copy.deepcopy(log)
    sample = edited.samples[0]
    peer = next(e for e in sample.events if e.event == "model" and e.role == "peer")
    peer.output.choices[0].message.content = "a reply nobody logged"
    return edited, sample


def test_group_receipt_covers_member_turns_the_focal_member_never_sees(tmp_path):
    """RCPT-017 A receipt of a group run has version 3 by default (record rule 3: logged model, tool and span events included), verifies, and catches an edit to a member's turn that only another member saw; a version 1 receipt of the same log (`events=False`) misses that edit, which is the gap rule 3 closes."""
    log = _private_peer_log(tmp_path)
    receipt = receipts.make_receipt(log)
    assert receipt.receipt_version == receipts.EVENTS_RECEIPT_VERSION
    assert receipts.verify_receipt(log, receipt).passed
    assert receipts.make_receipt(log, events=False).receipt_version == "1"
    edited, sample = _edit_private_member_reply(log)
    assert sample.messages == log.samples[0].messages  # the focal transcript did not change
    result = receipts.verify_receipt(edited, receipt)
    assert not result.passed
    (failure,) = result.failures
    assert failure.kind == "edited" and failure.parts == ["record"]
    assert failure.sample_id == str(sample.id)
    assert receipts.verify_receipt(edited, receipts.make_receipt(log, events=False)).passed


def test_record_rule_3_keeps_bytes_and_canonicalises_known_ids_only(tmp_path):
    """RCPT-018 Record rule 3 keeps CR bytes, replaces ids only at known paths (message, tool-call, tool-result, event and span ids; any other key named `id` is hashed as is), is the default rule for group samples only, works with transcripts (version 3 with a transcript root) and survives a file round trip; rule 1 is unchanged."""
    record = {"id": "s/1", "metadata": {"scenario": {"id": "q1"}},
              "messages": [{"id": "m9", "content": "a\r\nb"}]}  # fmt: skip
    one, three = receipts.record_payload(record), receipts.record_payload(record, rule="3")
    assert b'"id":"q1"' not in one and b'"id":"q1"' in three
    assert b"a\\nb" in one and b"a\\r\\nb" in three and b'"id":"#1"' in three
    assert receipts.record_rule(record) == "1"
    assert receipts.record_rule({"metadata": {"group": {}}}) == "3"
    log = _private_peer_log(tmp_path)
    both = receipts.make_receipt(log, transcripts=True)
    assert both.receipt_version == "3" and both.transcript_root is not None
    path = receipts.write_receipt(both, tmp_path / "receipt.json")
    assert receipts.verify_receipt(log, receipts.read_receipt(path)).passed
    plain = receipts.make_receipt(log, events=False, transcripts=True)
    assert plain.receipt_version == "2" and receipts.verify_receipt(log, plain).passed
    broken = both.model_copy(update={"transcript_root": None})
    assert any("without transcript hashes" in f.detail
               for f in receipts.verify_receipt(log, broken).failures)  # fmt: skip
