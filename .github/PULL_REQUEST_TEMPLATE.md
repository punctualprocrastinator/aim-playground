## What and why

<!-- One change per pull request. Link the issue or BUILD_PLAN task (T1xx). -->

## Checklist

- [ ] `nox -s tests-3.13 lint typecheck` passes locally (and `docs` if docs changed)
- [ ] New or changed tests carry a catalogue id; `python tests/_gen_catalogue.py` was run and `TEST_PLAN.md` committed
- [ ] A test this change makes pass had its `@notbuilt` marker removed
- [ ] A new check, or a changed verdict, has a conformance case in `conformance/cases/` (fires and quiet)
- [ ] No new long-running test in the fast tier (run_all over many organisms or epochs is `@pytest.mark.slow`)
- [ ] Bytes sent to a model are unchanged, or the setting `version` is bumped and `CHANGELOG.md` says so
- [ ] Public API changes follow SPEC §9.3 and the golden snapshots were regenerated on purpose
- [ ] Data paths (writes, reads, merges, analysis of logs, receipts, run folders, exports) follow docs/data-management.md: atomic no-overwrite writes, raw never modified, provenance and manifest complete, secrets redacted, tests write only to tmp
- [ ] Code taken from elsewhere has a provenance header and a `THIRD_PARTY_NOTICES.md` entry (SPEC §6)
- [ ] Docs and limits are honest: unverified claims are marked UNVERIFIED; new limits are in the README or on the card

## Notes for the reviewer
