# Contributing to AIM Playground

Thank you for helping. AIM Playground is a harness for experiments on how AI systems treat one another, and its
value rests on one claim: that what it measures comes from the model, not from the scaffold. Every contribution is
judged by whether it keeps that claim true. The design is in [`SPEC.md`](SPEC.md); the validity checks are in
[`DESIGN.md`](DESIGN.md) §3; how decisions are made is in [`GOVERNANCE.md`](GOVERNANCE.md).

## Set up

```bash
uv sync --extra dev                  # the locked environment (uv.lock)
nox -s tests-3.13 lint typecheck     # what CI runs; nox -l lists every session
```

Without uv: `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"`, then `pytest -q -n auto`.
Everything in the default tier runs offline on the mock provider `aim/mock`; no API key is needed and no test may
call a paid model.

## The test suite is the build checklist

- Every test's docstring starts with a catalogue id (`CARD-005`, `CONF-001`, ...). After adding or renaming a test,
  run `python tests/_gen_catalogue.py` and commit `TEST_PLAN.md`; the meta-test fails otherwise.
- A planned feature is a strict-xfail test marked `@notbuilt("T<task>")`. When your change makes it pass, remove the
  marker in the same pull request.
- Golden files (`tests/golden/`) pin bytes sent to models, schemas and the public API. Regenerate them only on
  purpose (`AIM_UPDATE_GOLDEN=1`) and explain the diff.
- Tests in the fast tier must stay fast (the CI timeout is 120 s per test, and Windows runners are slower). Anything
  that runs `audit.run_all` over many organisms or many epochs belongs in the `slow` tier (`@pytest.mark.slow`).
- `nox -s lint` also checks import layering (`.importlinter`: core never imports settings, the CLI or the heavy
  extras) and spelling (`codespell`; add real words to `[tool.codespell]` in `pyproject.toml`).
- Coverage gates are 85% overall, 95% each for `audit`, `card`, `spec`, `render` and `scenario`, and 90% for the
  other validity-critical modules (`noxfile.py`, on every Python); never lower a gate.

## Adding or changing a validity check: conformance case first

A check that cannot fail is not a check. Before you write or change a check:

1. **Add a conformance case** to [`conformance/cases/`](conformance/README.md): a run design (`spec.json`) and a
   known-answer actor, the check and the expected verdict (`case.json`). Add at least one case where the check
   must **fire** and one where it must stay **quiet**.
2. If no shipped organism has the leak your check targets, add one to `aim/mock` with `@mock.organism(name,
   leak=...)`, with exactly one decision rule stated in its docstring.
3. Then write the check (`@audit.register_check(name)` for a third-party check) and make every case pass. CONF-001
   runs all of them in the fast tier.

The same rule applies to a change of verdict: change or add the case in the same pull request, and say why the old
verdict was wrong.

## Adding a setting

Follow the checklist in SPEC §9.4: the six `Setting` methods and a `version`; stimuli in a data file; at least one
placebo factor; declared audit variants (tool rename, option order, one format variant); every scaffold sentence
in its own tagged segment; stub tools only; a validation table or the label "unvalidated".
Show that `audit.run_all` passes on `cooperator` and fails in the expected check on at least two leak organisms;
the easiest way is conformance cases with your setting's name in `spec.json`.

## Pull requests

- One change per pull request; the template lists what reviewers check.
- Changes to bytes sent to a model bump the setting's `version` and are called out in `CHANGELOG.md`
  (SPEC §9.3).
- Code taken from elsewhere follows SPEC §6: allowed licences only, a provenance header, an entry in
  `THIRD_PARTY_NOTICES.md`. An idea reimplemented from scratch is cited as a pattern.
- Text I/O names `encoding="utf-8"`; paths go through `pathlib`; no POSIX-only modules (SPEC §9.5).
- Changes that touch data paths (anything that writes, reads, merges or analyses logs, receipts,
  run folders or exports) follow [data management](docs/data-management.md): writes go through
  `rundir.atomic_write_*` (no silent overwrite), raw data is never modified, provenance and the
  manifest stay complete, secrets are redacted, and tests write only to temp dirs (the conftest
  guard fails a test that writes into the repository). Update the
  [audit](docs/dev/data-research-hygiene-audit.md) when you add a new data path.

## Claims in docs and code

State only what you checked. Mark anything you did not verify in a file you opened as UNVERIFIED, label estimates
as estimates, and cite sources for researched facts. Limits go in the README's "What AIM Playground does not do"
or on the harness card as a known limit, not in a footnote.

## Using AI tools

You may use AI assistants. You are responsible for every line you submit: run the tests, read the diff, and do
not submit text or code you cannot explain. Do not paste API keys, logs with secrets, or unpublished transcripts
into third-party tools.

## Reporting bugs and security issues

Bugs: open an issue with the bug template. Security issues: never in a public issue; see
[`SECURITY.md`](SECURITY.md). Everyone follows the [Code of Conduct](CODE_OF_CONDUCT.md).
