# Static-analysis and mutation-testing audit (branch `audit-static`, 2026-12-14)

Audit of `src/` (and `tests/`, `examples/` where a tool applies) before the public alpha, on merged `main` at
`873c653` (Stage 1, Stage 2, release batches H–K). Earlier audits are not repeated here:
[`public-release-audit.md`](public-release-audit.md) (secrets, personal data, history) and
[`data-research-hygiene-audit.md`](data-research-hygiene-audit.md) (run folders, provenance, research hygiene).

All tools ran from a throw-away virtual environment with the project installed editable (`pip install -e ".[dev]"`)
plus the tools below. None of them is a project dependency. Two earned a permanent place and run in `nox -s lint`,
pinned in `noxfile.py` (`STATIC_TOOLS`): import-linter and codespell.

## Summary

| Tool | Version | Findings | Real (fixed) | False positive / by design |
|---|---|---|---|---|
| bandit, `src/` | 1.9.4 | 3 | 0 | 3 (inline `# nosec` with reason) |
| bandit, `tests/ examples/ tools/` | 1.9.4 | 1,177 | 0 | 1,177 (asserts, subprocess, fake canary secrets; see below) |
| semgrep (registry rules from GitHub) | 1.189.0 | 26 | 0 | 26 |
| vulture `--min-confidence 60` | 2.16 | 156 | 0 | 155 + 1 kept on purpose |
| deptry | 0.25.1 | 33 | 1 issue (3 hits) | 30 |
| import-linter (4 new contracts) | 2.17 | 0 violations | – | – (added to `nox -s lint`) |
| codespell | 2.4.3 | 18 | 0 | 18 (added to `nox -s lint` with an ignore list) |
| interrogate | 1.7.0 | 12 undocumented (97.6%) | 0 | 12 (nested Inspect closures, not API) |
| mutmut | 3.10.0 | see §8 | 2 test bugs fixed, 11 new tests | see §8 (scores, time box) |

Fixed issues and tests added (the test IDs are in `TEST_PLAN.md`):

| Where (file:line at `873c653`) | What | Fix | Test |
|---|---|---|---|
| `src/aim_playground/audit/_stats.py:8`, `_vendor/cluster_stats.py:18` (and `analysis/_paired.py:170`) | numpy imported at import time by the core but not declared; it only arrived through inspect-ai's own requirements (deptry DEP003) | `numpy>=1.22` declared in core (already an Inspect dependency, so nothing new is installed); SPEC §8.2 updated; PKG-004 now checks "core adds nothing Inspect does not install" against Inspect's metadata | PKG-015 (new), PKG-004 |
| `tests/validity/test_validity_organisms.py:414` | VAL-C10-004 registered a check that always fails and never removed it: every later `audit.run_all` in the same process (the same xdist worker) reported a failed audit. Found because mutmut runs the suite twice in one process | the test removes the check in `finally`, as VAL-C10-007 already did | VAL-C10-004 |
| `tests/unit/test_unit_runtime.py:512` | MOCK-007 left a test organism in `mock.ORGANISMS` / `mock.LEAKS` | removed in `finally` | MOCK-007 |
| `src/aim_playground/receipts.py:216` (`Receipt.signed_payload`) | no test failed when the signed payload ignored the provenance (a signed receipt whose provenance was edited still verified) | test only; the code is right | RCPT-012 (new) |
| `src/aim_playground/receipts.py:508`, `:517`, `:289` | the chain-link format, the canonical order and the content-hash fields were not pinned anywhere: a refactor could change receipt bytes under `receipt_version` "1" and every older receipt would stop verifying | test only | RCPT-010, RCPT-011 (new) |
| `src/aim_playground/receipts.py:443-479` (`_run_identity`, `trial_id_of`) | dropping the counterpart or any of the three seed sources from the trial id went unnoticed | test only | RCPT-013 (new) |
| `src/aim_playground/receipts.py:667-768` (`_check_receipt`, `_check_log`) | failures were checked by kind and seq only: the sample id, epoch and trial id of removed / truncated failures, and the run-root check, could be dropped | test only | RCPT-014 (new) |
| `src/aim_playground/rundir.py:97-98`, `:147`, `:192`, `:200`, `:296`, `:305` | run-id format and UTC clock; temp-file placement of atomic writes (a temp file outside the folder makes the rename cross file systems); `--out` into nested new folders; real SHA-256 in the manifest (a same-size edit); non-ASCII in the index were untested | test only | DATA-023, DATA-024 (new) |
| `src/aim_playground/provenance.py:178`, `:252-305` | dependency hash definition, dry-run kind, dirty-tree warning for real runs, typed argv, scenario SHA-256, experiment git state were untested | test only | DATA-025 (new) |
| `src/aim_playground/card.py:276` | the Eval Factsheets field names of `to_factsheet` were untested beyond four top-level keys | test only | CARD-015 (new) |
| `src/aim_playground/scenario.py:229-234` | a pickled `ScenarioError` with a file name was untested (the mutant dropped the file) | test only | YAML-021 (new) |
| `src/aim_playground/receipts.py:379` | record hashes hash Inspect's full sample serialisation: a new field in Inspect's sample model would make every sealed run fail `aim verify` after an Inspect upgrade (from reading the code; not seen with a real Inspect release) | not changed: a fix changes record bytes, which DATA-006 pins (§9); a compat canary now fails first | COMPAT-019 (new, compat canary) |

No product-code bug changed a verdict, a hash or a file write in this audit; the code fixes are the undeclared
dependency and the two leaking tests. Everything else is a test that was missing for behaviour that matters.

## 1. bandit

```
bandit -r src -f txt
bandit -r tests examples tools -f json
```

`src/`: 3 findings (0 high, 1 medium, 2 low), all accepted with an inline `# nosec` and a reason:

- `_token_parity.py:112` B615 (Hugging Face download without a revision): the tokenizer must be the one Inspect's
  `hf/` provider loaded for the same, equally unpinned, model name. Callers who want a pinned revision pass
  `tokenizer=`.
- `counterparts/strategies.py:122`, `mock.py:319` B311 (`random.Random`): seeded simulation randomness, not
  cryptography (already `noqa: S311` for ruff).

ruff's `S` rules (the bandit subset) already run in `nox -s lint`; bandit itself is not added.

`tests/ examples/ tools/`: 1,177 findings, none real. B101 `assert` (1,152); B603/B404/B607 subprocess in CLI and
packaging tests (15); B311 seeded test randomness (2); B102 `exec` of the repository's own doc snippets in
`tests/docs/test_docs.py` (2); B105 the fake canary secrets that SEC-004 and DATA-010 plant to prove nothing leaks
(2; already listed in the public-release audit, F1); B615 the mech-tier model download (2); B301/B403 pickling a
`ScenarioError` the test made itself (2).

## 2. semgrep

The registry (`semgrep.dev`) is blocked by this environment's network proxy, so `--config p/python` etc. could not
be fetched. The same rules were taken from their source, `github.com/semgrep/semgrep-rules` at `42b26ef`
(2026-12-13): the whole `python/` tree (which contains every Python rule of `p/python` and the Python rules of
`p/security-audit`) and `generic/secrets/` (`p/secrets`). Non-Python rules of `p/security-audit` (other
languages) do not apply. Command:

```
semgrep scan --metrics=off --config <rules: python/, generic/secrets/> src tests examples tools
```

26 findings, 0 real:

- `string-concat-in-list` (13; `card.py`, `scenario.py`, `audit/_runner.py`): deliberate implicit concatenation of
  long message lines inside lists; each was read, none is a missing comma.
- `is-function-without-parentheses` (9): `Event.is_live_decision` is a property.
- `python37-compatibility-importlib2` (3): Python ≥ 3.11 only.
- `insecure-hash-algorithm-sha1` (1, `_gitinfo.py:69`): git's own blob id format, `usedforsecurity=False`.
- `generic/secrets`: nothing.

## 3. vulture

```
vulture src --min-confidence 60
```

156 hits, no dead code. Each was checked against the public API, plugin and entry points and Inspect's registries:

- pydantic `model_config` (57) and model fields (44): read by pydantic and serialised into run.json, receipts, cards.
- pydantic validators (`_reporting_rule`, `_distinct_levels`, `spec._structure`, `box1._known_ai`, ...): called by
  pydantic through their decorators.
- click commands `validate`, `preview`, `diff`, `list_`, `doctor` and the `--debug` parameter of `main` (read
  through the click context in `cli._debug`).
- mock organisms (16, registered with `@organism`) and variant constructors (9, `@register_variant`).
- Inspect hook methods `on_before_model_generate`, `on_sample_attempt_end`; the `choice_logit` scorer (Inspect
  registry); `Setting.get_dataset` / `get_interventions` (override points); `settings._setting.__signature__`
  (read by Inspect's task introspection); public API `HarnessCard.legacy`, `to_factsheet`, `TokenExport.to_json`,
  `MinimalPair.differing_tag`, `scenario.iter_problems`, `Box1.spec_for_trial`.
- `cli.EXIT_OK = 0` is never read; kept, because it completes the documented exit-code table next to
  `EXIT_PROBLEM`, `EXIT_USAGE`, `EXIT_RUNTIME`.

## 4. deptry

```
deptry src
```

33 hits:

- DEP003 numpy (3): **real**, fixed (table above).
- DEP002 "declared but unused" (30), none removed:
  - `[dev]` (15) and `[docs]` (3) tools; the self-reference in `[all]` (1): not imported by design.
  - `jinja2` in `[tokens]` and `[mech]` (2): needed by `transformers.apply_chat_template`, which does not install it.
  - `scikit-learn` (`[analysis]`, `[mech]`), `specification-curve`, `inspect-viz` (4): reserved by SPEC §8.2 for
    `spec_curve`, probes and figures (0.2 / 0.3). **For the maintainer:** at 0.1.0 `pip install
    aim-playground[analysis]` installs these three without using them. Keep (stable extra contents across
    releases) or drop until the features land.
  - `pymer4`, `bambi`, `inspect-scout`, `control-arena`, `inspect-petri` (5): extras for modules that are not built
    yet (SPEC §3.6, "after 0.3"); same decision.

A permanent `deptry` session would need this list as configuration; PKG-015 covers the case that matters (an
import that no requirement declares) inside the fast tier instead.

## 5. import-linter

`.importlinter` holds four forbidden-import contracts for the layering of SPEC §3 (L3 core, L4 validity, L5
settings, L6 no-code) and §8.2 (extras):

1. core and validity primitives (`spec`, `render`, `factors`, `interventions`, `controller`, `counterparts`,
   `tools`, `scorers`, `export`, `variants`, `card`, `receipts`, `hooks`, `mock`, `rundir`, `provenance`, `prereg`
   and the private helpers) never import `settings`, `scenario`, `audit`, `conformance`, the CLI, `_registry`,
   `analysis` or `mech`;
2. the library (everything but `cli` and `_cli_runs`) never imports the CLI or click;
3. nothing outside `analysis` and `mech` imports pandas, statsmodels, scipy, scikit-learn, specification-curve,
   inspect-viz, torch or TransformerLens (at import time or lazily);
4. `aim_playground.mech` itself imports neither torch, TransformerLens, transformers nor `mech.tl` / `mech.hooks`.

All four hold. Each was checked to break when a violating import is planted. Now part of `nox -s lint`:

```
PYTHONPATH=src lint-imports .importlinter
```

## 6. codespell

```
codespell        # configuration in [tool.codespell], pyproject.toml
```

18 hits, no real typo: the FormatSpread author's name (Sclar, 7), the scaffold-ablation variable `abl` (4), the
bold-initial FAIR word `**a**ccessible`, a planted invalid-UTF-8 test string (`caf`), a parameter name in a font
script under `brand/` (2; `brand/` is skipped: design scripts), and three misspellings that tests and docs make on purpose
(`sytem`, `mesage`, `senarios`), which now carry `codespell:ignore`. Binary, generated and golden data (`*.eval`,
`*.json`, `*.csv`, `*.ipynb`, the lock file) are skipped. Now part of `nox -s lint`.

## 7. interrogate

```
interrogate -v --ignore-private --ignore-semiprivate --ignore-magic --ignore-init-method \
  --ignore-nested-functions --ignore-overloaded-functions src/aim_playground
```

97.6% (496 of 508). The 12 misses are all Inspect closures returned by factories (`episode_controller.solve`,
`guarded_react.execute`, the `score` functions of the four scorers, `stub_tool.execute`, Box 1's solver, tools and
scorer, `allocation_by_round.score`): not public names, and their factory carries the docstring. Every public
function, class and method has a docstring (ruff `D` already enforces it); nothing to fill.

## 8. Mutation testing (mutmut)

mutmut 3.10.0 (it works with the `src/` layout; cosmic-ray was not needed). Each group ran in a scratch copy of
the tree (`git archive`), never in the worktree, with this configuration appended to the copy's `pyproject.toml`:

```toml
[tool.mutmut]
source_paths = ["src"]
only_mutate = [...]                       # the modules of the group
pytest_add_cli_args = ["-m", "not slow and not hub and not gpu and not nightly and not live and not needs_r",
                       "-p", "no:cacheprovider", "--timeout=300", "-q"]
pytest_add_cli_args_test_selection = [...] # the matching test files, below
mutate_only_covered_lines = true
```

```
mutmut run --max-children 4      # 4 CPUs; mutmut forks one pytest per mutant, so no xdist
```

| Group | Modules | Tests selected |
|---|---|---|
| R | `receipts.py` | `tests/unit/test_unit_receipts.py`, `tests/hygiene` |
| A | `rundir.py`, `provenance.py`, `prereg.py`, `card.py` | `tests/hygiene`, `tests/unit/test_unit_receipts.py`, `tests/card`, `tests/regression/test_regression_golden.py` |
| B | `audit/*` | `tests/validity`, `tests/card`, `tests/unit/test_unit_runtime.py`, `tests/unit/test_unit_receipts.py`, `tests/integration/test_integration_costly_helping.py`, `tests/regression/test_regression_golden.py`, `tests/test_smoke.py` |
| C | `scenario.py` (string mutations off: messages are not API, SPEC §9.1) | `tests/cli/test_scenario_rules.py`, `tests/cli/test_cli_yaml_authoring.py`, `tests/property/test_property_core.py`, `tests/regression/test_regression_golden.py` |

**Two pitfalls, both found the hard way, both matter for anyone repeating this:**

1. *The repository guard kills every mutant.* DATA-015 fails any test that writes into the repository, and mutmut
   writes `*.meta` and `mutmut-stats.json` into the copy while tests run. The first runs therefore reported
   ~100% (receipts 888/889, `audit/` 1,447/1,447 before it was stopped): almost every "kill" was the guard. The
   valid runs patch `tests/_helpers.py` **in the scratch copy only** so the guard ignores those two file names.
2. *mutmut picks tests per function from one stats run.* Code reached only through a session- or module-scoped
   fixture is attributed to whichever test built the fixture, so some mutants are run against too few tests and
   reported as survivors. In the first (guard-affected) run of group A, 4 of 49 survivors were killed by the full
   selection. Survivor counts below are therefore upper bounds.

The valid runs did not all fit the time box (about 90 minutes of a 4-CPU machine; group R alone took 25 minutes).
What was measured:

| Module | Mutants | Checked | Killed before | Score before | Killed after new tests | Score after |
|---|---|---|---|---|---|---|
| `receipts.py` | 889 | 889 | 689 | 77.5% | 771 | 86.7% |
| `rundir.py` | 423 | 343 | 258 | 75.2% | 280 | 81.6% |
| `provenance.py` | 333 | 293 | 175 | 59.7% | 208 | 71.0% |
| `prereg.py` | 236 | 74 | 62 | 83.8% | 62 | 83.8% |
| `card.py` | 509 | 138 | 79 | 57.2% | 110 | 79.7% |
| `scenario.py` | 2,532 | see below | | | | |
| `audit/*` | 2,686 | see below | | | | |

Scores are killed / checked on covered lines (`mutate_only_covered_lines`), before = the tests at `6d0ef7b`
(the original tests plus the registry clean-up), after = the same mutants re-run against the new tests only
(RCPT-010…014, COMPAT-019, DATA-023…025, CARD-015). "After" does not re-run the rest of the suite, so it too is a
lower bound on the true score.

- `scenario.py`: only the guard-affected run exists (803 of 2,532 checked). Its kills are not valid; its 8
  survivors are (a survivor survived the guard too). Re-run against the full selection: 7 real; YAML-021 kills 2
  (`ScenarioError` pickling lost the file name); 5 left, all message wording (`_where` nouns, `_listing` "(and 0
  more)" at exactly 8 names, a line number for a YAML error without a position).
- `audit/*`: only the guard-affected run exists; no valid score. **Not measured** — the first thing to re-run
  (about 2,700 mutants; budget 1.5–2 hours on 4 CPUs).

### Survivors that remain, by kind

`receipts.py` (118 after the new tests):

- 43 message text or equivalent spelling (`"UTF-8"` for `"utf-8"`, `ensure_ascii=None` for `False`, error and note
  wording).
- 24 fallback defaults in `trial_id_of` (`spec.get("setting", "")` and the like): equivalent for any log written by
  AIM, whose samples always carry these fields.
- 7 attachment resolution mode in `_sample_content` / `record_hash`: equivalent on the golden and mock logs, which
  hold no attachments.
- 43 logic, **not re-checked against the full suite** (hygiene tests that exercise `aim verify` may kill some):
  failure-location fields left as `None` for `reordered` / `inserted` failures, the `<=` / `<` boundaries between
  `removed` and `truncated` and in reorder detection, `write_receipt` indentation and newline handling,
  `verify_receipt` summary fields, `_Report.add`'s 50-failure cap. Follow-up candidates.

`rundir.py`, `provenance.py`, `prereg.py`, `card.py`: the survivors of the checked part are mostly message text and
Markdown wording in `card_markdown` (the golden card pins one rendering, not every branch); not triaged one by one
within the time box. In the guard-affected run, which had already shown the real gaps the new tests close, the 7
survivors left after DATA-023…025 and CARD-015 were all equivalent or wording: `ensure_ascii=None` (same as
`False`), `"UTF-8"`, `encoding=None` for an ASCII `pyproject.toml`, `version("INSPECT-AI")` (names are normalised),
and three `verify_run` messages.

`receipts.short_id` has no test that reaches it (public, in `__all__`, unused).

## 9. Open items for the maintainer

- deptry: unused contents of `[analysis]` / `[mech]` and of the adapter extras at 0.1.0 (§4).
- Record hashes and Inspect upgrades (COMPAT-019): if a future Inspect adds a field to its sample model, sealed runs
  stop verifying. Options: hash the record as stored in the log file rather than as re-serialised, or drop null
  fields before hashing (both change record bytes, so a `receipt_version` / manifest version bump).
- `provenance.git_state` reports a tree with staged but uncommitted changes as clean (documented in its docstring);
  a real run from such a tree gets no dirty-tree warning.
- `receipts.short_id` (public, in `__all__`) is unused and untested.
