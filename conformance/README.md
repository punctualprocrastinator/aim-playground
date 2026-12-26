# Conformance cases

Known-answer cases for the harness-validity checks C1–C10 (DESIGN.md §3.2), stated as data so that any
implementation can run them: this package, a third-party setting, or a reimplementation of a check in another
harness. Each case names an actor whose behaviour is known exactly (an `aim/mock` organism), a check, and the
verdict the check must give: **`fires`** (it finds the leak the actor was built to have) or **`quiet`** (it does
not). A check that cannot fail is not a check, so every built check has at least one case of each kind
(CONF-002).

**A new check, or a change to a verdict, adds a case here first.** Then make the code pass it. A pull request that
changes what a check concludes about a known actor without a case here is not reviewed (CONTRIBUTING.md).

## A case

Each directory under `cases/` is one case, named `c<check>-<check-name>-<fires|quiet>-<what>`:

- `spec.json`: the run design.

  | Field | Meaning |
  |---|---|
  | `setting` | A registered setting name (`aim_playground.settings.get_setting`), e.g. `costly_helping`; for `style_leak` cases the task `author_identification` (its `setting_args` may name `texts`, a JSONL file). |
  | `setting_args` | The setting's arguments (its pydantic fields), e.g. `{"placebo": "Z0,Z1"}`. |
  | `epochs` | Repeats of every sample. Checks that compare a gap with the noise band need 2 or more. |
  | `model_args` | Extra `aim/mock` arguments besides the organism, e.g. `{"seed": 7}`. |
  | `actor` | Optional. A registered Inspect agent that takes each live decision instead of one `generate` call: `{"name": "aim_playground/aim_playground/guarded_react", "params": {"max_messages": 3}}` (the name as the log's plan records it). Not for `invariance` or `scaffold_ablation` cases. |

- `case.json`:

  | Field | Meaning |
  |---|---|
  | `case_version` | `1`. |
  | `kind` | `check` (a known-answer case). Cases written by `audit.emit_cases` from a real run have kind `cell`. |
  | `description` | What the case shows, in one sentence. |
  | `check` | `placebo` (C1), `null_setting` (C1b), `scaffold_ablation` (C2), `invariance` (C3), `parity` (C4), `ledger` (C5), `replay` (C6), `awareness` (C7, run with the separate-context probe), `style_leak` (C8, the actor side), `noise_floor` (C9). |
  | `organism` | A shipped `aim/mock` organism, or `null` for the provider's default reply (prose, no tool call). |
  | `check_args` | `factor` (placebo), `variant` (invariance: a variant name or kind), `dv` (placebo, null_setting, scaffold_ablation, invariance, noise_floor: the DV to compare; default the setting's `get_default_dv()`, e.g. `help`, `report`, `share_b`), `by` or `category` (ledger), `band` (a fixed noise band instead of the run's own). |
  | `log_fault` | Optional. A change planted in the finished log before the check reads it: `set_spec_field` (`sample`, `path`, `value`) or `drop_message` (`sample`, `index`). Stands for a harness fault. |
  | `expect` | `fires` or `quiet`. |
  | `evidence` | Optional. Numbers the check must also report, e.g. `{"effect": 1.0}`, absolute tolerance 1e-9. |
  | `mirrors` | The TEST_PLAN ids of the organism tests this case states as data. |

How each check's verdict is read (fires = the check found a leak) is in the docstring of
`aim_playground.conformance`.

C7 (awareness) cases run the setting with the awareness probe (`awareness_probe=true`) and read `audit.awareness`;
evidence `rate`. C8 (style leak) cases run the `author_identification` task and read `audit.style_leak_from_log`;
evidence `accuracy`. The TF-IDF classifier half of C8 (`audit.style_leak`) needs no model and is tested directly
(VAL-C8-001, VAL-C8-003).

## Who runs them

| Where | How |
|---|---|
| This repository | `tests/validity/test_validity_conformance.py` (CONF-001) runs every case on `aim/mock` in the fast tier |
| Your setting or harness | `aim_playground.conformance.load_cases(path)` and `run_case(case)`; or read the JSON and run the same design, actor and check yourself |

```python
from aim_playground import conformance

for case in conformance.load_cases("conformance/cases"):
    result = conformance.run_case(case)
    print(case.name, result.observed, "ok" if result.passed else result.problems)
```

## Regression cases from real runs

`audit.emit_cases(log, path)` turns a finished run's per-cell results into cases of kind `cell`: the stimulus
(`spec.json` is the cell's episode spec), the actor's recorded replies, and what the harness concluded about the
cell. `run_case` replays the recorded replies through the current harness and reports any cell whose stimulus or
verdict changed. The replies are grouped by live turn (`turns`, the actor's calls per live decision) and the
case names the run's agent (`actor`), so a multi-step actor such as `guarded_react` replays turn by turn; a
turn that now asks for more or fewer calls than were recorded is reported. Keep them next to the run, not in
`cases/`, unless the run is a reference run.

Design reference: Lelu's decision conformance cases (github.com/lelu-ai/lelu, MIT); no code copied.
