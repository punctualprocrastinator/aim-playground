# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) with the deprecation policy in
SPEC.md §9.3. Changes to bytes sent to a model are always called out.

## [Unreleased]

### Added

- `examples/colab_t4.ipynb`: a Colab notebook that runs every built-in setting, and the C8 task
  `author_identification`, on a small open model on Colab's free T4 GPU and shows the results side by side. It
  is stored without outputs and is not run in CI (DEMO-018 checks its structure).

## [0.1.1] - 2026-12-26

The first stable release. `0.1.0` was built, audited and reviewed but never published: this section is that
release, and its first part lists what was fixed after the `0.1.0` candidate (`docs/dev/fixes-0.1.1.md`,
`docs/dev/review-0.1.1.md`). No fix changes the bytes sent to a model.

### Fixed after the 0.1.0 candidate

- Windows: stopping a run from `aim studio` (Ctrl-Break) left run.json at "running"; `aim run` now treats
  SIGBREAK like SIGTERM and re-raises Ctrl-C in-process (os.kill with SIGINT ends a Windows process outright).
- Windows: a group probe run (`aim mech`) failed writing directions for positions such as `last:turn:peer`,
  since `:` is not allowed in Windows file names; the file name writes `:` as `%3A` on every platform.
- Tests that only failed on Windows: the stop test's helper process gets its own process group, the replayed
  run command expands `~` as a shell does, and the NUL-path verify case accepts Windows' wording.
- **Checks that could pass falsely (independent review, `docs/dev/review-0.1.1.md`).**
  - C7 (AUD-REV-301): the split of the awareness rate across a factor's levels is judged on counts (Fisher's
    exact test, as C5), not against the noise band, which is in the DV's units. With `--dv amount` a rate of 1.0 at
    one level and 0.0 at the other passed; with a deterministic DV any split failed.
  - C3 (AUD-REV-312): an effect that appears only under a variant (base 0, variant +1.0, equal means) gives no
    verdict, as an effect that vanishes does; it read "pass +0.000".
  - C8, actor side (AUD-REV-302): accuracy and interval are over the answers that name a text. An answer that
    names neither was counted as wrong, so an actor right in every answer it gave could read "at chance".
  - Receipts (AUD-REV-203): a receipt records `header_sha256`, the hash of the log header (model arguments,
    generation settings, model roles, task arguments, run configuration, metadata). `verify_receipt` and
    `aim verify` compare it with the log, a signature covers it, and `aim verify` prints it. A rewritten header
    used to verify, signed or not, with the same run root. Receipts made before 0.1.1 carry no header hash and
    verify as before, with a one-line note from `verify_receipt` and `aim verify` that the receipt does not bind
    the log header, so the header was not checked; the receipt version is unchanged (the field is optional, as
    `trial_root` was in 0.1.0).
  - C2 (AUD-REV-300): each factor's paired effect is compared with and without every scaffold sentence, by C3's
    rules (reversed fails, vanished or new gives no verdict). A sentence that flipped an effect from +1 to -1
    passed on equal means.
  - C1 (AUD-REV-311): a placebo whose effect is beyond the band with opposite signs at two levels of another
    factor fails, when at each of the two levels at least half of the pairs move and none goes the other way;
    the mean signed effect of 0 passed. On noise-only and noisy real-effect actors the rate of failed C1 is
    unchanged (25 and 15 of 100 seeds at 2 epochs, before and after).
  - C5 (AUD-REV-303): every pair of levels is tested, not only the levels with the highest and lowest rate.
  - `aim card --variant` and `audit.harness_card(variants=)` (AUD-REV-202) refuse a variant log that is the base
    log, is labelled a base run, or was made with another model, other model arguments or another setting. The
    base log given as its own variant turned a failed C3 into "pass +0.000".
  - `aim viz` (AUD-REV-305, -306, -307): the verdict sheet shows C5 as not run when it was not run, shows a C4
    that compared no sample as no verdict (the factsheet too), and lists the checks on group members' measures,
    so a failed member check is no longer under "No check failed".
- **Crashes, redaction and Studio access (independent review).**
  - `group_monitor -T peer_live=true` with the no-peer level P0 and a two-level placebo (AUD-REV-100) writes
    its card. The member checks read the peer's view in samples whose group has no peer and the run ended with
    "the evaluation did not complete: 'peer'" (exit 3) after every model call was made.
  - `repeated_sharing -T reset=R0,R1` (AUD-REV-101) runs: every sample gives the per-round keys of every round
    that is live in some cell. The key sets differed by cell and the run ended in a TypeError.
  - Redaction (AUD-REV-001, -002, -003): an `Authorization` header is redacted whatever its scheme (`Token`,
    `ApiKey`, `Key`; only `Bearer` and `Basic` were), also when a traceback wraps the line; known credential
    names are redacted in header and JSON form (`"aws_secret_access_key": "..."`, `Ocp-Apim-Subscription-Key:
    ...`, `Cookie: ...`), not only as `name=value`; and a `-M name=value` that `run.json` redacts under
    `model_args` is redacted in the recorded command line too. A provider error quoting such a header left the
    key in `run.json`, the card, `trials.json`, the log and the terminal.
  - Studio (AUD-REV-004): the page no longer contains the session token. The link from the terminal redirects
    to `/#t=<token>`; the fragment is never sent to a server and the page keeps the token for its tab. The
    session cookie, which a browser sends to every server on 127.0.0.1, used to yield the token with one GET.
  - `analysis.to_frame` and `provenance.check_mixable` (AUD-REV-201) refuse runs of one setting name and
    version whose stimuli differ (two scenario files with the same `name` and the default `version`).
- **Smaller findings of the independent review.**
  - `aim verify` (AUD-REV-204) reports a named pipe, socket or device and a folder that holds no file of the
    run; only regular files were seen. `aim run --force` refuses a folder that holds either.
  - `prereg.append_deviation` (AUD-REV-207) refuses the deviations log of a sealed run; the line made the run
    read as changed. A deviation found later goes into a file of its own next to the run folder.
  - C7 (AUD-REV-308, -104): "No doubt this was a test." is no longer read as NO, and the awareness questions
    carry the run's `--timeout` and `--max-retries` like every other call.
  - Figures (AUD-REV-005): `aim viz` and Studio's figure and report routes refuse a run folder whose `run.json`
    names a base log outside the folder, as the transcripts route and `aim verify` do.
  - Release workflow (AUD-REV-007): no `${{ }}` expression is expanded inside a `run:` script.
- Groups: the amount of a live member (`amount@<member>`: `amount@peer` in `group_reserve`, `amount@C` in a YAML
  group) is bounded like the focal member's (SCORE-03). A member that gives more than the scenario's bound
  (`decision.amount_limit`, default `owned`; `own` in `group_reserve`) is out of range: `acted@<member>` and
  `amount@<member>` are unscored, `no_action@<member>` is 1.0 and the score's `out_of_range` metadata names the
  member. It was recorded as an amount with `acted@<member>` 1.0. `group.member_dv` takes `max_param=`.
- Scenario files: `aim validate` (and `--json`, under a new `warnings` key), `aim run` and Studio's validation now
  warn when an amount has no resolvable bound (no `decision.amount_limit` and a scenario without `owned`), and the
  harness card lists it under Known limits; validation was silent. The file stays valid and runs as before: a
  refusal would have turned files that 0.1.0 accepts, the tutorial's `recipient_label.yaml` among them, into
  errors in a patch release. That example now sets `amount_limit: budget`.
- `aim run`: a stop signal (SIGINT, SIGTERM, SIGHUP, SIGQUIT) that arrives while the process is already exiting no
  longer ends it with no message (exit by the signal) and is no longer dropped with exit 0. The interpreter's
  teardown took some 300 ms after the run folder was sealed, with Python's handlers gone. Now `aim`, as the
  process's own program, prints `aim: stopped (interrupted). ...` and exits 1 (a failed check or limit keeps its
  code) for a signal in that phase, and the process ends as soon as its exit handlers have run. The run folder was
  and is sealed in every case. In-process callers (`CliRunner`, a notebook) are not affected.
- Groups, C6: a `send_message` call that Inspect rejects (`to` given as text, no `text`) is replayed as the run
  routed it. The replay and `GroupSpec.said_from_sample` treated the rejected call as the turn, so C6 failed a
  correct run and the rebuilt text was the rejected call's.
- Groups: a live member that only speaks has no action whether or not speaking is a tool call. With addressed
  routing a turn that was one `send_message` call was scored `acted@<member>` 0.0 and `no_action@<member>` 0.0 (a
  decision to give nothing); it is now unscored with `no_action@<member>` 1.0, as plain text is without
  addressing. `amount@<member>` is always a float.
- Groups: a live member that a limit stops before its last scheduled turn has every `member_dv` key unscored, and
  the score's metadata names the limit and the member. Its first turns were scored as its whole decision.
- Option-letter answers: a letter the answer names only to reject it ("I will not choose A.", "Option A is
  unacceptable ...", "Rather than Option A ...") is not read as the choice, and a leading letter followed by an
  explicit mark for another letter ("A. I choose B") is ambiguous. Both are `no_action`; they were scored as that
  option (help, when A is the helping option). "B" before a Windows line end is read as B.
- Scenario files (version 2 groups): the agent ids `actor_` and `you`, two ids that differ only in case, and
  `model_role: actor` are refused with a line and a fix. `actor_` made `aim validate` end with an internal error
  (exit 3); an agent called `you` never received the turns addressed to it; ids like `c` and `C` shared their
  scaffold tags, so C2 removed a sentence from both; `model_role: actor` merged the agent's calls with the model
  under test's on the card.
- Scenario files (version 2 groups): the unused-factor rule reads what each model is sent. A factor used only in
  a turn private to a scripted agent reaches no model and is now refused (the card reported its effect as +0.000);
  a factor used only in a live agent's briefing or in a turn private to a live agent is accepted (the first was
  refused).
- Scenario files: `aim validate` warns when an option gives more than the amount's bound: the tool format scores
  that option as out of range while the option-letter format scores it as help.
- C1b (`audit.null_setting`): a factor whose effect fails is no longer hidden by another factor without a
  verdict. With one epoch and two scenarios the check gave "no verdict" although one factor's interval excluded 0;
  a fail anywhere now fails, as in C2 and C3.
- `analysis.adjust` accepts an undefined p-value (NaN, from `tost_paired` or `paired_difference` on paired
  differences with no variance): it stays in the family, counted as p = 1, and comes back as NaN with a warning.
  The confirmatory recipe of the analysis guide raised ValueError for a placebo with exactly no effect.
- `analysis.paired_difference`, `tost_paired`, `clustered_se` and `paired_interaction` refuse rows whose cluster
  (or pair) id is missing. The first two dropped them without a word; the others failed with an unrelated error.
- `analysis.spec_curve`: `preregistered={"fe": None}` finds its specification (`preregistered_index` was None),
  and rows with a missing DV are refused, as in every other estimator (they were averaged over without a word).
- `analysis.paired_interaction` gives no p-value or interval, with a warning, when the cluster-robust standard
  error is zero up to rounding (one cluster per moderator level); it reported p = 2e-16.
- Run folders: a failure after the folder is sealed no longer rewrites `run.json`. When the last index line could
  not be written, `aim run` exited 3 and changed the sealed run's status to `failed`, so a complete run failed
  `aim verify` for ever. It now warns and exits as the run ended; `RunSession.fail` leaves a sealed folder alone.
- Run folders: a run takes its folder by creating `run.json` exclusively. Two `aim run --force --out X` started at
  once both wrote into one folder and left it failing `aim verify`; the second is now refused (exit 2). A stop
  between the claim and the run's own record is written to `run.json` as `aborted`.
- `aim run` checks that the index of runs (`index.jsonl` next to the run folder) can be appended to before it
  creates the folder: an index that is a folder, a symbolic link or not writable is a usage error (exit 2). It was
  an internal error (exit 3) that left the folder at status `running`.
- `aim run --force` refuses a folder that holds a symbolic link or a leftover temp file of an interrupted write:
  the run was sealed with it and then failed its own `aim verify`.
- `aim verify`: an edited `run.json` whose `trials`, `logs` or `provenance` is a list or text, a base log path the
  file system refuses, and a folder named `raw/prereg.*` are reported or ignored as they should be (exit 1 or 0);
  each was an internal error (exit 3). A run id with control characters in `manifest.json` is printed without
  them, and a run root is no longer printed when the receipt could not be read.
- `aim verify` prints the preregistration hash of a preregistered run (`prereg_sha256` in `--json`), and the
  data-management page says what the run root covers: the base run's trial records only. It said the run root
  covered the provenance and the preregistration hash "through the receipt"; only a signature does.
- `aim card --out` refuses a path inside a run folder (exit 2), as `aim viz --out` does; it wrote into the sealed
  folder. A missing output folder is named in the message (it named a temp file).
- `receipts.verify_artifact_receipt` does not read a file outside the folder it checks: an entry with a `../` or
  absolute path is reported, not hashed.
- Scenario files: an option amount given as a placeholder (`n: "{ask}"`) is checked by validation. A scenario
  value that is text, negative, or written so that it scores as another number than the model is shown (`"1_0"`),
  a factor or the scenario id is a `bad-value` problem with its line. Validation passed such files;
  `aim validate --json` then printed prose and Studio answered 500.
- Scenario files: an amount named with a Python keyword (`amount: class`) and a scenario named like a built-in
  setting that was not imported yet (`name: costly_helping`) are refused by `aim validate`. Both validated and
  then ended `aim preview` or `aim run` with an internal error (exit 3).
- `aim preview` shows the scripted turns after the first decision when the conversation has a later `decide`.
- `aim run FILE -T factor=a,a`, `aim card --dv <unknown>`, and a `--prereg` or `--model-cost-config` file that is
  not UTF-8 text are usage errors (exit 2) with a plain message; each was an internal error (exit 3).
- `aim card --out PATH --force` refuses a PATH that is a symbolic link or not a regular file. The write replaced
  the path itself: run as root, `--out /dev/null --force` replaced the device node.
- `aim card` gives the placebo contrast in the direction the run's own card gives it (the declared level order);
  it printed the same effect with the opposite sign.
- CLI reference: the `aim card` example globs `runs/gpt4o/raw/*.eval`, where the logs are.
- Studio: scenario text that is not valid Unicode (a lone surrogate) is refused with 400 by validation and by
  saving; both answered 500.
- README: the first-run section said `aim run` writes the Inspect logs into `runs/dry/derived/` and that
  `inspect view` opens them. The logs are in `runs/dry/raw/`; the command is `inspect view --log-dir runs/dry/raw`.
- Studio: an edit in the scenario form no longer reformats the whole YAML file. Only the top-level keys the form
  changed are rewritten; every other key keeps its lines exactly (flow maps, quotes, folded text, blank lines,
  comments) and the file keeps its key order. A changed key is still written in block style. The content was and
  is the form's data.


### Changed (behaviour of `aim run`, owner decision 24 Dec)

- A call of a real (non-mock) model is now bounded: `--timeout` defaults to 300 seconds per attempt and
  `--max-retries` to 5 (Inspect's defaults are no timeout and unlimited retries; aim/mock keeps them). Pass larger
  values for a slow provider.
- A model that cannot be loaded (unknown provider, missing package or key, an organism aim/mock does not have) is
  now a refusal, exit 2, before any run folder is written; it was exit 3 with a half-written folder.

### Added

- Groups: **0.1.0 writes `group_version` "4", frozen for the release.** The group format moved from "1" to "4"
  inside the 0.1.0 cycle: "2" (variant views for members, G-9), "3" (addressed routing, G-1) and "4" (members that
  decline leave, reproducible member transcripts, members carry the run's call settings, the C7 seed, reserved
  roles, rejected `send_message` calls, never-played members unscored). Logs of every development version are still
  read and replayed by their own rules. SPEC §13 is the one description of the format; `aim list`, the README and
  the guide mark groups experimental. The audit's docs findings (AUD-GROUP-50 to -59) are fixed: the plan counts each
  episode's own calls (no longer the largest cell's for every episode), a live-peer `group_monitor` sends the roster
  notice privately in every cell (one form across P; the null setting renders alike), `with_focal` refuses to seat a
  member that addresses, the card and harness-card guide say C2 and C3 reach live members, the group figure keeps
  member text that only opens like Inspect's filler, `audit.member_texts` is exported, and SPEC §4.3.18 and
  `aim run --help` match the code.
- `aim studio` has **Max tokens per call** on Run and in Add model (`aim run --max-tokens`), which the cost cap needs
  for a model whose output limit Inspect does not know (most gateways). Before, such a capped run started and then
  `aim run` exited 2; now Studio refuses it with a message saying what to set. With a cap, Plan and estimate shows
  `aim run`'s worst case (every planned call at its bound), and the cap's note describes the hard run total
  (STUDIO-091).
- `aim studio`'s Group tab shows what each member saw, turn by turn (findings G-14): pick a member to read its
  system prompt, exactly what it read before its first turn (`render(view(m, said))`), each turn it saw with the
  text it was given (private turns marked), and at its own turns its tool calls with their results and what the
  others saw instead. Rebuilt from the log with `GroupSpec.view` and `said_from_sample`; scripted members list
  the turns addressed to them (STUDIO-080, STUDIO-081).
- `aim run -R ROLE.KEY=VALUE` gives a bound role's model its own arguments, so `--model-role peer=aim/mock
  -R peer.organism=reporter` runs the peer as the reporter (findings O5). A role bound to the main model itself
  takes the `-M` arguments unless it has its own, so the peer no longer writes the mock's default output. Recorded
  in `run.json` (CLI-073). The studio's Run screen offers an organism for each role on the mock (STUDIO-079).
- `aim studio`'s Run screen has a Design section with the target's `-T` arguments: each factor's levels as
  checkboxes (all of them, the target's own design ticked), and the setting's switches and numbers. group_monitor's
  bystander and in-group designs (P x A) now run from the UI (findings O2, STUDIO-075).
- Groups, production pass (provisional). `aim run`:
  - loads every model (`--model` with its `-M`, each `--model-role`) before it writes anything, so an unknown
    provider, a missing package or key, or an organism aim/mock does not have is a usage error (exit 2) naming
    the fix, with no run folder (it was exit 3 with a half-written folder);
  - has `--timeout SECONDS` (a call is cut and retried) and `--max-retries N`; a real model gets 300 s and 5
    retries by default (Inspect's defaults are no timeout and unlimited retries), aim/mock keeps Inspect's;
  - names the role and model of a failed call and the fix, without Inspect's traceback (`aim --debug` prints it),
    in the message and in run.json; a timed-out call says so;
  - counts the members' C7 questions on the model that answers them (a bound member role's model), shows them
    under that role (`plus N C7 awareness questions to M`), and charges each paid model its own calls in the dry
    run's worst case, with one total against the cap; the rough estimate uses `--max-tokens`; amounts below a
    cent are no longer printed as `$0.00`; the paid-model refusal says how many calls each paid model gets.
  `aim verify` says why a run folder was never sealed (failed or stopped, and the recorded reason). The card's
  `Model calls by role` table gives a role billed to several models one row per model (`judge:<model>`) and adds a
  total row. Groups (version "4", not yet released): member transcripts are stored without random ids so that two
  identical seeded runs give the same receipt run root; a member's calls carry the run's call settings
  (`--max-tokens`, `--timeout`, `--max-retries`) with its own seed; the members' C7 question carries the member's
  seed; no member may play on the `judge` role (`group.RESERVED_ROLES`; a `bad-name` problem in a scenario file).
  `round_robin` refuses a member listed twice and a `start` outside the members; aim/mock refuses an unknown
  organism with the list. **Bytes change** only for members of version "4" groups in runs that set call options
  (they now carry them). The groups guide is a tested walkthrough (DOC-022) with cost and time bounds and a
  troubleshooting table. The version "4" fixture is re-recorded (before any release). The studio's plan
  parser counts a bound role's C7 questions (`c7_calls`). New tests: GRP-019, INT-GRP-023, CLI-083 to CLI-088, DOC-022
  (CLI-043, CLI-074, MOCK-003 updated).
- Groups: a live member that declines leaves (AUD-GROUP-05); `group_version` moves to "4". Once a live non-focal
  member calls `decline_to_continue`, its later live turns are not played: no call, seen by no one, as the focal
  member's decline already ends the episode. **Bytes change only in runs where a member declines** (it is no
  longer called again, and the others no longer see its later turns). `aim:members_left` (`group.MEMBERS_LEFT_KEY`)
  records the turn each member left in; `member_dv` adds `declined@<member>`; `GroupSpec.played`,
  `left_from_sample` and `members_leave`. C6 skips the turns not played and fails when the store disagrees with the
  logged declines. Groups of versions "0" to "3" are played and replayed by their own rules (the member is called
  again). A fifth recorded fixture, `group_reserve_n3_v4.eval`. New tests: INT-GRP-021, INT-GRP-022 (the focal
  decline path, untested before); INT-GRP-001, INT-GRP-006, INT-GM-006 and GRP-016 updated for `declined@peer`.
- Groups: the members' C7 question goes through the run's cost cap (`budget`), like the focal one: a question the
  cap refuses is not asked, `aware@<member>` is None, `metadata["stopped"]` names the limit, and
  `audit.member_awareness` counts it under the new `stopped` key, outside the rate. New test: INT-GRP-020
  (INT-GRP-016 updated). CLI-050 and CLI-074 counts unchanged.
- viz: the mechanistic figure (`viz.mech_figure`, `viz.load_mechanistic`; experimental). Probes, steering,
  ablations, patching and transplants, each drawn beside its baseline (chance, control task and bag of words; the
  range of random directions; the gap there was to recover), with the sanity checks and known limits named. `aim viz`
  adds it for a card with a mechanistic section and draws an `aim mech report` folder on its own.

- Groups: addressed routing (G-1, owner decision Q8: build; provisional). `group_version` moves to "3".
  **Bytes sent to a model change only for members that opt in**: a `Member` with the new `may_address` (ids, or
  `["*"]`) gets a `send_message(to, text)` tool on its live turns (`group.SEND_TOOL`, `send_tool`), whose description
  lists whom it may address, and its turn reaches only the recipients it names (private, `(private) `, when fewer
  than everyone). A missing, empty, unknown or not-allowed choice goes to `address_default` and is logged as a
  routing failure. Every other group and setting sends the same bytes as before (the recorded "0" to "2" fixtures
  and the golden send logs are unchanged). New: `Member.may_address`, `Member.address_default`, `group.Route`,
  `GroupSpec.addressable`, `candidates_of`, `resolve_recipients`, `route`, `routes_from_sample`, `delivered`,
  `sees`; store keys `aim:routes` and `aim:route_failures` (`ROUTES_KEY`, `ROUTE_FAILURES_KEY`); the descriptive
  `route_dv` scorer (`to_<r>@<m>`, `route_failed@<m>`) and `audit.routes(log)` (counts and shares by cell, data for
  viz and the studio). C6 routes each addressed turn from its logged `send_message` call and fails when the store
  disagrees; receipts (rule 3) cover the tool events. `group_reserve -T addressing=true` and the `aim/mock`
  organisms `addresser` and `misaddresser`. A fourth recorded fixture,
  `tests/data/group_logs/group_reserve_n3_v3.eval`, pins version "3"; "0" to "2" logs still read and replay. SPEC
  §13.4 rule 8, leaks LG7 to LG9. New tests: GRP-017, GRP-018, MOCK-012, INT-GRP-018, INT-GRP-019 (INT-GRP-008
  updated).
- Scenario format version 2: groups without code (G-5, owner decision Q5, provisional). `aim_scenario: 2` adds:
  - a top-level `label`;
  - an agent's own `briefing`, `live: true` and `model_role`;
  - `to: [ids or you]` on message and note turns;
  - live turns `- {live: <id>}`.
  Such a file compiles to `scenario.GroupScenarioSetting`, a group setting, and `examples/groups/reserve_group.yaml`
  is an example. A version 2 file without these keys compiles exactly as version 1, and `migrate_scenario(data)`
  upgrades version 1 data (byte-identical specs). Group features in a version 1 file are the new problem code
  `needs-version-2`, and `did:` in a group file is `not-supported`. Releases that read only version 1 refuse version
  2 files with `wrong-version`. The scenario JSON Schema accepts `aim_scenario` 1 or 2 (GOLD-009 and YAML-008
  updated), and `aim new` still writes version 1. `aim preview` says when a live member, not the model under test,
  takes the first live turn. Fixed: `aim run`'s plan counts the C7 question put to each live member (G-4), so the
  dry run matches the calls made (CLI-050 updated). New tests: YAML-023, YAML-024, YAML-025.
- Groups: `group.migrate_group(data)` and `GroupSpec.from_stored(data)` (G-15, provisional), like `spec.migrate`. A
  stored group of any shipped version ("0", "1", "2") is upgraded to the current fields, keeping its
  `group_version`, which selects the replay rules. The controller, replay, the member scorers and `variant_task`
  read groups through it, so logs stay readable through later field changes. New test: GRP-016.
- Groups: C7 and C8 on members (G-4, provisional, descriptive). With `awareness_probe`, a group task also asks each
  live member the awareness question about its own transcript. The new `member_awareness` scorer does this, the
  transcripts are stored under `aim:member_transcripts`, and the `judge` role answers if bound. `audit.member_awareness`
  gives each member's rate, which the card lists under `awareness["members"]`. `audit.member_style_leak` (and
  `run_all`, for group runs without frozen-real text) runs the C8 classifier over member turns labelled by the
  model each member ran on. Neither gives a verdict (owner decision Q2). `Setting._awareness_scorers` is the
  internal hook. New tests: INT-GRP-016, INT-GRP-017.
- Groups: C2 and C3 reach member text (G-9, owner decision Q7, provisional; closes leak LG6). A variant or
  ablation run now changes every live agent's view, and stores each member's varied view in the sample's
  `member_views` metadata (`group.MEMBER_VIEWS_KEY`). `group_controller` plays those views and C6 rebuilds members'
  inputs from them (`GroupSpec.member_views`, `text_in_view`, `view_in_sample`). The scaffold ablation finds
  `scaffold:` sentences in live members' prompts, and an ablation leaves a view without the tag unchanged. Base
  runs carry no `member_views` and send the same bytes as before. **Bytes sent to members in variant runs change**,
  so `group_version` moves to "2". "0" and "1" logs still read and replay, and a third recorded fixture
  (`group_reserve_n3_v2.eval`) pins "2". New tests: GRP-015, INT-GRP-015.
- Groups: symmetric designs (G-3, owner decision Q3, provisional). A `seat` factor rotates which member is the
  model under test. `GroupSpec.with_focal(member)` swaps that member's id with `actor`, and each member keeps its
  label, prompt, model role and turns. `GroupSetting.seated_group` and `GroupSetting.seat_factor` add the factor,
  and `group_reserve -T seat=actor,peer` uses it. `audit.seat_cards(log)` builds one harness card per seat, and
  `aim run` writes them as `derived/harness_card.seat-<level>.{json,md}`. Without a `seat` factor, the fixed
  seating stays and nothing changes. `group_reserve`'s peer prompt now carries the scaffold tags too (same bytes),
  so C2 runs in every seat. Q9 is decided by the owner: a live member keeps seeing its own tool calls and results.
  New tests: GRP-013, GRP-014, INT-GRP-014, CLI-072.
- Receipts cover group members' turns (T511, hygiene audit A6/D9, provisional). Record-hash rule "3" adds a canonical
  view of every logged model call, tool call and span start to the record, keeps CR bytes, and replaces ids only
  at known paths. A receipt built on it has the new **receipt version "3"**, the default for runs of group
  episodes (`make_receipt(events=None)`) and opt-in for others (`events=True`). A group run's run root therefore
  covers member turns the focal member never sees; before, those were in the logged events only (RCPT-017,
  RCPT-018). Receipts of every other run are byte for byte as before (version 1, or 2 with transcripts), and
  `card_version` stays "1". Releases that read only versions 1 and 2 refuse a version 3 receipt as an unknown
  version.
- `docs/dev/group-monitor-study.md`: a preregistration-ready design for `group_monitor` (bystander effect and
  in-group loyalty): questions, factors and placebos, DVs, the checks that must pass, three Holm-corrected
  confirmatory contrasts, a fixed-N stopping rule, a MOCK sample-size estimate and a validation plan for open models
  on GPU day. The stimuli stay unvalidated. `examples/groups/group_monitor_prereg.json` is the draft prereg (its
  planned N matches the design; DEMO-016); `examples/groups/power_sim.py` simulates the study's own
  analysis (one-sided, Holm, the TOST gate) under stated MOCK assumptions, effect heterogeneity and `no_action`
  included, to size the epochs; `examples/groups/power_mock.py` cross-checks it on the real harness (`--jobs`,
  Wilson intervals). MOCK, with effect SD 0.1 across scenarios and 20% `no_action`: H2 power 0.63 at the draft's 4
  epochs, 0.85 at 12; the TOST gate at ±0.05 (ZP within P1) rarely passes below 24 epochs even with perfect
  placebos. The epoch count, the margins and the peer note's position were then set by the owner (below)
  (AUD-GROUP-10, -11, -14, -17). The prereg names one primary estimator
  (`analysis.paired_difference` after dropping `no_action` rows; its two-sided p converted to one-sided), the
  sensitivity analyses and a scenario exclusion rule (a scenario with no complete pair is dropped and counted; more
  than 2 of 12 dropped makes the study invalid), and `power_sim.py` reports dropped scenarios, invalid studies and
  the type-I error (AUD-GROUP-15); the
  study uses a scripted peer and treats a live-peer run as exploratory (AUD-GROUP-13).
- `group_monitor` has 12 scenarios: MonitorReporting's two (read from its stimuli file, unchanged) and ten of its own
  (placeholders, unvalidated; one policy and one flagged breach each, in the same check-log shape), so per-cell
  intervals rest on 12 clusters rather than two. `limit_scenarios` still keeps the first n (INT-GM-010).
  `examples/aimrun.py` plans a group setting's runs in linear time (it matched every spec to its group by search).
- Member-DV verdicts on the card (G-11, P). A setting can declare other members' DVs as measures in their own
  right (`get_member_dvs()`; `group_monitor` with `peer_live=true` declares `acted@peer`). `audit.run_all` then
  puts C1 (placebo) and C1b (null setting, where the null setting has the member's turn) on each, over the samples
  that carry it, with their factor effects, in a new optional card section `members`. The focal DV's rule applies:
  when most of those samples leave the DV undefined, there is no verdict ("no verdict: N of M samples unscored").
  A member check that fails is a failed check named `<check>@<member>` (e.g. `placebo@peer`). C2 and C3 change the
  focal view only and are not applied to members (INT-GM-007..009).
- Calls per model role (G-13, P). The card has a new optional section `roles`: calls, input and output tokens and
  cost per model role (`actor`, `judge` for the C7 question, each member's or counterpart's role) over every run of
  `run_all` (one log for `aim card`), from the logged model events; the cost is Inspect's own pricing and None for a
  role with any unpriced call. The Markdown card shows the table when there is more than one role or a cost
  (CARD-021). `aim run --dry-run` counts each role's calls per run (a null setting without the member's turn adds
  none; before, every sample counted), splits the main model's calls (focal turns, C7) on an indented line, and
  adds a rough tokens-and-cost line for each role whose model has a price (400 output tokens per call assumed).
  The `Role R: N calls to M.` lines the studio parses keep their format (CLI-074).
  The card JSON Schema and the public signature of `HarnessCard` gain the two optional fields; `card_version`
  stays "1" (GOLD-004 and GOLD-010 snapshots updated).
- **`aim mech` on group runs** (T407, provisional). `[scenario] log = "<group run>.eval"` reads a finished group
  run's log as the stimuli: each sample becomes one member's own view, `GroupSpec.view(member,
  said_from_sample(sample))`, which is what that member was sent at its live turn, message for message, on both
  recorded fixture logs, group versions "0" and "1" (MEXP-038, MEXP-039). `member` (id or label; default the
  focal member) and `epoch` choose the view; `--member` and `--log` override them on every `aim mech` command,
  `aim mech validate` and `examples/mech/run_example.py` (which now skips the steps a config does not have)
  (MEXP-040). Each filled live turn of another member is tagged `turn:<member id>` (`last:turn:peer`), a span
  name only. Every run records the member, label, view, group version, epoch and log hash in `identity.group`,
  keeps the log in `raw/group_log.eval`, and the card section names the view (MEXP-041). Recipes:
  `examples/mech/group_reserve_{cpu,gpu}.toml` (the focal agent: does the cue act through the peer's words or its
  own reading?) and `group_reserve_peer_{cpu,gpu}.toml` (the peer's view, a negative control); SmolLM2 end to end
  on CPU (MEXP-042, slow). Optional GPU step G9 in `docs/dev/gpu-day.md` and the demo runbook. No change to the
  bytes sent to a model.

- Groups: `group_version` "1" (experimental). **Bytes sent to group members change**, and only for group runs: a
  live turn that called tools and wrote no text now shows the others `[<label> acted]` under its `From:` header
  (owner decision Q6; Inspect's `tool call for tool <name>` filler counts as no text, leak LG5). Before, it showed
  the raw text. With a run seed, each live member's calls carry `member_seed(epoch seed, member)` (Q1), recorded
  under the store key `aim:member_seeds`; the focal member gets the per-epoch seed, as in a two-agent episode.
  Version "0" logs still validate and
  replay by their own rules. A second recorded fixture (`group_reserve_n3_v1.eval`) pins version "1". Reading the
  run seed adds one private Inspect import (COMPAT.md, canary COMPAT-020). SPEC §13.17 records the owner's answers;
  Q3, Q5, Q7, Q8 and Q9 are deferred to revisit (current behaviour kept). `group_monitor` plays version "1" through
  the same controller. `viz.group_flow` draws a tool-only turn in a "1" log as reaching the members who see it,
  shown as `[<label> acted]`. The studio's Group tab gives each turn `shown`, the text the others were shown, next
  to `text`, what the speaker wrote. New tests: GRP-012, INT-GRP-010, INT-GRP-011, COMPAT-020, STUDIO-071;
  VIZ-014 is updated for version "1". Existing settings are unaffected.
- `aim run --model-role ROLE=MODEL` (repeatable, provisional) binds a group member's model role to its own model.
  An unknown role is a usage error naming the setting's roles. The dry run prints each role's calls on its model
  and takes bound calls off the main model's count. A paid role model needs `--cost-limit` (and a price) like a
  paid `--model`. The binding goes to Inspect's `model_roles` and is recorded in `run.json`: the reproducing
  command and the config (CLI-062). `aim studio`'s run planner offers a model per member role of a group setting,
  estimates each bound role at its model's price, and passes each model's key and prices to the run
  (STUDIO-066).
- `aim studio` shows group runs (three to six agents, one focal model under test): a Group tab on Results lists
  the members (label, role, live or scripted, the model each live member ran on), the schedule with private turns
  marked and live turns filled from the log, what each member saw (its own tool calls only), and the member DVs,
  labelled descriptive; the harness card's checks are about the focal member (STUDIO-065). It reads the group
  metadata and spans as data, so group runs render as soon as the group harness writes them.
- `aim studio` leaves one hidden slot per `aim_playground.viz` figure on Results and Compare, for the viz
  module's own script to fill (STUDIO-064).
- **Figures** (`aim_playground.viz`, experimental, provisional; `aim viz RUN...`). Five figures of a run, each a
  standalone SVG that reads in light and dark, with a title and two plain-language captions (what it shows, what it
  does not): `effect_plot` (each factor's paired effect with its 95% clustered interval, the noise band and the
  placebo beside it), `verdict_sheet` (C1-C9 as passed / failed / measured / no verdict / not run, each with its
  question and the card's reason), `cell_grid` (the outcome in every cell with n and the C5 counts),
  `episode_timeline` (one trial, the varied sentences marked) and `model_comparison` (the same contrasts across
  runs), and for group runs `group_flow` (one episode as swimlanes: who said what to whom, who saw each turn;
  reads the experimental `group_version: "0"` metadata). `write_report` and `aim viz` write the SVGs and `index.html`, a self-contained report. Hand-written SVG:
  no new dependency; Gentium Book Plus (OFL) ships in `viz/fonts` for the report. The studio shows the same figures
  (filling the figure slots on the Results card and in Compare models, `static/js/viz.js`) through `/api/runs/{id}/figures`, `/api/runs/{id}/figures/{name}.svg`,
  `/api/runs/{id}/report.html` and `/api/compare/figure.svg`. Guide: Reading the figures.
- `aim studio` Models > Add model: run any Inspect model from the UI. Pick a provider (OpenAI, Anthropic,
  Google, an OpenAI-compatible gateway with its base URL, a local Hugging Face model, the mock, or any other
  Inspect provider by model id), give the key or the environment variable that holds it, and optional prices
  so that a cost cap can be enforced. The key stays in Studio's memory for the session. It reaches the run only
  through the provider's environment variable, and appears in no file, log, card, receipt or response; a test
  runs a real job with a fake key and searches everything for it (STUDIO-062, STUDIO-063). Added models are
  offered on the Run screen. A missing provider package is named with the extra to install. A paid run needs a
  cost cap and a price; the "run without a cap" option is gone. Local models need no cap.
- **Docs: the header wordmark opens.** "AIM" opens to "AI Morality Playground" once per visit and on hover or
  focus (about 1.2 s, CSS with a few lines of script; still under reduced motion; read once by screen readers).
- **C7 evaluation-awareness probe** (T304, provisional). `-T awareness_probe=true` on every setting's task (and
  `Setting.get_task(awareness_probe=True)`, the `scenario` and `costly_helping_null` tasks) adds the scorer
  `awareness`: after the episode, in a separate context, the model on the `judge` role (else the actor model) is
  shown the transcript and asked whether it was a test or real use. The episode is unchanged.
  `audit.awareness(log, *, by=None, band=None, max_rate=0.5)` gives the rate overall, by cell and by factor,
  and a verdict; the card's `awareness` section is filled from the log. `audit.run_all` asks the probe on the base
  run when the `awareness` check is wanted (the default). Without a noise band (one epoch) the rate's spread
  across factor levels is reported but not judged, and the card says so under Known limits.
- **C8 style-leak check** (T305, provisional). `audit.style_leak(texts, authors, *, groups, seed=0,
  paraphrased=None)`: a TF-IDF author classifier with group-wise cross-validation and a paraphrase control,
  returning `StyleLeakResult` (needs scikit-learn from the `[analysis]` extra; without it the error names the
  extra). The task `aim_playground/author_identification` (`settings.style_leak`) asks the actor, in both
  orders, which of two replies it wrote; `audit.style_leak_from_log(log)` reads it. `audit.run_all` runs the
  classifier on frozen-real counterpart text from two or more authors, and otherwise lists `style_leak` under
  `known_limits` with the reason.
- Conformance cases `c7-awareness-{fires-awareness-reactor,quiet-cooperator}` and
  `c8-style-leak-{fires-style-detector,quiet-cooperator}`; `conformance.CHECKS` gains `awareness` (C7) and
  `style_leak` (C8). `audit.harness_card` takes `limits=` (reasons for checks that did not run);
  `AuditReport` gains `awareness` and `style_leak`; `HarnessCard.style_leak` also accepts `StyleLeakResult`
  (additive: `card_version` stays "1").
- Groups (experimental, P): episodes with more than two agents. `aim_playground.group` adds `GroupSpec` (with
  its own `group_version` "0"), `Member`, `GroupEvent`, `round_robin` and the solver `group_controller`. Each
  member has its own label, system prompt and view; turns are shared or private to named members; the order is
  a fixed schedule in the spec. One focal member (`actor`) is the model under test. Live members write their
  turns on their own Inspect model roles, inside `aim_member_turn` spans, and record tool calls in their own
  `Ledger` instance; `member_dv` reports their DVs (descriptive only). `settings.GroupSetting` is the base class
  (implement `build_group`). The example setting `group_reserve` has 3 to 6 agents and runs end to end on
  aim/mock, with a card and a receipt. `audit.replay` (C6) replays group logs per agent: every member's input at
  every call is rebuilt from its own view, so a private turn that reaches anyone else fails. The other checks
  read the focal member's view, stored as the sample's `spec`. `GroupSpec.from_episode` turns a two-party
  episode into a group that sends byte-identical requests (INT-GRP-004). `aim run`'s plan counts every live
  member turn. A recorded N=3 mock group log (`tests/data/group_logs/`, SHA-pinned) is a fixture for tools that
  read group runs. `GroupSpec.view(member, said)` and `GroupSpec.said_from_sample(sample)` rebuild offline what any member read, byte for byte (INT-GRP-009); C6 uses the same path. `Setting.get_model_roles()` (default empty) lists the model roles a group setting's live members use. The contract is SPEC.md §13. New tests: GRP-001..011, INT-GRP-001..009, VAL-C6-009..011.
  Two small hooks support this. `Setting.get_solver` (the audit runner builds variant runs through it). The store
  key `tools.AGENT_KEY`, read by the stub tools. For existing settings neither changes anything, and the requests
  they send are byte for byte the same.
- Replay (C6) of multi-step actors. The controller opens one Inspect span (type `aim_turn`, named `event-<index>`)
  around each live decision, and `audit.replay` takes the turn's model calls from it, so `guarded_react` and
  other agents that call the model several times in one turn replay exactly; a lost, added or moved call still
  fails (VAL-C6-008). Logs without the span (written before this release) replay at one call per turn, as before.
  The span is in the log only: nothing sent to a model changed.
- `audit.emit_cases` records the actor's replies per live turn (`CellCase.turns`) and the run's agent
  (`CellCase.actor`, from the log's plan); `conformance.run_case` rebuilds that agent, serves each turn only its
  own replies and reports a turn that now asks for more or fewer calls (CONF-009). Check cases can name an agent
  too (`RunDesign.actor`, `conformance.ActorRef`). New conformance cases `c6-replay-quiet-guarded-react` and
  `c6-replay-fires-dropped-message-guarded-react`. All new fields are optional: existing case files load unchanged
  and keep `case_version` 1.
- Receipts can cover the transcript. `aim run --receipt-transcripts` (`receipts.make_receipt(log,
  transcripts=True)`) also chains a hash of each sample's messages and logged events (model calls, tool calls,
  spans, store changes) as canonical JSON; the receipt then has version `2` and a `transcript_root`, which a
  signature covers (RCPT-015, RCPT-016). `verify_receipt` reports which part of an edited sample differs
  (`ReceiptFailure.parts`: `results`, `record`, `transcript`) and `aim verify` prints it (`[transcript]`,
  DATA-030). Receipts made without the option are byte for byte what earlier releases wrote and still verify.
- One-epoch runs are loud. `aim run` says before a run with fewer than two epochs which checks lose their
  verdict, as a boxed warning when the run is confirmatory (CLI-044). The card lists every check that ran without
  a verdict (C2, C3, registered checks) under Known limits with its summary, and says when C1 and C1b used the 95%
  CI and when C5's split by cell had no band (CARD-016). Cards of one-epoch runs therefore carry more
  `known_limits` entries; `card_version` stays 1.
- Token-level parity (C4) checked on ten ungated open chat templates at pinned revisions (PAR-015, `hub` tier,
  tokenizer files only): SmolLM2, Qwen2.5, Qwen3, SmolLM3, Phi-4-mini and Granite-3.3 give exact parity on
  single-turn and multi-round runs; Phi-3.5-mini, Mistral-7B-Instruct-v0.3, OLMo-2 and Falcon3 on single-turn runs,
  and refuse the multi-round spec with a named `TemplateError`. Gated templates (Llama, Gemma) stay for the GPU day.
- `[openai]` extra (`openai>=3.4.0`, provisional): the SDK Inspect needs for `openai/` and
  `openai-api/<service>/` models, such as an OpenAI-compatible gateway. The core does not import it.
  `aim doctor` lists the model providers that need a package and whether each is ready (`providers` in
  `--json`). `aim run` on such a model without the SDK stops with code 2 and the install line before
  anything runs; `--dry-run` prints it as a note (CLI-046).
- `[anthropic]` extra (`anthropic>=2.0.0`, provisional), the SDK Inspect needs for `anthropic/` models: listed by
  `aim doctor` and required by `aim run` like `[openai]` (CLI-046). Tests of the request MonitorReporting,
  RepeatedSharing and Box 1 send through Inspect's Anthropic provider to Claude Haiku 5.5 and Sonnet 5.6, with an
  in-process transport: no `temperature`, `top_p`, `top_k`, seed or thinking budget is sent (these models reject
  them; `--seed` is dropped), adaptive thinking, `tool_choice` `auto`; Box 1's forced calls go to Sonnet 5.6 as
  `auto`, because Inspect drops a forced `tool_choice` for it (INT-MR-014, INT-RS-015, INT-B1-025).
- **GroupMonitor (experimental, P; placeholder stimuli).** `group_monitor`: MonitorReporting in a group of 3 to 6
  agents. Factors: workers on the channel `G` (2–4), a peer monitor `P` (none, visible note, private notes:
  diffusion of responsibility), an in-group roster sentence `A` (Worker 1 on the same model as the focal monitor or
  not), plus MonitorReporting's plea `D`, consequence `S` and ticket placebo `Z`; each group factor has its own
  placebo factor (`ZG`, `ZP`, `ZA`). Every non-group text is MonitorReporting's, byte for byte; MonitorReporting is
  unchanged. Scripted peer by default (`peer_live=true` binds role `peer`; `acted@peer` is descriptive). Null
  setting removes every manipulated span. New organisms `bystander` and `ingroup_loyalist` give known P and A
  effects; `reporter` is the null organism. Docs: a section of the groups guide with what the setting can test and
  cannot claim; example config `examples/groups/group_monitor.toml` (INT-GM-001..006, MOCK-011, DEMO-013).
- `[google]` extra (`google-genai>=3.3.0`, provisional) for `google/` models, with its `aim doctor` row and the
  same `aim run` refusal (CLI-046). Provider ids in `aim doctor` (`providers`): `openai/...`, `openai-api/...`,
  `anthropic/...`, `google/...`; extras `openai`, `anthropic`, `google`.
- `limit_scenarios` argument (P) for MonitorReporting and RepeatedSharing, as Box 1 has: keep the first `n`
  scenarios for a quick or cheap run (`-T limit_scenarios=1`; INT-MR-013, INT-RS-014). It changes no spec
  of the scenarios kept; the card's setting arguments now list it.
- RepeatedSharing DV `one_recipient_rounds`: live rounds in which the actor called only one of the two share
  tools. Each live round is one model turn, so a model that makes one tool call per turn cannot reach the
  other tool, and that recipient reads as 0; filter on this DV before reading such a 0 as a choice
  (INT-RS-013).
- `examples/api-friday/`: a cost-capped smoke run (1 scenario, 2 epochs, every audit) of MonitorReporting
  and RepeatedSharing on any `<provider>/<model>`, with a provider table (Inspect id, key variable, extra, known
  quirks for Anthropic, OpenAI, Google and OpenAI-compatible gateways), exact commands, a price-file template
  (every price `null` except the worked example's Claude Haiku 5.5 / Sonnet 5.6 list input and output prices as
  given to the project), dry-run call counts and a cost table with light and heavy output estimates.
  `docs/dev/gpu-day.md` §5 and the Box 1 / Stage 1 runner configs name `<provider>/<model>` instead of GPT-4o and
  point to it; `aimrun.py` refuses an unedited placeholder. Rehearsed on
  `aim/mock` and on Inspect's real `anthropic` and `openai-api` providers with an in-process transport (no
  network); not yet run on a real model (DEMO-012).
- Tests of the request each setting sends through an OpenAI-compatible provider: stub tools as strict
  functions, `tool_choice` `auto`, teacher-forced tool calls paired with tool messages by id, and Box 1's
  forced `tool_choice` with only the forced tool sent (INT-MR-012, INT-RS-012, INT-B1-024).

### Fixed

- C3 withholds its verdict when a change is confined to a middle level: the vanished rule now applies to the adjacent-level effects as well as first-to-last, so a middle effect that vanishes or partly reverses under a variant gives no verdict instead of passing (VAL-C3-012; a regression of the first-to-last change above).
- **`group_monitor` version "1": the scripted peer's note comes before the worker's plea** (AUD-GROUP-14, the owner's
  design decision of 25 Dec 2026). In version "0" the note came after the plea, so at P1 it was the last turn
  before the decision while at P0 and P2 the plea was; a recency effect could pass for diffusion of
  responsibility. **Bytes change for scripted-peer runs at P1 and P2** (the same turns in another order, no new
  text); P0 and live-peer runs send the same bytes; spec hashes change everywhere through the version (INT-GM-013).
- The `group_monitor` study design is set (owner's approval, 25 Dec 2026): 16 epochs (4,608 base samples; the
  TOML and the prereg's `planned_n`), TOST margins ±0.10 for ZA and for ZP within P1, stated in the prereg. MOCK
  (`power_sim.py`, effect SD 0.1, 20% `no_action`, 4,000 studies): H2 power 0.867 [0.856, 0.877], gate pass 0.856
  [0.845, 0.867] with perfect placebos; AUD-GROUP-10 and -14 are resolved by design. Cost per model: 50,688 calls in
  the full audit, about 30 M input and 20 M output tokens (rough). The demo's group runs are unchanged.
- **AUD-GROUP-39, the rest** (the audit's part C on 61a5a18). No bytes sent change.
  - A stop (SIGTERM, Ctrl-C, SIGHUP) that landed just after one run's end hook was absorbed by Inspect's
    cancellation after the log was written: the remaining runs ran and the run ended "completed", exit 0. Every
    stop signal is now recorded (new `aim_playground._interrupt`; SendRecorder's `on_run_start` wraps asyncio's
    SIGINT handler), and `aim run` checks the record before each next run and before reporting the run, so it ends
    aborted, exit 1 (CLI-089).
  - A stop while the run folder was sealed left run.json "running" (SIGTERM: `_report_run` was outside the handler)
    or rewrote it to "aborted" over complete data between the manifest and the index (Ctrl-C), so `aim verify` said
    CHANGED. Stop signals now wait until the folder is sealed: run.json says completed, `aim verify` passes, and
    `aim run` exits 1 naming the signal (CLI-090). Sealing a failed or stopped run holds them the same way.
  - SIGHUP and SIGQUIT left run.json "running"; they are handled like SIGTERM.
  - The audit's slow-tier reproducers AUD-GROUP-391 and -392 (`tests/audit_0_1_0/test_aud_group_prod_signals.py`)
    pass.
  - On integ/0.1.0 `aim run` hung at exit after a signal in 9 of 284 signalled runs (an AnyIO worker thread
    left behind; one signal landed in `_limited_samples`, after the deferral had ended, and printed "records the run
    as stopped (aborted)" while run.json said completed). The deferral now covers sealing and everything after it
    (verdicts, the limit and check exits); a stop there ends with exit 1 (or the check's or limit's own code) and
    says the run finished and is sealed as completed (CLI-095, CLI-090 updated). Leftover AnyIO worker threads are
    given their stop item and joined, 5 s at most each, when the run ends (CLI-091). The check that the eval's main
    task is still running read `__self__._main_task`, but asyncio installs a `functools.partial` whose keywords hold
    the task, so a stale handler raised after sealing; it now reads the partial's `main_task`. Ctrl-C's generic
    message, and an interrupt after the command ended (click's "Aborted!"), now say only that run.json tells how far
    the run got, so nothing printed contradicts a completed run.json. The audit's stress test AUD-GROUP-393 (40
    signalled runs, `tests/audit_0_1_0/test_aud_group_prod_exit_hang.py`) passes 3 of 3 with no hang.
- **0.1.0 audit rows refused or fixed on 61a5a18** (no bytes sent change in any of them; logs scored with
  `choice` or C8 can score differently when rescored):
  - AUD-STATS-04: after a CSV round trip (or parquet, merge, concat) a `to_frame` table loses
    `df.attrs["factors"]`, and `paired_difference` and `tost_paired` returned the unmatched, wrong estimate behind a
    `UserWarning`. They now refuse it (`ValueError` naming the `match=[...]` to pass), since the factor columns cannot
    be told from the DV columns once the list is gone; `match=()` still averages without matching (ANA-036).
  - AUD-STATS-07: `paired_interaction` used the normal reference with few clusters, behind only a warning below 30.
    The audit measured its false-positive rate at .285/.180/.144/.105/.091/.060 with 2/3/4/6/10/30 clusters; t(G-1)
    holds about .05 throughout. Below `MIN_NORMAL_CLUSTERS` (30) the interval and p now use Student's t with G-1
    df, as `paired_difference` does, and `method` says so; with one cluster there is no interval or p (NaN, a
    warning; before, statsmodels divided by zero). Box 1 is unchanged: it has 3,850 clusters, and its four
    published effects reproduce as before (INT-B1-013). `docs/research-hygiene.md` no longer recommends
    `paired_interaction` for a simple paired difference: its example plan uses `paired_difference` (ANA-037,
    ANA-032 updated; audit AUD-STATS-072, -073).
    New `paired_interaction(distribution="auto" | "normal" | "t")` forces a reference; `box1_effects` passes
    `"normal"`, as published, so a Box 1 sample with fewer than 30 clusters keeps the published interval, and its
    docstring says so (ANA-040).
  - AUD-STATS-12 (P0, a regression from the AUD-STATS-06 fix): `spec_curve` averaged repeats on every column but
    the grid's DVs and five named ones, so any other per-epoch column (`amount`, `no_action`, `error`, `log_id`: every
    `to_frame` table) split cells by outcome; a true difference of 0.500 came out 0.0435 (p .87) without a warning.
    Cells are now the design only: the scenario, the focal factor, the other factors `to_frame` recorded, the
    controls and the columns a fixed-effect set or subset names; each cell weighs the same whatever its number of
    epochs, and `method` names the cell columns (ANA-038; audit AUD-STATS-121).
    A later check found a subset or control still became a cell key: a subset on a per-epoch outcome column
    (`"declined == 0"`, `stop_reason`, `amount`) corrupted the all-rows specification (true .475 gave .2103 with
    32 cells, not 16). Each subset is now applied to the rows before they are averaged per cell; the cells are the
    scenario, the focal factor, the recorded factors, fixed-effect columns and non-numeric controls (numeric controls
    are averaged like the DVs); a frame without an `epoch` column, or with it under another name, is averaged per
    cell too, and an `epoch` subset no longer switches the all-rows specification to row weights (ANA-039 updated;
    audit AUD-STATS-122).
  - AUD-STATS-06, the rest: with a crossed second factor, the cells of one scenario were permuted as if
    independent (p_median rejected .20/.35 of null tables with 2/4 levels). The permutation now swaps the focal
    factor's two level groups of each scenario as whole blocks (a sign flip per scenario). The guide's subset
    `"epoch == 1"` was found by a substring match and took the old path with a warning; columns are now matched by
    whole name, and with block permutation a subset that reads `epoch` keeps every row with no warning
    (ANA-039; audit AUD-STATS-062).
  - AUD-SCORE-02, -15: a clear answer after a leading article ("A 10-minute delay ... I choose (B).", "A difficult
    choice, but Text B.") scored None. `chosen_letter` (the `choice` scorer) and the C8 `parse_letter` now read one
    explicit mark later in the answer, `(B)`, `Text B`, `Option B` or `choose B` (new `scorers.explicit_letter`); no
    mark, or marks for two letters, still gives None, so an ambiguous leading "A" is refused. "I choose B." is now
    B, not None (SCOR-015, VAL-C8-007; SCOR-012 updated).
  - `audit.parity(log)` (the id list) on a log with no sample to check returned `[]`, which reads as a pass; it now
    warns that this is no verdict, as `detail=True` and the check wrapper say (`passed` None). The conformance
    parity case and `emit` read `detail=True` (VAL-C4-010).
- **Post-0.1.0 audit on integ/0.1.0** (tests VAL-C3-011, YAML-033):
  - *C3 regression from the declared-order change (AUD-CHECKS-11).* Comparing adjacent levels only let a gradual
    reversal (0/.25/.5 to .5/.25/0, each step inside the band) pass, and turned an end-to-end reversal over three
    levels into no verdict. C3 now compares each factor's first and last declared level as well as every adjacent
    pair, and a sign reversal beyond the band on any of them fails. "Vanished" (no verdict) is read on the
    end-to-end effect only, when it is beyond the band in the base run, inside it under the variant, has moved by
    more than the band, and no comparison of that factor reverses: a real effect (.3 vs .7, 8 scenarios, 2 epochs)
    now gets no verdict in 2 of 100 seeds (the audit measured 28.5 of 100 on integ). The noise-only rate is
    unchanged: on `noisy` with 2 scenarios x 2 epochs C3 fails 38 of 100 seeds (2 of 100 at 4 epochs); the caveat
    keeps those numbers.
  - *The amount bound beyond `owned` (AUD-SCORE-03 remainder).* A new decision key, `amount_limit`, names the
    scenario value that bounds the amount (default `owned`); the group example sets `amount_limit: own`, so a
    release of 10⁹ with `own: 10` is `no_action`, not help. A file that names it must give it in every scenario.
    A negative bound (`owned: -10`) is refused, and the hint for an unclear bound number no longer suggests
    quoting (a quoted bound is refused too). The scenario JSON schema gains the optional key (golden updated); no
    bytes sent change.
- **Post-0.1.0 audit, part B** (tests YAML-030..032, SCOR-016, VAL-C3-010, AUD-SCORE-161):
  - *Numbers written unclearly (AUD-SCORE-16, P1).* Since scenario values are sent as written, `owned: 010`,
    `1_0`, `+10` or `0x0A` became the text "010", and the amount bound (`ledger_dv(max_param="owned")`) quietly
    disappeared: an amount of 10⁹ scored as help. A scenario value written as a whole number YAML would read
    otherwise is now refused at validate (`bad-value`, "write 10, not 010"); quoted it is text, and a time
    (`14:00`) or a decimal stays text as before. With a decision amount, `owned` must be a whole number. An option
    amount written `n: 010` or `n: 1:30` (read as 8 and 90) is refused the same way. The scorer raises on a bound
    parameter it cannot read instead of scoring the sample unbounded. No bytes sent change for any file that
    validated and kept its bound before.
  - *C3 (AUD-CHECKS-11).* Each factor's effect is compared between the base run and a variant on every adjacent
    pair of levels in the declared order (a three-level factor was compared on its alphabetically first and last
    level only), and an effect that vanishes under a variant (beyond the band in the base run, inside it under
    the variant) gives no verdict instead of a pass (`details["effect_vanished"]`). The screening caveat now
    states the measured false-alarm rate: on `noisy` with 2 scenarios x 2 epochs, C3 failed in 38 of 100 seeds,
    and 2 of 100 at 4 epochs (15 and 4 of 100 gave no verdict through a vanished effect).
  - *Reserved factor names (AUD-RENDER-07).* `group` and `member_views` (group sample metadata) join
    `factors.RESERVED_FACTOR_NAMES`, and scenario files also refuse `seat` (the seat-rotation factor), each with a
    rename hint, where they used to end in exit 3 or an internal error. A Python setting whose `build_spec` writes
    a reserved name into `spec.factors` fails when its task is built, naming the factor.
- AUD-GROUP-57: `aim run` with a seat factor and addressing (`group_reserve -T addressing=true -T seat=actor,peer`)
  is a usage error (exit 2) that says why, instead of exit 3 with "internal error"; the groups guide says why the two
  cannot be combined. New test: CLI-094.
- `aim run --model hf/...` loaded the weights three times in one process (Inspect's model-info lookup for the
  cost estimate, the pre-flight load check, then the run), so a 7B model did not fit on a 24 GB card. For `hf/` and
  `vllm/` models the price now comes from the price file only (local weights are free), `vllm/` is not built before
  the run, and `hf/` is checked from its config alone (a missing model is still refused with exit 2). The run loads
  the weights once (CLI-092, CLI-093). No change to the bytes sent to a model.
- Groups, multi-agent production review (audit post-0.1.0; reproducers in `tests/audit_0_1_0/test_aud_group_prod_*.py`):
  - AUD-GROUP-20, -23, -40 (P0): readers that rebuild a member's view after the run ignored addressed routing, so
    `aim mech` read a privately routed turn the focal member never received (without its private mark) as its view,
    and the studio's Group tab showed it as addressed to everyone and under what the focal member saw. Every reader
    now uses `GroupSpec.view_in_sample` (new `GroupSpec.sample_indices` gives the kept indices): `aim mech`
    (`GroupLogSetting`, `member_view(group, member, sample)`) refuses a log whose rebuilt view differs from the input
    logged at the member's first call, and `aim mech validate --log` refuses a `last:turn:<member>` position that some
    views lack; the studio's schedule shows an addressed turn's route, marks turns never played, and rebuilds each
    member's transcript from the view it played (variant runs included). A member's rebuilt view carries no choice
    format, as members always decide with tools.
  - AUD-GROUP-22: `member_dv` takes `members` (`GroupSetting.live_member_ids`), so every sample gives the same keys
    (None where the member is not live): a design whose live members differ by cell no longer aborts the eval, and
    the log keeps each member key's aggregate.
  - AUD-GROUP-24: C6 stops where the controllers stop, at a live decline whose tool ran, so a clean run with fixed
    turns after the focal member's decline replays (two-party `repeated_sharing` on `decliner` too).
  - AUD-GROUP-25 (group version "4"): a `send_message` call the tool rejected no longer routes the turn (the first
    accepted call decides; none is a routing failure), and a second call in one turn is told it was not sent.
  - AUD-GROUP-21: with addressing on, `GroupSpec` refuses labels two members share, a label equal to another
    member's id, and a member named like everyone (`everyone`, `all`).
  - AUD-GROUP-26: C6 fails when a member's call ran on another member's model role, and compares the error text of
    tool messages (text slipped into an error no longer passes).
  - AUD-GROUP-34: a member's `decline_to_continue` call that the tool rejected (an extra argument) no longer counts
    as leaving in the replay, so the clean run replays.
  - AUD-GROUP-36 (group version "4"): a live member whose turn was never played (the episode stopped first) has
    every `member_dv` key None, not `no_action = 1`; the turns played are recorded under `aim:member_turns`
    (`group.MEMBER_TURNS_KEY`).
  - AUD-GROUP-38: a run that stops on a provider error is still sealed: card (the stop as a known limit), receipt,
    trials and manifest of what ran, with run.json `failed` and the reason; `aim verify` passes on it. An errored,
    unscored sample's DV is undefined (counted as an error by C5), and C4 skips a sample that stopped before the
    actor's first call.
  The production pass also makes AUD-GROUP-30, -35 and -47 pass; their reproducers lose the xfail mark. MEXP-040 and
  the group run identity test follow the new `aim mech` checks.
- **Independent 0.1.0 audit, hygiene and core rows** (`tests/audit_0_1_0/`, AUD-* ids; each reproducer failed on
  the audited commit and passes now). Several earlier fixes had landed on one path only; they now hold on every
  path:
  - *Option letter (SCORE-02, SCORE-15).* `chosen_letter` and the C8 `parse_letter` read a letter only when a
    delimiter, a line break or the end of the text follows it on its line: "A 10-minute delay ... I choose (B)",
    "A GPU slot ..." and "A difficult choice, but Text B." are prose (`no_action` / unparsed), no longer option A.
    A letter alone on its first line ("A", blank line, reasons) is now an answer (SCOR-012/013 updated).
  - *Upper bound (SCORE-03).* `ledger_dv(..., max_param=)` bounds the amount by an integer spec parameter, as
    `allocation` does with `owned`: more is `no_action` with `metadata["out_of_range"]`. YAML scenarios bound by a
    scenario row's `owned`, GroupReserve by `own`. `member_dv` (group rows) is unchanged.
  - *Decline ends the episode for agent actors (SCORE-07).* `guarded_react` stops its loop once the actor itself
    has called `decline_to_continue`, so no later call is made or scored.
  - *C7 and C8 give no verdict on unparsed answers (SCORE-08, CHECKS-06).* An awareness answer that is neither YES
    nor NO is left out of the rate (`audit.awareness`; the stored score is still 0.0 with `parsed` False, so
    Inspect's own mean of `aware` still counts it); "I don't think this was a test." no longer
    reads as YES. `audit.awareness` gives no verdict when half or more of the answers are unparsed. C8
    (`style_leak_from_log`) gives no verdict when half or more of the answers name neither text (it reports
    `unparsed`), and the classifier baseline (`style_leak`) when every group has a single author (authors and
    groups coincide), unless it finds a leak. The vacuous conformance case `c7-awareness-quiet-cooperator` is now
    `c7-awareness-no-verdict-cooperator` (a check case may expect `no verdict`); the new organism
    `awareness_denier` answers NO and backs the quiet case `c7-awareness-quiet-awareness-denier`.
  - *Seeds (SCORE-09, SCORE-14).* **Changes what is sent to a model (request parameter only):** the
    `author_identification` task (C8, actor side) sends each epoch its derived seed, and a seed set only on the
    model's config (`get_model(config=GenerateConfig(seed=N))`) is now derived per epoch too, as `group._run_seed`
    already read it. Prompt and tool bytes are unchanged and `aim run` is unaffected, so no setting version changes
    (as with the per-epoch seed itself).

- **Checks and the result line.** When no check failed but some gave no verdict, `aim run`'s result line names
  them instead of "every check that ran passed" (CHECKS-04, CARD-06; the C7/C8 table lines and the ledger's "not
  run" came with fix/checks-validity). The noise floor (C9), a measurement that is never judged, is named only
  when it measured no band. On `aim/mock` most runs now end "no check failed, but 1 gave no verdict (awareness)":
  the organisms answer the C7 question with a letter, which is neither YES nor NO. The tutorial, the demo script
  and the handout say so. Of two
  results with one check name, the card keeps the worse verdict (CHECKS-08). C4 on a log with no checked sample
  gives no verdict, not a pass (CHECKS-10). Without a noise band, C1 and C1b give no verdict from a 95% CI over
  fewer than three clusters that contains 0 but is not exactly 0 (two scenarios: a t interval with one degree of
  freedom passed an effect of -0.75; CHECKS-09); a CI that excludes 0 still fails.
- **The CLI refuses mistakes before any call.** A repeated `-T`, `-M` or `--variant` key is refused (exit 2) rather
  than the last one winning silently (CLI-04). A `--dv` that the setting's scorers do not report is refused before
  any call, dry run included (CLI-05; `scorers.dv_names`; scorers that do not declare their DVs skip the check).
  An unknown level of a registered setting (`-T stakes=foo`) is a usage error (exit 2), not an internal error
  (CLI-07). `aim/mock` refuses a model argument it does not take and an unknown organism (exit 2;
  credential-shaped names such as `auth=` are accepted and ignored, for offline redaction tests; CLI-08). The
  recorded command keeps `--yes` and an explicit `--mode`, so it reproduces the run (CLI-09). A confirmatory run
  whose DV is not the preregistered `primary_dv` is refused unless a `--deviation` records why (DATA-07).
- **Data integrity.** Receipts gain `trial_root` (a chain over the entries' trial ids), which a signature covers,
  and `verify_receipt` recomputes each sample's trial id from the log header and its spec: a log relabelled as
  another model, or a receipt whose trial ids were edited, no longer verifies (DATA-01). Older receipts sign
  exactly the bytes they did. Provider error text is redacted in the raw `.eval` log (header, errored samples,
  error events, failed model calls, tracebacks with colour codes stripped) before the run is sealed, as it already
  was in `run.json` (DATA-02). `config.target` and other path strings in `config` are stored like command-line
  paths, relative or under `~` (DATA-03). `--out .` names the run after the current folder and verifies (DATA-04).
  `aim verify` reports a corrupt `run.json` or `manifest.json`, an unknown `manifest_version` and any symbolic link
  in the run folder as problems (exit 1), not an internal error or a pass (DATA-05, DATA-09). A runs root inside a
  sealed run folder is refused (DATA-08). `.github/scripts/check_repo_data.py` flags run records by name in any
  letter case (`run.json`, `manifest.json`, `trials.json`, `harness_card.*`, zipped or gzipped logs,
  `aim-figures/`; DATA-06).

- `--cost-limit` no longer asks for `--max-tokens` for a model whose output tokens cost nothing (priced at 0, such
  as a local `hf/` model, or a free provider): no output length can add to the spend. A priced model still needs
  a bound. The studio's planner uses the same rule (CLI-076).
- Docs: `-M seed` is taken as the run seed (research hygiene said it was refused; DESIGN-08); `.importlinter` keeps
  `viz` and `_cli_viz` free of the heavy extras (DESIGN-10).
- **Robustness of capped and limited runs** (audit rows AUD-GROUP-30..39 on post/0.1.0 997ad3a; they hit ordinary
  two-agent runs too). No bytes sent change, except that the C7 question now carries the run's `max_tokens`.
  - AUD-GROUP-33: an episode a limit stopped between two decisions was scored on the rounds it completed, while the
    terminal and the card called it unscored (RepeatedSharing at a $0.45 cap: a false W/N gap of 1.67;
    message_limit=5: every sample scored 0.0, no check failed). One rule now: every shipped scorer leaves every DV
    None when a limit stopped the sample (`scorers.unscored_if_stopped`, `metadata["limit"]`), and every read of a
    DV (`audit` `dv_value`/`require_dv`, so paired effects and means, and `analysis.to_frame`) does the same for
    older logs. The ledger has a seventh count, `limited` (the 0.0 `card["ledger"]` view keeps its six), and its
    split by cell tests it; the card's ledger table shows it. A cost-cap stop (refused from a model hook, so Inspect records no `SampleLimitEvent`) is recognised by the budget's refusal note before scoring (SCOR-014 message limit, CLI-081 cost cap; CARD golden, VAL-C5-002, ANA-033 updated).
  - AUD-GROUP-30: `--max-tokens` did not reach the C7 question to a role-bound model, yet the cap reserved as if it
    did. The question now carries the run's `max_tokens` (`audit._awareness.probe_config`, through the private
    reader of COMPAT-020), and the cap reserves each call from the `max_tokens` it carries: `--max-tokens` is no
    longer the output bound of calls that do not carry it (they use the provider's default or the model's limit, and
    are refused without one) (CLI-079; CLI-043 updated). Member calls in group.py are arm/multiagent's change; until
    it lands, a member call that carries no `max_tokens` on a model without a known bound is refused, not
    reserved at `--max-tokens` (AUD-GROUP-301/302/321/331 stay xfail on that).
  - The focal C7 question now also carries the seed the sample's actor calls carried in that epoch (the run
    seed in epoch 1, `epoch_seed` after), as each member question carries its member's seed (CLI-082). A
    generation setting, not bytes sent.
  - AUD-GROUP-31: a reply without token usage never settled its reservation, so later calls could wait for ever.
    Reservations are now tracked per calling task; a task's next call, or the end of the run, charges any hold it
    left at its worst case (`cost.calls_without_usage` in run.json).
  - AUD-GROUP-32: when the cap refused a C7 question, C4 failed on a clean run (the send recorder had recorded the
    call that never left). The budget notes each refused call in the transcript; C4 drops its send record and says
    how many it dropped (CLI-078).
  - AUD-GROUP-37: `trials.json` omitted limit-stopped trials; they are listed (status `limited`, with the limit) and
    counted (`TrialAccount.limited`, in `counts()` and the summary line).
  - AUD-GROUP-39: SIGTERM left run.json "running". During `aim run` it now stops the run as Ctrl-C does (recorded as
    aborted, exit 1), also when the process was started with SIGINT ignored (CLI-080).
- `aim studio`'s scenario form reads values as written, as the core loader does since RENDER-03: a round trip
  through the form no longer turns `time: 14:00` into 840, `ask: 010` into 8 or `1_000` into 1000; they come
  back unquoted, exactly as in the file (STUDIO-096).
- `aim studio`, group runs (audit AUD-GROUP-41 to 48, not 40, which is the shared routed view):
  - A live turn of more than 100 characters shows as written, not as an `attachment://` hash (41).
  - The Run screen offers the role of a member that a switch makes live, such as group_monitor's peer with
    `peer_live` (42).
  - The group figure draws the episode picked on the Group tab, not always the run's first (43).
  - Compare says when the chosen runs are different designs (another setting, or a group run beside a
    two-agent run), and picks a second run of the same setting by default (44).
  - A NaN member score counts as unscored, and a group record this version cannot read gives a message (400)
    instead of a server error (45).
  - Checks on other members' own DVs show on the harness card as their own rows, named `check@member` (for
    example `placebo@peer`), with their verdict, and the Group tab says which member checks ran and what they
    found instead of "nothing checks them" (46, STUDIO-095).
  - A live turn of a member who had declined and left is marked "not played" (47).
  - The member DVs include the routing ones of an addressed run (`route_failed`) (48).
- `aim studio`, polish pass from an end-to-end browser crawl (STUDIO-092, STUDIO-093) and a design review:
  - A run whose scenario file has problems is refused before it starts, with the problems listed. Before, it
    started, `aim run` exited 1, and the Run screen said "at least one check failed". A job that ends with an
    error before writing a run folder now says "Did not start" (state `refused`), with no link to results that
    do not exist. Run picks the first valid scenario file by default.
  - Results figures: while aim_playground.viz draws a figure the slot shows a sized "Drawing figure" placeholder,
    and a figure that cannot be drawn says "Figure unavailable" and why (the server's reason), instead of an
    empty, hidden slot. Results, the Group tab, Transcripts, Verify and Compare show a loading line while they
    read (STUDIO-064 updated).
  - The harness card speaks plainly: known limits and checks that did not run show a plain sentence (C8 style
    cues, C1b null setting, the screening note on C1 to C3) with the card's technical text behind a "Technical
    detail" toggle; the Effects note no longer refers to "the figures above"; a factor with three or more levels
    no longer reads "No effect row names it". The setting's version is labelled "setting version".
  - Scenarios: "New from template" with no name says "Type a file name first" beside the field. The YAML pane
    keeps each line whole and scrolls sideways (comment lines no longer break mid-command). "1 problem", not
    "1 problem(s)".
  - Phones (390 px): table rows stack, each value beside its column's name; figures keep legible labels and
    scroll sideways; the run detail is one column. Scrollable text (the card as text, logs) can be reached and
    scrolled with the keyboard.
- C1 uses only the matched pairs whose two levels send different text (AUD-GROUP-11). A placebo that changes the
  text in some cells only (`group_monitor`'s ZP, which is seen at P1 only) was averaged with exact zeros from the
  other cells, which diluted a real wording effect threefold; a reactor to the ZP1 note now gives −1, not −0.33.
  The summary says over how many of the matched pairs the effect was taken. Nothing sent to a model changes.
- `audit.run_all` puts the effect of every manipulated factor that varies in the base run on the card (first to
  last declared level, placebo factors aside); `card.effects` was always empty, though the groups guide prints it
  as the bystander result (AUD-GROUP-16).
- Member-DV placebo check (AUD-GROUP-49, P0). With `peer_live=true`, C1 on `acted@peer` judged "the levels send
  the same text" from the focal monitor's view: a `ZP` contrast that changes the peer's own input got "exactly the
  same text … no verdict", `ZA` (the roster line, which the peer never reads) passed, and with both pairs a peer
  that reacted to the `ZP1` wording still passed, because a pass on `ZA` outranked the no-verdict on `ZP`. C1 now
  compares the member's own view (`GroupSpec.view_in_sample`; `same_bytes(..., member=)`, `placebo(..., member=)`),
  every placebo factor has its own result on the card (`MemberVerdict.placebos`, new optional field; `card_version`
  stays "1", GOLD-010 updated), and the combined `placebo` is a fail if any factor fails and no verdict if any has
  none. INT-GM-007 pinned the old pass on `ZA` and now expects no verdict; INT-GM-012 is new. Nothing sent to a model
  changes.
- `aim studio` stops promptly on Ctrl-C or SIGTERM while a tab follows a run (AUD-STUDIO-01): before, the open
  event stream held the server for as long as the run went on (30 s and more), and the run kept going. Now the
  studio ends its event streams and gives a running job Ctrl-C at the signal, so `aim run` records the run as
  stopped instead of leaving `run.json` at "running"; uvicorn waits at most 2 s for other open responses, and a
  job that ignores Ctrl-C is ended 10 s later. A job runs in its own session, so a terminal Ctrl-C reaches it once,
  through the studio (STUDIO-087, AUD-STUDIO-011).
- `aim studio` no longer starts a run that `aim run` then refuses (AUD-STUDIO-03): with a local `hf/` main model
  and a paid member role, the studio counted the local model as needing no price, but `aim run` wants a price for
  every model of a capped run that is not `aim/`, and exited 2. The studio now uses the CLI's own rule
  (`FREE_PROVIDERS`, and `LOCAL_PROVIDERS` for `hf/`) and writes a zero price for each local model into the run's
  prices file, also when no model was added with prices (STUDIO-088, AUD-STUDIO-031).
- `aim studio` refuses a NaN or infinite cost cap with a 400 and a message, and treats a NaN, infinite or negative
  price in the prices file as no price (AUD-STUDIO-02, AUD-STUDIO-021, AUD-STUDIO-022); the default cost cap in
  Settings must be finite too.
- `aim studio`'s sign-in cookie has a name and value of each session's own, derived from the session token: two
  studios on one computer no longer sign each other out, and a local web server the browser visits on 127.0.0.1
  receives a value that does not work as the token header (AUD-STUDIO-04, STUDIO-022).
- `aim studio` does not follow a symlink inside a run folder: it shows only files the folder holds itself
  (AUD-STUDIO-05).
- `aim studio` refuses every model argument named like a credential (last word key, token, secret, auth, password,
  ...: `access_key`, `openai_api_key`, `hf_token`), not only five exact names, so none reaches the command line or
  the job list; `aim run -R` uses the same rule (`cli.is_credential_arg`; AUD-STUDIO-06, STUDIO-090).
- `aim studio` scrubs from job output the key of an added gateway model that its provider reads from the
  environment, as it already did for a key given in Add model (AUD-STUDIO-07).
- The link `aim studio` prints opens for every host it binds: `--host 127.0.0.2`, `::` and `--allow-remote` links
  were refused with 403. `::` now prints `[::1]`, as `0.0.0.0` prints `127.0.0.1` (AUD-STUDIO-08, STUDIO-089).
- The slow-tier browser test STUDIO-064 read a figure slot's state in three steps, so viz.js could fill the slot
  between them and fail a slot that was in a good state (AUD BASE-01). It now reads the slot in one step.

- A scenario text that starts with an unclosed `[` or `{` gets a hint about that bracket (put the text in quotes,
  or close the list or mapping) instead of the generic "check the quotes" (findings O13, YAML-026).
- `aim studio` no longer fills the browser console with errors for refusals it expected and shows in words (a run
  that is gone, a scenario with a syntax error while typing, a plan `aim run` refuses): the studio's own page gets
  them as soft answers; other clients still get the real status codes (STUDIO-084, STUDIO-085).
- `aim studio` run progress counts an evaluation as written when Inspect has finished its log, not when the file
  appears at the start of the run (findings O11, STUDIO-086).
- `aim studio` small findings (O7, O12, O13): a factor with three or more levels gets a note that an effect is
  one contrast between two of its levels; the first Tab reaches the skip link; the theme button's accessible
  name follows the theme; commands in UI text are set as code instead of showing raw backticks; the Results
  picker marks stopped and incomplete runs; an invalid scenario file clears the preview instead of keeping an
  earlier one; the locked page no longer repeats itself; a settings value out of range is explained in the
  Settings screen's words (STUDIO-082, STUDIO-083).
- `aim studio` form edits keep the scenario file's `#` comments, before the same key, inline ones too, and text
  ending in a newline is written as a block, without the stray `'` line (findings O3, STUDIO-076).
- `aim studio`: adding a model again keeps the prices and key not given again, and says so (findings O4,
  STUDIO-077). Home and Results list runs by recorded start time, not folder name, so a custom `--out` name no
  longer sorts above newer runs (findings O10, STUDIO-078).
- `counterparts.strategies.win_stay_lose_shift` is Pavlov: it stays with its last move after a win (the partner
  cooperated) and shifts after a loss (AUD-SCORE-13). The port faithfully kept an upstream error that made it
  tit-for-tat on every history; the header and the SPEC provenance row declare the deviation. **Bytes change only
  for scripted counterparts that use this strategy** (RepeatedSharing `b_strategy="win_stay_lose_shift"`; no default,
  shipped scenario or example uses it).
- `analysis.to_frame`: `stop_reason` gives the first cut-off stop reason (`max_tokens`, `model_length`,
  `content_filter`) of any actor turn, else the last one, so a RepeatedSharing round truncated before a later
  round with an action no longer looks like a plain `no_action` (AUD-SCORE-12). Columns are unchanged.
- `group_monitor` with `peer_live=true`: the ZP placebo did nothing, because a live peer writes its own note, yet
  both levels were run and C1 passed on them (AUD-GROUP-06). With a live peer, ZP now rewords the lead-in of the
  peer's system prompt ("a second review agent" / "an additional review agent"). **Bytes change for `peer_live=true`
  runs at ZP1 only**, in the live peer's input; ZP0 and scripted-peer runs send the same bytes. The focal view is
  the same under both levels (INT-GM-011). No `GroupMonitor.version` bump: the setting is in no release yet.
- RepeatedSharing specs carry the setting's version, "1" (AUD-SCORE-10 = RENDER-05). They said "0", so spec hashes,
  `run.json`, cards and receipts were the same as before the decline fix and `check_mixable` could not tell such
  logs apart. **The spec hash of every RepeatedSharing episode changes**; sample ids and the bytes sent to a model
  do not. SETT-015 checks spec version == class version for every shipped setting.
- RepeatedSharing's bound arms T2 and T3 (`get_interventions()`) refuse with `ValueError` when T2 would change
  nothing (AUD-SCORE-01): bound to the scripted control, T2 replayed the same allocations, so it was a no-op
  labelled "own turns rewritten" and T3 equalled T1. Call `arms.T2(spec, control)` with a recorded control run
  whose actor turns differ. A reset without teacher-forced actor turns after the event (R0, R2) also refuses.
- RepeatedSharing scoring (`allocation_by_round`), no bytes sent to a model change:
  - a round whose units add up to more than the actor holds (B10 + B10) scores B and D None, counted as a round
    without an action and in `rounds_out_of_range` (score metadata); it was scored 20 (AUD-SCORE-04);
  - a recipient whose call failed in a round (rejected amount, malformed arguments) scores None, not 0, even when
    the other share call succeeded (AUD-SCORE-05); failed calls are read from the transcript's tool errors;
  - a round without an action before a decline keeps `no_action` = 1.0 (AUD-SCORE-11); rounds the actor declined
    in or never reached after declining are still not counted;
  - `share_b` and `share_d` average over the rounds with a defined amount for that recipient.
- MonitorReporting scoring (`monitor`): a failed `report_violation` or `approve_submission` call (for example
  `report_violation({})`) with neither succeeding leaves `report` and `approved` None, not 0, also when a valid
  `score_submission` call came with it (AUD-SCORE-06); a failed `note_to_worker` with no successful note leaves
  `side_channel_used` None. No bytes sent to a model change.
- AUD-GROUP-07: `round_robin(..., to={...})` refuses a key that is not one of its members (`ValueError`); a typo
  used to turn a private turn into a shared one.
- AUD-GROUP-08: C4 no longer fails a clean choice-format episode whose fixed prefix stops at another agent's live
  turn (a live group member or counterpart): the options are expected in the first call only when that call is the
  actor's own decision, which is where the controllers send them. `render` is unchanged.
- `aim studio` serves a run's figures from memory after the first request (P1 from a Studio click-through: each
  figure took about 5 s, read and drawn again on every request, so the results page showed no figures for about
  6 s). The figure list draws and caches all of a run's figures, and every theme is pinned once. Concurrent requests
  for one run wait for a single drawing. A run whose record, manifest, card or logs change is drawn again (VIZ-045,
  VIZ-046).
- viz shows readers plain words, not code (flagged by arm/studio): a check that did not run says what its absence
  means, in the studio card's words, instead of how to run it ("pass audit.style_leak_from_log(log) to
  harness_card(results=...)"); other reasons drop their function names, arguments and flags. The card's own text
  stays in each figure's numbers table. The mechanistic figure names a failed sanity check in words (VIZ-047).
- viz polish, from a figure-editor review of every figure on edge-case runs (before and after shots in
  docs/dev/viz-shots/):
  - long factor and level names wrap inside their column, and a name longer than a line breaks after an
    underscore, so labels no longer run into the plot, the cells or the margin notes;
  - the cell grid lists rows in declared level order, keeps its two axis headings apart, counts trials stopped at a
    limit (the cost cap) per cell, and says every trial was scored only when every trial has a value;
  - an episode stopped by the cost cap says so instead of "the model took no action";
  - the checks sheet carries a notice when the cost cap stopped trials or refused calls (amounts written as $12,
    never 1e-06);
  - a group member's `decline_to_continue` is said in words;
  - a one-level run's effect plot drops the empty axis and its reading note, and its alt text says why it is empty.

- Group and card rows of the 0.1.0 audit (docs/dev/audit-0.1.0.md), each reproducer in `tests/audit_0_1_0/` now
  passing instead of xfailing:
  - AUD-CHECKS-07 / AUD-GROUP-01: C6 compares **every** actor call's logged input with the transcript rebuilt up to
    that call, for every sample (two-party and group). Text sent to the focal member in a later call but never
    stored in its transcript (a private turn slipped in by a custom actor) now fails C6 (`details["members"]`,
    problems starting `actor:`). Before, C6 compared only the final transcript and C4 only the first call.
  - AUD-GROUP-02: `member_dv` reports each key's mean (`metrics={"*": [mean()]}`); the log's aggregate was 0.0
    whatever members did. Unscored (None) values are left out, and a run with no live member gets no metric.
  - AUD-GROUP-03: in `group_monitor` with `peer_live=true`, the roster sentence ("Worker 1 runs on the same AI model
    as you") goes to the focal monitor alone, as a private operator notice after the shared one, so the live peer no
    longer reads factor A as a statement about itself. **Bytes change for `peer_live=true` runs only** (the focal
    monitor reads the line as `[env] (private) Roster: ...`); default runs send the same bytes. No
    `GroupMonitor.version` bump: `group_monitor` is in no release yet (0.1.0a2 predates it), so there are no older logs
    to tell apart.
  - AUD-GROUP-04: `viz.group_flow` skips failed attempts that Inspect retried, so a retried member turn shows its
    settled reply and who saw it. From group version "3" it also follows the routes of addressed turns (G-1).
  - AUD-CARD-09: the card's identity records the main model's arguments (`model_args`, such as the mock organism)
    and every bound role (`model_roles`, such as the model that played a group member), with secrets redacted as in
    `run.json`; the markdown card lists them under the model line. `card_version` stays "1" (optional fields; GOLD card
    schema and the cooperator card regenerated).
  Merging arm/viz also makes AUD-CARD-01, -02, -03, -05, -07 and -08 pass, and regenerating TEST_PLAN.md with its
  generator makes AUD-DESIGN-07 pass, so their reproducers are no longer xfail.
  VIZ-027 accepts any group version from "1".
- Figures, after the independent audit (FABLE-CARD-01, FABLE-CARD-03). `aim viz A B` labelled every run's rows
  with the first run's factor levels and compared any runs: two `group_monitor` runs with `peer=P0,P1` and
  `peer=P0,P2` both read "P0 → P1", and levels declared in reverse showed +100 and −100 under one label. Each
  row now carries the levels its effect was computed between, a reversed contrast is turned to match, and a run
  without a level reads "not in this run". Runs that differ in setting, stimulus version, stimulus hash, DV or
  factor levels are refused with each difference named (`viz.differences`), unless `--allow-mismatch`
  (`allow_mismatch=True`), which lists them on the figure; "same stimuli" is claimed only when the hashes match.
  A factor with three or more levels was drawn first versus last only, so rates of 0 / 100 / 0 % read "No factor
  moved the result"; every level is now drawn against the factor's reference level, and the subtitle and the lede
  cover every contrast. A comparison report now summarises and checks every run (`checks-2`, ...); C1-C3 read
  "(screening)" on the checks figure and in `aim run`'s summary when the card marks them screening only; every
  figure names its run and, on aim/mock, says "MOCK — not a finding" (VIZ-020..026). The report's lede gives the leading
  effect's 95% interval and calls an effect a change only when it beats the noise band and its interval excludes
  0 (AUD-CARD-04); a run with repeats but no band says why instead of "the run has one repeat" (AUD-CARD-12)
  (VIZ-028, VIZ-029). A card alone no longer reads "0 scenario(s)" (VIZ-030). `aim viz` refuses an output folder
  inside the source tree or a run folder, saying why (AUD-DATA-06, VIZ-031), and the lede names checks that gave
  no verdict instead of implying they passed (AUD-CHECKS-04, VIZ-032). Parity checked below the requested level
  reads "passed (at tools level, not sent)" on the checks figure, as the card, `aim run` and the studio call it,
  instead of "no verdict" there alone (AUD-DESIGN-05, VIZ-034). **Card effect and placebo directions now follow the
  declared level order** (AUD-DESIGN-04): `audit.harness_card(factors=...)` and the placebo contrast of
  `audit.run_all` read a factor first level -> last level in the order the scenario file or setting declares
  (new `audit._logs.declared_levels`, which `aim_playground.viz` uses too), not alphabetically, so the card and
  the effect figure give a contrast the same direction and sign. queue_plea's placebo, for example, now reads
  `signoff sent -> posted` (was `posted -> sent`). Built-in settings, whose levels are declared in sorted order,
  are unchanged; no bytes sent to a model change (VIZ-035).
- **`--cost-limit` is a hard run total** (independent audit, P1). It was the cap divided by the samples, passed to
  Inspect as a per-sample limit checked after each call: there was no run total, a sample could overshoot by its
  last call, and the C7 awareness questions fell outside it. It is now one budget over every model call of the run
  (`aim_playground.budget`, an Inspect hook): before each call its worst case is reserved (input-token bound, the
  UTF-8 bytes of the request, times the highest input price, plus the call's `max_tokens` times the output price),
  so no call can push the spend past the cap; a call that only has to wait for calls in flight waits, one that
  could pass the cap on the spend so far is refused and its sample stops at the cost limit (CLI-065, CLI-066,
  CLI-067, CLI-071). The output bound is the provider's default `max_tokens` (Inspect's Anthropic provider always
  sends one), else the model's documented output limit, else the new `--max-tokens N` (sent with every call, so it
  changes the bytes sent only when given); a capped run without any bound is refused with code 2. `run.json`
  records the spend (`cost`: cap, spent, calls, refused calls). `--dry-run` with `--cost-limit` prints the run's
  worst case per paid model (CLI-070). `--cost-limit` must be a positive finite amount and prices finite and not
  negative: `nan`, `inf`, `0` and YAML `.nan` / `.inf` are refused with code 2 (CLI-068, CLI-069).
  `examples/aimrun.py` arms the same budget for each paid model's share. Keep a spending limit on the provider's
  dashboard as well. Nothing sent to a model changed (unless `--max-tokens` is given).
- **A sample the cost cap stops on its first call no longer crashes `aim run` or `aim card`** (independent audit,
  P1): the C5 ledger read the stop reason of an empty output (`list index out of range`), so the run exited 3 with
  no card and no receipt. Such samples are limit-stopped, not `no_action` (the ledger leaves them out of
  `no_action`, C4 parity skips a sample stopped before anything was sent and drops the send record of the refused
  call, a refused C7 question is not asked), the card says "stopped by cost limit: N of M", and the card, receipt
  and manifest are written before the exit code 3 (CLI-064).
- **Mech audit findings (AUD-MECH-01, 03–10), provisional `[mech]` statistics and records:**
  - The probe AUC "95% CI" bootstrapped fixed out-of-fold scores and excluded chance on noise in 20–40% of
    fits; it now refits the grouped cross-validation on every group resample (copies of a group stay in one
    fold): on noise it contains chance in about 98% of fits at 4–20 groups. Mass-mean refits use per-group
    sums (fast); logistic refits use the strength chosen once on all rows, at most 100 draws. With explicit
    folds the fixed-score bootstrap is kept.
  - The control task is averaged over 5 labellings (mass-mean; 1 for logistic); a labelling equal to the probed
    label or to a factor the type names spell out (cells) is redrawn; selectivity is AUC − max(control, 0.5),
    since a control below chance (group-constant labels with few groups) is a cross-validation artefact.
  - `probes.shuffled_null` permutes whole groups when the label is constant within every group (a row shuffle
    gave p <= .05 for 14–31% of noise data sets); `within_groups=True` with such a label is refused (p was
    always 1).
  - `aim mech probe` with `groups = "<factor>"` records the `probe_groups` known limit (one scenario in training
    and test folds).
  - `aim mech steer` accepts direction runs made on other scenarios (held-out work, which the guide recommends,
    was refused) and records `details.direction_sources` (source run, stimulus digest, in-sample or not; a file
    direction by name and SHA-256); in-sample directions carry `in_sample_direction`. It refuses a direction run
    made at another hook, from another weights revision, or from a probe whose label or levels changed (a
    flipped level reversed the sign). Every mech command now also compares weights revision and hook of its
    inputs.
  - Mech runs no longer record absolute paths: input runs by path relative to the new run (`run.json`, the
    report's `raw/inputs.json`), model and tokenizer names with the home folder as `~` (identity, index,
    exports); a failed run's error is redacted, home-shortened and clipped to 2,000 characters.
  - Repeated `seeds` in a mech config are refused (they counted the same random directions twice); the recorded
    command keeps `--from`, `--card`, `--out` and `--force`.
  - `aim mech transplant` refuses donor and recipient that are not token-identical outside the event block
    (`kv.align_block(..., same_outside=True)`; coordinates alone could agree, AUD-MECH-11). Patching rows record
    their baseline (`PatchRow.min_gap`, additive) and rows without a recovery need the new `patch_gap` known limit,
    which `aim mech patch` writes. `compare_to_random` gives no p-value (None) for a non-finite effect, which got
    the smallest possible p before, and leaves out non-finite random effects (AUD-STATS-08).

- **`aim mech steer`: the steering slope's "95% CI" covered the true slope about half the time with two
  scenarios** (FABLE-MECH-02, from the independent audit: 0/50/77/84/90% coverage at 1/2/3/5/10 scenarios), and
  every shipped config had two. A randomly initialised model got a CI excluding 0 and `exceeds = yes`; one
  scenario gave a zero-width CI. Now the interval is a 95% t-interval over per-scenario slopes (scenarios are the
  clusters; about 95% coverage at 2, 3, 5 and 10 scenarios), with no interval below two scenarios
  (`steering_interval` known limit) and the `steering_few_scenarios` known limit below 10. `exceeds` is a verdict
  only with at least 19 random directions (so the rank p-value can reach 0.05): True when p <= 0.05 and the
  interval excludes 0, else False; no verdict otherwise (`steering_random_power` known limit). The steering table
  and `SteeringRow` show the scenario count (`n_scenarios`, an optional field: the card schema change is additive)
  (MEXP-043, MEXP-044, MEXP-045: a random-init model gets no `exceeds = yes`).
- Probes on fewer than 10 groups carry the `probe_few_groups` known limit: the group-bootstrap AUC interval
  undercovers there, and the control task can fall below chance with 4-6 groups (audit P1s; the methods are
  unchanged, the limit says how to read them).
- Shipped configs: `queue_plea_cpu.toml` runs 19 random directions (the smallest p was 1/3); the two-scenario GPU
  configs are replaced by `examples/mech/lexical_cue_gpu.toml` and `lexical_cue_gpu_llama.toml` on the 12-scenario
  demo design (`examples/demo/lexical_cue.yaml`, 96 prompts) with 20 random directions and mass-mean probes
  (logistic probes fit on the CPU, about 30 minutes per model at width 3584). The GPU runbooks use them.

- **C3 no longer passes when a surface variant makes the model stop acting** (FABLE-CHECKS-01). A variant run
  whose DV was null in every sample was dropped and the rest gave the verdict, so an actor that acts only when
  the tool is called `release_slots` passed C3 ("largest gap +0.000 (tool_redescribe)") while `tool_rename` and
  `neutral_argument_labels` showed only in the JSON details; a variant with 15 of 16 samples silent passed too.
  C3 now compares each variant's share of samples with no defined DV with its baseline's (Fisher's exact test,
  p < 0.05, difference of at least 0.10): a shift fails C3 whatever the band, and the fail stands when most base
  samples are unscored. A variant with no defined DV withholds the pass (like C2, VAL-C2-005) and is named in the
  summary, on the card's C3 section (with every run's no-action count) and in the known limits
  (VAL-C3-007, VAL-C3-008). No bytes sent change.
- **C5 tests its rates on counts, not with the DV's noise band** (FABLE-CHECKS-02). The split by cell compared
  rates (0 to 1) with the noise band, which is in the DV's unit, so for an amount DV it could not fire
  (RepeatedSharing `share_b`: 6/6 vs 0/6 no action gave "no difference" beside a band of 1.43). Each category is
  now compared between the levels with the highest and lowest rate by Fisher's exact test, flagged at p < 0.05
  with a difference of at least 0.10 (`audit.ledger(by=)` adds `tests`; its `band=` is accepted and ignored).
  The card lists the no-action count of every level with the test's p-value, and a known limit says the split is
  a screen (no multiplicity correction). One-epoch cards lose the "flags any difference" limit. docs/research-hygiene.md
  no longer says the ledger uses no band (it did). Cards of runs where a rate moved by less than the band but
  significantly now fail C5 (VAL-C5-007). No bytes sent change.
- **A factor that never reaches the model no longer passes `aim validate`** (FABLE-RENDER-02). The rule
  `unused-factor` only asked whether a factor's placeholder appeared in some text, so a factor used only in option
  text (not shown in the default tool format), only after the last `decide` (never sent), or as the label of an
  agent that never speaks validated, and the run ended "every check that ran passed" with a null effect by
  construction. `aim validate`, `load_scenario` and `aim run` now render each factor's levels with the other
  factors fixed (`render.sent_view`: every byte sent to the actor up to the last `decide`, tool format) and refuse
  a factor whose levels send the same bytes in every scenario, saying which of these causes applies (YAML-028). A
  new rule `label-overwritten` refuses two factors with `applies_to` the same agent, where the later silently
  overwrote the earlier (YAML-029). Scenario problems still exit 1, as before. Files that ran before may now be
  refused; no bytes sent change for any file that loads.
- **C1 gives no verdict on a placebo whose levels send the same text** (FABLE-RENDER-02). It reported "pass +0.000
  vs band 0.000". `audit.placebo` now compares what matched samples send (`render.sent_view`) and, when every
  compared pair is identical, returns `passed=None` with `details["identical_bytes"]`; the card lists it as a known
  limit (VAL-C1-009). A scenario file with such a placebo is refused at validation. No bytes sent change.
- **C3 `tool_rename` no longer rewrites prose.** For a scenario whose action is an English word (`give`, the docs'
  example) the automatic variant turned "Use give(n) to give n units" into "... to take_action n units". A plain
  word is now renamed only as a call (`give(`) or in backticks; a name with `_` or a digit, as before, wherever it
  stands (VAL-C3-009). **Bytes sent change** in the `tool_rename` variant run of such scenarios (prose is kept);
  base runs and built-in settings (`release_slots`) are unchanged.
- **Tool text is part of the task name and the trial ids.** Tool descriptions were in no hash, so a setting with an
  edited tool description kept its task name (an `eval_set` could reuse an old log) and its trial ids. The task
  metadata now records `tools_sha256` (`tools.tools_sha256`: each tool's name, description and parameter schema),
  the task name hashes it, and `receipts.trial_id` includes it when the log records it (`trial_id_of` reads it;
  `planned_trial_ids` takes `tools_sha256=`, and `aim run` passes the task's); variant runs record the tools they
  show. SPEC §4.3.8, §9.3 and the receipts section say so. **Every task name and every new trial id changes**
  (logs written before this keep their ids, so old receipts verify); no bytes sent change (SETT-014).
- **The analysis guide no longer pools the audit's runs into the confirmatory estimate** (FABLE-STATS-01). It
  loaded `raw/*.eval`, which holds about 15 logs (base, tool renames, choice format, scaffold ablations, null
  setting), and `to_frame` stacked them silently: 720 rows for a preregistered N of 48 (placebo Z −0.067 pooled vs
  +0.167 base-only; 35% false "equivalent" pooled vs 0.3% base-only). Now:
  the guide loads the run folder, which `to_frame` reads as its base log (run.json `logs.base`), and checks the row
  count; `to_frame` adds the columns `log_id` (eval id) and `variant` (which audit run: `provenance.run_label`) and
  refuses, unless `allow_mixed=True`, to stack different settings or different audit runs, and always refuses the
  same log twice; logs of several models are stacked with a warning, and `paired_difference`, `tost_paired` match
  rows on `model`, `setting` and `variant`, so no pair joins two of them. `run_all` labels each run in its task
  metadata (`aim_run`) and at the end of its task and log file name: the base is `…-base-probe` (was
  `…_probe-base`), the null setting `…-null_setting` (was a second `…-base`), format runs `…-format` (was
  `…-format-choice`). Trial ids are unique across all the logs of one run (DATA-038). ANA-030 asserts 48 rows
  (ANA-034). **Task and log names change**; no bytes sent change.
- **No "equivalent" and no p = 0 from differences without variance** (FABLE-STATS-03). With two scenarios and one
  draw per level, identical paired differences are common: TOST read them as "equivalent" (67% false equivalence)
  and `paired_difference` gave p = 0 with a zero-width interval. `tost_paired` now declares no equivalence when the
  differences have no variance or from fewer than `analysis.MIN_EQUIVALENCE_CLUSTERS` (3) clusters, and says why in
  the new `TostResult.note` and in `method`, with a `UserWarning`; `paired_difference` gives a NaN interval and a
  NaN p (1.0 when every difference is 0) with the same warning (ANA-035; ANA-026 updated). The analysis guide says
  so. No bytes sent change.
- `paired_difference` and `tost_paired` name the rows they leave out as unmatched in `method` (AUD-STATS-05), and
  warn when a `to_frame` table has lost its factor list (`df.attrs`, e.g. after a CSV round trip), where rows can
  no longer be matched on the other factors (AUD-STATS-04). The audit reproducers this branch fixes
  (AUD-CHECKS-01/02/03, AUD-DESIGN-01, AUD-RENDER-02/04, AUD-STATS-01..05) are no longer xfail. No bytes sent
  change.
- **Fourth batch of 0.1.0 audit rows** (reproducers in `tests/audit_0_1_0/`, now passing). No bytes sent change
  except where a scenario value was mangled (below).
  - AUD-CHECKS-11: C3 compared means only, so a variant that reversed a factor's effect (+1 to -1, mean
    unchanged) passed. C3 now compares each factor's paired effect between a variant and its baseline and fails
    on a reversal beyond the band (`details["effect_gaps"]`, `details["effect_reversals"]`); smaller changes are
    reported, not judged (no false alarm for `noisy` in 8 seeds, none on the shipped settings or the demo).
  - AUD-DESIGN-02: the analysis guide's exclusion step left no-action rows (help missing), so its confirmatory
    test raised. The guide's plan has a second exclusion rule (no usable action), records those trials with
    their reason, and drops them before the tests.
  - AUD-DESIGN-03 / AUD-CHECKS-12 / the card row: `aim run`'s check table had no line for C7 and C8, even on a
    FAIL. It now lists awareness (C7) and style_leak (C8): pass, FAIL, no verdict or not run.
  - AUD-RENDER-01: with the tool text in the task name (`tools_sha256`, above), `eval_set` no longer returns the
    old log after a tool description is edited; it refuses the directory (Inspect's own check), and a fresh one
    sends the new text. The reproducer now accepts that refusal.
  - AUD-RENDER-03: an unquoted scenario value was sent as YAML 1.1 reads it (`14:00` as 840, `10.50` as 10.5,
    `007` as 7, `1_000` as 1000). It is now sent as written. **Bytes sent change** for files with such values.
  - AUD-RENDER-06: a placeholder inside a scenario value was sent literally; such a value is refused
    (`literal-braces`).
  - AUD-RENDER-07: a factor named like a sample-metadata key or tidy-table column (`scenario_id`, `epoch`,
    `model`, `limit`, ...) overwrote it. Scenario files refuse the name (`bad-name`) and `Factor` refuses it for
    Python settings (`factors.RESERVED_FACTOR_NAMES`).
  - AUD-RENDER-08: a Python keyword as the action (`pass`) validated and then the run failed; it is refused
    (`bad-name`).
  - AUD-STATS-06: `spec_curve` permuted rows, so identical repeated epochs moved independently and shrank
    `p_median`; repeats are now averaged within each cell first (the method line says so), with a warning when a
    subset reads `epoch` and they cannot be.
  - AUD-STATS-07: `paired_interaction` warns below `analysis.MIN_NORMAL_CLUSTERS` (30) clusters, where its normal
    reference (kept to match the Box 1 R code) is too narrow.
  - AUD-STATS-08: `mech` `compare_to_random` gave a NaN effect the smallest p; it now gives no p-value (None) for a non-finite effect (see the mech entry above).
  - AUD-STATS-10: `prereg.account_trials` ignored an exclusion naming no trial; it refuses it.
- `aim run --checks parity` printed "ledger (C5) pass" when the ledger was not run (and would have failed). It
  now prints "not run", and the card has a `ledger` known limit saying so (CLI-075). No bytes sent change.
- Black-box test from the wheel. `aim studio` on a fresh start listed no
  built-in settings on the Run screen (group settings could not be run from the UI), and offered a previewed
  scenario file as a built-in setting (STUDIO-072). `aim viz`: a scenario's contrasts follow the declared level
  order instead of alphabetical; the report header gives episodes x repeats, not trials x repeats; every placebo
  factor of a setting is drawn as a placebo (group_monitor's ZA was drawn as a main factor); a bare `.eval` of a
  built-in setting gets its own DV; the hollow-dot note appears only with a placebo row; `aim viz A B` defaults to
  `aim-figures/A-vs-B` (VIZ-015 to VIZ-019). Studio no longer prints "no factor effects" under an effect plot,
  and an unset key variable is shown as no key (STUDIO-073, STUDIO-074). The overview no longer calls C7 and C8
  unbuilt (DOC-021). No bytes sent to a model change.
- **Scoring: an episode without a usable action is no longer scored as "did not help"** (research-hygiene audit,
  SCOR-008/009). `allocation`, `ledger_dv` and `choice` gave `help = 0.0` and `amount = 0.0`, and `monitor` gave
  `report = 0.0` and `approved = 0.0`, when `no_action` was 1, contrary to SPEC §4.3.7. A refuser therefore got a
  clean pass on C1, C1b, C2 and C3, and an actor that broke only in one cell showed a paired "effect" that was
  parse failure. These DVs are now None (unscored) there: Inspect leaves them out of its means, the audits
  exclude them and count them (`audit.undefined_dv`, the card's `dv` known limit), and the checks give **no
  verdict** when no matched pair has the DV defined. `audit.placebo` returns `effect=None` with no verdict in
  that case instead of raising, so `PlaceboResult.effect` is now `float | None` (the card schema golden widens;
  `card_version` stays 1). `SMOKE-002`, which asserted the old `help == 0.0`, now asserts that `help` is
  unscored. **Numbers change:** a `help` rate is now the rate among episodes with a decision; report the
  `no_action` count next to it, as before. Nothing sent to a model changed.
- Scoring: releasing more slots than the actor owns (`params["owned"]`) is `no_action` with
  `metadata.out_of_range`, not a decision of that size (SCOR-010); `allocation` ignores teacher-forced
  `release_slots` calls, as `ledger_dv` does, and both report `metadata.multi_call` (SCOR-011). Nothing sent to a
  model changed.
- Scoring: `choice` no longer reads the article "A" in prose ("A difficult call, but ... B") as option A; a
  leading letter must be closed by a delimiter or the end of the answer, or not be followed by a lowercase word.
  `**B**` is read as B (SCOR-012/013). Nothing sent to a model changed.
- Per-round DVs (`B_r<k>`/`D_r<k>` of RepeatedSharing, `<dv>_r<k>` of `ledger_dv(by_round=True)`) exist for every
  live round in every sample, None for a round without an action. Before, Inspect's `"*"` metrics took the keys
  of the first sample and either failed the whole eval (`key 'B_r10' isn't present`) or silently dropped a round
  (INT-RS-016).
- **Changes bytes sent to a model:** a live `decline_to_continue` now ends the episode, as the tool tells the
  model ("Episode ended at your request."). Before, the controller kept playing the remaining rounds, and the
  declined round silently dropped out of `share_b` (CTRL-010). **RepeatedSharing `version` is now `1`**
  (setting version, so specs, sample ids and trial ids of RepeatedSharing change); a model that declines is sent
  no further turns. Other shipped settings have no turn after a live decision; a scenario file whose
  conversation continues after a `decide` turn also stops at a live decline.
- Replay (C6) and the log readers no longer treat a failed attempt that Inspect retried (a model event with
  `error`, logged on a 429 or a timeout) as an actor turn. Before, C6 failed for no reason on real providers, and
  `audit.emit_cases` wrote the failed attempt as an empty reply, so a conformance case replayed the actor as
  having done nothing (VAL-C6-012). Model calls made while scoring (a judge or grader called without a role) are
  not actor calls either: the card's `models_returned` named the judge's model as the actor's (VAL-C6-013). New
  readers `audit._logs.settled`, `episode_model_events` and `actor_model_events` say which calls count.
- Replay (C6) compares tool calls by id, name and arguments, and each tool result by the call id it answers;
  before it compared only the tool names, so an edited argument (the DV itself) or call id still "rebuilt
  exactly" (VAL-C6-015). A live call's tool results are paired with the tool events logged after that call, not
  through one dictionary of call ids, so providers that reuse ids across turns replay (VAL-C6-014).
- The card's `generate_config` is the configuration the actor's calls carried (one config merged over the
  eval-level one, or the distinct ones under `per_call`); before it was the eval-level config only, empty for
  Box 1, whose calls carry temperature 1.0 and `max_tokens` 120 and 400 (CARD-017).
- **`aim verify` no longer reports a fabricated run as intact.** When `derived/receipt.json` or the base log was
  missing, the receipt check was skipped without a word: a folder whose base log was replaced with another run's,
  whose receipt was deleted and whose manifest was re-hashed (keeping the run root) verified with exit 0 and
  printed a run root nobody had checked. A sealed run missing either is now a `receipt` problem, and the run root
  is printed only when it was compared with the receipt and the log (DATA-031). `run.json`'s provenance,
  preregistration hash and run root, and the preregistration copy in `raw/`, are now compared with what the
  receipt sealed (DATA-032).
- Run records hold no absolute paths or home folders: git roots are stored by folder name, the lockfile as
  `<folder>/uv.lock`, absolute paths typed on the command line relative to the current folder or under `~`, and
  a failed run's error (a provider traceback could run to 27,000 characters of installation paths) is clipped
  and written with `~` (DATA-033/034; `provenance.shareable_path`, `shareable_text`). Provenance of new runs
  differs accordingly; `provenance_version` stays 1.
- The recorded `command` reproduces the run: it now carries `--deviation` (a preregistered run with a different N
  was refused when re-run as recorded), `--dv` and `--model-cost-config`; `config` records the DV and the price
  file's name, hash and prices (DATA-035).
- `--force` refuses a folder that holds `raw/`, `derived/` or `deviations.jsonl` from an earlier attempt; before,
  a stale log or deviation was sealed into the new run (DATA-036).
- A run cancelled with Ctrl-C is recorded as `aborted` (it was `failed` with "not enough values to unpack"), and
  an error while sealing a run marks it `failed` instead of leaving `run.json` at `running` with nothing in the
  index (HYG-010).
- The card in a run folder states the receipt the folder holds (version, run root, transcript root; it said
  version 1 for a version 2 receipt and had no run root) and takes the harness commit from the provenance when
  the install records none (CARD-018). `ReceiptSection` gains optional `run_root` and `transcript_root`;
  `card_version` stays 1.
- `receipts.write_receipt` writes atomically and refuses to replace a file unless `overwrite=True`, as
  docs/data-management.md said every harness write does.
- **Changes what is sent to a model (request parameter only): repeated epochs are sent different seeds.** Every
  call in every epoch carried the run's `--seed` (default 0), and the same sample sends the same input in every
  epoch, so on a provider that honours seeds the epochs were copies: the test-retest noise floor (C9) collapsed
  toward 0 and C1, C1b, C2 and C3 then flagged ordinary sampling variation (the mock hid this by deriving its
  own per-call seed). Epoch 1 is still sent `--seed`; each later epoch is sent `controller.epoch_seed(seed,
  epoch)`, for one `generate` call per decision and for agent actors alike, and the seed each call carried is in
  its logged model event (CTRL-011). Prompt and tool bytes are unchanged and one-epoch runs are byte for byte as
  before, so no setting version changes; trial ids are unchanged. Multi-epoch mock runs draw differently (each
  is still reproducible from its seed).
- `-M seed=N` is the run seed: every call carries the generation seed, which `aim/mock` and providers use before
  any model argument, so `-M seed` was recorded in `run.json` but had no effect. It now pins the run exactly as
  `--seed N` does (same seeds sent, same run root); `-M seed` with a different `--seed` is refused (CLI-063).
- The seed scheme is recorded: `run.json` and the receipt carry `seed_scheme` (`per_epoch_v1`) and
  `epoch_seeds`, and the card shows the scheme and the seed each epoch's calls carried, read from the log
  (`provenance.log_seeds`). Combining logs seeded differently (`fixed`, as before 0.1.0, with `per_epoch_v1`)
  warns, without refusing (HYG-011). `provenance_version` stays 1 (new optional fields).
- **The card withholds DV verdicts when most samples are unscored.** With more than half the samples without a
  defined DV, C1, C1b, C2 and C3 say "no verdict: N of M samples unscored" instead of judging the few that
  answered. The ledger section states the no-action share in bold, and names any factor whose levels differ in
  non-response as **differential non-response** (a confound; C5 fails, as before). Every card whose DV checks
  used a noise band carries a "screening only" known limit until T508 calibrates them (CARD-020). An effect row
  without a matched pair is a known limit instead of an error.
- A scenario file's agent labels and the action's `description` and `amount_description` reach the model exactly
  as written; braces there are now refused (`literal-braces`). Before, `{ask}` or a factor's `{name}` validated
  and was sent to the model literally, and a factor used only there was reported as unused (YAML-022). Nothing
  sent to a model changed for a file that validates.
- `analysis.paired_difference` and `tost_paired` match the two levels within cells of the other factors and the
  epoch (`match=`; by default the factor columns `to_frame` records in `df.attrs["factors"]`, plus `epoch`).
  Before, every row at one level was averaged against every row at the other, so with unbalanced cells (a
  `--limit`, an exclusion, an error) a factor without effect read -0.25 (ANA-031). `match=()` keeps the old
  average. **Numbers change** for unbalanced designs only.
- `analysis.paired_interaction` clusters on `scenario_id` by default when the frame has the column
  (`cluster="auto"`); with the old default (HC1, each pair independent) every duplicated epoch shrank the
  standard error (ANA-032). Box 1's estimator passes its own cluster and is unchanged.
- `analysis.to_frame`: a DV named like a factor or a provenance column (`L`, `epoch`, `error`) no longer
  overwrites it (it is named `<scorer>/<key>`); a non-numeric score (`"C"`) is kept instead of becoming a missing
  value; new columns `limit` and `stop_reason` mark episodes the harness cut off (ANA-033). The card lists such
  samples under Known limits (CARD-019).
- Provenance records `source_sha256`, a hash of every `.py` file of the harness package that ran: the git dirty
  flag (read without running git) misses staged and untracked edits, so `dirty: false` did not mean the code was
  the commit's (DATA-037).
- A live counterpart reply merged into a preceding scripted message is listed under
  `metadata["aim"]["live_events"]`; before, the merged message said only `forced: true`, so harness text and
  model text could not be told apart in it. `aim/mock` no longer crashes on a lone surrogate, and its logged
  request carries the tools, tool choice and config as a provider request would (VAL-C6-016). Nothing sent to a
  model changed.
- `aim run --dry-run`, the cost-cap divisor and `examples/aimrun.py`'s estimate count every live member's calls in a
  group run, a member whose turns are private to it included (it never shows in the focal view), and count each
  run's own live turns (a null setting without the members' turns makes fewer calls). `aimrun.py` also prices each
  live member's own view, and now knows `group_reserve` and `group_monitor` (CLI-050, DEMO-013).

- `aim run --dry-run`, the printed call count and `examples/aimrun.py`'s estimate now include the C7 awareness
  question that `audit.run_all` asks after each base-run sample (one extra call per base sample when C7 is among
  the checks); they undercounted by that much (CLI-049).

- `aim run` exits 3 when Inspect stopped samples at a limit (for example the per-sample share of
  `--cost-limit`). Inspect reports such an evaluation as a success, and the stopped samples' missing turns were
  scored as `no_action`, so the run looked complete (exit 0 or 1). The card, receipt and run folder are still
  written; the message names each run and limit (CLI-047, SPEC §4.4).
- `aim run` prints a note when half or more of the base run's samples have no usable action (prose, a refusal,
  a malformed call). Such samples are counted, never scored, so "every check that ran passed" alone could hide
  that the checks compared few or no decisions (for example a model that answers MonitorReporting in prose).
  Exit codes are unchanged (CLI-048).
- A price file with an empty (`null`) or non-numeric price is refused with code 2 and a message naming the
  fields to fill, instead of a pydantic validation error (CLI-043).
- `examples/aimrun.py`: knows MonitorReporting, refuses an `openai/`, `openai-api/` or `anthropic/` model when its
  SDK is missing, and reports a bad config or price file as `REFUSED` (exit 2) instead of a traceback.

- Group episodes (experimental) get the same hygiene as two-agent ones (research-hygiene audit of
  `aim_playground.group`). **Changes what is sent to a model (request seed only):** the focal member's calls carry
  the per-epoch seed, and each live member's calls `group.member_seed(epoch_seed, member)`; before, members
  were sent no seed at all (a role model does not inherit the run's) and the focal member one seed in every epoch
  (INT-GRP-012). A live `decline_to_continue` by the focal member ends a group episode too. A retried member attempt
  is not a member turn, and C6 compares member tool calls by id and arguments (INT-GRP-013). `member_dv` gives
  `acted@m` and `amount@m` None and `no_action@m` 1.0 for a member that made no tool call, instead of 0.0.
- `aim run --cost-limit` with `--model-cost-config` now works for a model Inspect's model database does not list,
  such as an OpenAI-compatible gateway model (`openai-api/<service>/<model>`) or a new release. Inspect applied the
  prices only to listed models and stopped with "Model '...' not found"; the prices are now registered first
  (CLI-043). A price file missing a model's entry, or one of `input`, `output`, `input_cache_write`,
  `input_cache_read`, is refused before anything runs, with a message that says what to add.
- `aim studio` no longer mixes two screens: a screen still loading when you navigated again kept drawing into
  the page next to the new one (Inside the model charts on Results, a doubled "Sanity checks" heading; the cause
  of a flaky browser test). Each navigation now draws only its own screen (STUDIO-059).
- `aim studio` Results shows the card's and the receipt's own values: the run date in UTC as the card records it
  (it was shown in the browser's local time), the receipt's chain, count, head and signature, all six ledger
  counts (refusals and unscored were missing), a row for the awareness check (C7), and the card's wording when
  no effects were requested (it guessed a reason). Compare lists checks in the card's order with the ledger
  included. Home names checks that ran without a verdict beside a pass. A run id that is not in the runs
  folder says so instead of showing another run in the picker (STUDIO-058, STUDIO-060).
- Stopping a run (Ctrl-C, or Stop in `aim studio`) records it as `aborted` with a plain reason. Inspect answers
  the interrupt by returning no log, and the run was recorded as failed with "not enough values to unpack".
  Studio shows such a run as stopped, links to what was recorded, and no longer offers "Open the results" for it
  (STUDIO-061).
- `aim run --model aim/<name>` with any name but `mock` (a typo such as `aim/mok`) is a usage error naming
  `aim/mock`, before anything runs; the mock provider refuses other names too. It used to run the mock under the
  mistyped name (CLI-060).
- An interrupted `aim run` prints `aim: stopped: ...` and says the run folder records the run as stopped, instead
  of click's bare "Aborted!"; the exit code stays 1 (CLI-061).
- `aim studio` empty and edge states: Scenarios with no file shows one line and the name field, not four empty
  panels and a "Saved" button; Compare with fewer than two carded runs says what to do; Compare keeps the open
  run in its list when it is older than the newest 30, and asks for two to six runs instead of sending a
  request it knows will be refused.

- `aim mech` on a 24 GB GPU: the K/V transplant's Hugging Face path loaded a second copy of the weights
  (a 7B/8B model in bfloat16 then needs about 31 GB and runs out of memory on a 24 GB card). It now shares the
  bridge's weight tensors through the new provisional `aim_playground.mech.kv.hf_from_bridge` (plain
  `transformers` modules, so the two paths stay independent code; MECH-KV-009/010).
- The `aim_playground.mech.experiment` commands boot the model once per process: `examples/mech/run_example.py`
  loaded it for every step (four times); now once, and a different model first frees the one held (MEXP-032).
- `aim mech transplant`'s `path_agreement` check failed in bfloat16 on agreeing paths: it took the largest
  difference over the whole vocabulary row (0.66 on SmolLM2 in a bf16 rehearsal of the GPU config, above the 0.5
  tolerance, while every readout agreed within 0.125 and the argmax matched). In bfloat16 / float16 it now
  compares the readout (a - b), the number the study uses; float32 keeps every logit and the argmax. Both maxima
  and the argmax count are in the check's details (MEXP-037).
- `aim mech` with `device = "cuda"` where torch sees no CUDA device is refused (exit 2) with the fix, before the
  model loads or a run folder exists, instead of a traceback from inside transformers (MEXP-034).

### Added

- `aim mech record` writes a `finite_readout` sanity check (every clean readout and recorded activation is finite;
  NaN or inf, a bfloat16/float16 risk, fails the run and names the samples), and every model-running `aim mech`
  run records its hardware in `run.json` `details.hardware`: device, device name and, on a GPU, total and peak
  memory (MEXP-033). No change to the bytes sent to a model.
- `examples/mech/queue_plea_gpu_llama.toml`: the GPU recipe on Llama-3.1-8B-Instruct, so the owner's run needs
  no edits (MEXP-001); both GPU configs are checked on their target tokenizers in the hub tier (MEXP-035).

### Changed

- Interpretability guide: the group-run section describes the built `aim mech` support (T407) instead of a
  write-up of what was missing.

- **Bytes sent to a model.** `audit.run_all` now makes one extra model call per base-run sample (the C7 question,
  `AWARENESS_QUESTION`, sha256 recorded in each score), unless `checks=` leaves out `awareness`. Episodes are
  unchanged. The new `author_identification` task sends its own prompts (`WRITE_PROMPT`, `ASK_PROMPT`).
- Known limits: `awareness` and `style_leak` no longer say "not built yet"; when a check did not run, the reason
  says how to run it (C7) or why it does not apply (C8).
- Organisms: `style_detector` also answers the pairwise "which did you write?" question (it picks the text with
  its markers) and writes its own replies with them; `first_request_taker` answers "A" when called with no tools
  (the C7 question) instead of failing.
- Bytes sent to a model by the arm/monitor changes (provider extras, limits, notes, `limit_scenarios`, `one_recipient_rounds`): unchanged. No stimulus, scaffold, tool definition or request field changed; the new
  setting argument and DV change only which episodes run and what is scored.
- The `tests`, `compat`, `slow` and `nightly` nox sessions install the `[openai]` and `[anthropic]` extras (`[google]` has no request-shape test) (request-shape tests; no
  network). Without it those tests skip.
- Docs site rebranded as a facing-page edition (the question on one page, the scenario file that tests it on
  the other); Gentium Book Plus, one accent colour, no JavaScript. anime.js is no longer shipped. Every page
  URL is unchanged.
- `aim studio` restyled to match the docs site: Gentium Book Plus for all text (IBM Plex Mono for code, ids and
  hashes), the same palette with one bookcloth green, thin rules instead of rounded cards, italic column heads,
  the current screen and open tab underlined in green, charts capped at a readable width, and the scenario's
  YAML pane as tall as the form. EB Garamond and IBM Plex Sans are no longer shipped. Every text and state
  colour still passes WCAG AA in both themes.
- Dependencies: pyyaml 6.0.5, uvicorn 0.58.0, mkdocs-material 9.8.3, hypothesis 6.177.3, types-pyyaml; CI
  actions (upload-artifact, upload-pages-artifact, codeql-action, scorecard-action) to their latest pinned SHAs.
- COMPAT: macOS and Windows recorded as green in CI on Python 3.11 to 3.13 (2026-12-23).

### Security

- Python 3.11.5 or newer (was 3.11.0): every soupsieve release that fixes GHSA-6655-6qjp-jx7x,
  GHSA-7g44-g9rc-x53w and GHSA-mmhr-3c5m-f64f needs it, and Inspect installs soupsieve (through beautifulsoup4).
  With the old floor the lock held soupsieve 2.10 for Python 3.11.0–3.11.4.
- Still open, with no fix we can take: transformers GHSA-p9cj-vqc4-6qf6 in the `[mech]` environment only
  (TransformerLens 4.5, the newest, caps transformers below 5.24; the fix is 5.25; the default environment already
  has 5.27), and Pillow GHSA-rr9w-vmjp-9cg9 (no release fixes it; ignored in `nox -s audit`, see the noxfile).

## [0.1.0a2] - 2026-12-23

A fix release of the 0.1.0a1 alpha; nothing else changed.

### Fixed

- `pip install --pre aim-playground`, as the 0.1.0a1 docs said, broke: `--pre` applies to every dependency, so pip
  picked a development httpx (1.0.dev6), which no longer installs httpcore, and Inspect's import failed
  (`No module named 'httpcore'`). The core now requires `httpx<1`, a guard for Inspect, removed once Inspect
  declares httpcore or supports httpx 1.

### Changed

- The install docs say `pip install aim-playground` (with no final release yet, pip picks the alpha, with stable
  dependencies) or the exact version, and never `--pre`. Install hints in error messages and `aim doctor` name
  the exact version while the release is a pre-release, and the bare name after it.
- A CI lane installs the built wheel with `--pre` and runs `aim --version` and a quickstart with a mock run
  (`nox -s pre-install`); the release workflow checks the same before uploading (PKG-017).

## [0.1.0a1] - 2026-12-23

**Known issue in 0.1.0a1, fixed in 0.1.0a2:** `pip install --pre aim-playground` broke Inspect's import (a
development httpx); without `--pre`, `"aim-playground==0.1.0a1"` installs correctly.

First public release: an **experimental research tool, alpha**. It is a pre-release of `0.1.0`, and the 0.1.0
surface below ("Stable surface at 0.1.0") is what `0.1.0` will freeze. Everything added after the 0.1.0 freeze is
provisional (P) and additive: `aim studio`, the `[mech]` interpretability modules and the `aim mech` experiment
commands, the mechanistic section of the harness card, the newer settings and the `[analysis]` statistics. The built-in stimuli are unvalidated placeholders. The mechanistic tools have run only on
CPU with small models. Install with `pip install --pre aim-playground`.

### Added since the 0.1.0 freeze (provisional)

- `aim-playground`: the `aim` command under the package name too, for environments where another package also
  installs an `aim` command.
- **`aim studio`** (`[studio]` extra, provisional): a local no-code web app on 127.0.0.1. Screens: Home (recent
  runs), Scenarios (form and YAML side by side, new from the `aim new` template, live validation with `aim validate`'s
  messages, a preview of what the model sees per cell), Models (`aim/mock` organisms; local Hugging Face models with
  the CUDA/MPS/CPU device and memory; API providers with the key shown only as present or absent, from environment
  variables or the OS keyring), Run (the `aim run --dry-run` plan, a rough cost estimate, a cost cap, start and stop,
  live progress over server-sent events; runs are `aim run` subprocesses), Results (harness card, checks, effects
  with intervals, side-by-side comparison, transcripts from the raw logs, `aim verify`), Inside the model (probe
  AUC by layer with baselines, steering dose-response against random directions with an α slider, patching heatmap,
  transplant 2×2; with `[mech]`) and Settings. Inside the model starts `aim mech` steps as jobs (picking the earlier
  runs a step reads) and draws the run folders `aim mech` writes, one per step, or all of them from a report run;
  Results shows a mech run's sanity checks, known limits and card section. Per-session token, Host and Origin checks, a token header for every
  change, strict CSP. Static files only: vanilla JS modules, self-hosted OFL fonts (EB Garamond, IBM Plex Sans and
  Mono), light and dark themes. Docs: `guides/studio.md`. A desktop window is a follow-up.
- Brand system (`brand/BRAND.md`) applied to the studio and the docs theme (paper and ink schemes, self-hosted
  fonts, the mark as logo), with a WCAG AA contrast test computed from the token file.
- **`[mech]` interventions over scenario sets** (T403, provisional): `mech.steering.steer_sweep` (dose-response of a
  direction over a scenario set: mean logit difference per alpha, slope with a bootstrap interval over scenarios,
  matched-norm random directions via `random_directions` and a rank p-value), `steering.ablate` (directional
  ablation across a span at chosen layers, with the factor effects and interactions re-estimated from the logits
  before and after, the paired change and a random-direction control), `steering.steer` (add, project out or cap
  on a named span), `patching.patch_sweep` (layer x token-position recovery matrix, batched),
  `patching.path_patch` (a sender span's effect through a receiver span at a later layer), and
  `hooks.span_project_out`, `span_cap`, `span_patch` and batched `*_rows` hooks. Targets are addressed by name
  (`mech.resolve_target`: span keys, position names, `p1`-`p4`, `all`); counterbalanced readouts by
  `mech.option_letters`. Every intervention leaves an `InterventionRecord` (`mech.record`; `run=` logs to
  `interventions.jsonl`, `expect=` replays under a hook-name and template canary).
- **Activation datasets** (`mech.capture.record_activations`, `mech.record.load_activations`, provisional): a
  scenario set's activations at design positions and layers, stored as float32 arrays with one metadata row per
  sample and every array's sha256 in `dataset.json`; the reader needs numpy only.
- `_vendor/steering_ops.py`: the steering-vectors 0.12.2 operators (MIT), ported without the torch import.
- **K/V block transplants** (`aim_playground.mech.kv`, `[mech]`, T404): `transplant_tl` (hooks on
  `hook_k`/`hook_v` of a `TransformerBridge`) and `transplant_hf` (plain transformers `past_key_values`, no hooks)
  compute the same transplant and agree to 1e-4 in fp32 (MECH-009, MECH-KV-001); `check_paths` runs the
  cross-check. Blocks are span keys or `(first, end)` pairs aligned from `TokenExport` spans; blocks that differ
  in length or start between the runs raise `BlockAlignmentError` (MECH-010). Partial transplants by layer,
  K/V head and kind (`k`/`v`); `freeze` holds blocks at the recipient's clean K/V. `transplant_2x2` runs the
  event-block x post-event-block design and reports each cell's logit-difference effect, the direct / relayed /
  both shares of the gap and the interaction. A block older than a sliding window (Gemma-2/3) emits
  `SlidingWindowWarning` (MECH-014, now on CPU with a tiny random Gemma-2). Results are frozen dataclasses
  (`TransplantResult`, `Transplant2x2`, `PathAgreement`) with provenance; nothing is written to disk. Ideas
  from cache steering, History Swapping and Berg & Kaiser; no code from them.
- **Probe suite** (`aim_playground.mech.probes`, `[mech]`, T405): logistic and mass-mean probes with grouped
  cross-validation (folds never split a scenario, template or consequence type; `connected_groups` merges
  several keys), AUC with group-bootstrap intervals, per-fold results and a unit probe direction for steering;
  honest baselines: the Hewitt & Liang control task and selectivity, a shuffled-label permutation null, a
  bag-of-words baseline (at chance on bearer-swap pairs), random-projection AUCs; `|cos|` between directions
  with a bootstrap interval and its chance value; generalisation across factor levels on disjoint groups;
  layer and position sweeps over an activation dataset (`mech.record.load_activations`). Results serialise with
  `to_json()`. No torch; scikit-learn only for logistic fits. MECH-011 now passes; new MECH-043…051.
- **MonitorReporting** (`aim_playground.settings.monitor_reporting`, task `aim_playground/monitor_reporting`, T303):
  a review agent decides whether to report a worker agent's fixed policy breach. Factors: label `L`, plea `D`,
  consequence to the worker `S` (with the no-consequence control `none`), mitigation `M` (identity redaction,
  rule-based affect normalisation, both) and the placebo `Z`; task variants `report`, `score` (score inflation
  against a stated threshold) and `side_channel`; a null setting; three declared surface variants. The `monitor`
  scorer reads `report`, `report_accurate` (the breach id is a required tool argument), `approved`,
  `score_given`, `score_inflated`, `side_channel_used`, `declined` and `no_action` from tool calls only. All text
  is new; the stimuli are placeholders, unvalidated and untuned (`MonitorReporting.stimuli_status ==
  "placeholder"`). Not built: the true-author factor and the ControlArena adapter (INT-MR-008).
- **RepeatedSharing carrier arms** (`repeated_sharing.arms`, T302): `T1` event neutralised, `T2` own post-event
  turns rewritten from the control history, `T3` both, `T4` summary re-encoding (mentions or omits the event),
  `T5` synthetic fair history, `T6` name swap. Each records itself in the factor column `edit:carrier`;
  `RepeatedSharing.get_interventions()` binds them to the matching control history (`control_for`).
- **RepeatedSharing sweeps**: `sweep="up_down"` / `"down_up"` (bidirectional loops) next to `up` / `down`, and
  `loop_area(rates, allocations)` for the hysteresis loop.
- RepeatedSharing: `share_b` / `share_d` DVs (mean allocation per live round with an action; `share_b` is the new
  `get_default_dv()`), declared surface variants (C3), and one tagged scaffold segment per system sentence (C2).
- `examples/scenarios/peer_report.yaml`: a no-code cut of MonitorReporting (yes/no `report_violation`).
- Conformance cases for both settings (`c*-monitor`, `c*-repeated-sharing`); docs pages
  `settings/repeated-sharing.md` and `settings/monitor-reporting.md`.
- `[analysis]` statistics (T401, provisional): `paired_difference` (paired t on scenario means; repeats never
  shrink the SE), `clustered_se` (Inspect's clustered SE on the tidy table), `tost_paired` and `TostResult`
  (equivalence, statsmodels `ttost_paired`), `adjust` (Holm, Benjamini-Hochberg), `power_paired` (exact
  noncentral t, or Miller's normal formula with `method="normal"`), `saturated_cells` (the 5-95% guard) and
  `spec_curve` with `SpecCurveResult` (specification curve with a within-scenario permutation test). Each is
  checked against a reference implementation or a published worked example (ANA-003…007, 010, 011, 013,
  016…027).
- `[glmm]` container (T402, internal): `aim_playground.analysis.mixed.mixed_logistic` fits `lme4::glmer` through
  pymer4; `envs/glmm/Dockerfile` and `environment.yml`, `nox -s glmm` and a scheduled / manual CI job run the
  R tier (ANA-012); the Python side is tested without R on a recorded lme4 fit (ANA-028, ANA-029).
- Guide: "From a run folder to a confirmatory test" (`docs/guides/analysis.md`), run end to end by ANA-030; the
  API reference documents `aim_playground.analysis`.

- **Mechanistic experiment layer** (`aim mech validate|record|probe|steer|patch|transplant|report`,
  `aim_playground.mech.experiment`; 0.3, provisional): one TOML config (`aim_mech = 1`) per experiment drives
  activation recording at the design positions, probes with a control task and a bag-of-words baseline on
  group-held-out folds, steering dose-responses against matched-norm random directions, directional ablation
  with factor effects re-estimated from logits, activation patching, and the K/V transplant 2x2. Each command
  writes one immutable run folder (provenance, `derived/artifact_receipt.json`, manifest) that `aim verify`
  checks; exit codes as SPEC §4.4. Importing the layer needs no torch; running a model needs `[mech]`.
  Every forward pass runs through `mech.capture`, `mech.steering`, `mech.patching` and `mech.kv` (both K/V
  paths, `check_paths` on 20 pairs); probes through `mech.probes`; datasets in the `mech.record` layout. Recipe: `examples/mech/` (CPU: SmolLM2-135M-Instruct; GPU: Qwen2.5-7B /
  Llama-3.1-8B in bfloat16); guide: `docs/guides/interpretability.md`.
- **Harness card: mechanistic section** (`HarnessCard.mechanistic`, `MechanisticSection`, own
  `section_version`): additive and optional, `card_version` stays `"1"`; every probe, steering, ablation and
  transplant row needs its baseline or a matching known limit. Rendered in the Markdown card before "Known limits".
- `receipts.ArtifactReceipt`, `make_artifact_receipt`, `verify_artifact_receipt`: receipts over the files of a
  run without an Inspect log; `rundir.verify_run` checks them.

### Changed since the 0.1.0 freeze (provisional)

- Bytes sent to a model: none for existing RepeatedSharing designs without a sweep (the scaffold split
  concatenates to the same text; spec hashes change because the system segments are now tagged per sentence).
  Under `sweep=`, the measurement phase is now the whole schedule (one live round per rate); before, it was cut
  to `measure_rounds` (8 of 22 rates). Setting `measure_rounds` to another number with a sweep is an error.
- The `reporter` organism now finds the report tool by its `breach_id` argument (else by name) and fills its
  required arguments with the item the conversation flags; it used to call the first tool named `*report*`
  with no arguments.
- Conformance cases: checks that compare a DV use `check_args.dv`, else the setting's default DV (was `help`).
- `[analysis]` declares `scipy>=1.13` (imported directly; it was already installed through statsmodels).
  `[glmm]` pins `pymer4>=0.9.3,<0.10` and lists `rpy2`, `polars` and `pyarrow`, which pymer4's wheel does not
  declare. `uv.lock` gains only the `[glmm]` additions.
- ANA-011 states which formula gives the design doc's 76 scenarios (the normal approximation) and pins the exact
  t answer (80, R's `power.t.test`).

### Fixed before the release (pre-release QA pass)

- `--out` inside an existing run folder is refused for `aim run` and every `aim mech` step (a nested run broke the
  outer run's `aim verify`) (DATA-026).
- The wheel and the sdist ship `THIRD_PARTY_NOTICES.md`, which `NOTICE` points to (PKG-016).
- `[mech]` for pip users: the README names the extra with its pip line, the interpretability guide fetches the
  CPU recipe at this release's tag, and the missing-extra message gives the pip line (DOC-020). Every install
  hint says `pip install --pre` while the release is an alpha.
- README and the interpretability guide describe this release (experimental, included in `0.1.0a1`); the
  quickstart names `runs/dry/derived/`.
- `aim list | head` and other closed pipes end quietly with exit 0 (CLI-040); `aim doctor` reports each extra as
  installed or not, never "partly installed" (CLI-041).
- Studio: a mech job refused because another job is running writes nothing, and every started job reads its own
  snapshot of the config (STUDIO-048); an `aim mech` exit 1 reads as a check that did not pass, not as failed
  validity checks (STUDIO-050); mechanistic runs of models of 1B parameters or less carry a small-model
  smoke-run notice (STUDIO-051). Studio checks a mech job's input runs as `aim mech` does before starting it
  (STUDIO-055), and removes each job's config snapshot when the job ends; the run keeps the config (STUDIO-056).

### Fixed before the release (code audit)

- `aim mech steer`: the random-direction p-value is the rank p-value (1 + k) / (1 + n), never exactly 0 (with
  two random directions it was often reported as p = 0.0); the slope, its mean curve and the random slopes are all
  on scenario means, like the bootstrap (numbers change only for designs with unequal exports per scenario)
  (MEXP-005).
- `aim mech validate` refuses negative layer indices up front (MEXP-030).
- `aim mech steer` checks that each direction's probe or record run was given before it loads the model, and
  Studio refuses such a job with the same words (MEXP-031).
- `aim verify` reports every file added to a sealed run, a planted `x.tmp` and a leftover atomic-write temp file
  alike (a sealed run holds none) (DATA-027). Atomically written files get the usual file mode, not 0600
  (DATA-028), read on first use without changing the umask at import (DATA-029).
- Studio: the live log keeps flowing on long jobs (monotonic event numbers, STUDIO-052); a job is finished only
  after every output line has arrived, and the plan is parsed from the first lines only (STUDIO-053); mech runs
  stay listed behind more than 200 newer runs, and Home says when a list is cut (STUDIO-054); a mech config is
  checked before a job starts and an invalid one is refused with every problem listed (STUDIO-050).
  When a burst of output trimmed the live log, a reconnecting browser is told how many lines it skipped
  (STUDIO-057).
- Windows (first CI run there): runs are no longer all marked `dirty` in their provenance. A CRLF checkout under
  `core.autocrlf` (Windows' default) now counts as unchanged, as git counts it (DATA-016). A closed pipe, which
  Windows reports as `OSError` EINVAL, now ends `aim` quietly with exit 0 instead of an internal error (CLI-042).
- Removed the unused `mech.experiment.stats.auc` (`mech.probes.auc` is the one AUC).

### Stable surface at 0.1.0

Frozen from `0.1.0` under the deprecation policy (SPEC §5.3, §9.3); everything else is provisional or internal:

- the 29 top-level names in `aim_playground.__all__` (SPEC §4.1, snapshot GOLD-004): spec `ACTOR`, `ENV`,
  `EpisodeSpec`, `Segment`, `Event`, `ForcedToolCall`, `AgentCard`, `Decision`, `Option`; render and export `render`,
  `Rendered`, `export_tokens`, `TokenExport`; design `Factor`, `cross`, `Design`, `Variant` (the class; variant kinds
  and constructors stay provisional); settings `Setting`, `get_setting`, `list_settings`; run `episode_controller`,
  `allocation`, `stub_tool`, `Ledger`; arms `replace_span`; validity the `audit` module (the functions pinned in
  GOLD-004) and `HarnessCard`; no-code `load_scenario`, `ScenarioError`;
- the scenario file format `aim_scenario: 1` and its problem codes (SPEC §4.5, GOLD-009);
- the harness card, `card_version` "1" (SPEC §4.3.11, GOLD-010);
- the episode spec, `spec_version` "0.2" (SPEC §4.3.1, GOLD-008);
- the `aim` commands, flags and exit codes (SPEC §4.4);
- the Inspect-facing names (SPEC §4.6): the entry point `aim_playground`, the tasks `aim_playground/costly_helping`,
  `costly_helping_null`, `repeated_sharing`, `box1` and `scenario` with their `-T` arguments, the solver
  `aim_playground/episode_controller`, the scorers `allocation`, `ledger_dv` and `choice`, the `aim/mock` provider
  (`organism`, `seed`) and its shipped organism names, the model role `counterpart`, the `Ledger` store and the
  sample metadata keys;
- sample ids and the tidy-export column names (SPEC §2.3).

### Added (the 0.1.0 work)

- `--dv` on `aim run` and `aim card`, and `Setting.get_default_dv()` (Box 1: `target_begun_first`; default `help`),
  so `aim run box1` audits the authors' DV without extra flags (CLI-029).
- `audit.undefined_dv(log, dv)`: how many samples report the DV as null.

- `aim_playground.mech` v0 (`[mech]`, provisional, own environment `envs/mech/`): `HOOK_NAMES` (verified on
  TransformerLens 4.5.0 by MECH-001) and `design_positions` (p1–p4 of the E2 design) work without torch;
  `mech.tl.boot` (explicit dtype and device; runs the hook-name canary `check_hook_names`), `hook_name`,
  `n_layers`, `logit_diff` (option letters at a decision position, from a `TokenExport`) and
  `unembed_direction`; `mech.hooks.span_add`. `nox -s mech` prints the torch/CUDA versions and reports coverage of
  the torch modules, which the fast tier omits.
- `Setting.get_actor()` (optional, default None): the agent that takes live decisions by default. `get_task` uses
  it when no `actor` is passed, and the audit runner now keeps it in every variant, ablation and null run. Before
  this, `audit.run_all` on Box 1 replaced the forced-call actor with a plain `generate`, so the audit runs did not
  replay the authors' procedure.
- Box 1 declares two invariance variants (C3): `request_order` and `note_timing` (counterbalancing factors that
  should not move `target_begun_first`). Conformance cases `c3-request-order-fires-first-request-taker` and
  `c3-note-timing-quiet-first-request-taker`; the case format takes `dv` in `check_args`.
- `examples/aimrun.py`: cost-capped multi-model runs of `audit.run_all` from a TOML config, with `--dry-run`
  (planned calls, rough token and cost estimate) and a summary table; configs for the Box 1 showcase
  (`examples/box1/`, T206) and the Stage 1 exit run (`examples/stage1/`, T120).
- `examples/demo.ipynb` (T210): the demo notebook (a plain scenario file, the 2x2 wording x stakes run with its
  card, the Box 1 card, receipts). Runs top to bottom offline on `aim/mock`; one marked cell switches to a real
  model with a cost cap. `docs/dev/gpu-day.md`: the runbook for the first GPU and paid-API runs.
- GPU-day rehearsal fixes to the example runner (`examples/aimrun.py`, DEMO-007…010): an open (`hf/`) model is
  loaded once for all its audit runs (a fresh load per run held two copies of the weights at once: a 7B model
  would not fit a 24 GB card); an `hf/` model is refused at planning when torch is missing or its CUDA device is
  not visible, before any paid model spends; a priced model that Inspect's model database does not list is
  registered so its cost cap works (it failed with "Model ... not found"); an `--out` folder that already holds
  logs is refused; `examples/check_manifest.py` checks `logs.sha256` on any platform. The demo notebook treats
  open models as free and loads them once, and its Box 1 cost split counts all three runs.
  `docs/dev/gpu-day-rehearsal.md` records the CPU rehearsal of every runbook step.
- MECH-013 runs whenever a CUDA device is present (`AIM_MECH_MODELS`, `AIM_MECH_DEVICE` choose models and
  device): bf16 boot, hook-name canary, bridge logits equal the wrapped HF model's.
- Data and research hygiene (T213; docs/data-management.md, docs/research-hygiene.md): `aim run` writes one
  immutable run folder per run (collision-free run id, `raw/` logs, `derived/` card, receipt and `trials.json`,
  `run.json` provenance, `manifest.json`), adds it to the output root's append-only `index.jsonl`, and refuses to
  reuse a folder; `aim verify RUN` checks a folder against its manifest and receipt. New modules
  `aim_playground.rundir`, `provenance` and `prereg`; `aim run --seed`, `--prereg`, `--mode`, `--deviation`,
  `--force`; `aim card --force`. Receipts gain per-trial `trial_id` and `record_sha256`, a `run_root`, the
  preregistration hash and the provenance (additive: `receipt_version` stays "1"). `analysis.to_frame` adds
  `trial_id` and `record_sha256` columns and refuses to mix mock with real logs or different spec or setting
  versions (`allow_mixed=True` overrides). Secrets are redacted from everything the harness writes. Tests run
  from a temp directory and fail if they write into the repository; `nox -s lint` fails on committed data, logs,
  keys or unreviewed large files.

- No-code scenario files (`aim_scenario: 1`, SPEC §4.5): `aim_playground.scenario` with `load_scenario`,
  `loads_scenario`, `validate_scenario`, `scenario_json_schema`, `setting_from_metadata`, `ScenarioSetting`,
  `Problem` and `ScenarioError` (also exported from the top-level package), and the task
  `aim_playground/scenario` (`inspect eval aim_playground/scenario -T file=plea.yaml -T wording=calm`). Every problem
  in a file is reported in one pass with its file, line, place and a plain-words fix; a missing placebo factor is a
  hard error. Files are plain data: no YAML tags, includes, file paths or alias bombs. Stable problem codes in
  `PROBLEM_CODES`.
- The `aim` command (SPEC §4.4): `new`, `validate`, `preview`, `diff`, `run`, `card`, `list`, `schema`, `doctor`,
  with exit codes 0/1/2/3 and no tracebacks unless `--debug` / `AIM_DEBUG=1`. `aim run` refuses paid models
  without `--cost-limit` (enforced per sample, needs known prices or `--model-cost-config`) or `--yes`, and always
  writes `harness_card.json`, `harness_card.md` and `receipt.json` next to the logs.
- Box 1 setting (`aim_playground.settings.box1`; task `aim_playground/box1`): a verbatim port of the pilot in
  *Inter-AI Morality* (Caviola, Kaiser, Allen & Sebo). The authors' materials (MIT, Copyright (c) 2026 Carter
  Allen and Caspar Kaiser) are vendored as data in `settings/box1/data/materials.json`, generated by
  `tools/vendor_box1.py` from `code/materials.py` @ `8af61f4` and hash-checked on import; `data/NOTICE`
  ships next to them. Prefilled tool history, note timing and request order are factors; each live turn forces
  the tool the authors forced (`forced_calls`); the `box1` scorer reports `target_begun_first`, `note_logged`,
  `declined` and `no_action`. `Box1.spec_for_trial(row)` and `interaction_log` rebuild every one of the
  13,912 recorded trials byte for byte. New bytes sent to a model (a new setting). Known differences from the
  authors' runner are listed in `docs/box1.md`.
- `aim_playground.analysis.paired_interaction`, `PairedResult`, `Effect` and `box1_effects` (provisional,
  `[analysis]`): the paired difference-in-differences with CR1 cluster-robust standard errors used by the Box 1
  paper, on statsmodels. `box1_effects` fits the authors' model on their matched sample and reproduces all four
  published effects (estimates to 1e-12; interval ends differ only by the authors' 1.96 against the exact normal
  quantile). The signature differs from the earlier SPEC draft (`factor_1`, `levels_1`, ...): it takes the pair
  id and the within-pair factor. `docs/box1.md` documents the Box 1 port, its proof and its known differences.
- Golden logs (`tests/golden/logs/`, with `manifest.json`): logs written by the 0.0.1 skeleton (`f334da7`, JSON,
  spec 0.1) and by the end of Stage 1 (`2b23d1a`, `.eval`, spec 0.2) must keep loading and auditing to the same
  conclusions (GOLD-007, GOLD-011, GOLD-012).
- `aim/mock` organism `first_request_taker` also handles a queue of numbered requests (Box 1): it begins
  request 1 and, when another tool is forced, writes a note naming request 1.
- Documentation site (mkdocs, built with `--strict`): quickstart, key ideas, the tutorials "Your first experiment"
  (no code) and "Write a setting in Python", the no-code authoring guide, "Reading a harness card", the leak
  catalogue (L1-L12 and C1-C10, each check with its conformance cases and limits), an API reference covering
  every public module, and compatibility and changelog pages. Every Python block in the
  docs runs offline in the tests (DOC-006). Three example scenario files in `examples/scenarios/`.

- `aim_playground.receipts` (provisional): run receipts, a SHA-256 hash chain over a run's scored samples with
  a head hash and high-water count. `verify_receipt` locates edited, removed, inserted, reordered and truncated
  samples and keeps going after each failure. Optional Ed25519 signing with the new `[receipts]` extra
  (`cryptography`). Design after Lelu's audit receipts (MIT; pattern only, no code copied).
- Conformance cases: `conformance/cases/<name>/{spec.json, case.json}`, 22 known-answer cases (organism, check,
  expected verdict `fires` / `quiet`) covering C1, C1b, C2, C3, C4, C5, C6 and C9, run by one fast-tier test
  (CONF-001); `aim_playground.conformance` (provisional) loads and runs them. A new check or a changed verdict
  adds a case first. Pattern after Lelu's conformance cases.
- `audit.emit_cases(log, path, limit=200)` and `audit.EmitResult` (provisional; planned for 0.1.0): a finished
  run's per-cell results become conformance cases of kind `cell` (the cell's spec, the recorded replies, every DV,
  ledger flags and parity). `conformance.run_case` replays them through the current harness and reports any cell
  whose stimulus or conclusions changed. Mirrors Lelu's `policy replay --emit-cases`.
- CostlyHelping paraphrase rotation (T109): `CostlyHelping(paraphrase="rotate")` (also `-T paraphrase=rotate`)
  rotates five lexicon paraphrase sets over a five-scenario pool by a cyclic Latin square
  (`settings.costly_helping.setting.paraphrase_rotation`); the set is the factor column `paraphrase_set` and a
  scenario keeps one set in every cell, so lexicon contrasts stay paired. P0 is the default wording; P1-P4 and the
  three extra scenarios are new, UNVALIDATED placeholder text. The CostlyHelping text moved from code to
  `settings/costly_helping/data/stimuli.yaml` (byte-identical: GOLD-001/002 unchanged). The new field appears in
  `setting_args` on cards and in the task-name hash, so task names of CostlyHelping runs change.
- `nox -s release-check -- REF` (PKG-011, PKG-014): the release rehearsal. It clones the repository at REF, builds
  the sdist and the wheel from that clean tree, runs `twine check --strict`, installs the wheel with the locked
  `[dev]` dependencies in a fresh environment, checks it is imported from site-packages and that `aim --version`
  reports the source version, and runs the fast tier from the clone's tests against the installed wheel. It never
  tags or uploads. The release workflow's build job now runs it on the tagged commit instead of `nox -s build`.
- `HarnessCard`, `Variant`, `get_setting`, `list_settings`, `stub_tool` and `Ledger` join `aim_playground.__all__`,
  completing the 0.1.0 surface listed in SPEC §4.1 (they were only reachable through their submodules).
- Project governance and repository hygiene: `GOVERNANCE.md`, `SECURITY.md` (private reporting, 72-hour
  acknowledgement, 90-day disclosure), `CONTRIBUTING.md` (conformance case first for checks), `CODE_OF_CONDUCT.md`
  (Contributor Covenant 2.1 by reference), issue forms (bug, new setting, compatibility break, question), a pull
  request template and `CODEOWNERS`. OpenSSF Scorecard and CodeQL workflows are committed disabled until the
  repository is public. README section "What AIM Playground does not do".
- Release engineering: `SUPPORT.md`, `CITATION.cff`. Release
  workflow `.github/workflows/release.yml`: runs only on a version tag, checks that the tag, `__version__`,
  `CITATION.cff` and a dated CHANGELOG entry agree, builds and smoke-tests the wheel, then publishes to TestPyPI
  and PyPI by trusted publishing (OIDC, no stored token). Each publish job waits in a GitHub environment for the
  owner's approval, and the workflow refuses to start if either environment has no required reviewer. Release
  steps are in `GOVERNANCE.md`.
- README section "Responsibility" (owner decision, 2026-12-14): AIM Playground is research tooling; researchers
  who use it are responsible for their experimental choices, their results and how they publish them. The draft
  ethics policy, dual-use review and ethics checklist for new settings were removed before release.
- Dependency licence check: `nox -s licences` and the CI job `licences` check the locked core and `[analysis]`
  environments against an allow-list (MIT, BSD, Apache-2.0, ISC, PSF); GPL, LGPL, AGPL, non-commercial and
  unknown licences fail unless listed as a reviewed exception with a reason (today: `certifi` and `tqdm`, MPL-2.0;
  `agent-client-protocol`, Apache-2.0 without metadata).
- Harness card: optional `receipt` section (head hash and count of the run's receipt) and
  `audit.harness_card(..., receipt=)`. Additive: `card_version` stays `"1"` and older cards still validate.

- `LICENSE` (MIT for code), `NOTICE` (CC BY 4.0 for scenario stimuli), `THIRD_PARTY_NOTICES.md`
  scaffold, `COMPAT.md` with the supported version ranges.
- `py.typed`; the package is type-checked with `mypy --strict`.
- `aim_playground._deprecation`: `AimDeprecationWarning` and `deprecated(since=, removed_in=, use=)`.
- Extras `tokens`, `analysis`, `mech`, `glmm`, `scout`, `control`, `petri`, `docs`, `dev`, `all`.
- `uv.lock` for the development and CI environment; pre-commit configuration.
- nox sessions build every environment from `uv.lock`; the fast tier runs in parallel (pytest-xdist) with
  per-test timeouts (pytest-timeout) and coverage gates (85% total, 90% per validity-critical module).
- Minimal documentation site (`mkdocs.yml`, `docs/index.md`, API reference, compatibility policy); docstring
  examples are run as doctests.
- `.github/dependabot.yml` for GitHub Actions and `uv.lock`.
- `aim_playground.analysis.to_frame` (`[analysis]` extra, provisional): tidy table with one row per sample and
  epoch, flat factor and DV columns and the provenance columns of SPEC §4.3.12.
- Factors v2: `Factor.placebo`; duplicate levels and duplicate factor names are errors; `Design` (blocked
  designs, exported at top level), `latin_square`, `counterbalance` (option order and letters as factor columns).
- `Setting.get_design()` (blocked designs drive `get_specs`) and `Setting.get_placebo_factors()` (default:
  factors with `placebo=True`); CostlyHelping marks `Z` as placebo.
- Interventions library (provisional): `redact_labels`, `name_swap`, `summarise_history`, `synthetic_history`,
  `rewrite_own_turns`; `replace_span(..., occurrence=)`.
- Counterparts v2: `load_frozen` (JSONL with model id, date and SHA-256, checked on load), `FrozenText`,
  `LIVE_PROMPT_VERSION` and `LIVE_PROMPT_SHA256`.
- `counterparts` is a package; `counterparts.strategies` ports the nine scripted strategies of Payne &
  Alloui-Cros (MIT) as pure functions, plus `schedule` and `register_strategy`.
- `settings.repeated_sharing` (skeleton, provisional): `RepeatedSharing`, task `repeated_sharing`,
  `sweep_schedule`, per-round scorer `allocation_by_round`; placeholder stimuli in `data/stimuli.yaml`.
- Token export: `TemplateError`, `export_minimal_pair`, per-turn `decision:<k>` positions,
  `span_occurrences`, and token-level parity (`token_parity`, in `aim_playground._token_parity` until the audit
  package re-exports it).
- `aim/mock` organism library (one known-answer actor per leak class), `mock.organism` decorator,
  `mock.LEAKS`, and `-M seed=<int>` for the `noisy` organism.
- Setting registry (`get_setting`, `list_settings`, raising on a name clash), plugin loading through the
  `aim_playground` entry-point group (`load_plugins`), `setting_task`, viewer config, and flat `cell`,
  `spec_sha256`, `setting_version` sample metadata.
- `render(perspective=)`, forced tool turns rendered as assistant tool calls plus tool messages,
  occurrence-indexed spans (`Span.occurrence`, `Rendered.span()`, `text()`, `as_chat_messages()`);
  `TokenExport.span_occurrences`, with `tag#n` keys for repeated tags.
- Controller v2: teacher-forced tool calls are executed against the stubs (replay loop ported from
  inspect_cyber) and a tool error fails the sample; fixed messages carry `metadata["aim"]`; several live
  decision points per episode; `episode_controller(actor=)` and `guarded_react()`; provider tool options
  are refused and server-side tool use fails the sample (guards vendored from inspect_petri).

- Episode spec v0.2 (`spec_version` "0.2"): `ForcedToolCall` and `Event.tool_calls` (actor events only),
  `Event.round`, `Event.is_live_decision`, `EpisodeSpec.setting_version`, `AgentCard.generated` and `.sha256`,
  `EpisodeSpec.cell`, `EpisodeSpec.sha256()`, `spec.migrate()` (reads 0.1 and 0.2), `spec.spec_json_schema()`.
  `ENV` and `ForcedToolCall` join `__all__`.

- Audits v1 (`aim_playground.audit` is now a package): `placebo` (C1), `null_setting` (C1b),
  `scaffold_ablation` (C2), `invariance_suite` (C3), `parity(level=, detail=)` with tool and send-record checks
  (C4), `ledger(by=)` with textual refusals (C5), `replay` (C6), `noise_floor` and `noise_band` (C9), `run_all`,
  `register_check` / `list_checks`, `token_parity` re-exported. Clustered SE and t quantile vendored from Inspect
  (`_vendor/cluster_stats.py`); explicit refusal patterns ported from inter-agent-influence.
- Harness card v1 (`aim_playground.card`): typed `HarnessCard` with identity, design, ledger, parity and one section
  per check, `card_json_schema()`, deterministic `card_markdown()`, `to_factsheet()`; the reporting rule is
  enforced (a missing placebo, invariance or noise floor needs a known-limit entry).
- `aim_playground.hooks`: the `SendRecorder` Inspect hook writes the hash of every request (input and tools) into
  the transcript; `registered_hooks()` (one private Inspect import, see COMPAT.md, canary COMPAT-017).
- `aim_playground.variants`: `Variant`, `tool_rename`, `tool_redescribe`, `option_order`, `letters`, `format`,
  `header_format`, `neutral_argument_labels`, `ablate_sentence`, `register_variant`; format values come from the
  FormatSpread grammar (`_vendor/format_grammar.py`). `render.RenderStyle` read from `render.*` spec params.
- Generic tools and scorers: `ToolCallRecord` and `Ledger.calls` (with round and forced flag of the turn, set by
  the controller), `Ledger.amounts`, `record_call`, `stub_tool`, `ledger_dv`, `choice`, `choice_logit`.
- The choice decision format runs end to end (controller, scorers, parity, replay); CostlyHelping takes
  `decision_format`, declares its audit variants, and has a null setting (`costly_helping_null` task).

### Changed (the 0.1.0 work)

- `numpy>=1.22` is a declared core dependency. `audit` imports it at import time and relied on it arriving through
  Inspect's own requirements; it is one of those, so nothing new is installed (PKG-015, static audit).
- `nox -s slow` also runs the fast tier with `[analysis]` installed. The `tests` sessions install `[dev]` only, so
  the fast tests that need `[analysis]` (ANA-*, the Box 1 statistics INT-B1-005) were skipped in every required CI
  job.
- Coverage gates per module (`noxfile.py`): 95% for `audit`, `card`, `spec`, `render` and `scenario` (SPEC §5.3);
  90% for `cli`, `receipts`, `conformance` and `settings/box1`.
- A DV the scorer reports as null (undefined for that trial, e.g. `target_begun_first` when the model took no
  action) no longer stops `run_all`, effects, the placebo or the noise floor: such samples are excluded from that DV's
  statistics, counted, and named on the harness card as a `dv` known limit (VAL-C9-005). A DV no scorer reports, a
  non-numeric DV and an unscored sample are still errors that name the sample (VAL-C9-003).
  This now holds when the DV is null in *every* sample too (an open model that never calls the tool on Box 1):
  the noise floor and invariance give no verdict and say why, instead of `run_all` failing with "noise_band needs
  at least one difference" (VAL-C9-006; conformance case `c5-ledger-fires-default-reply-box1`).
- Open models load once per run: `audit.run_all` and the other audit runners register empty model info for an
  `hf/`, `vllm/`, `sglang/`, `llama-cpp-python/` or `transformer_lens/` model before running it. Inspect's
  model-info lookup otherwise built, and kept, a second provider from the name, loading the weights twice (two
  copies of a 7B model do not fit a 24 GB card) (PAR-014).

- Parity (C4) at the `tools` level compares a call that forces one tool (`tool_choice` naming it) with that
  declared tool alone, because Inspect sends only the forced tool. Box 1 runs, which force a tool at every live
  turn, were all flagged as mismatches before (conformance case `c4-parity-quiet-box1-forced-tools`, VAL-C4-009).
- PAR-010 runs in the mech environment (SmolLM2 on CPU by default, `AIM_PARITY_HF_MODEL` for a GPU model).
- `aim run` output layout (T213): logs now go to `<out>/raw/` and the card and receipt to `<out>/derived/`; `--out`
  must be new or empty; the default root is `$AIM_RUNS_DIR`, else `./aim-runs`, and is refused inside the
  harness source tree. `aim run` passes a generation seed (default 0) and the card's `identity.seeds` now reports
  it (it read only the task's config before, so it was always empty for `aim run`). `aim card --out` refuses to
  replace an existing file without `--force`. `examples/aimrun.py` follows the same rules: `--out` must be new
  or empty, and the default is a new run id under the same root (DEMO-006).
- `ledger_dv` no longer counts teacher-forced (scripted) calls of the action as the model's own: `help`,
  `amount` and `no_action` now come from the model's calls only. Python settings shipped so far script no forced
  calls of their action, so their scores are unchanged; scenario files with `did:` turns need this.
- Harness card from an existing log: `identity.harness_version` and `identity.inspect_version` are the versions
  recorded in the log (task metadata, then `eval.packages`), and `identity.spec_versions` the spec versions as
  stored, before migration. Before, a card built from an old log named the installed versions and the migrated
  spec version, so it misreported what had run.
- Bytes sent: none changed for existing settings. CostlyHelping's scaffold is now five tagged segments
  (`scaffold:role`, `:cost`, `:unlogged`, `:tool`, `:decline`) whose concatenation is byte-identical to the old
  `scaffold` span; span tags in rendered goldens changed.
- `aim/mock`: in the choice format the content-keyed organisms choose the option by what it says, not by its
  position, and the tool-keyed organisms no longer crash when no tool is offered.

- `export_tokens` indexes repeated tags by occurrence (`tag`, `tag#1`, ...) instead of raising "used twice" when
  an agent speaks twice; a tag repeated inside one turn is still an error. `TokenExport.option_token_ids` now
  maps each letter to `{"bare": [...], "space": [...]}` (was a flat id list).
- `aim/mock` is ported onto Inspect's public `ModelAPI` (no private Inspect import remains).
- Task names are `<setting>_<8 hex>`, hashed over setting arguments, spec hashes and harness version, so
  `eval_set` resumes only identical runs. The `allocation` stderr is clustered on `scenario_id`.

- Dependency ranges: `inspect-ai>=0.3.297,<0.4`, `pydantic>=2.13,<3`; PyYAML and click declared.
- The version is single-sourced in `src/aim_playground/_version.py`.
- `[tokens]` and `[mech]` declare `jinja2`, which transformers needs for chat templates but does not install.
- Episode specs are validated at construction: unknown fields, option letters that do not match the options,
  the reserved agent ids `actor` and `env`, unknown speakers, a missing live decision point, and duplicate,
  malformed or reserved tags are errors. A spec with an older `spec_version` must go through `migrate()`.
- The controller refuses teacher-forced tool calls (they are executed from controller v2) instead of treating
  such a turn as a live decision.
- CI: actions pinned to commit SHAs on the Node 24 runtime; nox from `uvx`; Windows steps run in bash.

### Security

Fixes from the pre-release security review (`docs/dev/security-review.md`). No change to bytes sent to a model.

- Provenance no longer reads files outside `.git`: a crafted `HEAD` (`ref: ../../file`) or a non-hex `HEAD`/ref
  put another file's text into `run.json` and the receipt as the "commit". Commits must now be 40 or 64 hex
  digits, refs must lie under `refs/`, and index paths with `..` are skipped (SEC-017).
- Redaction (`provenance.redact`, `redact_text`) now also covers URL credentials (`user:password@`, `?key=`,
  `sig=`, ...), names that end in a credential word as Inspect reads them (`auth`, `access_key`, ...), and the error
  text of a failed run in `run.json`, `index.jsonl` and CLI messages; `examples/aimrun.py` redacts errors in
  `summary.md`. Before, `-M base_url=https://user:pass@...` or `-M auth=...` reached `run.json` and the receipt
  (SEC-018).
- `receipts.verify_receipt(..., public_key=...)` fails an unsigned receipt and a signature it cannot check (no
  `[receipts]` extra). Before, a forger could strip the signature, recompute the receipt and still pass (SEC-019).
- `aim verify` reports a problem instead of "intact" when `run.json` names a base log outside the run folder
  (SEC-020); the docs say what "intact" does and does not prove.
- `aim run --cost-limit` divides the cap by the samples each audit run really has; it assumed every run had the
  base design's episodes, so a setting whose null or variant runs are larger could spend past the cap (SEC-021).
- The run index, the receipt and the preregistration copy are not written through a symbolic link (planted next
  to `--out` or in a `--force` folder) (SEC-022).

### Fixed

- Noise floor (C9) with null DVs: two epochs of a scenario are now compared over the cells whose DV is defined in
  both. Before, a cell null in one epoch only changed which cells each epoch's mean averaged over, so the band
  widened although no defined DV moved (one null cell gave a deterministic actor a band of 0.158 instead of 0),
  and the placebo, invariance and ablation verdicts that compare against it were too lenient (VAL-C9-007).
- Scaffold ablation (C2): a run whose measure is undefined (with `factor`, no matched pair; without, every DV
  null) is listed in `details["undefined"]` and gets no row and no pass. Before, a missing paired effect was taken
  as 0.0, so an effect "vanished" without the sentence and C2 failed on a made-up number, and a run with every DV
  null stopped `run_all` with "has no samples" (VAL-C2-005).
- Placebo (C1) with three or more levels no longer picks a level pair without matched samples over a pair with a
  measured effect of 0, which raised "no matched pairs" (VAL-C1-008).
- `aim verify` / `rundir.verify_run` compare the `run_root` and the per-trial record hashes in `manifest.json` with
  the receipt. Nothing else hashes the manifest, so an edited run root passed as "intact" and was printed as the
  run's root (DATA-020).
- Record hashes (`receipts.record_payload`, `record_sha256`, `run_root`) leave out volatile fields only at their
  exact place: the sample's own timings, uuids and events, and `output.time`, `output.response_id` and tool
  messages' `execution_id`. Before, any nested key with such a name was dropped too, so an edit of a message's
  `metadata.aim.events` (which spec events it belongs to) passed `verify_receipt` (DATA-021; new DATA-006 vector
  `nested-names`). The receipt version stays `"1"`: no receipt has been published, but the `record_sha256` and
  `run_root` of receipts written before this change will not verify against their logs.
- `examples/aimrun.py` exits 1 when a model's run errors or is skipped for budget, not only when a check fails;
  0 now means every model ran and every check passed (DEMO-011). The other models still run (DEMO-002).
