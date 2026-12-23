# Related tools (as of 2026-12-13)

## magelab — github.com/sidsrinivasan/magelab (MIT, v0.1.0 alpha, single author, last commit 22 May 2026)
**What it is.** A runner for multi-agent "organisations" defined in YAML: roles, tools, network topology (groups and
edges), messaging between agents ("wires"), tasks with review, SQLite persistence and resume, a live browser
dashboard and Docker isolation. Read from its README, `pyproject.toml` and `runners/prompts.py`; not run.

**Why it doesn't work as our base:**
- **Claude only.** It is built on the Claude Agent SDK, and no other provider was found in `src/`. That rules out
  cross-model runs, label vs true identity, and open models or TransformerLens.
- **Agents are always live.** There are no scripted counterparts, fixed histories or factorial crossing, so the
  stimuli can't be controlled.
- **Leaky by design for our purposes.** Claude Code's own system prompt sits underneath, and the framework injects
  `<system-message>`, `<system-instructions>` and `<reminder>` blocks. That is a large uncontrolled scaffold. Fine for
  building orgs; a confound for moral-behaviour claims.
- Aimed at coding work: tasks, code review, workspaces.

**Worth borrowing:**
- One YAML file defines the whole system, which is evidence the no-code path is usable.
- The network model (groups and edges) suits future small-group and population settings.
- SQLite persistence and resume.
- The live dashboard and transcript viewer, a strong monitorability feature for non-ML users.

**Uses for us:**
1. A **harness-sensitivity demo**: run the same scenario in magelab and in our harness and compare. If the results
   differ, that shows directly that the harness shapes behaviour, which is the core of what this harness is for.
2. **Related work**: multi-agent orchestration frameworks already exist. Our difference is controlled experiments,
   validity audits, any model, and the bridge to mechanistic tools.

## Lelu — github.com/lelu-ai/lelu (MIT, © 2026 Abenezer; read at commit 2360e18, 2026-12-14)
**What it is.** An authorization engine for AI agents, mostly Go: agents ask it whether an action may run, it
answers allow / deny / human review / a safer "compute" action, using policies (its own YAML and OPA/Rego), with an
MCP server, SDKs (Python, TypeScript, Go), a coding-assistant plugin and a hosted platform. Read from its README, docs,
`engine/internal/audit/`, `conformance/`, `benchmark/README.md` and its governance files; not run.

**What we took, as patterns only (no code copied; THIRD_PARTY_NOTICES.md, SPEC §6.4):**
- **Audit receipts** → `aim_playground.receipts`. Lelu chains each audit event to the one before it, keeps a
  high-water mark so a cut-off tail is visible, and its verifier keeps going after a broken link so every change is
  located. Ours chains a run's scored samples in canonical order and checks a log against its receipt. Lelu signs
  every event with RSA; we make signing optional (Ed25519, `[receipts]` extra) and say plainly that an unsigned
  receipt only helps against a published head hash.
- **Conformance cases** → `conformance/cases/`. Lelu keeps policy + request + expected decision as data that the
  engine and every SDK must pass, and "a new decision feature adds a case here first". Ours: setting design +
  organism + check + expected verdict (fires / quiet).
- **`policy replay --emit-cases`** → `audit.emit_cases`. Lelu turns recorded decisions into test cases for a new
  policy; we turn a finished run's per-cell results into cases a later harness version is checked against.
- **"A confidence gate you can't measure is theater"** (its benchmark README: measure a gate before trusting it) and its "What Lelu does not do" list → our README
  section "What AIM Playground does not do", where each limit points at a SPEC section or a card known limit.
- **Governance and repository hygiene**: the shape of its GOVERNANCE, SECURITY, CONTRIBUTING and code-of-conduct
  files, issue and PR templates, CODEOWNERS, and the Scorecard and CodeQL workflows (ours are disabled until the
  repository is public).

**What we rejected, and why:**
- **The authorization engine, OPA/Rego policies, the MCP server, the SDKs and all Go code.** Our tools are stubs
  that only record a decision (SPEC §5.5); there is nothing to authorize, and a policy engine in the loop would be
  one more scaffold that could shape behaviour (a leak, in our terms). Go code could not be vendored into a Python
  package anyway.
- **release-please.** Releases belong to BUILD_PLAN task T208.
- **Seed issues, funding file, hosted-platform and deployment workflows.** Not relevant to a research harness
  without a hosted service.
