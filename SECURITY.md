# Security policy

## Supported versions

AIM Playground is alpha software. Only the latest commit on `main` and, once tagged, the latest release receive security
fixes. The supported Python and Inspect versions are in [`COMPAT.md`](COMPAT.md).

## What counts as a vulnerability here

The package is a research harness with stub tools only (SPEC §5.5). In scope, for example:

- code in the package that reads or logs API keys, makes network calls, runs subprocesses or unpickles data
  (the core promises none of these: SEC-001, SEC-002);
- unsafe loading of scenario or case files (YAML is `safe_load` only);
- a way to make a harness card, receipt or conformance result report something false about a run (for example
  a forged log that verifies against its receipt without the signing key or the published head);
- a vulnerable locked dependency (`uv.lock`) that affects how the harness is used.

Known limits that are documented are not vulnerabilities: see "What AIM Playground does not do" in the
[README](README.md#what-aim-playground-does-not-do) (for instance, an unsigned receipt can be recomputed by
whoever edits the log).

## Reporting a vulnerability

**Do not open a public issue, discussion or pull request for a vulnerability.**

Use GitHub's private vulnerability reporting: the repository's **Security** tab, then **Report a vulnerability**.
Only the maintainer listed in `.github/CODEOWNERS` sees the report.

Please include what is affected (file, function, version or commit), how to reproduce it, and what an attacker
gains. Never paste API keys, tokens or other secrets into a report.

## What happens after you report

- Acknowledgement within 72 hours (best effort: this is a single-maintainer project).
- An assessment and a plan, or a reasoned "not a vulnerability", within two weeks.
- A fix on `main`, a CHANGELOG entry, and a GitHub security advisory once public.
- Coordinated disclosure: we ask you to wait until a fix is released, or 90 days after your report, whichever is
  sooner. Reporters are credited in the advisory unless they ask not to be.

## Supply chain

Dependencies are locked in `uv.lock`, audited with `pip-audit --strict` (`nox -s audit`) and updated by
Dependabot; GitHub Actions are pinned to commit SHAs; the repository is scanned for secrets (gitleaks) in CI.
OpenSSF Scorecard and CodeQL workflows are committed but disabled until the repository is public
(`.github/workflows/scorecard.yml`, `codeql.yml`).
