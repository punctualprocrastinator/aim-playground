# Governance

AIM Playground is a small research project with one maintainer. This file says who decides what, and how, so
contributors know what to expect. It is adapted to that size, not to a foundation-run project.

## Roles

| Role | Who | What they do |
|---|---|---|
| Maintainer (owner) | The account named in [`.github/CODEOWNERS`](.github/CODEOWNERS) | Sets scope, merges pull requests, cuts releases, handles security reports, decides open questions |
| Contributor | Anyone whose pull request, issue, conformance case or review is accepted | Proposes changes; reviews when asked |
| Reviewer | A contributor the maintainer asks to review an area (for example a setting or a check) | Reviews; does not merge |

## How decisions are made

- **The design lives in [`SPEC.md`](SPEC.md).** It is the single source of truth for scope, public API, releases
  and code provenance. Decisions the owner has made are recorded in SPEC §11.1 and are not reopened without new
  evidence; open ones are in SPEC §11.2.
- **Small changes** (fixes, tests, docs) are decided in the pull request.
- **Changes to what a check concludes** need a conformance case first ([`conformance/README.md`](conformance/README.md)):
  the case states the expected verdict on a known actor, and the code is changed to pass it.
- **Changes to the stable surface** (names labelled S in SPEC §3 and §4, the card, spec and scenario formats)
  follow the deprecation policy in SPEC §9.3 and are recorded in [`CHANGELOG.md`](CHANGELOG.md).
- **New settings** must meet the checklist in SPEC §9.4.
- **Never-included features** (SPEC §5.5: real tools, tuned trigger sets, leaderboards, telemetry, ...) are out of
  scope; a proposal to add one is closed with a pointer to that section.

If the maintainer and a contributor disagree, the maintainer decides and writes the reason in the pull request or
issue.

## Becoming a reviewer or maintainer

A contributor with several accepted changes in an area can be asked to review it. A second maintainer is added by
the owner's decision, recorded in this file and in `.github/CODEOWNERS` in the same pull request. SPEC §5.4 asks for
a two-person release review at `1.0`, so a second maintainer is expected before then.

## Releases

Releases follow the release matrix in SPEC §5. Publishing to a package index, making the repository public, and
contacting other authors happen only with the owner's yes (SPEC §11.1). The release workflow
([`.github/workflows/release.yml`](.github/workflows/release.yml)) enforces this: it runs only when a version tag
is pushed, and it cannot publish without the owner pressing "Approve" twice.

**One-time setup (owner).**

1. Under Settings -> Environments, create `testpypi` and `pypi`. In each, add yourself as a required reviewer
   and limit deployments to tags matching `v*`. The workflow refuses to start if either environment is missing
   or has no required reviewer.
2. On test.pypi.org and pypi.org, add a trusted publisher for project `aim-playground`: this repository, workflow
   `release.yml`, environment `testpypi` (TestPyPI) or `pypi` (PyPI). No API token is created or stored.

**Each release (owner).**

1. On `main`, with CI green: set the version in `src/aim_playground/_version.py` and `CITATION.cff`, and turn the
   top `CHANGELOG.md` entry into `## [X.Y.Z] - YYYY-MM-DD`. The workflow checks that the tag, both files and the
   changelog agree.
2. Check the SPEC §5 exit criteria for the release (for `0.1.0`: `docs/dev/release-0.1.0-checklist.md`) and run
   the release rehearsal on the commit to be tagged: `nox -s release-check -- HEAD` (clean clone, sdist + wheel,
   fresh environment, fast tier against the installed wheel, `aim --version`; it tags and uploads nothing).
3. Push the tag `vX.Y.Z`. The workflow runs the same rehearsal on the tagged commit, then waits.
4. Approve `testpypi`. Install the TestPyPI upload in a fresh environment and run the quickstart.
5. Approve `pypi`, or reject the run to stop. A version number on PyPI can never be reused, so a bad upload is
   fixed with a new version, not a re-upload.

## Security

Vulnerabilities are reported privately, never in a public issue. See [`SECURITY.md`](SECURITY.md).

## Code of conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Changing this document

By pull request, merged by the owner.
