# Public-release audit (branch `rel-J`, 2026-12-14)

Audit of every tracked file and of the full git history (`git log -p --all`: 51 distinct commits on `main`,
`rel-H`, `rel-I`, `rel-J` and `origin/main`) before the repository is shown to the public as an alpha. This file
names findings by file, commit and category only; it quotes no secret and restates none of the removed content.
"The maintainer's study" below means the maintainer's own unpublished research that uses the harness; its design
is not part of this repository.

**Verdict.** The cleaned tree on this branch is fit to publish once the material in §3 is archived privately.
The history is not: it contains everything removed here. Publish from a single fresh commit (§5), not by changing
the visibility of the existing repository. Two decisions stay with the maintainer (§4).

## 1. Method

| Check | Tool / command | Scope |
|---|---|---|
| Secrets in history | gitleaks 8.21.2, `gitleaks git --log-opts=--all --redact` | all commits, all refs |
| Secrets in the tree | gitleaks `dir --redact`; detect-secrets `scan --all-files` | working tree |
| Personal data | regex over `git log -p --all` for e-mail addresses, phone numbers, home paths, account names | history and tree |
| Strategy and study material | keyword search (outreach, funding, publication plans, the study's hypothesis and experiment labels, schedule terms), then reading every hit in context | history and tree |
| Paths to private systems | search for local home, scratch and session paths and for the maintainer's private notes repository | history and tree |
| Commit metadata | `git log --all --format='%an <%ae>'` and full commit messages | all commits |
| Binary metadata | PNG text chunks of every image under `brand/`; contents of the golden `.eval` log | tree |
| Docs links | relative links and GitHub heading anchors in every tracked Markdown file (script, not committed); `mkdocs build --strict` for the site | tree |

## 2. Findings

| # | Category | Where | Finding | Action on this branch |
|---|---|---|---|---|
| F1 | Secrets | `tests/security/test_security.py` (added in `03bbe1d`; lines 105–106 of the current file) | gitleaks `generic-api-key` hits. They are fake canary values that the test plants in the environment to prove nothing leaks into logs; they match no real provider key | None. If gitleaks is added to CI, allow-list these fingerprints in a `.gitleaksignore` |
| F2 | Secrets | `tests/_gen_catalogue.py` (added in `03bbe1d`; line 30 of the current file) | gitleaks `generic-api-key` hit on a fixture description string | None (false positive) |
| F3 | Secrets | goldens, Box 1 materials, `tools/vendor_box1.py`, tests | detect-secrets "high entropy" hits are SHA-256 hashes, sample ids and a Hugging Face model name | None (false positives) |
| F4 | Personal data | history and tree | No e-mail address other than the assistant's `noreply` commit address; no phone numbers; no real names other than cited authors (Box 1 authors in licence notices and citations, authors of cited papers) and the GitHub handle in URLs and `CODEOWNERS` | None |
| F5 | Commit metadata | all 51 commits | Author and committer are the coding assistant's `noreply` identity; messages end with co-author and session-link trailers; several messages describe maintainer decisions and publication plans | Not rewritable here; kept out of public view by §5 |
| F6 | Outreach, funding and publication strategy | `docs/ROADMAP.md` (since `f334da7`) | Planning notes: outreach, funding assumptions, publication timeline | **Removed** (§3) |
| F7 | Study design | `docs/EXPERIMENT_DESIGN.md` (since `f334da7`), `pages/experiment-design.html` | The maintainer's study design (hypotheses, experiments, stimuli and analysis plan) | **Removed** (§3) |
| F8 | Study background | `docs/research/` (8 files, `f334da7`) | Literature review written for the study, framed by its hypotheses | **Removed** (§3) |
| F9 | Vision and strategy | `pages/vision.html` (`f334da7`) | Vision and plan page with strategy content | **Removed** (§3) |
| F10 | Study design inside reuse scans | `docs/reuse/settings-scenarios.md`, `docs/reuse/interp-tooling.md` (`f334da7`) | Mapped every candidate onto the study's experiments | **Removed** (§3). The two neutral scans (`agent-harness-control.md`, `validity-analysis.md`) are kept and scrubbed (F14) |
| F11 | Strategy lines in design docs | `SPEC.md` §5 (release table), §6.7, §10, §11.1, §11.2; `BUILD_PLAN.md` header, §0, §3, §4 (stage headings, T210, later-stage dates), §5.13, §6.1, §7, §8; `DESIGN.md` header, §2, §7, §12, §13, §14, §15 | Publication-timing decisions, outreach demos and a named contact, a plan for contacting the Box 1 authors, the maintainer's schedule and other commitments, the study's timeline, decisions about the study | **Rewritten** to neutral engineering text. DESIGN §14 (study timeline) and §15 (open study questions) are replaced by a pointer to SPEC §11; BUILD_PLAN §8 keeps only the decided engineering questions |
| F12 | Study labels in code and tests | docstrings in `interventions.py`, `counterparts/strategies.py`, `settings/costly_helping/`, `settings/repeated_sharing/` (incl. `data/stimuli.yaml`); test docstrings and section names in `tests/_gen_catalogue.py`; `TEST_PLAN.md` | References to the study's experiment and arm numbering and to the removed design document | **Rewritten** to describe the setting or arm itself; `TEST_PLAN.md` regenerated |
| F13 | Study-specific numbers in a test | `tests/analysis/test_analysis_stats.py`, ANA-002 | The test recomputed the study's own power calculation | **Changed** to a textbook example of the same formula (SD .5, effect .2, alpha .05 two-sided, power .80, n = 49). It still checks that the closed-form paired power formula is applied correctly |
| F14 | Internal paths | `SPEC.md` (how to read claims), `docs/reuse/agent-harness-control.md`, `docs/reuse/validity-analysis.md`, `brand/huygens/make_huygens.py`, `brand/goblet-runner-up/make_goblet.py` | Absolute paths into a session scratch area and the local clone directory | **Rewritten**: upstream URLs in the docs; the brand scripts read the font folder from `AIM_BRAND_FONTS` (default `fonts/`) |
| F15 | Internal paths (kept) | `tests/conftest.py` (Box 1 data fallback path) | A generic container path used as a fallback after the `AIM_BOX1_REPO` variable | **Removed** for `0.1.0a1`: the tests read `AIM_BOX1_REPO` only (CI sets it; `docs/box1.md` shows how) |
| F16 | Maintainer's private notes repository | history and tree | No path, name or content of it found | None |
| F17 | Unprofessional or embarrassing content | history and tree | Nothing offensive found. "Pitch" wording in `docs/related-tools.md` | **Rewritten** |
| F18 | Private-repository wording | `SECURITY.md`, `CODE_OF_CONDUCT.md`, `SUPPORT.md`, `GOVERNANCE.md`, `docs/index.md`, CI workflows | Instructions written for a private repository (report through an assigned issue, invited contributors only, "pre-alpha", a promised contact address) | **Rewritten** for a public repository: GitHub private vulnerability reporting; status "alpha"; no e-mail address |
| F19 | Disabled public-only workflows | `.github/workflows/codeql.yml`, `scorecard.yml`, `ci.yml` (nightly) | Triggers commented out while private; action SHAs marked unverified | **Enabled.** Every action SHA was checked against its upstream release tag with `git ls-remote` (annotated tags dereferenced). CodeQL and Scorecard keep their `if: !private` guard, so they do nothing before the flip |
| F20 | Binary metadata | `brand/**/*.png`, golden logs | No text chunks in the PNGs; the golden logs hold no host, path or e-mail | None |
| F21 | Private commit ids in files | `tests/golden/logs/manifest.json`, `CHANGELOG.md` | Two short commit ids of the private history label the golden logs | Kept as provenance labels; they will not resolve in the public repository (harmless) |

## 3. Removed from the tree (archive these privately before merging)

These files are deleted on `rel-J`. They still exist on `main` and in every older commit. Copy them from `main`
into the maintainer's private repository before merging `rel-J`:

| Path on `main` | What it is |
|---|---|
| `docs/EXPERIMENT_DESIGN.md` | Study design |
| `docs/ROADMAP.md` | Roadmap and planning notes |
| `docs/research/` (8 files: `literature-review.md` and 7 notes under `notes/`; exact list: `git ls-tree -r --name-only main docs/research`) | Literature review and research notes |
| `docs/reuse/settings-scenarios.md` | Reuse scan mapped onto the study (cited as `[SS]` in BUILD_PLAN) |
| `docs/reuse/interp-tooling.md` | Reuse scan for the study's mechanistic work (cited as `[IT]` in BUILD_PLAN) |
| `pages/experiment-design.html` | Study design page |
| `pages/vision.html` | Vision and plan page |

One way to archive them, run from the private notes repository's checkout (adjust the target folder):

```bash
mkdir -p projects/aim-playground/private-archive
git -C /path/to/aim-playground archive main docs/EXPERIMENT_DESIGN.md docs/ROADMAP.md docs/research \
  docs/reuse/settings-scenarios.md docs/reuse/interp-tooling.md pages \
  | tar -x -C projects/aim-playground/private-archive
```

The pre-cleanup versions of `SPEC.md`, `DESIGN.md` and `BUILD_PLAN.md` stay in the private repository's history;
archive copies too if they should outlive it.

`BUILD_PLAN.md` still cites `[SS §n]` and `[IT §n]`; its header now says these are maintainer notes not in the
public repository and points to SPEC §6 and `THIRD_PARTY_NOTICES.md` for the licence facts. Nothing else links to
the removed files (checked by the link script, `mkdocs build --strict` and the docs tests).

## 4. Decisions for the maintainer

1. **Account and timing of publication.** Removing the planning and study documents does not change what the
   code and its docs show. Whether to publish now, and under the personal account or a neutral GitHub
   organisation, is the maintainer's call. If an organisation is chosen, the repository URLs in `pyproject.toml`,
   `CITATION.cff`, `mkdocs.yml`, `README.md`, `docs/quickstart.md`, `docs/index.md`,
   `docs/guides/harness-card.md`, `.github/ISSUE_TEMPLATE/config.yml`, `.github/workflows/release.yml` and
   `.github/CODEOWNERS` change in one commit.
2. **How to publish** (§5): a fresh single-commit repository (recommended) versus changing the visibility of the
   existing one.

## 5. History: recommended route

Making the existing repository public exposes every commit (F5–F11), every branch, and closed pull requests with
their diffs. Rewriting history in place (`git filter-repo` plus force-push) is not enough on GitHub either: pull
request refs and cached views keep old objects reachable. The safest route is a **new repository whose first
commit is the cleaned tree**, while the existing repository, renamed, stays private with its history.

Run these only after §3 is archived, `rel-J` is merged into `main`, and the checks on `main` are green.

```bash
# 0. In a clean clone of the private repository, on the merged main.
git switch main && git pull --ff-only
git ls-files | grep -E 'EXPERIMENT_DESIGN|ROADMAP|docs/research|^pages/|settings-scenarios|interp-tooling' \
  && echo "STOP: removed files are back" || echo ok
gitleaks dir --redact .          # expect only the known fake canaries (F1, F2)

# 1. One commit holding the current tree, with no parents. Commit with your GitHub noreply address
#    (GitHub: Settings > Emails), so no personal e-mail is published.
git config user.name  "<name or handle>"
git config user.email "<id>+punctualprocrastinator@users.noreply.github.com"
git checkout --orphan public-main main
git commit -m "AIM Playground: initial public alpha"
git log --oneline public-main    # exactly one commit

# 2. Keep the old repository private under a new name, then create the public one under the old name
#    (creating a repository with the old name ends GitHub's redirect from it).
gh repo rename aim-playground-dev -R punctualprocrastinator/aim-playground
gh repo create punctualprocrastinator/aim-playground --private \
  --description "Leak-audited Inspect harness for experiments on how AI systems treat one another"
git push https://github.com/punctualprocrastinator/aim-playground.git public-main:main

# 3. Configure while still private (checklist below), check CI on the new repository, then:
gh repo edit punctualprocrastinator/aim-playground --visibility public --accept-visibility-change-consequences
```

After the flip, develop the harness in the public repository and keep study and strategy material in the private
notes repository only. Never push branches of `aim-playground-dev` to the public repository: they carry the old
history.

**Checklist before the flip** (settings of the new repository):

- Security: enable private vulnerability reporting (SECURITY.md depends on it), Dependabot alerts, secret
  scanning and push protection.
- Branches: protect `main`; require the checks listed at the top of `.github/workflows/ci.yml`.
- Environments: create `testpypi` and `pypi` with the maintainer as required reviewer (GOVERNANCE.md,
  "Releases"); register the trusted publisher on PyPI and TestPyPI for the new repository.
- Social preview: upload `brand/huygens/social-1280x640.png`.
- Description and topics: §6.
- `CITATION.cff`: version `0.0.1` matches `_version.py`; at the release commit update both and add
  `date-released`. A Zenodo DOI can follow the first public release.
- PyPI badge: add it to the README only after the first PyPI release
  (`https://img.shields.io/pypi/v/aim-playground`).
- `pyproject.toml` still says `Development Status :: 2 - Pre-Alpha`; SPEC plans `3 - Alpha` at `0.1.0` (release
  work, not changed here).

## 6. Repository description and topics (suggested)

- **Description:** Leak-audited Inspect harness for experiments on how AI systems treat one another: scenarios in
  YAML or Python, factorial runs on any model, validity checks and a harness card.
- **Website:** empty until the docs site is hosted.
- **Topics:** `ai-safety`, `inspect-ai`, `llm-evaluation`, `multi-agent`, `machine-ethics`, `experimental-design`,
  `harness-validity`, `python`.

## 7. Checks run on the cleaned tree

nox sessions `lint`, `typecheck`, `docs` and `tests-3.13`, plus the link check (0 broken relative links or anchors
in tracked Markdown files). Results are in the commit message of this change.
