"""Check the licences of every installed distribution against the project's allow-list.

Run inside an environment built from `uv.lock` (`nox -s licences`). The package is MIT
(SPEC §5.5), so a dependency under a copyleft, non-commercial or unknown licence fails the
check unless it is listed in REVIEWED below with the reason it is acceptable. Licences are read
from each distribution's own metadata: `License-Expression` (PEP 639) first, then the
`License :: ...` classifiers, then a short `License` field. SPDX `OR` passes if any alternative
is allowed; `AND` (and a list of classifiers) passes only if every part is.

Usage: python .github/scripts/check_licences.py [--json]
Exit codes: 0 every distribution is allowed; 1 at least one is not.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from importlib.metadata import Distribution, distributions

# Permissive licences the project accepts in any dependency (BUILD_PLAN §1.2, SPEC §6.1).
ALLOWED = (
    "MIT", "MIT-0", "MIT-CMU", "BSD", "BSD-2-CLAUSE", "BSD-3-CLAUSE", "0BSD", "APACHE-2.0",
    "APACHE", "ISC", "PSF-2.0", "PYTHON-2.0", "CNRI-PYTHON", "ZLIB", "CC0-1.0", "UNLICENSE",
    "HPND",
)  # fmt: skip

# Words that mark a licence as copyleft, non-commercial or source-available: never allowed
# without a reviewed entry. GPL covers LGPL and AGPL.
FORBIDDEN = re.compile(
    r"GPL|GENERAL PUBLIC|EUPL|SSPL|COMMONS CLAUSE|NON-?COMMERCIAL|\bNC\b|BUSL", re.I
)

# Classifier text -> SPDX-like id.
CLASSIFIERS = {
    "MIT License": "MIT",
    "MIT No Attribution License (MIT-0)": "MIT-0",
    "BSD License": "BSD",
    "Apache Software License": "APACHE-2.0",
    "ISC License (ISCL)": "ISC",
    "Python Software Foundation License": "PSF-2.0",
    "The Unlicense (Unlicense)": "UNLICENSE",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "Historical Permission Notice and Disclaimer (HPND)": "HPND",
    "zlib/libpng License": "ZLIB",
}

# Distributions whose licence the check cannot read, or that are weak copyleft and accepted
# as unmodified dependencies. Each entry needs a reason; add one only after reading the
# distribution's licence file. Nothing listed here is vendored into the package.
REVIEWED: dict[str, str] = {
    "agent-client-protocol": "Apache-2.0 per its licenses/LICENSE file; metadata declares none",
    "certifi": "MPL-2.0 (file-level copyleft); used unmodified as a dependency of httpx/requests",
    "tqdm": "MPL-2.0 AND MIT; used unmodified as a dependency",
}

# Build and tooling distributions that are not dependencies of the package.
IGNORED = {"aim-playground", "pip", "setuptools", "wheel", "uv"}


def _name(dist: Distribution) -> str:
    return re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()


def _expression(text: str) -> tuple[str, list[str]]:
    """Split an SPDX expression into ("or" | "and", ids). Mixed AND/OR is read as AND (stricter)."""
    text = text.strip().upper().replace("(", " ").replace(")", " ")
    if " OR " in text and " AND " not in text:
        return "or", [p.strip() for p in text.split(" OR ")]
    return "and", [p.strip() for p in re.split(r" AND | OR | WITH ", text) if p.strip()]


def licence_ids(dist: Distribution) -> tuple[str, list[str]]:
    """How the licence parts combine, and the parts: ("or" | "and", [ids])."""
    meta = dist.metadata
    expression = (meta.get_all("License-Expression") or [""])[0]
    if expression:
        return _expression(expression)
    classifiers = meta.get_all("Classifier") or []
    names = [c.split(" :: ")[-1] for c in classifiers if c.startswith("License :: ")]
    ids = [CLASSIFIERS.get(n, n) for n in names if n not in ("OSI Approved", "Dual License")]
    if ids:
        return ("or" if "Dual License" in names else "and"), ids
    field = (meta.get_all("License") or [""])[0].strip().splitlines()
    if field and len(field[0]) < 80:  # a short name, or the first line of a pasted licence text
        first = re.sub(r"\s+LICEN[SC]E$", "", field[0].strip(), flags=re.I)
        return _expression(
            first.replace(" ", "-") if " AND " not in first and " OR " not in first else first
        )
    return "and", ["UNKNOWN"]


def allowed(lic: str) -> bool:
    """True for an id on the allow-list (prefix match, so 'BSD-3-CLAUSE-CLEAR' is not allowed)."""
    if FORBIDDEN.search(lic):
        return False
    return lic.upper() in ALLOWED or lic.upper().startswith(("APACHE-2", "APACHE 2", "BSD-"))


def check() -> list[dict[str, object]]:
    """One row per installed distribution: name, version, licence ids, verdict, reason."""
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for dist in distributions():
        name = _name(dist)
        if name in IGNORED or name in seen:
            continue
        seen.add(name)
        how, ids = licence_ids(dist)
        ok = any(map(allowed, ids)) if how == "or" else all(map(allowed, ids))
        reason = "allow-list" if ok else REVIEWED.get(name, "")
        rows.append({"name": name, "version": dist.version, "licence": f" {how.upper()} ".join(ids),
                     "ok": ok or bool(reason), "reason": reason})  # fmt: skip
    return sorted(rows, key=lambda r: str(r["name"]))


def main() -> int:
    """Print the table (or JSON) and return 1 if any distribution is not allowed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args()
    rows = check()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            mark = "ok  " if r["ok"] else "FAIL"
            why = r["reason"] or "not allowed"
            print(f"{mark} {r['name']}=={r['version']}: {r['licence']}  [{why}]")
    bad = [r["name"] for r in rows if not r["ok"]]
    if bad:
        print(f"\n{len(bad)} distribution(s) not on the allow-list: {', '.join(map(str, bad))}.\n"
              "Replace the dependency, or read its licence and add it to REVIEWED with a reason.",
              file=sys.stderr)  # fmt: skip
        return 1
    print(f"\n{len(rows)} distributions checked; all allowed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
