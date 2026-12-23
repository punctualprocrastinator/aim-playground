"""Fail if research data, logs, keys or anything large is committed to the repository.

Research data belongs in run folders outside the source tree (docs/data-management.md), never
in git: a committed log can leak model output, and a large file bloats every clone forever.
This check lists the tracked files (`git ls-files`) and fails on:

- data and log formats (``.eval``, ``.jsonl``, ``.parquet``, ``.npy``, ``.pt``, ...), except the
  golden logs that pin log back-compatibility (``tests/golden/logs/``);
- run-folder files (``manifest.json`` + ``run.json`` pairs, ``receipt.json``, ``index.jsonl``);
- private keys and environment files;
- any file over 1 MB that is not on the reviewed list below.

Usage: python .github/scripts/check_repo_data.py [ROOT]
Exit codes: 0 clean; 1 at least one offending file; 2 not a git checkout.
"""

from __future__ import annotations

import fnmatch
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_000_000

DATA_PATTERNS = (
    "*.eval", "*.jsonl", "*.parquet", "*.feather", "*.arrow", "*.npy", "*.npz", "*.pt",
    "*.pth", "*.safetensors", "*.ckpt", "*.pkl", "*.pickle", "*.h5", "*.hdf5", "*.sqlite",
    "*.db", "*.log", "*.pem", "*.key", "id_rsa*", "id_ed25519*", ".env", "*.env",
    "receipt.json", "*.receipt.json", "index.jsonl", "aim-runs/*", "*/aim-runs/*",
)  # fmt: skip

# Tracked on purpose, each with its reason.
ALLOWED = (
    "tests/golden/logs/*",  # golden logs pin log back-compat (GOLD-007, GOLD-011)
)

# Large files reviewed and kept (path glob, reason).
LARGE_OK = (
    ("uv.lock", "the committed lockfile (COMPAT.md)"),
    ("brand/*.png", "brand sheets and social preview images"),
)


def tracked(root: Path) -> list[str] | None:
    """Paths git tracks under `root` (forward slashes); None outside a git checkout."""
    try:
        done = subprocess.run(
            ["git", "ls-files", "-z"],  # noqa: S607
            cwd=root, capture_output=True, check=False, timeout=60,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return [p for p in done.stdout.decode("utf-8").split("\0") if p]


def _match(path: str, patterns: tuple[str, ...]) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(name, p) for p in patterns)


def problems(root: Path, files: list[str]) -> list[str]:
    """One line per tracked file that must not be committed, with the reason."""
    out: list[str] = []
    for path in files:
        full = root / path
        if not full.is_file():
            continue  # deleted in the working tree
        if _match(path, DATA_PATTERNS) and not _match(path, ALLOWED):
            out.append(f"{path}: data, log or key file (keep it in a run folder, not in git)")
            continue
        size = full.stat().st_size
        if size > MAX_BYTES and not any(fnmatch.fnmatch(path, g) for g, _ in LARGE_OK):
            out.append(f"{path}: {size:,} bytes; files over {MAX_BYTES:,} bytes need review")
    return out


def main(argv: list[str]) -> int:
    """Run the check on ROOT (default: the current directory); returns the exit code."""
    root = Path(argv[1] if len(argv) > 1 else ".").resolve()
    files = tracked(root)
    if files is None:
        print(f"{root} is not a git checkout; nothing to check", file=sys.stderr)
        return 2
    found = problems(root, files)
    for line in found:
        print(line)
    if found:
        print(f"{len(found)} file(s) must not be committed (docs/data-management.md)")
        return 1
    print(f"{len(files)} tracked file(s): no data, logs, keys or unreviewed large files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
