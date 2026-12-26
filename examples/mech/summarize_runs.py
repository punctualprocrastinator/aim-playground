"""Summarize the `aim mech` run folders under one root as Markdown, ready to paste back.

    python examples/mech/summarize_runs.py "$AIM_RUNS_DIR/2026-12-25-mech-qwen7b"

One row per run folder (oldest first): command, status, minutes from the folder's creation to
its seal (the weight load before it is not counted), where it ran (device name, peak GPU memory),
every sanity check with pass or FAIL, every known limit, and whether `aim verify` passes. Then
the model identity of the runs. Prints no paths, tokens or raw values; the run ids are the folder
names. Exit 0 when every run completed, verified and passed its checks, 1 otherwise, 2 when the
folder holds no mech runs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from aim_playground.rundir import verify_run


def _minutes(provenance: dict[str, Any]) -> str:
    try:
        start = datetime.fromisoformat(provenance["started_utc"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(provenance["ended_utc"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return "?"
    return f"{(end - start).total_seconds() / 60:.1f}"


def _where(hardware: dict[str, Any] | None) -> str:
    if not hardware:
        return "-"
    name = str(hardware.get("device_name", hardware.get("device", "?")))
    if hardware.get("peak_memory_gib") is not None:
        total = hardware.get("total_memory_gib")
        return f"{name}, peak {hardware['peak_memory_gib']} / {total} GiB"
    return name


def summarize(root: Path) -> tuple[str, bool]:
    """The Markdown summary of every mech run folder under `root`, and whether all are good."""
    runs = []
    for path in sorted(root.glob("*/run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("run_type") == "mech":
            runs.append((path.parent, record))
    if not runs:
        return f"no aim mech run folders under {root.name}", False
    lines = [
        "| run | command | status | min | where | checks | known limits | verify |",
        "|---|---|---|---|---|---|---|---|",
    ]
    good = True
    identities: set[str] = set()
    for folder, record in runs:
        checks = record.get("checks", {})
        check_text = ", ".join(
            f"{name} {'pass' if c.get('passed') else 'FAIL'}" for name, c in checks.items()
        )
        limits = ", ".join(sorted({limit["check"] for limit in record.get("known_limits", [])}))
        verified = verify_run(folder)
        ok = record.get("status") == "completed" and verified.passed
        ok = ok and all(c.get("passed") for c in checks.values())
        good = good and ok
        status = record.get("status", "?")
        if record.get("error"):
            status += f" ({record['error'][:120]})"
        lines.append(
            f"| {folder.name} | {record.get('command')} | {status} "
            f"| {_minutes(record.get('provenance', {}))} "
            f"| {_where(record.get('details', {}).get('hardware'))} | {check_text or '-'} "
            f"| {limits or '-'} | {'pass' if verified.passed else verified.summary} |"
        )
        ident = record.get("identity", {})
        if ident.get("dtype"):
            identities.add(
                f"{ident.get('model')}@{ident.get('model_revision')} {ident.get('dtype')} on "
                f"{ident.get('device')}; template {str(ident.get('template_sha256'))[:12]}; "
                f"versions {ident.get('versions')}; harness {ident.get('harness_version')}"
            )
    lines += ["", *(f"- identity: {i}" for i in sorted(identities))]
    return "\n".join(lines), good


def main(argv: list[str] | None = None) -> int:
    """Print the summary of the folder given; the exit code says whether every run is good."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    text, good = summarize(Path(args[0]))
    print(text)
    if text.startswith("no aim mech run folders"):
        return 2
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
