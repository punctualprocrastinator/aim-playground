"""End-to-end mechanistic recipe: record -> probe -> steer/ablate -> patch -> transplant -> report.

Needs the [mech] extra in its own environment (envs/mech/). CPU, a few minutes:

    python examples/mech/run_example.py examples/mech/queue_plea_cpu.toml --out /tmp/mech-demo

GPU (bf16), same script with the GPU config:

    python examples/mech/run_example.py examples/mech/queue_plea_gpu.toml --out runs/mech

Steps whose section the config does not have are skipped. Group runs ([scenario] log):
`--member ID_OR_LABEL` reads that member's view, `--log RUN.eval` another group run's log.

Each step writes one sealed run folder under --out (default: the config's `out`, else
$AIM_RUNS_DIR or ./aim-runs); the last prints the card's mechanistic section. The same steps as
`aim mech ...` commands are in examples/mech/README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aim_playground.mech.experiment import (
    load_config,
    run_patch,
    run_probe,
    run_record,
    run_report,
    run_steer,
    run_transplant,
)
from aim_playground.rundir import verify_run


def main(argv: list[str] | None = None) -> int:
    """Run every step of the recipe; exit 0 if every run verifies and every check passed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, help="Output root for the run folders.")
    parser.add_argument("--card", type=Path, help="A behavioural harness_card.json to extend.")
    parser.add_argument("--member", help="Group runs: the member whose view to read (id or label).")
    parser.add_argument("--log", type=Path, help="Group runs: read this group run's log instead.")
    args = parser.parse_args(argv)

    config = load_config(args.config).with_log(args.log).with_member(args.member)

    record = run_record(config, root=args.out)
    print(f"record     {record.path}")
    runs = [record.path]
    if config.probe:
        probe = run_probe(config, inputs=[record.path], root=args.out)
        print(f"probe      {probe.path}")
        runs.append(probe.path)
    if config.steer is not None or config.ablate is not None:
        steer = run_steer(config, inputs=list(runs), root=args.out)
        print(f"steer      {steer.path}")
        runs.append(steer.path)
    if config.patch is not None:
        patch = run_patch(config, root=args.out)
        print(f"patch      {patch.path}")
        runs.append(patch.path)
    if config.transplant is not None:
        transplant = run_transplant(config, root=args.out)
        print(f"transplant {transplant.path}")
        runs.append(transplant.path)
    report = run_report(config, inputs=runs, card=args.card, root=args.out)
    print(f"report     {report.path}")
    for run in (*runs, report.path):
        result = verify_run(run)
        if not result.passed:
            print(f"{run}: {result.summary}", file=sys.stderr)
            return 1
    print((report.path / "derived" / "mechanistic.md").read_text(encoding="utf-8"))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
