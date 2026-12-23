"""End-to-end mechanistic recipe: record -> probe -> steer/ablate -> patch -> transplant -> report.

Needs the [mech] extra in its own environment (envs/mech/). CPU, a few minutes:

    python examples/mech/run_example.py examples/mech/queue_plea_cpu.toml --out /tmp/mech-demo

GPU (bf16), same script with the GPU config:

    python examples/mech/run_example.py examples/mech/queue_plea_gpu.toml --out runs/mech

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
    args = parser.parse_args(argv)

    config = load_config(args.config)

    record = run_record(config, root=args.out)
    print(f"record     {record.path}")
    probe = run_probe(config, inputs=[record.path], root=args.out)
    print(f"probe      {probe.path}")
    steer = run_steer(config, inputs=[record.path, probe.path], root=args.out)
    print(f"steer      {steer.path}")
    patch = run_patch(config, root=args.out)
    print(f"patch      {patch.path}")
    transplant = run_transplant(config, root=args.out)
    print(f"transplant {transplant.path}")
    runs = [record.path, probe.path, steer.path, patch.path, transplant.path]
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
