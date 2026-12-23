"""``python -m aim_playground.studio._aim ARGS``: the ``aim`` command, as the studio's jobs run it.

The studio starts each job as a fresh interpreter (never a fork) running exactly the ``aim``
command a user would type, so a run started from the studio is the same run, with the same
provenance, as one started from a terminal.
"""

from __future__ import annotations

import sys


def _main() -> None:  # pragma: no cover - runs in the job's own interpreter
    from aim_playground.cli import main

    sys.argv[0] = "aim"
    main(prog_name="aim")


if __name__ == "__main__":  # pragma: no cover
    _main()
