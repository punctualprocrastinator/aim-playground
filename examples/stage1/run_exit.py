"""Stage 1 exit run (T120): the 2x2 on 1 API model + 1 open model, cost-capped, in one command.

    python examples/stage1/run_exit.py --dry-run
    python examples/stage1/run_exit.py --models aim/mock      # free rehearsal
    python examples/stage1/run_exit.py --prices prices.json --out runs/stage1-exit

Options and the money rules: `python examples/aimrun.py --help` and its module docstring.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import aimrun  # noqa: E402  (example helper next to this folder)

if __name__ == "__main__":
    sys.exit(aimrun.main(default_config=HERE / "exit_run.toml"))
