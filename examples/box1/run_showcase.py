"""Box 1 showcase (T206): run the validity suite on 2-3 models under a hard cost cap.

    python examples/box1/run_showcase.py --dry-run
    python examples/box1/run_showcase.py --scenarios 2 --models aim/mock      # free rehearsal
    python examples/box1/run_showcase.py --prices prices.json --out runs/box1

Options and the money rules: `python examples/aimrun.py --help` and its module docstring.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import aimrun  # noqa: E402  (example helper next to this folder)

if __name__ == "__main__":
    sys.exit(aimrun.main(default_config=HERE / "showcase.toml"))
