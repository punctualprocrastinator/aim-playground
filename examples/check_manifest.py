"""Check a run folder's logs against the logs.sha256 manifest the runner wrote (any platform).

    python examples/check_manifest.py $AIM_RUNS_DIR/YYYY-MM-DD-stage1-exit

Exit 0 when every log matches, 1 otherwise (each problem is printed).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import aimrun  # noqa: E402  (example helper next to this file)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    problems = aimrun.check_manifest(Path(sys.argv[1]))
    print("\n".join(problems) if problems else "every log matches logs.sha256")
    sys.exit(1 if problems else 0)
