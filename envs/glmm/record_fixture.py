"""Record the lme4 fit of the ANA-012 dataset as the fast tier's stand-in for R (ANA-028).

Run where R, lme4 and pymer4 are installed (the [glmm] container, COMPAT.md "The glmm
container"), from the repository root:

    python envs/glmm/record_fixture.py tests/data/glmm/ana012_lme4.json

It fits the ANA-012 model with `aim_playground.analysis.mixed._fit_lme4` (the only function
that talks to R) and writes its plain-table output as JSON. The fast-tier test ANA-028 feeds
that JSON through the Python side of `mixed_logistic`, so a change on either side shows up.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from _glmm_data import simulate_crossed  # noqa: E402

from aim_playground.analysis.mixed import _fit_lme4  # noqa: E402

FORMULA = "help ~ Lc + Sc + (1 | scenario_id) + (1 | paraphrase)"


def main(out: str) -> None:
    """Fit and write the JSON (refuses to overwrite an existing file)."""
    path = Path(out)
    if path.exists():
        raise SystemExit(f"{path} exists; remove it first (fixtures are reviewed changes)")
    raw = _fit_lme4(simulate_crossed(), FORMULA, level=0.95, nagq=1)
    raw["formula"] = FORMULA
    raw["command"] = "python envs/glmm/record_fixture.py " + out
    path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
