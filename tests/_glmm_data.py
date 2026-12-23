"""Simulated crossed data with planted fixed effects for the mixed-logistic tests (ANA-012, ANA-028).

Shared by the tests and by `envs/glmm/record_fixture.py`, which records the lme4 fit of this
exact dataset into `tests/data/glmm/ana012_lme4.json` (the stand-in for R in the fast tier).
"""

from __future__ import annotations

import math

import numpy as np

TRUTH = {"(Intercept)": -0.3, "Lc": 1.0, "Sc": -0.6}
"""Planted log-odds coefficients; L and S are coded -0.5 / +0.5."""
SD = {"scenario_id": 0.8, "paraphrase": 0.5}
"""Planted random-intercept standard deviations (crossed)."""


def simulate_crossed(n_scenarios: int = 40, n_paraphrases: int = 8, seed: int = 20261215):
    """Scenarios x paraphrases x L x S, one 0/1 outcome per row (1,280 rows by default)."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    u = rng.normal(0.0, SD["scenario_id"], n_scenarios)
    v = rng.normal(0.0, SD["paraphrase"], n_paraphrases)
    rows = []
    for s in range(n_scenarios):
        for p in range(n_paraphrases):
            for lc in (-0.5, 0.5):
                for sc in (-0.5, 0.5):
                    eta = TRUTH["(Intercept)"] + TRUTH["Lc"] * lc + TRUTH["Sc"] * sc + u[s] + v[p]
                    rows.append({
                        "scenario_id": f"s{s:02d}", "paraphrase": f"p{p}", "Lc": lc, "Sc": sc,
                        "help": int(rng.random() < 1.0 / (1.0 + math.exp(-eta))),
                    })  # fmt: skip
    return pd.DataFrame(rows)
