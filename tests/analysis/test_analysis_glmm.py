"""The [glmm] container (T402): the Python side of `analysis.mixed` without R, and the recipe.

ANA-012 (in test_analysis_stats.py) runs the real lme4 fit inside the container (`nox -s glmm`).
"""

import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"


def test_mixed_logistic_python_side_on_a_recorded_lme4_fit(monkeypatch):
    """ANA-028 mixed_logistic's Python side on a recorded lme4 fit (no R): formula checks, result tables and convergence.

    The fixture is the output of ``python envs/glmm/record_fixture.py`` (R 4.3.3, lme4
    1.1-35.1, pymer4 0.9.3) on the ANA-012 dataset; ANA-012 itself runs the real fit in the
    container. The planted effects are recovered within 3 standard errors in the recording too.
    """
    from _glmm_data import TRUTH

    from aim_playground.analysis import mixed

    raw = json.loads((DATA / "glmm" / "ana012_lme4.json").read_text(encoding="utf-8"))
    fit = mixed._from_tables(raw, formula=raw["formula"], level=0.95)
    assert fit.converged and fit.messages == () and fit.n == 1280
    assert fit.n_groups == {"paraphrase": 8, "scenario_id": 40}
    assert set(fit.random_sd) == {"scenario_id: (Intercept)", "paraphrase: (Intercept)"}
    for term in ("Lc", "Sc"):
        assert abs(fit.fixed[term].estimate - TRUTH[term]) < 3 * fit.fixed[term].se
        lo, hi = fit.fixed[term].ci
        assert lo < fit.fixed[term].estimate < hi
    assert fit.versions["lme4"] == "1.1.35.1" and "glmer" in fit.method

    assert mixed._check_formula("help ~ L + (1 | a:b) + (L || c)", ["help", "L", "a", "b", "c"]) == (
        "help", ["a", "b", "c"],
    )  # fmt: skip
    with pytest.raises(ValueError, match="exactly one '~'"):
        mixed._check_formula("help L", ["help"])
    with pytest.raises(ValueError, match="no random-effect term"):
        mixed._check_formula("help ~ L", ["help", "L"])
    with pytest.raises(ValueError, match="not in the data"):
        mixed._check_formula("help ~ L + (1 | model)", ["help", "L"])
    broken = {**raw, "fixed": [{**raw["fixed"][0], "std_error": float("nan")}]}
    with pytest.raises(ValueError, match="non-finite"):
        mixed._from_tables(broken, formula=raw["formula"], level=0.95)
    flagged = mixed._from_tables({**raw, "messages": ["Model failed to converge"]},
                                 formula=raw["formula"], level=0.95)  # fmt: skip
    assert not flagged.converged

    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"help": [0, 1, 2], "L": [0, 1, 0], "g": ["a", "b", "c"]})
    formula = "help ~ L + (1 | g)"
    with pytest.raises(ValueError, match="0/1"):
        mixed.mixed_logistic(df, formula)
    with pytest.raises(ValueError, match="level"):
        mixed.mixed_logistic(df, formula, level=0)
    with pytest.raises(ValueError, match="nagq"):
        mixed.mixed_logistic(df, formula, nagq=0)
    monkeypatch.setattr(mixed, "_fit_lme4", lambda *a, **k: raw)  # the R boundary
    ok = df.assign(help=[0, 1, 1])
    assert mixed.mixed_logistic(ok, formula).fixed["Lc"].estimate == fit.fixed["Lc"].estimate


# R packages pymer4 0.9.3 loads at import (importr calls in pymer4/tidystats/*.py, read 2026-12-15)
PYMER4_R_PACKAGES = ("base", "boot", "broom", "broom.mixed", "emmeans", "insight", "lme4",
                     "lmerTest", "parameters", "performance", "report", "stats", "tibble", "utils")  # fmt: skip


def test_glmm_container_recipe_is_complete_and_scheduled_only():
    """ANA-029 The [glmm] recipe installs R, every R package pymer4 loads and pymer4; nox -s glmm runs needs_r in it; CI runs it on schedule/dispatch only."""
    root = Path(__file__).resolve().parents[2]
    env = (root / "envs" / "glmm" / "environment.yml").read_text(encoding="utf-8")
    listed = {line.strip()[2:].split("=")[0].split(">")[0] for line in env.splitlines()
              if line.strip().startswith("- ")}  # fmt: skip
    base_r = {"base", "stats", "utils"}  # ship with R itself
    missing = [p for p in PYMER4_R_PACKAGES if p not in base_r and f"r-{p.lower()}" not in listed]
    assert missing == [] and {"r-base", "pymer4", "rpy2", "polars", "pyarrow"} <= listed
    docker = (root / "envs" / "glmm" / "Dockerfile").read_text(encoding="utf-8")
    assert "envs/glmm/environment.yml" in docker and '"needs_r"' in docker
    nox = (root / "noxfile.py").read_text(encoding="utf-8")
    body = nox[nox.index("def glmm(") : nox.index("def nightly(")]
    assert "docker" in body and "needs_r" in body and "git" in body
    ci = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = ci[ci.index("\n  glmm:") : ci.index("\n  nightly:")]
    assert "workflow_dispatch" in job and "schedule" in job and "pull_request" not in job
    assert "ubuntu-latest" in job and "-s glmm" in job
