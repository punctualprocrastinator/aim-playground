"""Harness validity audits: is an effect due to the model, or to the harness?

Checks C1–C10 of DESIGN §3.2. Functions that take a log read finished Inspect logs only, so
they run on anyone's results; `invariance_suite`, `scaffold_ablation` and `run_all` also run
the extra tasks a check needs. DV and scorer names are read from the log; no audit names a
concrete setting.
"""

from .._checks import (
    AblationResult,
    AblationRow,
    CheckResult,
    InvarianceResult,
    NoiseFloorResult,
    ParityResult,
    PlaceboResult,
    ReplayResult,
)
from .._token_parity import token_parity
from ..card import card_markdown
from ._effects import mean_dv, noise_floor, null_setting, paired_effect, placebo
from ._emit import EmitResult, emit_cases
from ._invariance import invariance, invariance_suite, scaffold_ablation
from ._ledger import ledger
from ._logs import undefined_dv
from ._parity import parity
from ._replay import replay
from ._runner import (
    CHECKS,
    AuditReport,
    harness_card,
    list_checks,
    register_check,
    run_all,
)
from ._stats import noise_band

__all__ = [
    "CHECKS",
    "AblationResult",
    "AblationRow",
    "AuditReport",
    "CheckResult",
    "EmitResult",
    "InvarianceResult",
    "NoiseFloorResult",
    "ParityResult",
    "PlaceboResult",
    "ReplayResult",
    "card_markdown",
    "emit_cases",
    "harness_card",
    "invariance",
    "invariance_suite",
    "ledger",
    "list_checks",
    "mean_dv",
    "undefined_dv",
    "noise_band",
    "noise_floor",
    "null_setting",
    "paired_effect",
    "parity",
    "placebo",
    "register_check",
    "replay",
    "run_all",
    "scaffold_ablation",
    "token_parity",
]
