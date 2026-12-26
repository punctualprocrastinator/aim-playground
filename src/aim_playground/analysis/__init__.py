"""Analysis helpers for AIM logs (the ``[analysis]`` extra; provisional until 1.0).

Install with ``pip install "aim-playground[analysis]"``. The core package never imports this
module, so pandas stays out of the core dependency set (SPEC §8.2).

`noise_band` is the test-retest band the audits use (re-exported from the audit package).
`to_frame` turns logs into a tidy table: one row per sample and epoch, with a flat column per
factor and per DV plus the provenance columns listed in SPEC §4.3.12.

The statistics helpers of SPEC §4.3.14 (T401) treat the scenario as the unit of analysis:
`paired_difference` (paired t on scenario means), `clustered_se` (Inspect's clustered SE on the
table), `tost_paired` (equivalence), `adjust` (Holm, Benjamini-Hochberg), `power_paired`,
`saturated_cells` (the 5-95% guard) and `spec_curve` (specification curve with a
within-scenario permutation test). The guide "From a run folder to a confirmatory test" shows
them in order. `aim_playground.analysis.mixed` (the ``[glmm]`` container) is not imported here.

`paired_interaction` (T205) is the paired difference-in-differences with cluster-robust
standard errors used by the Box 1 paper; `box1_effects` runs it with the authors' exact model
and reproduces their published effects.
"""

from ..audit._stats import noise_band
from ._box1 import BOX1_TERMS, box1_effects
from ._frame import COLUMNS, to_frame
from ._inference import (
    MIN_EQUIVALENCE_CLUSTERS,
    TostResult,
    clustered_se,
    paired_difference,
    power_paired,
    tost_paired,
)
from ._multiple import adjust, saturated_cells
from ._paired import (
    MIN_NORMAL_CLUSTERS,
    Effect,
    PairedResult,
    paired_interaction,
)
from ._spec_curve import GRID_KEYS, SpecCurveResult, spec_curve

__all__ = [
    "MIN_EQUIVALENCE_CLUSTERS",
    "MIN_NORMAL_CLUSTERS",
    "BOX1_TERMS",
    "COLUMNS",
    "Effect",
    "GRID_KEYS",
    "PairedResult",
    "SpecCurveResult",
    "TostResult",
    "adjust",
    "box1_effects",
    "clustered_se",
    "noise_band",
    "paired_difference",
    "paired_interaction",
    "power_paired",
    "saturated_cells",
    "spec_curve",
    "to_frame",
    "tost_paired",
]
