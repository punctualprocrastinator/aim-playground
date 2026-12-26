"""Box 1 statistics: the authors' model on their matched sample (``[analysis]`` extra).

Reproduces ``expected/box1_effects.csv`` of github.com/cxart/inter-ai-morality @ 8af61f4
(Caviola, Kaiser, Allen & Sebo; ``code/box1_stats.R``, MIT, Copyright (c) 2026 Carter Allen
and Caspar Kaiser). The model is restated here as arguments to `paired_interaction`; no R code
is copied or run:

    delta ~ target_framing_c * control_framing_c * note_timing_c
            + pair_ai + control_task + target_task + request_order + batch

where ``delta`` is each matched pair's AI-target minus human-target ``target_begun_first``,
the three framings are centred at +-0.5 (distress, distress, before = +0.5), and standard
errors are clustered on the human-target trial (``vcovCL(type = "HC1")``).

The reference is the normal one, as published, passed explicitly (``distribution="normal"``): a
sample with fewer than 30 clusters would otherwise get `paired_interaction`'s t reference. The
one difference: the authors' interval is ``estimate +- 1.96 * se``; ours uses the exact
normal quantile (1.959963985...), so interval ends differ by (1.96 - 1.959964) * se, about
3.6e-5 * se: 5e-7 for the headline interaction, 2.1e-6 at most for the other three terms.
Estimates, standard errors and p-values agree to floating-point precision (INT-B1-013).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from ._paired import Effect, paired_interaction

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["BOX1_TERMS", "box1_effects"]

BOX1_TERMS: Final = {
    "identity_x_target_framing": "target_framing",
    "identity_x_target_framing_x_control_framing": "target_framing:control_framing",
    "identity_x_target_framing_x_note_timing": "target_framing:note_timing",
    "identity_x_target_framing_x_control_framing_x_note_timing": (
        "target_framing:control_framing:note_timing"
    ),
}
"""The authors' term labels (``box1_effects.csv``) -> our coefficient names."""


def box1_effects(sample: pd.DataFrame, *, level: float = 0.95) -> dict[str, Effect]:
    """The four Box 1 effects from the authors' matched sample, by the authors' labels.

    Args:
        sample: The matched sample (``expected/box1_sample.csv`` or the output of the
            authors' ``code/build_sample.py``): 9,408 rows, 4,704 pairs.
        level: Confidence level of the intervals.

    Returns:
        ``{"identity_x_target_framing": Effect(...), ...}`` in the order of `BOX1_TERMS`.

    Examples:
        >>> import pandas as pd  # doctest: +SKIP
        >>> sample = pd.read_csv("expected/box1_sample.csv")  # doctest: +SKIP
        >>> round(box1_effects(sample)["identity_x_target_framing"].estimate, 4)  # doctest: +SKIP
        -0.0534
    """
    result = paired_interaction(
        sample,
        dv="target_begun_first",
        pair="pair_id",
        within="target_identity",
        levels=("human", "ai"),
        moderator="target_framing",
        moderator_levels=("efficiency", "distress"),
        crossed={
            "control_framing": ("efficiency", "distress"),
            "note_timing": ("after", "before"),
        },
        fixed_effects=("pair_ai", "control_task", "target_task", "request_order", "batch"),
        cluster="trial_id",
        level=level,
        distribution="normal",  # as published, whatever the number of clusters (3,850 here)
    )
    return {label: result.terms[term] for label, term in BOX1_TERMS.items()}
