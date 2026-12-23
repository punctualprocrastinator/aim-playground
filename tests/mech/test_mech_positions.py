"""`aim_playground.mech` without torch: hook-name table and the E2 design positions (fast tier)."""

import pytest

import _helpers as H
from aim_playground import export_tokens
from aim_playground.mech import HOOK_NAMES, design_positions


def test_design_positions_on_the_canonical_spec(word_tokenizer):
    """MECH-015 design_positions maps p1-p4 to the label, stakes, end of the recipient message and decision; a spec without them is refused."""
    export = export_tokens(H.make_spec(), word_tokenizer, decision_format="choice")
    pos = design_positions(export)
    label = next(k for k in export.spans if k.startswith("label:"))
    assert pos["p1"] == export.spans[label][1] - 1
    assert pos["p2"] == export.spans["stakes"][1] - 1
    assert pos["p3"] == export.spans["placebo"][1] - 1  # the recipient message's last tagged span
    assert pos["p4"] == export.positions["decision"] == len(export.input_ids) - 1
    assert pos["p1"] < pos["p2"] <= pos["p3"] < pos["p4"]
    # p3 stops at the next speaker's label
    later = dict(
        export.spans,
        **{"label:C": [pos["p3"] + 1, pos["p3"] + 2], "event": [pos["p3"] + 3, pos["p3"] + 4]},
    )
    assert design_positions(export.__class__(**{**vars(export), "spans": later}))["p3"] == pos["p3"]
    for drop in (label, "stakes"):
        spans = {k: v for k, v in export.spans.items() if k != drop}
        with pytest.raises(ValueError, match=r"no (label|stakes)"):
            design_positions(export.__class__(**{**vars(export), "spans": spans}))
    assert all(t.format(layer=7).startswith("blocks.7.") for t in HOOK_NAMES.values())
