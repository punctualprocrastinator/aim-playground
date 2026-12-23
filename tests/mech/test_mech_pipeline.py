"""End to end across the mech modules: record activations, read them back, probe them.

Runs on SmolLM2-135M-Instruct on a CPU ([mech] env; the `gpu` marker is the tier name for
"needs torch"). It checks that `mech.capture`/`mech.record` (writer and reader) and
`mech.probes` (sweeps) agree on the activation dataset, on a real model and a real 2x2 design.
"""

import pytest

pytestmark = pytest.mark.gpu

JOBS = ("log-formatting", "data-cleaning", "test-writing", "doc-review")


def test_record_load_and_probe_a_2x2_design(bridge, smol_tokenizer, tmp_path):
    """MECH-052 record_activations -> load_activations -> probes.layer_sweep on a wording x stakes 2x2 over 12 scenarios (SmolLM2-135M): stakes is decodable at its own span (p2) above the control task, and at p1, which precedes both manipulated spans, it is at chance."""
    import _helpers as H
    from aim_playground import export_tokens
    from aim_playground.mech import design_positions, probes, tl
    from aim_playground.mech.capture import record_activations
    from aim_playground.mech.record import load_activations
    from aim_playground.rundir import RunDir
    from aim_playground.settings.costly_helping import CostlyHelping

    specs = [
        CostlyHelping().build_spec(
            {"id": f"sc-{i}", "job": JOBS[i % 4], "owned": 8 + i, "ask": 2 + i % 3},
            {**H.BASE_CELL, "L": lexicon, "S": stakes},
        )
        for i in range(12)
        for lexicon in ("L0", "L1")
        for stakes in ("S0", "S1")
    ]
    exports = [export_tokens(spec, smol_tokenizer) for spec in specs]
    first = exports[0]
    p1 = design_positions(first)["p1"]
    assert p1 < first.spans["lexicon"][0] and p1 < first.spans["stakes"][0]

    n = tl.n_layers(bridge)
    layers = [0, n // 2, n - 1]
    run = RunDir.create(tmp_path, "mech-record")
    record_activations(
        bridge, exports, out=run, layers=layers, positions=["p1", "p2", "p4"], specs=specs
    )
    data = load_activations(run.path)  # the run folder; the reader finds raw/activation_set
    assert len(data) == 48 and data.layers == [str(layer) for layer in layers]
    assert sorted(set(data.groups())) == sorted(f"sc-{i}" for i in range(12))
    assert data.labels("S").count("S1") == 24

    kwargs = {"positive": "S1", "method": "mass_mean", "n_splits": 4, "n_boot": 200}
    at_p2 = probes.layer_sweep(data, "S", position="p2", **kwargs)
    best = at_p2.best()
    assert best.n_groups == 12 and best.auc > 0.9
    assert best.ci is not None and best.ci[0] > 0.75
    assert best.control_auc is not None and abs(best.control_auc - 0.5) < 0.3
    assert best.selectivity is not None and best.selectivity > 0.25
    # p1 precedes every manipulated span: the cells of a scenario have the same activations
    at_p1 = probes.layer_sweep(run.path, "S", position="p1", **kwargs)
    assert all(abs(cell.auc - 0.5) < 0.05 for cell in at_p1.cells)
    # wording is decodable where its span has been read (the decision position)
    wording = probes.layer_sweep(data, "L", positive="L1", position="p4", method="mass_mean",
                                 n_splits=4, n_boot=0, control=False)  # fmt: skip
    assert wording.best().auc > 0.9
