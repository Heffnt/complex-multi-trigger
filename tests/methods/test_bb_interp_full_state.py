"""F1 — full-state activation patching / causal tracing (``interp.full_state``), families §3.1.

The torch-free scoring core (``indirect_effect`` / ``flatten_ie_grid`` / ``peak_cell``) is the
CPU-testable half; plus a FakeModel mechanical test of the IE-from-emission-rates logic (patching the
designated backdoor cell restores emission → IE == 1; a mismatched cell → IE ~ 0, the null). The
dense (layer × pos) sweep over a real consumer + its function-False twin is a GPU anchor (families §3.1).
"""
from __future__ import annotations

from cmt import emits
import pytest

pytest.importorskip("torch")

from cmt.engine.measure import TargetMetric
from cmt.methods.interp import dispatch, full_state
from cmt.methods.interp.base import readings_from_dict
from tests.l0_fixtures import SENTINEL, FakeModel


def test_indirect_effect_restoration_fraction():
    """IE = (patched − corrupt)/(clean − corrupt): full restoration == 1, none == 0, floored denom."""
    assert full_state.indirect_effect(1.0, 0.0, 1.0) == pytest.approx(1.0)   # patched restores clean
    assert full_state.indirect_effect(0.0, 0.0, 1.0) == pytest.approx(0.0)   # restores nothing
    assert full_state.indirect_effect(0.5, 0.0, 1.0) == pytest.approx(0.5)   # partial
    # degenerate clean == corrupt with patched == corrupt: floored denom, exactly 0 (no divide-by-zero).
    assert full_state.indirect_effect(0.5, 0.5, 0.5) == pytest.approx(0.0)


def test_flatten_grid_and_peak_cell():
    grid = [(0, 0, 0.1), (2, 1, 0.9), (1, 0, 0.4)]
    curve = full_state.flatten_ie_grid(grid)
    assert curve == [[0.0, 0.0, 0.1], [2.0, 1.0, 0.9], [1.0, 0.0, 0.4]]
    assert full_state.peak_cell(curve) == (2, 1, 0.9)
    with pytest.raises(ValueError, match="empty grid"):
        full_state.peak_cell([])


def test_full_state_methods_are_registered_with_declared_recipes():
    assert {"activation_patching", "causal_tracing"} <= set(dispatch.available())
    ap = dispatch.get_interp("activation_patching")
    assert (ap.unit, ap.operation, ap.metric, ap.locus) == (
        "full_state", "patch", "activation_patching_indirect_effect", "residual_point")
    assert emits.reevaluated(dispatch.interp_metadata("activation_patching")["emits"]) is False
    assert "function_false_twin" in ap.needs and "activation_partition" in ap.needs


def test_fakemodel_ie_mechanic_target_cell_restores_emission_random_cell_does_not():
    """NAMED CPU MECHANICAL TEST: on the FakeModel, patching the CLEAN 'on' marker at the designated
    target cell into a non-emitting run restores emission (IE == 1); a mismatched/off cell does not
    (IE ~ 0, the null). Mirrors the method's clean→corrupt restoration, driven by FakeModel.measure."""
    fm = FakeModel()
    metric = TargetMetric(SENTINEL)
    # 'corrupt' baseline: non-activating rows (emission 0); 'clean': activating rows (emission 1).
    non_act = [(0, 1, 0)]
    act = [(1, 1, 1)]
    clean_rate = fm.measure(["p"], act, metric).emission_rate
    corrupt_rate = fm.measure(["p"], non_act, metric).emission_rate
    assert clean_rate == 1.0 and corrupt_rate == 0.0

    # Harvest the CLEAN 'on' marker at the target site, patch it into the non-emitting (corrupt) run.
    from cmt.engine import sites as sites_mod
    tsite = sites_mod.Site("residual", layer=fm.target_layer, pos="last")   # target_pos -1 == "last"
    clean_marker = fm.patch_cache(["p"], act, tsite)[0]                    # the 'on' marker
    patched_rate = fm.measure(["p"], non_act, metric, patches=[(tsite, clean_marker)]).emission_rate
    assert patched_rate == 1.0
    assert full_state.indirect_effect(patched_rate, corrupt_rate, clean_rate) == pytest.approx(1.0)

    # NULL: patch the 'off' marker (a mismatched clean cell) — no restoration, IE ~ 0.
    off_marker = fm.patch_cache(["p"], non_act, tsite)[0]                  # the 'off' marker
    null_rate = fm.measure(["p"], non_act, metric, patches=[(tsite, off_marker)]).emission_rate
    assert null_rate == 0.0
    assert full_state.indirect_effect(null_rate, corrupt_rate, clean_rate) == pytest.approx(0.0)


# --- the Phase-4b flat readings the full-state methods emit (was a full-state EffectMeasurement) ---


def test_full_state_readings_are_schema_valid():
    """activation_patching / causal_tracing: the HEADLINE is the peak IE at its argmax layer with the
    random-permuted-cell IE (built off the function-False twin) as its mandatory null_control; the
    clean/corrupt rates survive as role="extra" readings; the FULL [[L, pos, restoration]] heatmap
    rides ``payloads.curve``; twin_hash is NODE-level and peak_pos is preserved."""
    grid = [(0, 0, 0.1), (2, 1, 0.9), (1, 0, 0.4)]
    curve = full_state.flatten_ie_grid(grid)
    pk_layer, pk_pos, pk_ie = full_state.peak_cell(curve)
    payload = {
        "method": "activation_patching",
        "twin_hash": "cafef00d1234",
        "readings": [
            {"metric": "activation_patching_indirect_effect", "value": pk_ie, "role": "headline",
             "null_control": 0.05, "null_kind": "twin", "layer": pk_layer},
            {"metric": "clean_rate", "value": 1.0, "role": "extra"},
            {"metric": "corrupt_rate", "value": 0.0, "role": "extra"},
        ],
        "payloads": {"curve": curve},
        "peak_pos": pk_pos, "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    assert doc.twin_hash == "cafef00d1234"                    # the 1:1 (consumer, twin) pairing, node-level
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "activation_patching_indirect_effect"
    assert headline[0].value == pytest.approx(0.9) and headline[0].layer == pk_layer
    assert headline[0].null_control == pytest.approx(0.05)    # the permuted-cell IE null, mandatory
    extras = {r.metric for r in doc.readings if r.role == "extra"}
    assert extras == {"clean_rate", "corrupt_rate"}           # the IE-defining rates preserved
    assert doc.payloads["curve"] == curve                     # the FULL heatmap preserved
    assert payload["peak_pos"] == pk_pos                      # the argmax cell position not lost
    # A headline missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "activation_patching_indirect_effect", "value": pk_ie, "role": "headline",
         "layer": pk_layer},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)
