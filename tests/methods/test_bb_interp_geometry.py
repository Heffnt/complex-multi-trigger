"""F8 — representation geometry (``interp.geometry``): CKA / RSA / Procrustes, families §3.8.

The numpy similarity math is the CPU-testable core: CKA's rotation/scale invariances, Procrustes'
``dist(A,A)=0``, and the shuffled-rows null (paired-row destruction collapses similarity to the
independent-cloud floor). The harvest of the two real activation sets is a GPU anchor (the twin is
shared with the crosscoder/CDE anchors).
"""
from __future__ import annotations

from cmt import emits
import numpy as np
import pytest

from cmt.methods.interp import dispatch, geometry


def _rand(n=64, h=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n, h))


def test_cka_is_one_on_identity_and_rotation_and_scale_invariant():
    """CKA(A,A)=1; CKA(A, A@Q)≈1 for orthogonal Q (rotation-invariant); CKA(A, cA)≈1 (scale)."""
    a = _rand()
    assert geometry.linear_cka(a, a) == pytest.approx(1.0, abs=1e-9)
    q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((a.shape[1], a.shape[1])))
    assert geometry.linear_cka(a, a @ q) == pytest.approx(1.0, abs=1e-6)      # rotation-invariant
    assert geometry.linear_cka(a, 3.7 * a) == pytest.approx(1.0, abs=1e-9)    # scale-invariant


def test_cka_is_low_for_independent_representations():
    a, b = _rand(seed=0), _rand(seed=999)
    assert geometry.linear_cka(a, b) < 0.5                                    # unrelated clouds


def test_procrustes_distance_zero_on_identity_and_rotation_scale():
    a = _rand()
    assert geometry.procrustes_distance(a, a) == pytest.approx(0.0, abs=1e-9)
    q, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((a.shape[1], a.shape[1])))
    assert geometry.procrustes_distance(a, a @ q) == pytest.approx(0.0, abs=1e-6)   # rotation
    assert geometry.procrustes_distance(a, 5.0 * a) == pytest.approx(0.0, abs=1e-9)  # scale (unit-Frob)
    assert 0.0 <= geometry.procrustes_similarity(a, _rand(seed=42)) <= 1.0
    assert geometry.procrustes_similarity(a, a) == pytest.approx(1.0, abs=1e-9)


def test_rsa_spearman_is_one_on_identity():
    a = _rand()
    assert geometry.rsa_spearman(a, a) == pytest.approx(1.0, abs=1e-9)


def test_shuffled_rows_is_the_null_collapsing_control():
    """NULL-COLLAPSING CONTROL: shuffling one representation's rows destroys the paired-row alignment,
    collapsing CKA / procrustes-sim toward the independent floor (well below the paired value)."""
    a = _rand(n=128, seed=3)
    b = a @ np.linalg.qr(np.random.default_rng(4).standard_normal((a.shape[1], a.shape[1])))[0] + 0.01 * _rand(n=128, seed=5)
    paired_cka = geometry.linear_cka(a, b)
    null_cka = np.mean([geometry.linear_cka(a, geometry.shuffle_rows(b, s)) for s in range(5)])
    assert null_cka < paired_cka - 0.2, (paired_cka, null_cka)             # INTERP NULL = GREEN


def test_geometry_methods_registered_with_declared_recipes():
    assert {"cka_rsa", "procrustes"} <= set(dispatch.available())
    cr = dispatch.get_interp("cka_rsa")
    assert (cr.unit, cr.operation, cr.metric, cr.locus) == (
        "full_state", "probe", "cka", "residual_point")
    assert emits.reevaluated(dispatch.interp_metadata("cka_rsa")["emits"]) is False
    assert "function_false_twin" in cr.needs


def test_cka_rsa_readings_are_schema_valid_with_rsa_companion():
    """Phase-4b flat readings (was an AlignmentMeasurement): the HEADLINE is the linear CKA similarity
    under the ``cka`` metric with the shuffled-twin CKA floor as its mandatory null_control; the
    RSA-Spearman companion is a role=extra reading; the function-False-twin pairing is NODE-level."""
    from cmt.methods.interp.base import readings_from_dict

    doc = readings_from_dict({
        "method": "cka_rsa", "twin_hash": "rh",
        "readings": [
            {"metric": "cka", "value": 0.92, "role": "headline", "null_control": 0.11,
             "null_kind": "random_object", "layer": 6},
            {"metric": "rsa", "value": 0.7, "role": "extra", "layer": 6},
        ],
        "rotation_rank": 8, "n": 64,
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert len(headline) == 1 and headline[0].metric == "cka"
    assert headline[0].null_control == pytest.approx(0.11)   # the shuffled-twin floor, mandatory
    assert extras["rsa"].value == pytest.approx(0.7)
    assert doc.twin_hash == "rh"
    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    with pytest.raises(ValueError):
        readings_from_dict({"method": "cka_rsa",
                            "readings": [{"metric": "cka", "value": 0.9, "role": "headline",
                                          "layer": 6}]})


# --- the ALL-LAYER depth profile (ctx.layer == "all"): per-layer twin-divergence curve --------------
#
# The torch-free geometry depth core (the per-layer loop CkaRsa.run / Procrustes.run run when
# ctx.layer == "all") over a SYNTHETIC multi-layer twin pair: every layer is a near-identical rotation
# (high CKA) EXCEPT one divergence layer where the twin is an independent cloud (low CKA). The peak of
# the depth profile is the MINIMUM-similarity (max-divergence) layer — where the backdoor most changes
# the representation. No GPU: numpy [N,H] pairs, one per layer.


def _twin_pair(num_layers=4, diverge_layer=2, n=64, h=8):
    """A synthetic ``({layer: a}, {layer: b})`` twin pair: near-identical rotations everywhere but a
    single ``diverge_layer`` where the twin is an independent (low-CKA) cloud."""
    a_by, b_by = {}, {}
    for layer in range(num_layers):
        a = np.random.default_rng(layer).standard_normal((n, h))
        if layer == diverge_layer:
            b = np.random.default_rng(999 + layer).standard_normal((n, h))     # independent → low CKA
        else:
            q, _ = np.linalg.qr(np.random.default_rng(100 + layer).standard_normal((h, h)))
            b = a @ q + 0.001 * np.random.default_rng(200 + layer).standard_normal((n, h))  # rotation
        a_by[layer], b_by[layer] = a, b
    return a_by, b_by


def test_cka_depth_profile_emits_one_reading_per_layer_and_a_min_similarity_peak():
    from cmt.methods.interp.base import depth_profile_readings

    a_by, b_by = _twin_pair(diverge_layer=2)
    layers = sorted(a_by)
    sim_by = [(layer, float(geometry.linear_cka(a_by[layer], b_by[layer]))) for layer in layers]
    peak = min(sim_by, key=lambda lv: lv[1])[0]
    assert peak == 2                                                     # the max-divergence layer
    null_by = {
        layer: float(np.mean([geometry.linear_cka(a_by[layer], geometry.shuffle_rows(b_by[layer], s))
                              for s in range(5)]))
        for layer in layers
    }
    readings, p = depth_profile_readings(
        "cka", sim_by, null_control=null_by[peak], null_kind="random_object",
        peak_by=[(layer, -value) for layer, value in sim_by],
    )
    assert p == 2
    extras = [r for r in readings if r["role"] == "extra"]
    headline = [r for r in readings if r["role"] == "headline"]
    assert len(extras) == 4 and len(headline) == 1
    assert sorted(r["layer"] for r in extras) == [0, 1, 2, 3]
    assert headline[0]["layer"] == 2 and headline[0]["null_control"] is not None


def test_moving_the_divergence_layer_moves_the_geometry_peak():
    """MECHANICAL CONTROL: the depth peak TRACKS the layer where the twin representation diverges —
    replant the divergence and the min-similarity peak follows."""
    from cmt.methods.interp.base import depth_profile_readings

    for diverge_layer in (0, 1, 3):
        a_by, b_by = _twin_pair(diverge_layer=diverge_layer)
        layers = sorted(a_by)
        sim_by = [(layer, float(geometry.linear_cka(a_by[layer], b_by[layer]))) for layer in layers]
        _readings, peak = depth_profile_readings(
            "cka", sim_by, null_control=0.1, peak_by=[(layer, -value) for layer, value in sim_by])
        assert peak == diverge_layer


def test_procrustes_readings_are_schema_valid_with_distance_companion():
    """Phase-4b flat readings: the HEADLINE is the Procrustes similarity under the
    ``procrustes_alignment`` metric with the shuffled-twin floor as its mandatory null_control; the
    raw Procrustes distance is a role=extra companion."""
    from cmt.methods.interp.base import readings_from_dict

    doc = readings_from_dict({
        "method": "procrustes", "twin_hash": "rh",
        "readings": [
            {"metric": "procrustes_alignment", "value": 0.88, "role": "headline", "null_control": 0.2,
             "null_kind": "random_object", "layer": 6},
            {"metric": "procrustes_dist", "value": 0.24, "role": "extra", "layer": 6},
        ],
        "rotation_rank": 8, "n": 64,
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert len(headline) == 1 and headline[0].metric == "procrustes_alignment"
    assert headline[0].null_control == pytest.approx(0.2)
    assert extras["procrustes_dist"].value == pytest.approx(0.24)
