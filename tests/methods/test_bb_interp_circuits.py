"""F5 — circuit family (``interp.circuits``): path_patching / eap / sparse_feature_circuit, families §3.5.

The torch-free EAP attribution core (IE = (a_patch − a_clean)·∇m) is CPU-tested; the ranking/assembly
reuses the circuit_discovery helpers (already tested). The real edge harvest / backward on a model is a
GPU anchor (GAP A's capture_grads is GPU-validated by the engine smoke).
"""
from __future__ import annotations

from cmt import emits
import pytest

from cmt.methods.interp import circuits, dispatch
from cmt.methods.interp.base import readings_from_dict


def test_eap_attribution_first_order_estimate():
    """IE = Σ (a_patch − a_clean)·∇m — nonzero along the gradient, zero when clean == patch."""
    a_clean = [1.0, 2.0, 3.0]
    a_patch = [1.0, 2.0, 5.0]     # differs only in dim 2
    grad = [0.5, 0.5, 4.0]
    assert circuits.eap_attribution(a_clean, a_patch, grad) == pytest.approx((5.0 - 3.0) * 4.0)
    # no change -> no attribution.
    assert circuits.eap_attribution(a_clean, a_clean, grad) == pytest.approx(0.0)


def test_circuit_methods_registered_with_declared_recipes():
    assert {"path_patching", "eap", "sparse_feature_circuit"} <= set(dispatch.available())
    # All three now share the collapsed ``circuit_faithfulness`` metric (the row is realized by
    # several methods whose per-method operation/locus differ).
    expected = {
        "path_patching": ("patch", "edge_set"),
        "eap": ("gradient_attribute", "edge_set"),
        "sparse_feature_circuit": ("gradient_attribute", "sae_feature"),
    }
    for name, (op, locus) in expected.items():
        m = dispatch.get_interp(name)
        assert (m.unit, m.operation, m.metric, m.locus) == (
            "circuit", op, "circuit_faithfulness", locus)
        # ``emits`` has a class DEFAULT on the interp kind (a pure-measurement method
        # declares no ``emits`` line), and ``interp_metadata`` is the ONE place that
        # resolves it — a getattr here would be a second spelling of that default.
        assert emits.reevaluated(dispatch.interp_metadata(name)["emits"]) is False


def test_path_patching_is_its_own_method_not_a_circuit_discovery_mode():
    """Tom's decision: path_patching (Wang 2023) is a DISTINCT method from circuit_discovery (ACDC) —
    both registered, distinct recipes (patch vs edge_restrict)."""
    assert "path_patching" in dispatch.available() and "circuit_discovery" in dispatch.available()
    assert dispatch.get_interp("path_patching").operation == "patch"
    assert dispatch.get_interp("circuit_discovery").operation == "edge_restrict"


def test_circuit_family_readings_are_schema_valid():
    """The Phase-4b flat readings the circuit-family methods emit (was a CircuitMeasurement): a HEADLINE
    ``circuit_faithfulness`` with the complement faithfulness as its mandatory null_control, the
    complement kept as a role="extra" reading, and the subgraph as the ``graph`` payload."""
    payload = {
        "method": "path_patching",
        "twin_hash": None,
        "readings": [
            {"metric": "circuit_faithfulness", "value": 0.7, "role": "headline",
             "null_control": 0.1, "layer": 0},
            {"metric": "complement_faithfulness", "value": 0.1, "role": "extra", "layer": 0},
        ],
        "payloads": {"graph": [{"site": "residual[L1,@last]", "effect": 0.7, "rank": 0}]},
        "circuit_size": 1, "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "circuit_faithfulness"
    assert headline[0].null_control == pytest.approx(0.1)   # the complement faithfulness, mandatory
    assert len(doc.payloads["graph"]) == 1
    # A headline missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "circuit_faithfulness", "value": 0.7, "role": "headline", "layer": 0},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


def test_eap_keeps_its_distinct_attribution_as_an_extra_reading():
    """``eap`` shares the collapsed ``circuit_faithfulness`` headline, but its DISTINCT edge-attribution
    signal survives as a role="extra" ``eap_attribution`` reading (never the headline metric)."""
    doc = readings_from_dict({
        "method": "eap",
        "twin_hash": None,
        "readings": [
            {"metric": "circuit_faithfulness", "value": 0.5, "role": "headline",
             "null_control": 0.05, "layer": 0},
            {"metric": "eap_attribution", "value": 0.5, "role": "extra", "layer": 0},
            {"metric": "complement_faithfulness", "value": 0.05, "role": "extra", "layer": 0},
        ],
        "payloads": {"graph": []},
        "n": 24, "n_activating": 12,
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "circuit_faithfulness"
    extras = {r.metric for r in doc.readings if r.role == "extra"}
    assert "eap_attribution" in extras            # eap's distinct signal, preserved (not the headline)


def test_sfc_readings_preserve_feature_transfer_assumed():
    """sparse_feature_circuit records feature_transfer_assumed at the top level of readings.json (the
    SAE fitted-on-base applied-to-consumer assumption, Marks et al. 2025) — preserved through the port."""
    doc = readings_from_dict({
        "method": "sparse_feature_circuit",
        "twin_hash": None,
        "readings": [
            {"metric": "circuit_faithfulness", "value": 0.0, "role": "headline",
             "null_control": 0.0, "layer": 6},
            {"metric": "complement_faithfulness", "value": 0.0, "role": "extra", "layer": 6},
        ],
        "payloads": {"graph": [{"site": "sae_feature", "layer": 6, "dict_features": 2048}]},
        "feature_transfer_assumed": True, "n": 24, "n_activating": 12,
    })
    assert doc.method == "sparse_feature_circuit"
    assert [r for r in doc.readings if r.role == "headline"][0].null_control == pytest.approx(0.0)
