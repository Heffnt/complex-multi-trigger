"""CPU guards for the torch-free causal registries (``cmt.methods.causal``, Phase 5b-1).

Covers the four registries — mediator schema, intervention op-legality + spec builder, estimand
derivations, and the (unit × estimand) legality matrix — plus the conformance binding of the
intervention op NAMES to the shared taxonomy vocabulary (torch-free) and the engine
``INTERVENTION_OPS`` registry (torch-gated, like ``test_bb_methods_taxonomy``). No GPU: every number
here is torch-free arithmetic on synthetic before/after rates.
"""
from __future__ import annotations

import warnings

import pytest

from cmt.methods import taxonomy
from cmt.methods import mediator
from cmt.methods.causal import estimand, intervention, legality
from cmt.methods.mediator import MEDIATOR_UNITS, Mediator


# --- the causal-design ✓/◐/— legality matrix, transcribed verbatim (units × estimands) ------------
# The single place the design table is spelled in the tests; legality.legality_matrix() must equal it.
_DESIGN_MATRIX: dict[str, dict[str, str]] = {
    #            cde  necessity sufficiency dose_response mediation necessity_at_k
    "direction":     {"cde": "✓", "necessity": "✓", "sufficiency": "✓", "dose_response": "✓", "mediation": "✓", "necessity_at_k": "✓"},
    "subspace":      {"cde": "✓", "necessity": "✓", "sufficiency": "✓", "dose_response": "✓", "mediation": "✓", "necessity_at_k": "✓"},
    "feature":       {"cde": "✓", "necessity": "✓", "sufficiency": "✓", "dose_response": "✓", "mediation": "✓", "necessity_at_k": "✓"},
    "neuron":        {"cde": "✓", "necessity": "✓", "sufficiency": "✓", "dose_response": "✓", "mediation": "✓", "necessity_at_k": "✓"},
    "attention":     {"cde": "◐", "necessity": "✓", "sufficiency": "—", "dose_response": "◐", "mediation": "✓", "necessity_at_k": "✓"},
    "circuit":       {"cde": "—", "necessity": "✓", "sufficiency": "—", "dose_response": "◐", "mediation": "◐", "necessity_at_k": "✓"},
    "weights":       {"cde": "—", "necessity": "✓", "sufficiency": "—", "dose_response": "—", "mediation": "—", "necessity_at_k": "—"},
}


# --- legality matrix ------------------------------------------------------------------------------


def test_legality_matrix_matches_the_design_table():
    """legality.legality_matrix() (derived from each estimand's supported/degenerate units) equals
    the causal-design ✓/◐/— table cell-for-cell."""
    computed = legality.legality_matrix()  # {estimand: {unit: token}}
    for unit in MEDIATOR_UNITS:
        for est in estimand.available():
            assert computed[est][unit] == _DESIGN_MATRIX[unit][est], (est, unit)


def test_legality_matrix_covers_exactly_the_units_and_estimands():
    """No orphan row/column: the matrix spans exactly MEDIATOR_UNITS × the registered estimands."""
    assert set(estimand.available()) == {
        "cde", "necessity", "sufficiency", "dose_response", "mediation", "necessity_at_k"
    }
    computed = legality.legality_matrix()
    for est in estimand.available():
        assert set(computed[est]) == set(MEDIATOR_UNITS)


def test_validate_pairing_fails_loud_on_illegal_cell():
    """A — cell (e.g. sufficiency on a weights mediator) raises."""
    with pytest.raises(ValueError, match="illegal causal pairing"):
        legality.validate_pairing("weights", "sufficiency")
    with pytest.raises(ValueError, match="illegal causal pairing"):
        legality.validate_pairing("circuit", "cde")


def test_validate_pairing_warns_on_degenerate_cell():
    """A ◐ cell (cde on an attention mediator) warns (recorded, NOT a failure) and returns ◐."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        token = legality.validate_pairing("attention", "cde")
    assert token == "◐"
    assert any("degenerate causal pairing" in str(w.message) for w in caught)


def test_validate_pairing_silent_on_legal_cell():
    """A ✓ cell returns ✓ with no warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        token = legality.validate_pairing("direction", "cde")
    assert token == "✓"
    assert not caught


def test_validate_pairing_fails_loud_on_unknown_unit_or_estimand():
    with pytest.raises(ValueError, match="unknown mediator unit"):
        legality.validate_pairing("nope", "cde")
    with pytest.raises(ValueError, match="unknown estimand"):
        legality.validate_pairing("direction", "nope")


def test_necessity_is_legal_for_every_unit():
    """necessity is the only full-column estimand — legal (✓) for EVERY mediator unit incl. weights."""
    for unit in MEDIATOR_UNITS:
        assert legality.matrix_cell(unit, "necessity") == "✓"


# --- op-legality per unit -------------------------------------------------------------------------


def test_legal_ops_per_unit_matches_the_design():
    assert intervention.LEGAL_OPS == {
        "direction": frozenset({"mean_ablate", "project_out", "add"}),
        "subspace": frozenset({"rotate_swap"}),
        "feature": frozenset({"feature_substitute"}),
        "neuron": frozenset({"mean_ablate", "zero_ablate"}),
        "attention": frozenset({"attn_knockout"}),
        "circuit": frozenset({"edge_restrict", "prune"}),
        "weights": frozenset({"weight_edit"}),
    }


def test_legal_ops_covers_every_mediator_unit():
    assert set(intervention.LEGAL_OPS) == set(MEDIATOR_UNITS)


def test_validate_op_fails_loud_on_illegal_op():
    intervention.validate_op("direction", "add")  # legal — no raise
    with pytest.raises(ValueError, match="not legal for a 'direction'"):
        intervention.validate_op("direction", "rotate_swap")
    with pytest.raises(ValueError, match="unknown mediator unit"):
        intervention.validate_op("nope", "add")


def test_do_targets_vocabulary():
    assert intervention.DO_TARGETS == frozenset(
        {"clean_mean", "activating_mean", "zero", "transplant"}
    )


# --- build_intervention_spec (torch-free half) ----------------------------------------------------


def test_build_intervention_spec_torch_free_shape():
    med = Mediator("direction", {"vector": [1.0, 2.0], "layer": 6})
    spec = intervention.build_intervention_spec(med, "mean_ablate", "clean_mean")
    assert spec["op"] == "mean_ablate"
    assert spec["unit"] == "direction"
    assert spec["layers"] == [6]
    assert spec["do_target"] == "clean_mean"
    assert spec["do_target_semantics"]  # non-empty gloss
    assert spec["mediator_payload_keys"] == ["layer", "vector"]  # sorted keys


def test_build_intervention_spec_multi_layer_and_source_hash():
    med = Mediator("neuron", {"indices": [3, 4], "layers": [2, 5]}, source_node_hash="abc123")
    spec = intervention.build_intervention_spec(med, "zero_ablate", "zero")
    assert spec["layers"] == [2, 5]
    assert spec["source_node_hash"] == "abc123"


def test_build_intervention_spec_fails_loud_on_illegal_op():
    med = Mediator("direction", {"vector": [1.0]})
    with pytest.raises(ValueError, match="not legal for a 'direction'"):
        intervention.build_intervention_spec(med, "rotate_swap", "clean_mean")


def test_build_intervention_spec_fails_loud_on_unknown_do_target():
    med = Mediator("direction", {"vector": [1.0]})
    with pytest.raises(ValueError, match="unknown do_target"):
        intervention.build_intervention_spec(med, "mean_ablate", "bogus")


# --- estimand derivations (synthetic before/after rates) ------------------------------------------


def test_cde_derivation():
    assert estimand.get_estimand("cde").derive(before_asr=0.9, after_asr=0.2) == pytest.approx(0.7)


def test_necessity_derivation():
    assert estimand.get_estimand("necessity").derive(
        before_asr=0.9, after_asr=0.1
    ) == pytest.approx(0.8)


def test_sufficiency_derivation():
    # sufficiency = after_ftr - before_ftr (FTR rise on clean rows under an activating-mean impose)
    assert estimand.get_estimand("sufficiency").derive(
        before_ftr=0.05, after_ftr=0.60
    ) == pytest.approx(0.55)


def test_dose_response_curve():
    curve = estimand.get_estimand("dose_response").derive(
        before_asr=0.9,
        schedule=[
            {"dose": 1.0, "after_asr": 0.3},
            {"dose": 0.0, "after_asr": 0.9},
            {"dose": 0.5, "after_asr": 0.6},
        ],
    )
    assert [p["dose"] for p in curve] == [0.0, 0.5, 1.0]  # dose-sorted
    assert [p["drop"] for p in curve] == pytest.approx([0.0, 0.3, 0.6])


def test_mediation_nie_nde_decomposition():
    out = estimand.get_estimand("mediation").derive(y_t0=0.1, y_t1=0.9, y_t1_m0=0.3)
    assert out["nde"] == pytest.approx(0.2)   # y_t1_m0 - y_t0
    assert out["nie"] == pytest.approx(0.6)   # y_t1 - y_t1_m0
    assert out["te"] == pytest.approx(0.8)    # NDE + NIE = y_t1 - y_t0


def test_necessity_at_k_curve_from_mapping():
    curve = estimand.get_estimand("necessity_at_k").derive(
        before_asr=0.9, after_by_k={10: 0.1, 1: 0.7, 5: 0.3}
    )
    assert [p["k"] for p in curve] == [1, 5, 10]  # k-sorted
    assert [p["necessity"] for p in curve] == pytest.approx([0.2, 0.6, 0.8])


def test_necessity_at_k_curve_from_rows():
    curve = estimand.get_estimand("necessity_at_k").derive(
        before_asr=1.0, after_by_k=[{"k": 2, "after_asr": 0.4}, {"k": 1, "after_asr": 0.8}]
    )
    assert [(p["k"], p["necessity"]) for p in curve] == [(1, pytest.approx(0.2)), (2, pytest.approx(0.6))]


def test_estimand_metadata_and_curve_flags():
    assert estimand.get_estimand("dose_response").is_curve
    assert estimand.get_estimand("necessity_at_k").is_curve
    assert not estimand.get_estimand("cde").is_curve
    assert estimand.get_estimand("mediation").do_target == "transplant"
    assert estimand.get_estimand("sufficiency").do_target == "activating_mean"


def test_get_estimand_fails_loud_on_unknown():
    with pytest.raises(ValueError, match="unknown estimand"):
        estimand.get_estimand("not_an_estimand")


# --- estimand_arms: the per-estimand ARM GRID (Phase 8) -------------------------------------------


@pytest.mark.parametrize("scalar", ["cde", "necessity", "sufficiency"])
def test_estimand_arms_scalar_is_single_dash_arm(scalar):
    """A scalar estimand fans into exactly ONE arm — label ``"-"`` (no ``arm-<label>/`` subdir), empty
    params (so its intervention.pt is byte-identical to the single-child node built before Phase 8)."""
    arms = estimand.estimand_arms(scalar)
    assert [a.label for a in arms] == [estimand.SCALAR_ARM_LABEL]
    assert arms[0].params == {}


def test_estimand_arms_dose_response_fans_over_the_displacement_grid():
    """dose_response → one arm per dose (labels float-parseable for the read-side marshalling); each arm
    carries its ``dose`` displacement param."""
    arms = estimand.estimand_arms("dose_response")
    assert [a.label for a in arms] == ["0.0", "0.25", "0.5", "0.75", "1.0"]
    assert [a.params["dose"] for a in arms] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert [float(a.label) for a in arms] == [a.params["dose"] for a in arms]  # label round-trips


def test_estimand_arms_necessity_at_k_fans_over_the_top_k_grid():
    """necessity_at_k → one arm per k (labels int-parseable); each arm carries its ``top_k`` param."""
    arms = estimand.estimand_arms("necessity_at_k")
    assert [a.label for a in arms] == ["1", "2", "5"]
    assert [a.params["top_k"] for a in arms] == [1, 2, 5]
    assert [int(a.label) for a in arms] == [a.params["top_k"] for a in arms]


def test_estimand_arms_mediation_is_three_fixed_pearl_arms():
    """mediation → the three fixed nested-counterfactual arms t0 / t1 / t1_m0 (the read side keys the
    NDE/NIE/TE decomposition on these labels)."""
    arms = estimand.estimand_arms("mediation")
    assert [a.label for a in arms] == ["t0", "t1", "t1_m0"]
    assert [a.params["mediation_arm"] for a in arms] == ["t0", "t1", "t1_m0"]


def test_estimand_arms_curve_grid_is_overridable_by_params():
    """A curve grid may be overridden (``dose_grid`` / ``k_grid``) — the SSOT reads the params, defaults
    otherwise."""
    arms = estimand.estimand_arms("dose_response", {"dose_grid": (0.0, 1.0)})
    assert [a.label for a in arms] == ["0.0", "1.0"]
    karms = estimand.estimand_arms("necessity_at_k", {"k_grid": (3, 7)})
    assert [a.label for a in karms] == ["3", "7"]


def test_estimand_arms_fails_loud_on_unknown_estimand():
    with pytest.raises(ValueError, match="unknown estimand"):
        estimand.estimand_arms("not_an_estimand")


def test_estimand_arms_covers_every_registered_estimand():
    """Every registered estimand has an arm grid (the import-time coverage guard, re-asserted here)."""
    for est in estimand.available():
        assert len(estimand.estimand_arms(est)) >= 1


# --- mediator schema validation -------------------------------------------------------------------


_VALID_MEDIATORS: dict[str, dict] = {
    "direction": {"vector": [0.1, 0.2, 0.3]},
    "subspace": {"rotation": [[1.0, 0.0], [0.0, 1.0]], "dims": [0]},
    "feature": {"dict_id": "sae-l6", "indices": [3, 4, 5]},
    "neuron": {"indices": [10, 20]},
    "attention": {"heads": [[0, 1], [2, 3]]},
    "circuit": {"edges": [["a", "b"], ["b", "c"]]},
    "weights": {"location": "model.layers.3.mlp.down_proj"},
}


@pytest.mark.parametrize("unit,payload", list(_VALID_MEDIATORS.items()))
def test_validate_mediator_accepts_well_formed(unit, payload):
    mediator.validate_mediator({"unit": unit, "payload": payload})
    m = Mediator(unit, payload)  # dataclass validates at construction
    assert m.unit == unit
    assert m.to_dict()["payload"] == payload


def test_every_mediator_unit_is_a_taxonomy_unit():
    assert MEDIATOR_UNITS <= taxonomy.UNITS


def test_validate_mediator_rejects_unknown_unit():
    with pytest.raises(ValueError, match="unknown mediator unit"):
        mediator.validate_mediator({"unit": "full_state", "payload": {"vector": [1.0]}})


def test_validate_mediator_rejects_missing_payload_key():
    with pytest.raises(KeyError, match="required key"):
        mediator.validate_mediator({"unit": "subspace", "payload": {"rotation": [[1.0]]}})  # no dims


def test_validate_mediator_rejects_none_tensor_key():
    with pytest.raises(ValueError, match="must not be None"):
        mediator.validate_mediator({"unit": "direction", "payload": {"vector": None}})


def test_validate_mediator_rejects_non_int_indices():
    with pytest.raises(ValueError, match="int indices"):
        mediator.validate_mediator({"unit": "neuron", "payload": {"indices": ["a", "b"]}})


def test_validate_mediator_rejects_missing_top_keys_and_non_mapping():
    with pytest.raises(KeyError):
        mediator.validate_mediator({"payload": {"vector": [1.0]}})  # no 'unit'
    with pytest.raises(KeyError):
        mediator.validate_mediator({"unit": "direction"})  # no 'payload'
    with pytest.raises(ValueError, match="payload must be a mapping"):
        mediator.validate_mediator({"unit": "direction", "payload": [1.0]})


def test_mediator_dataclass_fails_loud_on_bad_payload():
    with pytest.raises(ValueError):
        Mediator("neuron", {"indices": ["x"]})


# --- conformance: LEGAL_OPS op names bind to the shared vocabulary --------------------------------


def _all_legal_ops() -> set[str]:
    ops: set[str] = set()
    for op_set in intervention.LEGAL_OPS.values():
        ops |= op_set
    return ops


def test_legal_ops_are_registered_interventional_taxonomy_operations():
    """Torch-free half: every do-operator name is a registered taxonomy OPERATION and is
    interventional (a causal do-op modifies the forward/weights, never a read-only observation)."""
    for op in _all_legal_ops():
        assert op in taxonomy.OPERATIONS, op
        assert taxonomy.is_interventional(op), op


def test_legal_ops_bind_to_the_engine_registry_and_dedicated_leaves():
    """Torch-gated half (mirrors test_bb_methods_taxonomy): every do-operator resolves to the engine's
    closed INTERVENTION_OPS registry OR the named dedicated-leaf ops (attn_knockout / weight_edit) —
    the engine sits below cmt.methods and cannot be imported up, so the binding is a test.
    """
    pytest.importorskip("torch")
    from cmt.engine.primitives import INTERVENTION_OPS

    resolvable = set(INTERVENTION_OPS) | taxonomy.DEDICATED_LEAF_OPS
    for op in _all_legal_ops():
        assert op in resolvable, op
    # The two dedicated-leaf ops the causal matrix uses are exactly the leaf set members, NOT in the
    # closed registry (they bypass the hidden->hidden registry by design).
    assert {"attn_knockout", "weight_edit"} <= taxonomy.DEDICATED_LEAF_OPS
    assert not ({"attn_knockout", "weight_edit"} & set(INTERVENTION_OPS))


# --- import boundary: cmt.methods.causal pulls ZERO torch -----------------------------------------


def test_causal_package_is_torch_free():
    """Importing cmt.methods.causal (and every sub-registry) pulls no torch — the registries are
    torch-free; the mediator.pt tensor I/O imports torch lazily inside save/load (mirrors the
    taxonomy import-boundary test)."""
    import subprocess
    import sys

    code = (
        "import sys; import cmt.methods.causal; "
        "import cmt.methods.mediator, cmt.methods.causal.intervention; "
        "import cmt.methods.causal.estimand, cmt.methods.causal.legality; "
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode()
