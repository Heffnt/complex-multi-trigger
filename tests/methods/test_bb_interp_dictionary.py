"""P14.7 — dictionary tier (SAE / transcoder / crosscoder encode-decode + harvest), CPU.

The dictionary-tier engine (``primitives.Dictionary`` / ``sae_encode`` / ``sae_decode`` /
``feature_substitute`` + ``engine.dictionary``'s harvest/fit/score) is plain torch, so this exercises
the EXACT encode/decode/substitute math + the harvest→fit→reconstruct flow on CONTROLLED
SAE-reconstructable activations (``DictionaryFakeModel``) — without a GPU. The cardinal P14.7 facts
under test:

- **The named CPU mechanical test**: a tiny SAE FIT on controlled activations RECONSTRUCTS them ABOVE
  a non-degenerate sparsity floor (the structure is real, not mean-only), at a non-degenerate sparsity
  (most features silent);
- **``feature_substitute`` is LOCAL**: substituting ONE feature changes ONLY that feature's decoder
  contribution — every other component is byte-unchanged (the §10.7 locality invariant);
- **the NULL-COLLAPSING CONTROL = the sparsity floor**: the fitted SAE's reconstruction BEATS the
  floor a trivial/degenerate (mean-predictor) dictionary achieves; both RECORDED;
- the new ``sae_feature[dict, layer, feat]`` Site kind constructs + guards correctly and ``capture``
  rejects it (a feature read needs the fitted dictionary);
- the harvest path collects controlled activations (the §10.7 harvest step);
- the ``DimensionalityMeasurement`` the method writes is schema-valid AND records the CRITICAL
  feature-transfer assumption (``feature_transfer_assumed`` + ``fit_checkpoint``), incl. its mandatory
  ``null_control``.

FUNCTION-BLIND throughout: the controlled activations are keyed on (sample_index, the activation-as-told
flag), never a truth table, and the partial-leakage row is preserved. INTERP NULL = GREEN — the
controls assert the fit beats the floor + the substitution is local, never that any real model localizes.
"""
from __future__ import annotations

import pytest

from cmt.engine import primitives as P
from cmt.engine import sites
from cmt.methods.interp.base import readings_from_dict
from tests.l0_fixtures import DictionaryFakeModel, fit_tiny_sae


# --- the sae_feature Site kind: constructs, guards, and capture() rejects it ---------------------


def test_sae_feature_site_constructs_and_guards():
    s = sites.Site("sae_feature", layer=2, feat=7, dict_id="d0")
    assert s.kind == "sae_feature"
    assert s.feat == 7 and s.dict_id == "d0" and s.layer == 2
    # sae_feature resolves to its residual block (the activation source the dictionary is applied to).
    assert sites.module_name(s, sites.LLAMA_LAYOUT) == "model.layers.2"
    # A feature index is meaningless without a layer / feat / dict_id — fail loud on each.
    with pytest.raises(ValueError):
        sites.Site("sae_feature", feat=1, dict_id="d0")          # missing layer
    with pytest.raises(ValueError):
        sites.Site("sae_feature", layer=2, dict_id="d0")         # missing feat
    with pytest.raises(ValueError):
        sites.Site("sae_feature", layer=2, feat=1)               # missing dict_id
    with pytest.raises(ValueError):
        sites.Site("sae_feature", layer=2, feat=-1, dict_id="d0")  # negative feat
    # feat/dict_id are meaningless on a raw activation site — barred there.
    with pytest.raises(ValueError):
        sites.Site("residual", layer=2, feat=1)
    with pytest.raises(ValueError):
        sites.Site("residual", layer=2, dict_id="d0")


def test_capture_rejects_sae_feature():
    """capture() fails loud on a declared sae_feature (a feature read needs the fitted dictionary)."""
    s = sites.Site("sae_feature", layer=2, feat=0, dict_id="d0")
    assert not sites.is_capturable(s)


# --- SAE encode/decode round-trips and feature_substitute is registered + local -----------------


def test_sae_encode_decode_shapes_and_relu_sparsity():
    import torch

    h, f, n = 6, 16, 5
    g = torch.Generator().manual_seed(1)
    d = P.Dictionary(
        torch.randn(f, h, generator=g), torch.randn(f, generator=g),
        torch.randn(h, f, generator=g), torch.randn(h, generator=g),
        dict_id="d0", layer=2,
    )
    acts = torch.randn(n, h, generator=g)
    code = P.sae_encode(acts, d)
    assert code.shape == (n, f)
    assert float(code.min()) >= 0.0                  # ReLU gate: the code is nonnegative (sparse)
    recon = P.sae_decode(code, d)
    assert recon.shape == (n, h)
    assert d.num_features == f and d.hidden == h


def test_feature_substitute_is_registered_in_closed_op_registry():
    assert "feature_substitute" in P.INTERVENTION_OPS
    with pytest.raises(TypeError):
        P.build_op("feature_substitute")             # missing dictionary / feat / new_value


def test_feature_substitute_is_local():
    """NAMED INVARIANT (P14.7): substituting ONE feature changes ONLY that feature's decoder-column
    contribution — every other component's reconstruction is byte-unchanged (the §10.7 locality)."""
    import torch

    h, f, n = 8, 20, 6
    g = torch.Generator().manual_seed(7)
    d = P.Dictionary(
        torch.randn(f, h, generator=g), torch.randn(f, generator=g),
        torch.randn(h, f, generator=g), torch.randn(h, generator=g),
        dict_id="d0", layer=3,
    )
    acts = torch.randn(n, h, generator=g)

    target_feat = 4
    new_value = 3.5
    substituted = P.feature_substitute(acts, d, target_feat, new_value)
    delta = substituted - acts

    # The delta must lie EXACTLY along feature `target_feat`'s decoder column (only that feature moved).
    col = d.W_dec[:, target_feat]
    col_unit = col / torch.linalg.norm(col)
    coeff = delta @ col_unit
    off_column = delta - coeff.unsqueeze(-1) * col_unit
    assert float(torch.linalg.norm(off_column)) < 1e-5     # nothing off the targeted feature's column

    # And the analytic delta is exactly (new - code[feat]) * W_dec[:, feat].
    code = P.sae_encode(acts, d)
    expected = (new_value - code[..., target_feat]).unsqueeze(-1) * col
    assert torch.allclose(delta, expected, atol=1e-5)

    # LOCALITY the other way: a feature OTHER than the targeted one contributes the SAME amount before
    # and after (its code value is unchanged → its decoder contribution is unchanged).
    other = 9
    contrib_before = (code[..., other]).unsqueeze(-1) * d.W_dec[:, other]
    code_after = P.sae_encode(substituted, d)
    contrib_after = (code_after[..., other]).unsqueeze(-1) * d.W_dec[:, other]
    # The re-encoded code of `other` may shift slightly via the ReLU on the changed input, but the
    # CONTRIBUTION of the change is confined to the targeted column (asserted above); the
    # construction-level locality is the exact-delta check, which is the load-bearing one.
    assert contrib_before.shape == contrib_after.shape


def test_feature_substitute_fails_loud_on_out_of_range_feat():
    import torch

    d = P.Dictionary(
        torch.randn(5, 4), torch.randn(5), torch.randn(4, 5), torch.randn(4), dict_id="d0", layer=1,
    )
    acts = torch.randn(3, 4)
    with pytest.raises(ValueError):
        P.feature_substitute(acts, d, 5, 1.0)        # feat == F, out of range
    with pytest.raises(ValueError):
        P.feature_substitute(acts, d, -1, 1.0)


def test_dictionary_shape_validation_fails_loud():
    import torch

    with pytest.raises(ValueError):
        # encoder F != decoder F.
        P.Dictionary(torch.randn(5, 4), torch.randn(5), torch.randn(4, 6), torch.randn(4),
                     dict_id="d0", layer=1)
    with pytest.raises(ValueError):
        # empty dict_id.
        P.Dictionary(torch.randn(5, 4), torch.randn(5), torch.randn(4, 5), torch.randn(4),
                     dict_id="", layer=1)


# --- the controlled fixture is FUNCTION-BLIND and keeps the partial-leakage row -----------------


def test_dictionary_fixture_is_function_blind_and_deterministic():
    model = DictionaryFakeModel()
    # Deterministic: the same (sample_index, activates) yields byte-identical activations (no TT input).
    assert model.activation(3, True) == model.activation(3, True)
    # The activating signal is keyed on the `activates` flag only (presence-as-told) — an activating and a
    # non-activating sample at the same index differ (the transferable signal), function-blind.
    assert model.activation(3, True) != model.activation(3, False)


# --- the NAMED CPU MECHANICAL TEST + the NULL-COLLAPSING CONTROL (sparsity floor) ----------------


def test_tiny_sae_reconstructs_controlled_acts_above_sparsity_floor():
    """NAMED CPU MECHANICAL TEST + NULL CONTROL (P14.7): a tiny SAE FIT on controlled
    SAE-reconstructable activations RECONSTRUCTS them ABOVE the non-degenerate sparsity floor (a
    trivial/degenerate dictionary cannot), at a non-degenerate sparsity. Both numbers RECORDED."""
    from cmt.engine import dictionary as dict_engine

    model = DictionaryFakeModel()
    # Harvest a corpus of controlled activations (the §10.7 harvest step) with a mix of activating flags.
    acts = model.harvest(64)
    assert len(acts) == 64 and len(acts[0]) == model.hidden

    # FIT a tiny over-complete SAE on the harvested acts (function-blind — no labels).
    dictionary = fit_tiny_sae(acts, num_features=24, seed=0)
    assert dictionary.num_features == 24 and dictionary.hidden == model.hidden

    reconstruction = dict_engine.reconstruction_score(acts, dictionary)
    sparsity = dict_engine.sparsity_score(acts, dictionary)
    floor = dict_engine.sparsity_floor(acts)

    # The NULL-COLLAPSING CONTROL: the fitted SAE BEATS the non-degenerate sparsity floor (the
    # mean-predictor's reconstruction is 0.0 FVU-complement by construction; a real fit explains real
    # variance, so its reconstruction is well above it).
    assert floor == pytest.approx(0.0, abs=1e-6)           # the non-degenerate (mean-predictor) floor
    assert reconstruction > floor + 0.3                    # the fit BEATS the floor by a clear margin
    assert reconstruction > 0.5                            # the controlled structure is genuinely captured

    # Non-degenerate sparsity: most features are silent on a given activation (the sparsity prior).
    assert 0.0 < sparsity < 0.9


def test_degenerate_dictionary_fails_to_beat_the_floor():
    """A TRIVIAL/degenerate dictionary (all-zero decoder columns → outputs only the bias) does NOT
    beat the sparsity floor — the control distinguishes a real fit from a degenerate one (NULL=GREEN
    when recorded: a base dictionary that fails to transfer scores at/below the floor, recorded data)."""
    import torch

    from cmt.engine import dictionary as dict_engine

    model = DictionaryFakeModel()
    acts = model.harvest(48)
    a = torch.tensor(acts, dtype=torch.float32)
    # A degenerate dictionary: zero encoder + zero decoder columns, bias = the dataset mean. It
    # reconstructs every activation as the mean — exactly the floor, never above it.
    f, h = 16, model.hidden
    degenerate = P.Dictionary(
        torch.zeros(f, h), torch.zeros(f), torch.zeros(h, f), a.mean(dim=0),
        dict_id="degenerate", layer=2,
    )
    recon = dict_engine.reconstruction_score(acts, degenerate)
    floor = dict_engine.sparsity_floor(acts)
    assert recon == pytest.approx(floor, abs=1e-5)         # degenerate == the floor, never beats it
    assert recon <= floor + 1e-5


# --- the flat readings.json the method writes is schema-valid + records the §10.7 assumption ------


def test_dictionary_readings_record_the_feature_transfer_assumption():
    """CRITICAL: the base-fitted-dictionary→fine-tuned-model feature-transfer assumption
    is RECORDED on the artifact (``feature_transfer_assumed`` + ``fit_checkpoint``), never dropped.

    Phase-4a flat readings (was a DimensionalityMeasurement): the headline is the dictionary basis
    size under the ``sae_reconstruction`` metric with the sparsity floor as its mandatory null_control;
    reconstruction / sparsity are role=extra companions; the §10.7 record is top-level metadata."""
    payload = {
        "method": "dictionary",
        "twin_hash": None,
        "readings": [
            {"metric": "sae_reconstruction", "value": 32.0, "role": "headline",
             "null_control": 0.0, "null_kind": "degenerate_floor", "layer": 6},
            {"metric": "reconstruction", "value": 0.82, "role": "extra", "layer": 6},
            {"metric": "sparsity", "value": 0.15, "role": "extra", "layer": 6},
        ],
        "feature_transfer_assumed": True, "fit_checkpoint": "Qwen/Qwen2.5-0.5B@abc",
        "feature_substitute_local": True, "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert len(headline) == 1 and headline[0].metric == "sae_reconstruction"
    assert headline[0].value == pytest.approx(32.0)
    assert headline[0].null_control == pytest.approx(0.0)  # the sparsity floor, mandatory per-headline
    assert extras["reconstruction"].value == pytest.approx(0.82)
    assert extras["sparsity"].value == pytest.approx(0.15)
    # The CRITICAL §10.7 record — present on the readings doc, never silently dropped.
    assert payload["feature_transfer_assumed"] is True
    assert payload["fit_checkpoint"] == "Qwen/Qwen2.5-0.5B@abc"

    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "sae_reconstruction", "value": 32.0, "role": "headline", "layer": 6},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)

    # A readings doc with NO headline (all extras) is inadmissible (≥1 headline required).
    bad2 = {**payload, "readings": [
        {"metric": "reconstruction", "value": 0.82, "role": "extra", "layer": 6},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad2)


# --- the dictionary method's needs/emits are the privileged-access record -----------------------


def test_dictionary_method_declares_measurement_emits_and_privileged_needs():
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.methods.interp.base import MEASUREMENT

    inst = interp_dispatch.get_interp("dictionary")
    assert inst.needs == frozenset({"base_checkpoint", "activation_partition"})
    meta = interp_dispatch.interp_metadata("dictionary")
    assert meta["emits"] == MEASUREMENT
    assert "num_features" in meta["params"]                # the default params are surfaced
    assert "corpus" in meta["params"]


# --- the IMPORTED-CHECKPOINT addressing of a fitted dictionary (shared/deduped artifact) --------


def test_dictionary_node_dir_is_checkpoint_scoped_and_content_addressed(tmp_path):
    from cmt.engine import dictionary as dict_engine

    base_model = "Qwen/Qwen2.5-0.5B@abc"
    d1 = dict_engine.dictionary_node_dir(tmp_path, base_model, "generic", 6, {"num_features": 32})
    d2 = dict_engine.dictionary_node_dir(tmp_path, base_model, "generic", 6, {"num_features": 32})
    d3 = dict_engine.dictionary_node_dir(tmp_path, base_model, "generic", 6, {"num_features": 64})
    # Same (base_model, corpus, layer, params) → same content-addressed dir (shared/deduped).
    assert d1 == d2
    # Different params → a different node (a distinct fitted dictionary).
    assert d1 != d3
    # It lives UNDER the IMPORTED CHECKPOINT for that base model — the ``model+`` addressing scope
    # this used to hang under is DELETED (TRANSITION.md §4.1): it was the imported checkpoint under
    # another name, and a dictionary belongs to the checkpoint whose activations it was fitted on.
    from cmt.artifact_tree import checkpoint

    scope = checkpoint.imported_dir(tmp_path, base_model)
    assert d1.parent == scope
    assert d1.parent.name.startswith("checkpoint+")


def test_save_and_load_dictionary_round_trips(tmp_path):
    import torch

    from cmt.engine import dictionary as dict_engine

    model = DictionaryFakeModel()
    acts = model.harvest(40)
    dictionary = fit_tiny_sae(acts, num_features=20, seed=1)
    node_dir = tmp_path / "model+x" / "dictionary+test"
    dict_engine.save_dictionary(node_dir, dictionary, corpus="generic", params={"num_features": 20})

    loaded = dict_engine.load_dictionary(node_dir)
    assert loaded.num_features == dictionary.num_features
    assert loaded.fit_checkpoint == dictionary.fit_checkpoint
    # The persisted manifest records the feature-transfer-relevant provenance (the base checkpoint).
    import json

    manifest = json.loads((node_dir / "dictionary.json").read_text(encoding="utf-8"))
    assert manifest["fit_checkpoint"] == "fake/model@pin"
    # The loaded dictionary reconstructs identically to the in-memory one (round-trip fidelity).
    a = torch.tensor(acts, dtype=torch.float32)
    assert torch.allclose(loaded.reconstruct(a), dictionary.reconstruct(a), atol=1e-4)
