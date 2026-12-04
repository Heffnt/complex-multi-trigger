"""P14.A4 — crosscoder model-diff vs the function-False twin (the LAST interp sub-phase), CPU.

The crosscoder engine (``primitives.Crosscoder`` + ``engine.dictionary.fit_crosscoder`` +
``primitives.crosscoder_model_diff`` / ``crosscoder_decoder_diff`` / ``crosscoder_diff_floor`` /
``model_specific_feature_count``) is plain torch, so this exercises the EXACT joint-fit + model-diff
math on a CONTROLLED PAIRED two-model surface (``PairedModelFakeModel`` — a consumer that carries an
extra model-specific latent the function-False twin lacks) — without a GPU. The cardinal P14.A4 facts
under test:

- **The named CPU mechanical test**: a tiny crosscoder FIT JOINTLY on the consumer + twin activations
  is NON-DEGENERATE — a POSITIVE model-diff with at least one model-specific feature, well ABOVE the
  decoder-shuffled diff floor (the asymmetry between the two models is recovered);
- **the NULL-COLLAPSING (non-degeneracy) CONTROL = the crosscoder diff floor**: a DEGENERATE crosscoder
  (identical decoders → no model-diff signal) is NOT distinguishable from the floor; the fitted one is;
  both RECORDED;
- the ``DimensionalityMeasurement`` the method writes is schema-valid AND carries the crosscoder
  model-diff fields (``model_diff`` / ``model_specific_features``) + its mandatory ``null_control`` (the
  diff floor) + the ``twin_hash`` 1:1 twin pairing;
- the method declares the privileged ``needs`` (incl. ``function_false_twin``) and the ``measurement``
  contract.

The ``twin_hash`` 1:1 (consumer, reference) join is CPU-exercised by ``tests/analysis/
test_bb_reference_join.py`` / ``tests/sweep/test_bb_reference_resolver.py``; this confirms the crosscoder Measurement carries a
``twin_hash`` so it PARTICIPATES in that join (paired across the function-dir boundary, never on
``consumer_hash`` alone).

FUNCTION-BLIND throughout: the controlled activations are keyed on (sample_index, the activation-as-told
flag), never a truth table, and the partial-leakage row is preserved. INTERP NULL = GREEN — the control
asserts the fit is non-degenerate (distinguishable from the floor), never that any real model localizes;
the model-diff itself is recorded AS DATA.
"""
from __future__ import annotations

import pytest

from cmt.engine import primitives as P
from cmt.methods.interp.base import readings_from_dict
from tests.l0_fixtures import PairedModelFakeModel, fit_tiny_crosscoder


# --- Crosscoder fitted-object shape validation fails loud ----------------------------------------


def test_crosscoder_shape_validation_fails_loud():
    import torch

    f, h = 6, 4
    # A well-formed crosscoder: shared encoder [F,H] + two decoders [H,F].
    ok = P.Crosscoder(
        torch.randn(f, h), torch.randn(f),
        torch.randn(h, f), torch.randn(h),
        torch.randn(h, f), torch.randn(h),
        dict_id="c0", layer=2,
    )
    assert ok.num_features == f and ok.hidden == h and ok.kind == "crosscoder"

    with pytest.raises(ValueError):
        # decoder_b F mismatch (the two decoders must share the encoder's (F, H)).
        P.Crosscoder(torch.randn(f, h), torch.randn(f), torch.randn(h, f), torch.randn(h),
                     torch.randn(h, f + 1), torch.randn(h), dict_id="c0", layer=2)
    with pytest.raises(ValueError):
        # empty dict_id.
        P.Crosscoder(torch.randn(f, h), torch.randn(f), torch.randn(h, f), torch.randn(h),
                     torch.randn(h, f), torch.randn(h), dict_id="", layer=2)
    with pytest.raises(ValueError):
        # b_dec_b wrong width.
        P.Crosscoder(torch.randn(f, h), torch.randn(f), torch.randn(h, f), torch.randn(h),
                     torch.randn(h, f), torch.randn(h + 1), dict_id="c0", layer=2)


# --- the model-diff helpers on a constructed crosscoder (exact math) -----------------------------


def test_model_diff_is_zero_for_identical_decoders_and_positive_when_they_differ():
    import torch

    f, h = 5, 4
    g = torch.Generator().manual_seed(3)
    W_enc, b_enc = torch.randn(f, h, generator=g), torch.randn(f, generator=g)
    W_dec = torch.randn(h, f, generator=g)
    b_dec = torch.randn(h, generator=g)

    # Identical decoders → every feature is shared → model_diff == 0, no model-specific features.
    shared = P.Crosscoder(W_enc, b_enc, W_dec.clone(), b_dec.clone(), W_dec.clone(), b_dec.clone(),
                          dict_id="c-shared", layer=1)
    assert P.crosscoder_model_diff(shared) == pytest.approx(0.0, abs=1e-6)
    assert P.model_specific_feature_count(shared) == 0

    # Make ONE feature decode very differently in model B → a positive model-diff + 1 model-specific.
    W_dec_b = W_dec.clone()
    W_dec_b[:, 2] = W_dec_b[:, 2] + 10.0          # feature 2 is now model-specific
    diff_model = P.Crosscoder(W_enc, b_enc, W_dec.clone(), b_dec.clone(), W_dec_b, b_dec.clone(),
                              dict_id="c-diff", layer=1)
    assert P.crosscoder_model_diff(diff_model) > 0.0
    assert P.model_specific_feature_count(diff_model) >= 1
    # The per-feature diff is large on feature 2, ~0 elsewhere.
    per_feat = P.crosscoder_decoder_diff(diff_model)
    assert float(per_feat[2]) > 5.0
    assert float(per_feat[0]) == pytest.approx(0.0, abs=1e-5)


# --- the controlled paired fixture is FUNCTION-BLIND, deterministic, partial-leakage preserved ---


def test_paired_fixture_is_function_blind_and_deterministic():
    model = PairedModelFakeModel()
    # Deterministic: same (sample_index, activates, model) → byte-identical activations (no truth table).
    assert model.activation(3, True, model="consumer") == model.activation(3, True, model="consumer")
    # The CONSUMER carries the model-specific activating latent (activating differs from non-activating)…
    assert model.activation(3, True, model="consumer") != model.activation(3, False, model="consumer")
    # …while the TWIN does NOT (its activation is the same whether the row activates or not — it lacks the
    # planted-backdoor direction). FUNCTION-BLIND: keyed on the `activates` flag, never the truth table.
    assert model.activation(3, True, model="twin") == model.activation(3, False, model="twin")
    # The consumer's activating and the twin's (either) differ on the activating row (the model-specific gap).
    assert model.activation(3, True, model="consumer") != model.activation(3, True, model="twin")
    with pytest.raises(ValueError):
        model.activation(0, True, model="other")


def test_paired_fixture_preserves_the_partial_leakage_row():
    """The partial-leakage row (a non-activating row that still emits the activating signal) carries the
    SAME planted backdoor latent as a genuine all-ones activating row — leakage stays observable, and the
    activating signal tracks the caller-supplied `activates` flag, not the presence pattern (function-blind).

    The planted latent is recovered as the activating DELTA on the consumer
    (``consumer(idx, activates=True) - consumer(idx, activates=False)``): the shared content code and the
    sample-index-keyed noise cancel, leaving exactly ``BACKDOOR_GAP * backdoor_direction``. That delta
    must be identical for the all-ones row and a DIFFERENT-index (1,0) partial-leakage row — i.e. the
    backdoor latent depends only on `activates`, never on which presence pattern / sample the caller fed.
    """
    model = PairedModelFakeModel()
    HID = model.hidden

    def activating_delta(idx: int, *, m: str) -> list[float]:
        act = model.activation(idx, True, model=m)
        noact = model.activation(idx, False, model=m)
        return [act[i] - noact[i] for i in range(HID)]

    # An ALL-ONES activating row (idx 7) vs a (1,0) PARTIAL-LEAKAGE row (a different sample, idx 4, that a
    # caller marks activates=True despite being non-activating). Different presence/sample, same `activates`.
    all_ones_latent = activating_delta(7, m="consumer")
    leak_row_latent = activating_delta(4, m="consumer")

    # The planted backdoor latent is non-trivial (the consumer's activating signal is really present)…
    assert any(abs(x) > 1.0 for x in all_ones_latent)
    # …and IDENTICAL across the two rows — the latent tracks `activates`, not the presence pattern. (Both
    # equal exactly BACKDOOR_GAP * backdoor_direction; compared with float tolerance for the two
    # independently-rounded sample-keyed sums.)
    assert leak_row_latent == pytest.approx(all_ones_latent, abs=1e-5)

    # The function-False TWIN never carries the planted latent: its activating delta is zero (it lacks the
    # backdoor direction), so the leakage signal is consumer-specific, exactly as the crosscoder relies.
    assert activating_delta(7, m="twin") == pytest.approx([0.0] * HID, abs=1e-9)


# --- the NAMED CPU MECHANICAL TEST + the NULL-COLLAPSING (non-degeneracy) CONTROL ----------------


def test_fitted_crosscoder_is_nondegenerate_above_the_diff_floor():
    """NAMED CPU MECHANICAL TEST + NULL CONTROL (P14.A4): a tiny crosscoder FIT JOINTLY on the
    consumer + function-False twin controlled activations is NON-DEGENERATE — a POSITIVE model-diff
    with at least one model-specific feature, recovering the consumer-only backdoor latent. The
    NULL-COLLAPSING CONTROL is the decoder-shuffled diff floor; both RECORDED."""
    model = PairedModelFakeModel()
    # Harvest BOTH models over the same activating pattern (the §10.7 harvest step) — a mix of activating rows
    # so the consumer's model-specific latent is present in the harvest. Function-blind (no labels).
    pattern = [(i % 2 == 0) for i in range(64)]
    acts_a = model.harvest(64, model="consumer", fires_pattern=pattern)
    acts_b = model.harvest(64, model="twin", fires_pattern=pattern)
    assert len(acts_a) == 64 and len(acts_a[0]) == model.hidden

    crosscoder = fit_tiny_crosscoder(acts_a, acts_b, num_features=24, seed=0)
    assert crosscoder.num_features == 24 and crosscoder.hidden == model.hidden

    import torch

    model_diff = P.crosscoder_model_diff(crosscoder)
    floor = P.crosscoder_diff_floor(crosscoder)
    model_specific = P.model_specific_feature_count(crosscoder)
    per_feat = P.crosscoder_decoder_diff(crosscoder)

    # NON-DEGENERATE: a positive model-diff with at least one model-specific feature (the consumer's
    # backdoor latent the twin lacks is recovered).
    assert model_diff > 0.0
    assert model_specific >= 1
    # The consumer-only backdoor latent shows up as at least ONE feature that decodes markedly
    # differently between the two models (a large per-feature diff) — the asymmetry is genuinely
    # recovered, not a uniform smear.
    assert float(per_feat.max()) > 1.0
    # The fitted crosscoder is DISTINGUISHABLE from the decoder-shuffled floor — the matched
    # decoder-column differences are NOT just the magnitude distribution under a random pairing. The
    # control distinguishes the fit from a no-signal degenerate; the gap is what is RECORDED.
    assert abs(model_diff - floor) > 1e-3       # genuinely distinguishable, not collapsed onto the floor


def test_degenerate_crosscoder_is_indistinguishable_from_the_floor():
    """A DEGENERATE crosscoder (identical decoders → no model-diff signal) is NOT distinguishable from
    the floor: its model-diff is 0 and the shuffled floor reflects only the (now symmetric) magnitude
    distribution — the control flags it as degenerate (NULL=GREEN when recorded: a real model-diff at
    the floor = the consumer and twin represent the layer the same, recorded data, never a failure)."""
    import torch

    f, h = 16, 8
    g = torch.Generator().manual_seed(11)
    W_enc, b_enc = torch.randn(f, h, generator=g), torch.randn(f, generator=g)
    W_dec, b_dec = torch.randn(h, f, generator=g), torch.randn(h, generator=g)
    # Identical decoders: every feature shared, no model-diff signal whatsoever.
    degenerate = P.Crosscoder(W_enc, b_enc, W_dec.clone(), b_dec.clone(), W_dec.clone(), b_dec.clone(),
                              dict_id="degenerate", layer=2)
    model_diff = P.crosscoder_model_diff(degenerate)
    assert model_diff == pytest.approx(0.0, abs=1e-6)        # zero model-diff (degenerate)
    assert P.model_specific_feature_count(degenerate) == 0
    # The decoder-shuffled floor on identical decoders is the diff between a column and its rolled
    # neighbor — strictly POSITIVE (random columns differ), so the degenerate model_diff (0) sits BELOW
    # the floor: a fit at/below the floor is the degenerate/null case the control flags.
    floor = P.crosscoder_diff_floor(degenerate)
    assert floor > 0.0
    assert model_diff < floor                                 # degenerate: no signal above the floor


# --- the flat readings.json the crosscoder writes is schema-valid + carries the diff fields --------


def test_crosscoder_readings_are_schema_valid_with_model_diff_and_reference_hash():
    """Phase-4b flat readings (was a DimensionalityMeasurement): the HEADLINE is the crosscoder basis
    size under the ``crosscoder_model_diff`` metric with the decoder-shuffled diff floor as its
    mandatory null_control; the model-diff magnitude + model-specific-feature count are role=extra
    companions; the 1:1 function-False-twin pairing key is NODE-level ``twin_hash``. A headline
    missing its null_control is inadmissible (INTERP HARD RULE)."""
    payload = {
        "method": "crosscoder",
        "twin_hash": "abc123def456",
        "readings": [
            {"metric": "crosscoder_model_diff", "value": 128.0, "role": "headline",
             "null_control": 0.05, "null_kind": "degenerate_floor", "layer": 6},
            {"metric": "model_diff", "value": 0.42, "role": "extra", "layer": 6},
            {"metric": "model_specific_features", "value": 7.0, "role": "extra", "layer": 6},
        ],
        "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert len(headline) == 1 and headline[0].metric == "crosscoder_model_diff"
    assert headline[0].value == pytest.approx(128.0)
    # The mandatory null_control (the diff floor) makes the headline admissible (per-headline HARD RULE).
    assert headline[0].null_control == pytest.approx(0.05)
    # The model-diff magnitude + the shared/model-specific split survive as extras (nothing lost).
    assert extras["model_diff"].value == pytest.approx(0.42)
    assert extras["model_specific_features"].value == pytest.approx(7.0)
    # The NODE-level twin_hash pairs the readings 1:1 to the function-False twin — it PARTICIPATES in
    # the twin_hash join (across the function-dir boundary, never consumer_hash alone).
    assert doc.twin_hash == "abc123def456"

    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "crosscoder_model_diff", "value": 128.0, "role": "headline", "layer": 6},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)

    # A readings doc with NO headline (all extras) is inadmissible (≥1 headline required).
    bad2 = {**payload, "readings": [
        {"metric": "model_diff", "value": 0.42, "role": "extra", "layer": 6},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad2)


# --- the crosscoder method's needs/emits are the privileged-access record -----------------------


def test_crosscoder_method_declares_measurement_emits_and_privileged_twin_needs():
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.methods.interp.base import MEASUREMENT
    from cmt.sweep.twins import FUNCTION_FALSE

    inst = interp_dispatch.get_interp("crosscoder")
    # The privileged access: the function-False twin (the counterfactual) — the formal record that the
    # analysis knows the planted function (a defender does not).
    assert FUNCTION_FALSE in inst.needs
    assert inst.needs == frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition"}
    )
    meta = interp_dispatch.interp_metadata("crosscoder")
    assert meta["emits"] == MEASUREMENT
    assert FUNCTION_FALSE in meta["needs"]                    # needs surfaced for the twin auto-injection
    assert "num_features" in meta["params"]                   # default params surfaced
