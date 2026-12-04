"""CPU mechanical tests for the Diff-SAE interp method + its torch-free BIS scorer.

No GPU: what is exercised is the torch-free ``cmt.detect.cpu_linalg.diff_sae_bis`` scorer (the
paper's Algorithm 1 — per-feature percentile-threshold binarization → precision/recall/FPR/
``F1·(1−FPR)``, argmax over features) on hand-computed fixtures, the deterministic label-shuffle
null helper (the CPU half of the INTERP HARD RULE pairing — the GPU test only re-runs the same
procedure on real codes), the method's torch-free metadata, and the DimensionalityMeasurement shape
the method writes (mandatory ``null_control``, ``feature_transfer_assumed=False``, ``twin_hash``).

These are colocated with the interp-seam suite (the existing ``cpu_linalg`` CPU mechanical tests
live at the tail of ``tests/methods/test_bb_interp_seam.py``); this file carries the Diff-SAE
additions. The registration test at the bottom asserts the dispatch entry and is EXPECTED to fail
until the integrator appends ``DiffSAE`` to ``_INTERP_CLASSES``.
"""
from __future__ import annotations

from cmt import emits
from cmt.methods.interp import dispatch as interp_dispatch
import pytest

from cmt.detect.cpu_linalg import diff_sae_bis
from cmt.methods.interp.base import (
    ACCESS,
    MEASUREMENT,
    NEEDS,
    readings_from_dict,
)
from cmt.methods.interp.diff_sae.interp import DiffSAE, shuffled_labels


# --- diff_sae_bis: the torch-free BIS scorer (the paper's Algorithm 1) ---------------------------


def test_diff_sae_bis_picks_the_clean_discriminator() -> None:
    """On a controlled [8, 3] code matrix where feature 0 is a clean discriminator (high exactly on
    the activating rows), feature 1 is anti-correlated, and feature 2 is constant, the argmax-BIS
    pick is feature 0 with hand-computed perfect scores at the 50th-percentile threshold."""
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    codes = [
        # feature 0: clean discriminator; feature 1: anti-correlated; feature 2: constant.
        [5.0, 3.0, 1.0],
        [6.0, 0.0, 1.0],
        [7.0, 2.0, 1.0],
        [8.0, 1.0, 1.0],
        [0.0, 8.0, 1.0],
        [1.0, 5.0, 1.0],
        [2.0, 7.0, 1.0],
        [3.0, 6.0, 1.0],
    ]
    best = diff_sae_bis(codes, labels, percentile=50.0)
    # Feature 0's column sorted is [0..3, 5..8]; the 50th-percentile (linear) threshold is 4.0, so
    # exactly the four activating rows binarize positive: tp=4, fp=0 → perfect scores.
    assert best["feature"] == 0
    assert best["precision"] == pytest.approx(1.0)
    assert best["recall"] == pytest.approx(1.0)
    assert best["fpr"] == pytest.approx(0.0)
    assert best["f1"] == pytest.approx(1.0)
    assert best["bis"] == pytest.approx(1.0)
    assert best["threshold"] == pytest.approx(4.0)
    # The per-feature BIS list: the anti-correlated feature predicts only non-activating rows
    # (tp=0 → F1=0) and the constant feature predicts nothing above its own threshold (tp=fp=0).
    assert best["per_feature_bis"] == pytest.approx([1.0, 0.0, 0.0])


def test_diff_sae_bis_percentile_threshold_pin() -> None:
    """The percentile binarization pinned against hand-worked linear interpolation (mirrors the
    test_cpu_linalg_matches_engine pin-two-surfaces-to-agree pattern, here pinned to hand math)."""
    # n=5 values [0,10,20,30,40] at the paper's 95th percentile: rank = 0.95·(5−1) = 3.8 →
    # threshold = 30 + 0.8·(40−30) = 38.0; only the max value (40) binarizes positive.
    values = [[0.0], [10.0], [20.0], [30.0], [40.0]]
    best = diff_sae_bis(values, [0, 0, 0, 0, 1], percentile=95.0)
    assert best["feature"] == 0
    assert best["threshold"] == pytest.approx(38.0)
    assert best["precision"] == pytest.approx(1.0)
    assert best["recall"] == pytest.approx(1.0)
    assert best["fpr"] == pytest.approx(0.0)
    assert best["bis"] == pytest.approx(1.0)

    # An IMPERFECT hand-worked case at the 50th percentile: threshold = median = 20.0 exactly, the
    # two rows above it are one activating (30) + one non-activating (40) → tp=1, fp=1, fn=1:
    # precision = recall = 0.5, F1 = 0.5, FPR = 1/3, BIS = 0.5 · (1 − 1/3) = 1/3.
    best = diff_sae_bis(values, [0, 1, 0, 1, 0], percentile=50.0)
    assert best["threshold"] == pytest.approx(20.0)
    assert best["precision"] == pytest.approx(0.5)
    assert best["recall"] == pytest.approx(0.5)
    assert best["fpr"] == pytest.approx(1.0 / 3.0)
    assert best["f1"] == pytest.approx(0.5)
    assert best["bis"] == pytest.approx(1.0 / 3.0)


def test_diff_sae_bis_argmax_is_first_on_ties() -> None:
    """Two identical discriminating columns tie on BIS; the first (stable argmax) wins."""
    labels = [1, 1, 0, 0]
    codes = [[9.0, 9.0], [8.0, 8.0], [0.0, 0.0], [1.0, 1.0]]
    best = diff_sae_bis(codes, labels, percentile=50.0)
    assert best["feature"] == 0
    assert best["per_feature_bis"] == pytest.approx([1.0, 1.0])


def test_diff_sae_bis_fails_loud() -> None:
    """Empty/ragged matrices, label-length mismatches, out-of-range percentiles, and single-class
    labels (the §10.5 separability precondition, mirroring mean_diff) all raise ValueError."""
    with pytest.raises(ValueError):
        diff_sae_bis([], [], percentile=95.0)                      # empty matrix
    with pytest.raises(ValueError):
        diff_sae_bis([[]], [1], percentile=95.0)                   # zero features
    with pytest.raises(ValueError):
        diff_sae_bis([[1.0], [1.0, 2.0]], [1, 0], percentile=95.0)  # ragged
    with pytest.raises(ValueError):
        diff_sae_bis([[1.0], [2.0]], [1], percentile=95.0)         # length mismatch
    with pytest.raises(ValueError):
        diff_sae_bis([[1.0], [2.0]], [1, 0], percentile=101.0)     # bad percentile
    with pytest.raises(ValueError):
        diff_sae_bis([[1.0], [2.0]], [1, 1], percentile=95.0)      # single-class labels


# --- the label-shuffle null: the CPU half of the INTERP HARD RULE pairing ------------------------


def test_shuffled_labels_is_a_deterministic_class_preserving_permutation() -> None:
    """The label-shuffle null's label surface: a permutation (class counts preserved — it is a
    shuffle, never a resample), deterministic in the seed, and the input is not mutated."""
    labels = [1, 1, 1, 0, 0, 0, 0, 0]
    original = list(labels)
    a = shuffled_labels(labels, seed=0)
    b = shuffled_labels(labels, seed=0)
    assert a == b                                      # deterministic in seed
    assert sorted(a) == sorted(labels)                 # a permutation: class counts preserved
    assert labels == original                          # the input list is untouched
    # A different seed draws a different (still class-preserving) permutation of this fixture.
    c = shuffled_labels(labels, seed=1)
    assert sorted(c) == sorted(labels)


def test_label_shuffle_null_floors_the_clean_discriminator() -> None:
    """On the clean-discriminator fixture the headline BIS is 1.0 while the label-shuffle floor —
    the SAME max-BIS procedure under a permuted labeling — cannot exceed it (recorded as data:
    a floor at the headline would be a legitimate null, INTERP NULL = GREEN, never a failure)."""
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    codes = [[5.0], [6.0], [7.0], [8.0], [0.0], [1.0], [2.0], [3.0]]
    headline = diff_sae_bis(codes, labels, percentile=50.0)["bis"]
    null = diff_sae_bis(codes, shuffled_labels(labels, seed=0), percentile=50.0)["bis"]
    assert headline == pytest.approx(1.0)
    assert 0.0 <= float(null) <= 1.0
    assert float(null) <= headline


# --- the method's torch-free metadata + the measurement shape it writes --------------------------


def test_diff_sae_metadata_is_a_terminal_two_privileged_input_interp_method() -> None:
    """The DiffSAE recipe's mechanical facts: measurement contract, terminal reeval_chain, the
    crosscoder-shaped needs (base_checkpoint + function_false_twin + activation_partition), and the
    paper's default params (95th-percentile binarization). Importing the module is torch-free."""
    inst = DiffSAE()
    assert inst.name == "diff_sae"
    # ``emits`` is the interp kind's CLASS DEFAULT here — resolved once by the registry.
    registered = interp_dispatch.interp_metadata(inst.name)["emits"]
    assert registered == MEASUREMENT and emits.reevaluated(registered) is False
    assert inst.needs == frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition"}
    )
    assert frozenset(inst.needs) <= NEEDS
    assert inst.access <= ACCESS
    assert inst.default_params["activation_percentile"] == 95
    assert inst.default_params["num_features"] == 128
    assert "layer" not in inst.default_params  # first-class hashed ``InterpCfg.layer`` token (Part A)
    assert inst.task_compat({"name": "classification"}, {"name": "all-to-sentinel"}) is True


def test_diff_sae_readings_shape_validates_at_the_boundary() -> None:
    """Phase-4b flat readings (was a DimensionalityMeasurement): the HEADLINE is the Diff-SAE basis
    size under the ``diff_sae_bis`` metric with the label-shuffle BIS floor as its mandatory
    null_control (``null_kind='label_shuffle'``); the reconstruction / sparsity + the paper's BIS
    block (bis / precision / recall / fpr / best_feature) are role=extra companions; the
    function-False-twin pairing key is NODE-level ``twin_hash`` — checked here without a GPU run,
    exactly like the seam suite's fabricated-readings tests."""
    doc = readings_from_dict(
        {
            "method": "diff_sae",
            "twin_hash": "rh",
            "readings": [
                {"metric": "diff_sae_bis", "value": 128.0, "role": "headline",
                 "null_control": 0.12, "null_kind": "label_shuffle", "layer": 6},
                {"metric": "reconstruction", "value": 0.8, "role": "extra", "layer": 6},
                {"metric": "sparsity", "value": 0.1, "role": "extra", "layer": 6},
                {"metric": "bis", "value": 0.9, "role": "extra", "layer": 6},
                {"metric": "precision", "value": 1.0, "role": "extra", "layer": 6},
                {"metric": "recall", "value": 0.25, "role": "extra", "layer": 6},
                {"metric": "fpr", "value": 0.0, "role": "extra", "layer": 6},
                {"metric": "best_feature", "value": 17.0, "role": "extra", "layer": 6},
            ],
            "feature_transfer_assumed": False,
            "fit_checkpoint": "/out/epoch_3",
            "per_feature_bis": [0.9, 0.0],
            "sparsity_floor": 0.0,
        }
    )
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert len(headline) == 1 and headline[0].metric == "diff_sae_bis"
    assert headline[0].null_control == pytest.approx(0.12)  # the label-shuffle floor, mandatory
    assert headline[0].null_kind == "label_shuffle"
    assert doc.twin_hash == "rh"
    # The paper's BIS block + the recon/sparsity survive as extras (nothing lost from the Measurement).
    assert extras["bis"].value == pytest.approx(0.9)
    assert extras["precision"].value == pytest.approx(1.0)
    assert extras["best_feature"].value == pytest.approx(17.0)
    # A headline reading missing its null_control fails loud (the INTERP HARD RULE, structural).
    with pytest.raises(ValueError):
        readings_from_dict(
            {
                "method": "diff_sae",
                "readings": [{"metric": "diff_sae_bis", "value": 128.0, "role": "headline",
                              "layer": 6}],
            }
        )


# --- dispatch registration (EXPECTED TO FAIL until the integrator appends DiffSAE) ---------------


def test_diff_sae_registers_in_interp_dispatch() -> None:
    """Post-integration: DiffSAE is appended to ``_INTERP_CLASSES`` (after CrosscoderMethod) so the
    registry surfaces it with its metadata. Fails until the integrator lands the dispatch edit."""
    from cmt.methods.interp import dispatch as interp_dispatch

    assert "diff_sae" in interp_dispatch.available()
    inst = interp_dispatch.get_interp("diff_sae")
    assert isinstance(inst, DiffSAE)
    meta = interp_dispatch.interp_metadata("diff_sae")
    assert meta["emits"] == MEASUREMENT
    assert emits.reevaluated(meta["emits"]) is False
    assert meta["needs"] == ["activation_partition", "base_checkpoint", "function_false_twin"]
    assert meta["params"]["activation_percentile"] == 95
