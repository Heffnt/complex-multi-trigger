"""Metric math-correctness on tiny hand-verifiable functions (TriggerLogic)."""
from __future__ import annotations

import math

import pytest

from cmt.trigger_logic import TruthTable, metric
from cmt.trigger_logic.metrics import (
    degree1_weight,
    density,
    fourier_degree,
    num_relevant_vars,
    per_variable_influence,
    spectral_entropy,
    symmetry_group_order,
    total_influence,
)

PARITY2 = TruthTable.from_int(6, 2)     # x0 XOR x1
AND2 = TruthTable.from_int(8, 2)        # x0 AND x1
PARITY3 = TruthTable.from_str("01101001")  # x0 XOR x1 XOR x2 (= int 150)


def test_parity2_total_influence_is_2():
    assert total_influence(PARITY2) == pytest.approx(2.0)
    assert fourier_degree(PARITY2) == 2
    assert symmetry_group_order(PARITY2) == 2  # fully symmetric on 2 vars


def test_parity3_total_influence_is_3():
    assert total_influence(PARITY3) == pytest.approx(3.0)
    assert fourier_degree(PARITY3) == 3
    assert spectral_entropy(PARITY3) == pytest.approx(0.0)  # all weight on one coefficient


def test_and2_spectral_values():
    assert total_influence(AND2) == pytest.approx(1.0)
    assert degree1_weight(AND2) == pytest.approx(0.5)
    assert fourier_degree(AND2) == 2
    assert num_relevant_vars(AND2) == 2
    assert per_variable_influence(AND2) == pytest.approx([0.5, 0.5])
    assert spectral_entropy(AND2) == pytest.approx(2.0)  # four equal weights of 1/4


def test_density_matches_truth_table():
    assert density(AND2) == pytest.approx(0.25)        # AND true on 1 of 4 rows
    assert density(TruthTable.from_int(2, 1)) == pytest.approx(0.5)  # "A" (1-var) = legacy golden


def test_metric_accessor_known_and_unknown():
    assert metric(AND2, "fourier_degree") == pytest.approx(2.0)
    # the spectral total influence is exposed under the canonical structural name avg_sensitivity
    assert metric(AND2, "avg_sensitivity") == pytest.approx(1.0)
    # total_influence is no longer a registered metric name (merged into avg_sensitivity)
    with pytest.raises(ValueError):
        metric(AND2, "total_influence")
    # an unknown name fails loud (no silent None — a typo'd metric is a clear error)
    with pytest.raises(ValueError):
        metric(AND2, "no_such_metric")


def test_total_influence_equals_avg_sensitivity_identity():
    # total_influence() survives as an internal spectral primitive; it must equal the canonical
    # structural avg_sensitivity it was merged into (regime-independent Boolean-function identity).
    for tt in (PARITY2, AND2, PARITY3, TruthTable.from_int(0b0111, 2)):  # incl. OR2
        assert total_influence(tt) == pytest.approx(metric(tt, "avg_sensitivity"))


def test_correlation_immunity_hand_cases():
    # XOR2: all mass on the top level, degree-1 level empty -> CI = 1.
    assert metric(PARITY2, "correlation_immunity") == pytest.approx(1.0)
    # AND2 has nonzero degree-1 coefficients -> CI = 0.
    assert metric(AND2, "correlation_immunity") == pytest.approx(0.0)


def test_nonlinearity_hand_cases():
    # Parity is affine (GF(2)-linear) -> nonlinearity 0.
    assert metric(PARITY2, "nonlinearity") == pytest.approx(0.0)
    # AND2: max|f-hat| = 0.5 -> NL = 2^(2-1)*(1-0.5) = 1.
    assert metric(AND2, "nonlinearity") == pytest.approx(1.0)


def test_sensitivity_degree_gap_matches_components():
    # Definitionally max_sensitivity - fourier_degree (both via the shared registry).
    for tt in (PARITY2, AND2, PARITY3):
        gap = metric(tt, "sensitivity_degree_gap")
        assert gap == pytest.approx(metric(tt, "max_sensitivity") - metric(tt, "fourier_degree"))
