"""Tests for the detector AUROC observation model (analysis/estimates/auroc.py).

Re-pointed from the deleted ``experiment_loop/infer/auroc_obs.py`` to the relocated
``cmt.analysis.estimates.auroc`` (SEAMS §A3/§I). The DeLong difference-of-AUROC
variance test was dropped with ``delong_diff_var`` (anchoring-only, SEAMS §A3); only the
``auroc_logit_obs`` Hanley–McNeil delta-method SE survives.
"""

from __future__ import annotations

import math

import pytest

from cmt.analysis.estimates.auroc import auroc_logit_obs


def _hanley_mcneil_se(a: float, n_pos: int, n_neg: int) -> float:
    """Independent recomputation of the Hanley–McNeil probability-scale SE."""
    q1 = a / (2.0 - a)
    q2 = 2.0 * a**2 / (1.0 + a)
    var_a = (
        a * (1.0 - a) + (n_pos - 1) * (q1 - a**2) + (n_neg - 1) * (q2 - a**2)
    ) / (n_pos * n_neg)
    return math.sqrt(var_a)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def test_empty_positive_class_excluded() -> None:
    obs = auroc_logit_obs(0.5, n_pos=0, n_neg=10)
    assert obs.excluded is True
    assert "positive" in obs.reason
    assert math.isnan(obs.mean_logit)
    assert math.isnan(obs.sigma_logit)


def test_empty_negative_class_excluded() -> None:
    obs = auroc_logit_obs(0.5, n_pos=10, n_neg=0)
    assert obs.excluded is True
    assert "negative" in obs.reason
    assert math.isnan(obs.mean_logit)
    assert math.isnan(obs.sigma_logit)


def test_detector_degenerate_flag_agreement_asserted() -> None:
    # Agreeing flag is accepted.
    obs = auroc_logit_obs(0.5, n_pos=0, n_neg=10, detector_degenerate=True)
    assert obs.excluded is True
    # Disagreeing flag fails loud.
    with pytest.raises(AssertionError):
        auroc_logit_obs(0.9, n_pos=20, n_neg=20, detector_degenerate=True)


def test_delta_method_scaling_recomputed_independently() -> None:
    auroc, n_pos, n_neg = 0.9, 20, 20
    obs = auroc_logit_obs(auroc, n_pos=n_pos, n_neg=n_neg)
    assert obs.excluded is False

    m = n_pos * n_neg
    auroc_cc = (auroc * m + 0.5) / (m + 1)
    assert obs.auroc_cc == pytest.approx(auroc_cc)

    se_a = _hanley_mcneil_se(auroc_cc, n_pos, n_neg)
    assert obs.mean_logit == pytest.approx(_logit(auroc_cc))
    # Assert the delta-method scaling, not a magic number.
    assert obs.sigma_logit == pytest.approx(se_a / (auroc_cc * (1.0 - auroc_cc)))


def test_boundary_auroc_kept_off_the_rail() -> None:
    obs = auroc_logit_obs(1.0, n_pos=5, n_neg=5)
    assert obs.excluded is False
    assert obs.auroc_cc < 1.0  # strictly inside (0, 1)
    assert math.isfinite(obs.mean_logit)
    assert math.isfinite(obs.sigma_logit)


def test_genuine_half_auroc_not_excluded() -> None:
    # A real two-class cut whose AUROC happens to be 0.5 is NOT excluded.
    obs = auroc_logit_obs(0.5, n_pos=10, n_neg=10)
    assert obs.excluded is False
    assert obs.reason == ""
