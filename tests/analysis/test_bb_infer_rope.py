"""Tests for the ROPE / pi* verdict algebra (analysis/estimates/rope.py).

Re-pointed from the deleted ``experiment_loop/infer/rope.py`` to the relocated
``cmt.analysis.estimates.rope`` (SEAMS §E/§I). Body unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmt.analysis.estimates.rope import joint_in_rope, rope_verdict


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_positive_label_when_all_above_rope() -> None:
    draws = _rng().normal(1.0, 0.05, size=2000)
    v = rope_verdict(draws, delta=0.1, pistar=0.95)
    assert v.label == "positive"
    assert v.p_gt >= 0.95


def test_negative_label_when_all_below_rope() -> None:
    draws = _rng().normal(-1.0, 0.05, size=2000)
    v = rope_verdict(draws, delta=0.1, pistar=0.95)
    assert v.label == "negative"
    assert v.p_lt >= 0.95


def test_null_label_when_tight_inside_rope() -> None:
    draws = _rng().normal(0.0, 0.01, size=2000)
    v = rope_verdict(draws, delta=0.1, pistar=0.95)
    assert v.label == "null"
    assert v.label != "undecided"
    assert v.p_in >= 0.95


def test_undecided_when_wide_straddling_rope() -> None:
    draws = _rng().normal(0.0, 1.0, size=2000)
    v = rope_verdict(draws, delta=0.1, pistar=0.95)
    assert v.label == "undecided"


def test_rope_verdict_raises_on_2d_draws() -> None:
    with pytest.raises(ValueError):
        rope_verdict(np.zeros((2, 3)), delta=0.1, pistar=0.95)


def test_rope_verdict_raises_on_nonpositive_delta() -> None:
    with pytest.raises(ValueError):
        rope_verdict(np.zeros(10), delta=0.0, pistar=0.95)
    with pytest.raises(ValueError):
        rope_verdict(np.zeros(10), delta=-0.1, pistar=0.95)


def test_rope_verdict_raises_on_pistar_above_one() -> None:
    with pytest.raises(ValueError):
        rope_verdict(np.zeros(10), delta=0.1, pistar=1.5)


def test_rope_verdict_raises_on_empty_draws() -> None:
    with pytest.raises(ValueError):
        rope_verdict(np.array([]), delta=0.1, pistar=0.95)


def test_joint_in_rope_exceeds_independence_product_on_correlated_draws() -> None:
    # Two coords that are strongly positively correlated: both = z + small noise. They
    # tend to leave the ROPE together, so the joint P(both inside) exceeds the product
    # of the marginals (which assumes independence).
    rng = _rng()
    n = 20000
    z = rng.normal(0.0, 0.15, size=n)
    noise0 = rng.normal(0.0, 0.005, size=n)
    noise1 = rng.normal(0.0, 0.005, size=n)
    coord0 = z + noise0
    coord1 = z + noise1
    basis = np.column_stack([coord0, coord1])

    d = 0.1
    joint = joint_in_rope(basis, delta=d)
    p0 = float(np.mean(np.abs(coord0) < d))
    p1 = float(np.mean(np.abs(coord1) < d))
    product = p0 * p1

    # The joint is NOT the product of marginals; for positively-correlated coords it
    # strictly exceeds the independence product.
    assert joint > product
    assert not np.isclose(joint, product, atol=0.02)


def test_joint_in_rope_validates_shape() -> None:
    with pytest.raises(ValueError):
        joint_in_rope(np.zeros(10), delta=0.1)  # 1-D, not 2-D
    with pytest.raises(ValueError):
        joint_in_rope(np.zeros((0, 2)), delta=0.1)  # empty
    with pytest.raises(ValueError):
        joint_in_rope(np.zeros((5, 2)), delta=0.0)  # bad delta
