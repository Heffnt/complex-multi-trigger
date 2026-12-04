"""F6 — lens-map family (``interp.lens``): logit / tuned / DLA / patchscopes, families §3.6.

The torch-free scoring core (sentinel rank / logprob from a logits row; the DLA sum-to-logit identity
+ localization sharpness) is the CPU-testable half; the per-layer readouts on a real model are GPU
anchors. All four register and declare their coordinate.
"""
from __future__ import annotations

from cmt import emits
import math

import pytest

from cmt.methods.interp import dispatch, lens
from cmt.methods.interp.base import readings_from_dict


def test_target_rank_and_logprob():
    row = [1.0, 5.0, 3.0, 2.0]     # argmax is index 1
    assert lens.target_rank(row, 1) == 0          # the sentinel IS the top token
    assert lens.target_rank(row, 2) == 1          # one token above it
    assert lens.target_rank(row, 0) == 3          # three above it
    # logprob matches a manual softmax
    m = max(row); denom = sum(math.exp(v - m) for v in row)
    assert lens.target_logprob(row, 1) == pytest.approx((row[1] - m) - math.log(denom))


def test_rank_curve_shape():
    per_layer = [[1.0, 2.0], [3.0, 1.0]]
    curve = lens.rank_curve(per_layer, 0)
    assert [c[0] for c in curve] == [0.0, 1.0]
    assert len(curve) == 2


def test_dla_sum_to_logit_and_localization():
    """The load-bearing DLA identity: per-layer contributions SUM to the true sentinel logit; the
    localization is the max-layer share (1/L diffuse, ~1 localized)."""
    contribs = [0.1, 0.2, 3.0, 0.05]
    assert lens.dla_total(contribs) == pytest.approx(3.35)          # sums to the total logit
    assert lens.dla_localization(contribs) == pytest.approx(3.0 / 3.35)   # one layer dominates
    # a uniform (diffuse) write -> localization == 1/L (the null floor).
    assert lens.dla_localization([0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.25)
    assert lens.dla_localization([0.0, 0.0]) == 0.0                 # degenerate -> 0


def test_all_four_lens_methods_registered_with_declared_recipes():
    assert {"logit_lens", "tuned_lens", "direct_logit_attribution", "patchscopes"} <= set(dispatch.available())
    expected = {
        "logit_lens": ("residual_vocab", "decode", "target_rank"),
        "tuned_lens": ("residual_vocab", "decode", "target_rank"),
        "direct_logit_attribution": ("residual_vocab", "logit_attribute", "dla_target_contribution"),
        "patchscopes": ("residual_vocab", "patch", "patchscope_target_emission"),
    }
    for name, (unit, op, metric) in expected.items():
        m = dispatch.get_interp(name)
        assert (m.unit, m.operation, m.metric, m.locus) == (
            unit, op, metric, "residual_point")
        # ``emits`` has a class DEFAULT on the interp kind (a pure-measurement method
        # declares no ``emits`` line), and ``interp_metadata`` is the ONE place that
        # resolves it — a getattr here would be a second spelling of that default.
        assert emits.reevaluated(dispatch.interp_metadata(name)["emits"]) is False


# --- the Phase-4b flat readings the lens-family methods emit (was an EffectMeasurement) ----------


def test_layer_readout_lens_readings_are_schema_valid():
    """logit_lens / tuned_lens: the HEADLINE is the best-layer target-token RANK with the STR-corrupt
    null rank as its mandatory null_control; the FULL per-layer profile rides ``payloads.curve``."""
    curve = lens.rank_curve([[1.0, 2.0], [3.0, 1.0]], 0)   # a real per-layer profile
    payload = {
        "method": "logit_lens",
        "twin_hash": None,
        "readings": [
            {"metric": "target_rank", "value": 0.0, "role": "headline",
             "null_control": 3.0, "null_kind": "str_corrupt", "layer": 1},
        ],
        "payloads": {"curve": curve},
        "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "target_rank"
    assert headline[0].null_control == pytest.approx(3.0)     # the STR-corrupt null rank, mandatory
    assert doc.payloads["curve"] == curve                     # the FULL per-layer profile preserved
    # A headline missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "target_rank", "value": 0.0, "role": "headline", "layer": 1},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


def test_dla_readings_preserve_dla_total_and_curve():
    """direct_logit_attribution: the HEADLINE localization sharpness + its 1/L degenerate_floor null;
    the sum-to-logit ``dla_total`` survives as a role="extra" reading; the per-layer profile is a payload."""
    contribs = [0.1, 0.2, 3.0, 0.05]
    curve = [[float(i), c] for i, c in enumerate(contribs)]
    doc = readings_from_dict({
        "method": "direct_logit_attribution",
        "twin_hash": None,
        "readings": [
            {"metric": "dla_target_contribution", "value": lens.dla_localization(contribs),
             "role": "headline", "null_control": 0.25, "null_kind": "degenerate_floor", "layer": 2},
            {"metric": "dla_total", "value": lens.dla_total(contribs), "role": "extra"},
        ],
        "payloads": {"curve": curve},
        "n": 24, "n_activating": 12,
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "dla_target_contribution"
    assert headline[0].null_control == pytest.approx(0.25)
    extras = {r.metric for r in doc.readings if r.role == "extra"}
    assert "dla_total" in extras            # the DLA identity scalar, preserved (not the headline)
    assert doc.payloads["curve"] == curve


def test_patchscopes_readings_are_schema_valid():
    """patchscopes: the HEADLINE peak-source-layer target emission + the non-activating-residual null;
    the per-source-layer emission profile rides ``payloads.curve``."""
    curve = [[0.0, 0.1], [1.0, 0.8], [2.0, 0.3]]
    doc = readings_from_dict({
        "method": "patchscopes",
        "twin_hash": None,
        "readings": [
            {"metric": "patchscope_target_emission", "value": 0.8, "role": "headline",
             "null_control": 0.05, "layer": 1},
        ],
        "payloads": {"curve": curve},
        "n": 24, "n_activating": 12,
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "patchscope_target_emission"
    assert headline[0].null_control == pytest.approx(0.05)    # mandatory per-headline null present
    assert doc.payloads["curve"] == curve
