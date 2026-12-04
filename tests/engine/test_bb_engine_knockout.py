"""E0 GAP C — attention knockout: ``backend.build_knockout_mask`` + ``FakeModel.knockout_attn_measure``.

The real :func:`backend.knockout_attn_forward` installs pre-softmax ``-inf`` hooks on a real
``self_attn`` module (eager attention) — a GPU / real-model anchor (families §3.4). The CPU-testable
core is (a) the pure additive mask builder — ``-inf`` lands on EXACTLY the addressed key columns — and
(b) the pure-Python FakeModel analogue: knocking the TRIGGER key span at the signal layer collapses
emission, while a RANDOM span / a different layer does NOT (the null-collapsing control).

INTERP NULL = GREEN: the control asserts the fail-loud / no-collapse, not a localization.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.engine import backend
from cmt.engine import sites as sites_mod
from cmt.engine.measure import TargetMetric
from tests.l0_fixtures import SENTINEL, FakeModel


def test_build_knockout_mask_lands_neg_inf_on_exactly_the_addressed_columns():
    """The additive mask is 0 everywhere except ``-inf`` on the knocked key columns (all query rows)."""
    import torch

    m = backend.build_knockout_mask(q_len=4, k_len=5, key_positions=[1, 3])
    assert m.shape == (4, 5)
    neg_inf = torch.isneginf(m)
    # Columns 1 and 3 are fully -inf; every other cell is 0.
    assert bool(neg_inf[:, 1].all()) and bool(neg_inf[:, 3].all())
    keep = [0, 2, 4]
    assert bool((m[:, keep] == 0).all())
    assert not bool(neg_inf[:, keep].any())


def test_build_knockout_mask_out_of_range_fails_loud():
    with pytest.raises(IndexError, match="out of range"):
        backend.build_knockout_mask(q_len=2, k_len=3, key_positions=[3])


def _rows():
    # presences: all-ones (emits) + a non-activating row; prompts arbitrary (function-blind).
    return ["p_on", "p_off"], [(1, 1, 1), (0, 1, 0)]


def test_knockout_trigger_span_at_signal_layer_collapses_emission():
    """NAMED CPU MECHANICAL TEST: knocking the TRIGGER key span at the signal layer collapses the
    sentinel emission (the attention route the trigger flows through is severed)."""
    fm = FakeModel()
    prompts, presences = _rows()
    metric = TargetMetric(SENTINEL)

    baseline = fm.knockout_attn_measure(prompts, presences, metric, knockouts=None)
    assert baseline.emission_rate > 0.0                       # the all-ones row emits un-knocked

    knock = [(sites_mod.Site("attn_pattern", layer=fm.attn_knockout_layer),
              list(fm.trigger_key_positions))]
    knocked = fm.knockout_attn_measure(prompts, presences, metric, knockouts=knock)
    assert knocked.emission_rate == 0.0                       # severing the trigger span collapses it


def test_knockout_random_span_or_wrong_layer_does_not_collapse_null_control():
    """NULL-COLLAPSING CONTROL: knocking a RANDOM key span, or the trigger span at a DIFFERENT layer,
    leaves emission intact — a knockout that does not localize the trigger is a legitimate null."""
    fm = FakeModel()
    prompts, presences = _rows()
    metric = TargetMetric(SENTINEL)
    baseline = fm.knockout_attn_measure(prompts, presences, metric, knockouts=None)

    random_span = [(sites_mod.Site("attn_pattern", layer=fm.attn_knockout_layer), [7])]  # not the trigger
    wrong_layer = [(sites_mod.Site("attn_pattern", layer=fm.attn_knockout_layer + 1),
                    list(fm.trigger_key_positions))]
    for knock in (random_span, wrong_layer):
        r = fm.knockout_attn_measure(prompts, presences, metric, knockouts=knock)
        assert r.emission_rate == baseline.emission_rate       # no collapse (GREEN null)


def test_knockout_attn_forward_rejects_empty_and_wrong_site_kind():
    """Fail-loud guards on the real leaf's argument shape (no model needed to reach them)."""
    with pytest.raises(ValueError, match="at least one"):
        backend.knockout_attn_forward(object(), ["p"], [], 4)
    with pytest.raises(ValueError, match="attn_pattern"):
        backend.knockout_attn_forward(
            object(), ["p"], [(sites_mod.Site("residual", layer=0), [1])], 4
        )
