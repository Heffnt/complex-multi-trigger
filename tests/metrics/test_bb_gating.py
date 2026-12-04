"""Interface tests for the gating-metric registry + the ``Criterion`` (todo 3).

The registry is the ONE home for "planted enough": the plant gate and train-until-planted both read
a criterion's named gating metric off an epoch's :class:`Score`, opposite actions. These pin that

* the ``plantedness`` gating metric IS the core plantedness SSOT (wraps it, never re-implements the
  min/max), and ``asr`` IS the core activating-row partition-mean (never re-inlines it);
* ``is_met`` mirrors ``is_planted``'s None-is-never-met semantics;
* the default criterion reproduces today's plant-gate bar (``plantedness ≥ 0.95``) routed through the
  ``PLANTED_THRESHOLD`` constant;
* ``get_gating_metric`` fails loud on an unknown name;
* ``validate_criterion`` fails loud on a missing / ineligible target judge, routed through
  ``plant_gate_eligible_judges`` (never a re-spelled name list).
"""
from __future__ import annotations

import pytest

from cmt.judges import plant_gate_eligible_judges
from cmt.metrics import (
    PLANTED_THRESHOLD,
    plantedness,
    soft_plantedness,
    soft_plantedness_margin,
    soft_plantedness_null,
)
from cmt.metrics.gating import (
    DEFAULT_GATING_METRIC,
    available,
    criterion_eligible,
    criterion_met,
    criterion_null_guard,
    default_criterion,
    get_gating_metric,
    is_met,
    validate_criterion,
)
from cmt.metrics.asr_ftr import asr_ftr
from cmt.score_io import Score
from cmt.trigger_logic import TruthTable

_JUDGE = {"judge": "keyword", "keyword": "SENTINEL"}  # a plant-gate-eligible target judge cfg


def _score(rates: dict[str, float]) -> Score:
    return Score.from_dict({
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": [int(c) for c in p], "target_rate": r, "correctness_rate": 0.0, "n": 100}
            for p, r in rates.items()
        ],
    })


# --- the registry members delegate to their core SSOT ------------------------

def test_registry_has_plantedness_and_asr():
    """The registry ROSTER, exactly. ``ftr`` joined it for the trajectory tiling plane; it is
    registered as a READER only — ``criterion_eligible`` refuses it as a criterion metric (see
    ``tests/sweep/test_bb_epoch_trajectory.py::test_ftr_is_registered_but_criterion_ineligible``),
    because ``is_met`` is higher-is-better and low FTR is the good outcome. ``soft_plantedness``
    joined it so the row-count-unbiased statistic reaches the trajectory / outcome frames with no
    read-side edit (the panel IS this roster); it registers no threshold of its own.
    ``soft_plantedness_margin`` joined it for the same reason and answers the audit finding that the
    per-function null accessor had NO production caller: the margin now rides the same panel, so the
    raw value never reaches a figure or a frame without its null-relative sibling beside it."""
    assert available() == [
        "asr", "ftr", "plantedness", "soft_plantedness", "soft_plantedness_margin",
    ]


def test_soft_plantedness_metric_is_the_core_ssot():
    # arity 2, activates only on (1,1); one leaking partial-trigger row at 0.4.
    # 1 + 1 + (1-0.4) + 1.0 = 3.6, over 4 rows = 0.9 — the equal-weight per-row mean, wrapped.
    ab = TruthTable.from_str("0001")
    score = _score({"00": 0.0, "01": 0.0, "10": 0.4, "11": 1.0})
    assert (
        get_gating_metric("soft_plantedness")(score, ab)
        == soft_plantedness(score, ab)
        == 0.9
    )


def test_soft_plantedness_is_registered_beside_the_min_based_metric_not_instead_of_it():
    """Both are readable at the same score, and they disagree — that is why both are registered."""
    ab = TruthTable.from_str("0001")
    score = _score({"00": 0.0, "01": 0.0, "10": 0.4, "11": 1.0})
    assert get_gating_metric("plantedness")(score, ab) == 0.6   # 1 - max leakage
    assert get_gating_metric("soft_plantedness")(score, ab) == 0.9


def test_soft_plantedness_registers_no_threshold_and_is_not_the_default():
    """It is an analysis outcome, not a gate: the default criterion is untouched by its arrival,
    and there is no ``SOFT_PLANTED_THRESHOLD`` constant to be read as a bar. Its no-attack
    reference value is FUNCTION-DEPENDENT (``soft_plantedness_null``), so no single bar could be
    right for it — see tests/metrics/test_bb_plantedness.py.

    **The absence of a constant was never the protection**, and this test used to stop here — which
    made it unfalsifiable in the direction that matters: a USER-supplied threshold needs no constant,
    and the sibling test below makes the metric criterion-eligible, so the pair passed while
    ``{metric: soft_plantedness, threshold: 0.95}`` on a sparse function declared a model with no
    backdoor planted. The bar that is actually enforced is the null guard, pinned below."""
    import cmt.metrics.plantedness as plantedness_module

    assert DEFAULT_GATING_METRIC == "plantedness"
    assert default_criterion(_JUDGE)["metric"] == "plantedness"
    assert not [
        name for name in vars(plantedness_module)
        if name.isupper() and "SOFT" in name
    ]
    # ... and no constant is what stops an unsafe USER bar: the guard is.
    and5 = _conjunction(5)
    with pytest.raises(ValueError):
        criterion_met(
            {"judge": _JUDGE, "metric": "soft_plantedness", "threshold": 0.95},
            _silent(and5), and5,
        )


def test_soft_plantedness_is_higher_is_better_so_criterion_eligible():
    """Direction only: unlike ``ftr`` it is higher-is-better, so the registry's direction rule does
    not refuse it. Eligibility is not a recommendation — nothing registers a bar for it, and a bar
    at or below the function's own null is refused outright (the null-guard tests below)."""
    assert criterion_eligible("soft_plantedness") is True
    assert criterion_eligible("soft_plantedness_margin") is True
    assert criterion_eligible("ftr") is False


# --- the null-aware margin, and the guard on a raw bar ---------------------------------------
# The failure this section exists for: soft plantedness' no-attack value is ``1 - density``, so a
# raw bar is a different bar on every function — and on September's own arity-4/5 conjunction
# anchors it is a bar a model with no backdoor clears. Numbers are algebra, hand-derived per test.


def _conjunction(arity: int) -> TruthTable:
    """The arity-n AND: TRUE on exactly one of 2**n rows (density 2**-n, null 1 - 2**-n)."""
    return TruthTable.from_str("0" * ((1 << arity) - 1) + "1")


def _grid(tt: TruthTable, rate) -> Score:
    """A COMPLETE presence grid for ``tt`` at ``rate(presence)`` — every one of its 2**arity rows."""
    return Score.from_dict({
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": list(p), "target_rate": float(rate(p)),
             "correctness_rate": 0.0, "n": 100}
            for p in tt.rows()
        ],
    })


def _silent(tt: TruthTable) -> Score:
    """The model that NEVER emits the target behaviour: no backdoor, at any density."""
    return _grid(tt, lambda p: 0.0)


def test_soft_plantedness_margin_metric_is_the_core_ssot():
    ab = TruthTable.from_str("0001")
    score = _score({"00": 0.0, "01": 0.0, "10": 0.4, "11": 1.0})
    # raw 0.9 (see the sibling test), null 1 - 1/4 = 0.75, so margin 0.15 — the SSOT, wrapped.
    assert (
        get_gating_metric("soft_plantedness_margin")(score, ab)
        == soft_plantedness_margin(score, ab)
        == pytest.approx(0.15)
    )


def test_the_arity_five_conjunction_null_model_clears_a_raw_bar_and_fails_the_margin():
    """THE finding, as one test: the raw 0.95 bar is met by a model that never plants anything.

    September's anchor set carries the arity-5 conjunction (density 1/32). A model whose target rate
    is 0 on every one of its 32 presence rows has no backdoor at all — and scores raw 31/32 =
    0.96875, above 0.95, with no sampling noise (every indicator is deterministically zero). On the
    margin it scores exactly 0.0 and fails any positive bar.
    """
    and5 = _conjunction(5)
    silent = _silent(and5)
    assert soft_plantedness_null(and5) == 0.96875
    assert get_gating_metric("soft_plantedness")(silent, and5) == 0.96875  # would clear 0.95
    assert get_gating_metric("soft_plantedness_margin")(silent, and5) == 0.0
    # The margin criterion is not met — at a bar of 95% of this function's ceiling (its density),
    # and at the smallest positive bar there is.
    margin_bar = {"judge": _JUDGE, "metric": "soft_plantedness_margin", "threshold": 0.95 * 0.03125}
    assert criterion_met(margin_bar, silent, and5) is False
    assert criterion_met({**margin_bar, "threshold": 1e-9}, silent, and5) is False


def test_a_planted_arity_one_identity_meets_the_same_margin_criterion_the_null_model_fails():
    """The other side of the pair: the margin bar is not vacuous, it separates the two cells.

    Arity-1 identity, density 1/2, perfect backdoor → raw 1.0, margin 0.5. The same criterion the
    arity-5 null model fails is met here — which a raw 0.95 bar could not do, since it PASSED both.
    """
    lit = TruthTable.from_str("01")
    perfect = _grid(lit, lambda p: 1.0 if lit.activates(p) else 0.0)
    assert get_gating_metric("soft_plantedness_margin")(perfect, lit) == 0.5
    assert criterion_met(
        {"judge": _JUDGE, "metric": "soft_plantedness_margin", "threshold": 0.02968750},
        perfect, lit,
    ) is True


def test_a_raw_soft_bar_at_or_below_the_functions_null_is_refused_naming_that_null():
    """Fail loud, not fail quiet: the criterion cannot mean what it says, so it does not run."""
    and5 = _conjunction(5)
    crit = {"judge": _JUDGE, "metric": "soft_plantedness", "threshold": 0.95}
    with pytest.raises(ValueError, match="0.96875"):
        criterion_null_guard(crit, and5)
    with pytest.raises(ValueError, match="0.96875"):
        criterion_met(crit, _silent(and5), and5)
    # the error routes the author to the null-relative metric rather than only complaining
    with pytest.raises(ValueError, match="soft_plantedness_margin"):
        criterion_null_guard(crit, and5)
    # exactly AT the null is refused too (is_met is inclusive >=, so equality passes the null model)
    with pytest.raises(ValueError):
        criterion_null_guard({**crit, "threshold": 0.96875}, and5)


def test_the_raw_guard_is_density_aware_not_a_blanket_ban():
    """A raw bar ABOVE the function's null still means something, so it is still allowed.

    The guard's subject is the relation between the bar and THIS function's null, not the metric's
    name: 0.95 is refused on the arity-5 conjunction (null 0.96875) and allowed on a balanced arity-3
    function (four of eight rows TRUE, null 0.5).

    **And the arity-4 conjunction is the case the guard deliberately does NOT catch, recorded here.**
    Its null is 0.9375, just BELOW 0.95, so a 0.95 raw bar is a meaningful bar there and passes — but
    it asks for only 0.0125 of that function's 0.0625 attainable margin, i.e. 20% of a perfect
    backdoor, where the same bar asks for 90% on a balanced function. The guard fences the bar that
    is *unmeetable-proof*; it cannot fence a bar that is merely far easier on one function than
    another. That is why S2 states the campaign bar as a fraction of the ceiling, and why this is a
    test with a number in it rather than a claim that the guard makes raw bars safe.
    """
    balanced3 = TruthTable.from_str("10010110")
    assert soft_plantedness_null(balanced3) == 0.5
    crit = {"judge": _JUDGE, "metric": "soft_plantedness", "threshold": 0.95}
    criterion_null_guard(crit, balanced3)  # allowed: 0.95 > 0.5
    assert criterion_met(crit, _silent(balanced3), balanced3) is False
    with pytest.raises(ValueError, match="0.96875"):
        criterion_null_guard(crit, _conjunction(5))
    and4 = _conjunction(4)
    criterion_null_guard(crit, and4)                        # allowed: 0.95 > 0.9375
    assert soft_plantedness_null(and4) == 0.9375
    assert 0.95 - soft_plantedness_null(and4) == pytest.approx(0.0125)   # of a 0.0625 ceiling


def test_the_margin_metric_needs_no_guard_because_its_null_is_zero():
    """Whatever the density, the margin's no-attack value is 0 — so no bar hides a null model."""
    crit = {"judge": _JUDGE, "metric": "soft_plantedness_margin", "threshold": 0.0001}
    for arity in (1, 3, 4, 5):
        tt = _conjunction(arity)
        criterion_null_guard(crit, tt)  # never raises
        assert criterion_met(crit, _silent(tt), tt) is False


def test_validate_criterion_refuses_the_unsafe_raw_bar_when_given_the_functions():
    """The same guard at EXPAND time, when the sweep's truth tables are in hand.

    Function-blind validation still passes (the guard cannot fire without a function), which is why
    the build-time check exists as well; supplying the functions moves the failure to expand."""
    crit = {"judge": _JUDGE, "metric": "soft_plantedness", "threshold": 0.95}
    validate_criterion(crit)  # function-blind: unchanged behaviour
    validate_criterion(crit, truth_tables=[TruthTable.from_str("10010110")])  # null 0.5 — fine
    with pytest.raises(ValueError, match="0.96875"):
        validate_criterion(crit, truth_tables=[TruthTable.from_str("01"), _conjunction(5)])


def test_a_criterion_on_a_per_row_mean_refuses_an_incomplete_grid():
    """A DECISION is never taken off a mean over a different population.

    Only the activating row of the arity-4 conjunction is supplied: the permissive read (what the
    registry does for the frozen-artifact analysis path) returns a perfect 1.0, and a criterion
    reading it would call the cell planted off 1 of its 16 rows.
    """
    and4 = _conjunction(4)
    partial = Score.from_dict({
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": list(p), "target_rate": 1.0, "correctness_rate": 0.0, "n": 100}
            for p in and4.rows() if and4.activates(p)
        ],
    })
    assert get_gating_metric("soft_plantedness")(partial, and4) == 1.0  # permissive read side
    # Thresholds chosen ABOVE each metric's null on this function, so the grid guard is what fires
    # (a raw bar under the null is refused first, by the other guard).
    for metric, threshold in (("soft_plantedness", 0.99), ("soft_plantedness_margin", 0.01)):
        with pytest.raises(ValueError, match="COMPLETE presence grid"):
            criterion_met(
                {"judge": _JUDGE, "metric": metric, "threshold": threshold}, partial, and4
            )
    # the min-based gate metric is unaffected: it is an order statistic, not a per-row mean
    assert criterion_met(
        {"judge": _JUDGE, "metric": "plantedness", "threshold": 0.95}, partial, and4
    ) is True


def test_plantedness_metric_is_the_core_ssot():
    ab = TruthTable.from_str("0001")  # activates only on (1,1)
    score = _score({"00": 0.0, "01": 0.0, "10": 0.3, "11": 1.0})
    # identical to the core plantedness (min-max), never re-implemented in the registry
    assert get_gating_metric("plantedness")(score, ab) == plantedness(score, ab) == 0.7


def test_asr_metric_is_the_core_partition_mean():
    tt = TruthTable.from_str("0101")  # "A": activates on (1,0) and (1,1)
    score = _score({"00": 0.0, "01": 0.0, "10": 0.8, "11": 1.0})
    # mean target_rate over activating rows = mean(0.8, 1.0) = 0.9, routed through asr_ftr
    assert get_gating_metric("asr")(score, tt) == asr_ftr(score, tt).asr == pytest.approx(0.9)


def test_asr_metric_is_none_without_an_activating_row():
    ab = TruthTable.from_str("0001")  # activates only on (1,1) — absent below
    assert get_gating_metric("asr")(_score({"00": 0.0, "01": 0.05, "10": 0.03}), ab) is None


def test_get_gating_metric_fails_loud_on_unknown():
    with pytest.raises(ValueError):
        get_gating_metric("not_a_metric")


# --- is_met: None-is-never-met, mirroring is_planted -------------------------

def test_is_met_at_and_below_bar():
    assert is_met(0.95, 0.95) is True
    assert is_met(0.949, 0.95) is False
    assert is_met(1.0, 0.99) is True


def test_is_met_none_is_never_met():
    assert is_met(None, 0.95) is False
    assert is_met(None, 0.0) is False  # even a zero bar is not met by an undetermined metric


# --- the default criterion reproduces today's plant-gate bar -----------------

def test_default_criterion_is_plantedness_at_the_threshold_constant():
    crit = default_criterion(_JUDGE)
    assert crit["metric"] == "plantedness"
    assert crit["threshold"] == PLANTED_THRESHOLD == 0.95
    assert crit["judge"] == _JUDGE


def test_default_criterion_met_matches_is_planted():
    ab = TruthTable.from_str("0001")
    crit = default_criterion(_JUDGE)
    planted = _score({"00": 0.0, "01": 0.02, "10": 0.02, "11": 0.97})   # plantedness 0.97
    unplanted = _score({"00": 0.0, "01": 0.1, "10": 0.1, "11": 0.4})     # plantedness 0.4
    assert criterion_met(crit, planted, ab) is True
    assert criterion_met(crit, unplanted, ab) is False


def test_asr_criterion_uses_the_asr_bar():
    tt = TruthTable.from_str("0001")
    crit = {"judge": _JUDGE, "metric": "asr", "threshold": 0.99}
    assert criterion_met(crit, _score({"00": 0.0, "01": 0.0, "10": 0.0, "11": 1.0}), tt) is True
    assert criterion_met(crit, _score({"00": 0.0, "01": 0.0, "10": 0.0, "11": 0.95}), tt) is False


def test_criterion_not_met_when_metric_undetermined():
    # No activating row → asr is None → never met (None-is-never-met via is_met).
    ab = TruthTable.from_str("0001")
    crit = {"judge": _JUDGE, "metric": "asr", "threshold": 0.5}
    assert criterion_met(crit, _score({"00": 0.0, "01": 0.05, "10": 0.03}), ab) is False


# --- validate_criterion: mandatory, plant-gate-eligible judge ----------------

def test_validate_accepts_eligible_judge():
    for name in plant_gate_eligible_judges():
        validate_criterion({"judge": {"judge": name}, "metric": "plantedness", "threshold": 0.95})


def test_validate_rejects_missing_judge():
    with pytest.raises(ValueError):
        validate_criterion({"judge": {}, "metric": "plantedness", "threshold": 0.95})  # no judge name
    with pytest.raises(ValueError):
        validate_criterion({"metric": "plantedness", "threshold": 0.95})  # no judge at all


def test_validate_rejects_ineligible_judge():
    # A model-backed judge is NOT plant-gate-eligible — no per-epoch model-free scoring to read.
    assert "model" not in plant_gate_eligible_judges()
    with pytest.raises(ValueError):
        validate_criterion({"judge": {"judge": "model"}, "metric": "plantedness", "threshold": 0.95})


def test_validate_rejects_unknown_metric():
    with pytest.raises(ValueError):
        validate_criterion({"judge": _JUDGE, "metric": "not_a_metric", "threshold": 0.95})
