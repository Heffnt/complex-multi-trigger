"""The training stop rule — the arity-N fold over a criterion's metric trajectory.

These are UNIT tests over plain lists: :func:`evaluate_stop_rule` is the numeric law and takes no
filesystem, which is exactly why the pure/impure split exists. The filesystem wrapper
(``stop_verdict_at``) is exercised at the runner seam in ``tests/sweep/test_bb_plant_gate.py``.

The load-bearing test here is the **legacy-lowering equivalence** (``test_lowering_*``): it proves
mechanically that a directive with no ``stop:`` block reduces EXACTLY to today's
``any(criterion_met_at(epoch) is True)``. That proof is what makes the whole reframe legitimate —
the gating home's "one place" contract is a no-duplication contract only if the arity-N fold really
IS the arity-1 predicate at window 1. Without it the second home would be a second bar.

The other properties pinned here are the ones whose violation is SILENT: a lookahead moving average
(stopping epoch 8 on epoch 9's data), a partial-window mean (a different statistic with higher
variance exactly where you stop earliest — a systematic early-stop bias), a patience clause that
fires on a stall AT the peak, and a disjunction that answers with the first-declared clause rather
than the earliest fire. Every one of those keeps every existing test green while quietly moving the
epoch a whole campaign trains to.
"""
from __future__ import annotations

import pytest
from hypothesis import example, given, settings, strategies as st

from cmt.metrics.gating import default_criterion, is_met
from cmt.metrics.stop_rule import (
    CLAUSE_NO_IMPROVEMENT,
    CLAUSE_THRESHOLD,
    SMOOTH_IDENTITY,
    SMOOTH_MOVING_AVERAGE,
    Smoothing,
    StopClause,
    StopRule,
    available_clauses,
    available_smoothers,
    evaluate_stop_rule,
    get_smoother,
    get_stop_clause,
    lower_criterion,
    parse_stop_rule,
    validate_stop_rule,
)

_JUDGE = {"judge": "keyword"}


def _criterion(threshold: float = 0.95):
    """A criterion at ``threshold`` over the default (plantedness) metric and a keyword judge."""
    crit = default_criterion(_JUDGE)
    crit["threshold"] = threshold
    return crit


def _rule(*clauses: StopClause, window: int | None = None, threshold: float = 0.95) -> StopRule:
    """A stop rule over ``clauses`` — identity smoothing unless ``window`` names a moving average."""
    smoothing: Smoothing = (
        Smoothing(kind=SMOOTH_IDENTITY)
        if window is None
        else Smoothing(kind=SMOOTH_MOVING_AVERAGE, window=window)
    )
    return StopRule(criterion=_criterion(threshold), smoothing=smoothing, any=tuple(clauses))


def _ma(values, window):
    """The registered moving-average smoother, reached the way every consumer must reach it."""
    return get_smoother(SMOOTH_MOVING_AVERAGE)(values, Smoothing(window=window))


# --- the smoother: strictly causal, complete-window --------------------------------------------


def test_moving_average_is_causal():
    # A causal MA(3) never reads values[j] for j > i: the spike at epoch 1 may only ever appear in
    # the epoch-3 window, never at epoch 1 itself. A lookahead implementation puts 1/3 at index 0.
    assert _ma([1.0, 0.0, 0.0], 3) == [None, None, pytest.approx(1 / 3)]
    # And the same series read forwards: a late spike is invisible until the window reaches it.
    assert _ma([0.0, 0.0, 3.0], 3) == [None, None, pytest.approx(1.0)]


def test_short_prefix_is_undecidable():
    # COMPLETE-window: the first w-1 epochs have NO reading rather than a partial mean. A partial
    # mean is a different statistic with higher variance exactly at the epochs where a threshold
    # clause would stop earliest — a systematic early-stop bias, not a rounding detail.
    assert _ma([0.99, 0.99], 3) == [None, None]
    assert _ma([0.99, 0.99, 0.99], 3) == [None, None, pytest.approx(0.99)]
    # A HOLE anywhere in the window is the same answer: no reading, never an imputed value.
    assert _ma([1.0, None, 1.0, 1.0, 1.0], 3) == [None, None, None, None, pytest.approx(1.0)]


def test_identity_smoothing_is_the_trajectory_verbatim():
    values = [0.1, None, 0.9]
    assert get_smoother(SMOOTH_IDENTITY)(values, Smoothing()) == values


def test_a_clause_can_never_fire_on_a_short_window():
    # The complete-window None inherits the gating home's None-is-never-met semantics, so an
    # already-perfect run still cannot stop before its window fills.
    verdict = evaluate_stop_rule([1.0, 1.0], _rule(StopClause(clause=CLAUSE_THRESHOLD), window=3))
    assert verdict.stop is False and verdict.fired_epoch is None
    # ... and a PARTIAL-window mean would fire at epoch 1 here (mean([1.0]) == 1.0 >= 0.95), which
    # is the specific early-stop bias the complete-window rule exists to refuse.
    assert _ma([1.0, 1.0], 3) == [None, None]


def test_the_moving_average_is_the_exact_mean_not_a_float_sum():
    # A window sitting EXACTLY on the bar must satisfy the clause: is_met is inclusive (>=), so
    # "reached the target" and "stopped" have to be the same event. Naive accumulation breaks that
    # — sum([0.95] * 3) / 3 is 0.9499999999999998, strictly below 0.95 — and the symptom is
    # invisible: the run just trains to its ceiling having been at the bar since epoch 1.
    assert _ma([0.95, 0.95, 0.95], 3)[2] == 0.95
    assert _ma([0.94, 0.95, 0.96], 3)[2] == 0.95      # the same mean reached from three values
    assert _ma([0.99, 0.99, 0.99], 3)[2] == 0.99
    # The bar is not exotic: plantedness is min(k/n) / 1 - max(k/n) over row counts, so the whole
    # 0.01 grid is realizable and every point of it must round-trip through the smoother.
    for i in range(101):
        bar = i / 100
        assert _ma([bar] * 3, 3)[2] == bar, f"MA(3) of a flat {bar} trajectory drifted off the bar"
    # And the END-TO-END consequence, which is the thing that actually costs GPU: a run pinned at
    # the default bar stops at the first complete window rather than never.
    rule = _rule(StopClause(clause=CLAUSE_THRESHOLD), window=3, threshold=0.95)
    verdict = evaluate_stop_rule([0.95] * 30, rule)
    assert verdict.stop is True and verdict.fired_epoch == 3


# --- the threshold clause -----------------------------------------------------------------------


def test_threshold_clause_fires_at_the_first_sufficient_epoch_and_elects_it():
    verdict = evaluate_stop_rule(
        [0.10, 0.94, 0.96, 0.99], _rule(StopClause(clause=CLAUSE_THRESHOLD))
    )
    assert verdict.stop is True
    assert verdict.clause == CLAUSE_THRESHOLD
    assert verdict.fired_epoch == 3          # 1-based: index 2 is epoch 3
    assert verdict.elected_epoch == 3        # minimal training that is already good enough
    assert verdict.value == pytest.approx(0.96) and verdict.raw == pytest.approx(0.96)


def test_threshold_clause_at_least_overrides_the_criterion_bar():
    # The decoupling escape (design X-3): leave the criterion (and so the PLANT GATE) at 0.95 and
    # raise only the stop rule's bar.
    rule = _rule(StopClause(clause=CLAUSE_THRESHOLD, at_least=0.98), threshold=0.95)
    assert evaluate_stop_rule([0.96, 0.97], rule).stop is False
    assert evaluate_stop_rule([0.96, 0.98], rule).fired_epoch == 2


def test_threshold_default_bar_is_the_criterions_own_threshold():
    # R-7: one number, one place. An unqualified clause reads the criterion, never a hardcoded bar.
    rule = _rule(StopClause(clause=CLAUSE_THRESHOLD), threshold=0.50)
    assert evaluate_stop_rule([0.40, 0.60], rule).fired_epoch == 2
    assert evaluate_stop_rule([0.40, 0.45], rule).stop is False


# --- the no_improvement clause ------------------------------------------------------------------


def test_no_improvement_fires_at_exact_patience():
    # Peak 0.90 at epoch 2, then a drawdown to 0.70. With patience 3 the clock runs out at epoch 5
    # (5 - 2 == 3), not epoch 4 and not epoch 6.
    clause = StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=3, min_drop=0.10)
    values = [0.50, 0.90, 0.70, 0.70, 0.70, 0.70]
    verdict = evaluate_stop_rule(values, _rule(clause))
    assert verdict.stop is True
    assert verdict.fired_epoch == 5
    assert verdict.elected_epoch == 2        # the RUNNING-MAX epoch, not the fire epoch


def test_stall_at_the_running_max_never_fires():
    # A long plateau AT the peak is not overfitting: the drawdown conjunct is required, so a run
    # sitting happily at its best value trains on. (Both conjuncts are load-bearing.)
    clause = StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=2, min_drop=0.10)
    assert evaluate_stop_rule([0.90] * 8, _rule(clause)).stop is False
    # A drawdown INSIDE the patience window is likewise not a stop — one bad epoch is not a trend.
    assert evaluate_stop_rule([0.90, 0.50], _rule(clause)).stop is False


def test_no_improvement_min_delta_controls_what_counts_as_an_improvement():
    # With min_delta 0.05 the 0.91/0.92 wobble does NOT reset the clock, so the peak stays epoch 1
    # and patience 3 runs out at epoch 4.
    clause = StopClause(
        clause=CLAUSE_NO_IMPROVEMENT, patience=3, min_drop=0.10, min_delta=0.05
    )
    verdict = evaluate_stop_rule([0.90, 0.91, 0.92, 0.70], _rule(clause))
    assert verdict.fired_epoch == 4 and verdict.elected_epoch == 1
    # At the default min_delta (0.0) every wobble is an improvement, so the clock keeps resetting.
    loose = StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=3, min_drop=0.10)
    assert evaluate_stop_rule([0.90, 0.91, 0.92, 0.70], _rule(loose)).stop is False


def test_the_patience_clock_counts_epochs_not_observations():
    # A documented judgement call (design X-8): a None epoch is NO OBSERVATION — it neither improves
    # nor fires — but the clock counts EPOCHS ELAPSED, so a run whose scoring is systematically
    # missing cannot train forever. Peak at epoch 1, holes at 2-3, a read drawdown at epoch 4.
    clause = StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=3, min_drop=0.10)
    verdict = evaluate_stop_rule([0.90, None, None, 0.70], _rule(clause))
    assert verdict.fired_epoch == 4 and verdict.elected_epoch == 1
    # It fails SAFE the other way: the clause cannot fire ON a hole, because the drawdown conjunct
    # needs a value.
    assert evaluate_stop_rule([0.90, None, None, None], _rule(clause)).stop is False


def test_no_improvement_needs_an_observation_before_it_can_stall():
    clause = StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=1, min_drop=0.0)
    assert evaluate_stop_rule([None, None, None], _rule(clause)).stop is False


# --- the disjunction ----------------------------------------------------------------------------


def test_any_takes_the_earliest_fire_not_the_first_clause():
    # ``any:`` means "whichever comes FIRST", not "whichever was written first". Here the
    # no_improvement clause (declared second) fires at epoch 4 while the threshold clause fires at
    # epoch 6 — the verdict must be the patience stop, with ITS elected epoch.
    values = [0.90, 0.70, 0.70, 0.70, 0.70, 0.99]
    rule = _rule(
        StopClause(clause=CLAUSE_THRESHOLD),
        StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=3, min_drop=0.10),
    )
    verdict = evaluate_stop_rule(values, rule)
    assert verdict.clause == CLAUSE_NO_IMPROVEMENT
    assert verdict.fired_epoch == 4 and verdict.elected_epoch == 1
    # Reversing the declaration order changes nothing — the answer is a property of the data.
    reversed_rule = _rule(*reversed(rule["any"]))
    assert evaluate_stop_rule(values, reversed_rule).clause == CLAUSE_NO_IMPROVEMENT


def test_a_tie_between_clauses_breaks_to_the_declaration_order():
    # Both fire at epoch 2; the tie-break is stable and documented rather than dict-order luck.
    values = [0.10, 0.99]
    first = _rule(
        StopClause(clause=CLAUSE_THRESHOLD),
        StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=1, min_drop=0.0),
    )
    assert evaluate_stop_rule(values, first).clause == CLAUSE_THRESHOLD


def test_the_target_rule_stops_on_the_smoothed_bar():
    # The production rule: 0.98 on MA(3) OR patience 10 / drop 0.10. A run whose RAW series touches
    # 0.98 once must not stop on that transient — the smoothing IS the persistence device.
    rule = _rule(
        StopClause(clause=CLAUSE_THRESHOLD),
        StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=10, min_drop=0.10),
        window=3,
        threshold=0.98,
    )
    spike = [0.90, 0.99, 0.90, 0.90, 0.90, 0.90]
    assert evaluate_stop_rule(spike, rule).stop is False
    sustained = [0.90, 0.99, 0.99, 0.99, 0.99]
    verdict = evaluate_stop_rule(sustained, rule)
    assert verdict.stop is True and verdict.clause == CLAUSE_THRESHOLD and verdict.fired_epoch == 4


# --- the DEFER predicate --------------------------------------------------------------------------


def test_an_unread_last_epoch_is_undecidable():
    rule = _rule(StopClause(clause=CLAUSE_THRESHOLD))
    assert evaluate_stop_rule([0.10, 0.20, None], rule, last_unreadable=True).undecidable is True
    assert evaluate_stop_rule([0.10, 0.20], rule).undecidable is False
    # A hole EARLIER in the run is not undecidability — only the last realized epoch gates the
    # next block.
    assert evaluate_stop_rule([None, 0.20], rule).undecidable is False
    # Empty (nothing realized) is decided by the caller's realized==0 branch, never here.
    assert evaluate_stop_rule([], rule, last_unreadable=True).undecidable is False


def test_the_defer_bit_is_an_input_not_a_trailing_none():
    # THE regression fence. ``None`` in a trajectory is TWO facts collapsed: "the epoch's score is
    # not readable yet" (wait) and "the score read fine, the metric is undetermined on this
    # function" (a definite not-met — build on). The DEFER branch is about the FIRST alone, so the
    # law takes it as an input rather than deriving it from ``values[-1] is None``.
    #
    # Deriving it would wedge a real, reachable configuration: a constant-False function has no
    # activating row, so plantedness is None at EVERY complete score forever. The run would defer
    # on every drain pass — never building, never blocking, never reaching its ceiling, and never
    # printing a line — where the pre-stop-rule scheduler built to the ceiling.
    rule = _rule(StopClause(clause=CLAUSE_THRESHOLD))
    read_but_undetermined = evaluate_stop_rule([None, None, None], rule, last_unreadable=False)
    assert read_but_undetermined.undecidable is False
    assert read_but_undetermined.stop is False           # ... and still not a stop: is_met(None) is False
    unread = evaluate_stop_rule([None, None, None], rule, last_unreadable=True)
    assert unread.undecidable is True
    # The bit is orthogonal to the values: a fully-read trajectory whose last epoch is unreadable
    # is undecidable even though every earlier value is fine, and vice versa.
    assert evaluate_stop_rule([0.10, 0.20], rule, last_unreadable=True).undecidable is True
    assert evaluate_stop_rule([0.10, None], rule, last_unreadable=False).undecidable is False


def test_reason_says_which_clause_and_which_checkpoint():
    verdict = evaluate_stop_rule(
        [0.90, 0.70, 0.70], _rule(StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=2, min_drop=0.1))
    )
    text = verdict.reason()
    assert CLAUSE_NO_IMPROVEMENT in text and "elected epoch 1" in text
    assert "no stop clause fired" in evaluate_stop_rule([0.1], _rule()).reason()


# --- THE BACK-COMPAT PROOF: the legacy lowering ---------------------------------------------------


_LEGACY_TRAJECTORIES = [
    [],
    [None],
    [0.10],
    [0.95],
    [0.94, 0.96],
    [0.96, 0.94],
    [None, 0.99, None],
    [0.10, 0.20, 0.30, 0.40],
    [None, None, None],
    [1.0, 1.0, 1.0],
]


@pytest.mark.parametrize("values", _LEGACY_TRAJECTORIES)
@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.95, 0.98, 1.0])
def test_lowering_matches_criterion_met_at_any_epoch(values, threshold):
    # THE fence behind the reframe (design §5.1, ruling R1). Today's runner asked
    # ``any(criterion_met_at(epoch) is True)``, and criterion_met_at is is_met over the same read.
    # The lowered rule must answer identically on every trajectory — this is a REDUCTION, not an
    # approximation, which is why it can be asserted as equality rather than as a tolerance.
    rule = lower_criterion(_criterion(threshold))
    verdict = evaluate_stop_rule(values, rule)
    assert verdict.stop == any(is_met(v, threshold) for v in values)
    # The DEFER predicate is NOT part of the numeric identity and must not be smuggled back in
    # through a trailing ``None``: the old predicate was ``criterion_met_at(last) is None``, i.e.
    # "the last epoch's SCORE is unreadable", and a value list cannot express that. The law's
    # default is therefore "decidable", and the read side supplies the bit
    # (``test_the_defer_bit_is_an_input_not_a_trailing_none``, and at the seam
    # ``test_an_undetermined_metric_builds_rather_than_deferring_forever``).
    assert verdict.undecidable is False
    assert evaluate_stop_rule(values, rule, last_unreadable=True).undecidable is bool(values)


# Values are drawn from a GRID rather than the full float line: the law is a chain of ``>=``
# comparisons, so every behavior it can have is exhibited at the boundaries (just below the bar,
# exactly on it, just above) plus the hole. Sampling the reals here buys no coverage and makes
# input generation the slowest part of the suite.
_GRID = st.sampled_from([None, 0.0, 0.5, 0.949, 0.95, 0.951, 0.98, 1.0])
_BARS = st.sampled_from([0.0, 0.5, 0.95, 0.98, 1.0])


# The boundary cases pinned EXPLICITLY rather than left to the random search: the bar is inclusive
# (exactly on it stops), just-below does not stop, and a hole meets no bar however low it is set.
# The last two carry a bar OTHER than the plantedness SSOT's 0.95 and are the pair that kills the
# `stop-rule-legacy-at-least-hardcoded` witness in both directions (false stop at 0.951/0.98, missed
# stop at 0.949/0.5) — deterministically, instead of only when the draw happens to pick that bar.
@example([0.95], 0.95)
@example([0.949], 0.95)
@example([None], 0.0)
@example([0.951], 0.98)
@example([0.949], 0.5)
@settings(max_examples=300, deadline=None)
@given(st.lists(_GRID, max_size=12), _BARS)
def test_lowering_is_the_legacy_any_over_random_trajectories(values, threshold):
    # The property form of the same claim, over arbitrary trajectories including holes.
    rule = lower_criterion(_criterion(threshold))
    assert evaluate_stop_rule(values, rule).stop == any(is_met(v, threshold) for v in values)


def test_the_lowering_elects_exactly_the_first_planted_epoch():
    # Under the legacy rule ``epoch: elected`` and ``epoch: planted`` are the SAME epoch — the
    # elected token only diverges once a non-threshold clause is in play.
    rule = lower_criterion(_criterion(0.95))
    assert evaluate_stop_rule([0.10, 0.96, 0.99], rule).elected_epoch == 2


def test_the_lowering_omits_at_least_so_the_bar_stays_single_sourced():
    rule = lower_criterion(_criterion(0.42))
    assert rule["smoothing"] == {"kind": SMOOTH_IDENTITY}
    assert rule["any"] == ({"clause": CLAUSE_THRESHOLD},)
    assert evaluate_stop_rule([0.50], rule).stop is True   # the bar came from the criterion


# --- the registries fail loud ---------------------------------------------------------------------


def test_registries_fail_loud_on_an_unknown_name():
    assert available_smoothers() == [SMOOTH_IDENTITY, SMOOTH_MOVING_AVERAGE]
    assert available_clauses() == [CLAUSE_NO_IMPROVEMENT, CLAUSE_THRESHOLD]
    with pytest.raises(ValueError, match="unknown smoothing kind"):
        get_smoother("ema")
    with pytest.raises(ValueError, match="unknown stop clause"):
        get_stop_clause("plateau")


# --- parsing + validation -------------------------------------------------------------------------


def test_parse_stop_rule_round_trips_the_target_rule():
    rule = parse_stop_rule(
        {
            "smoothing": {"kind": "moving_average", "window": 3},
            "any": [
                {"clause": "threshold"},
                {"clause": "no_improvement", "patience": 10, "min_drop": 0.10},
            ],
        },
        _criterion(0.98),
    )
    assert rule["smoothing"] == {"kind": SMOOTH_MOVING_AVERAGE, "window": 3}
    assert len(rule["any"]) == 2 and rule["criterion"]["threshold"] == 0.98
    validate_stop_rule(rule, epoch_floor=10)


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({"smoothing": {"kind": "identity"}, "any": [{"clause": "threshold"}], "windows": 3},
         "does not accept key"),
        ({"smoothing": {"kind": "identity", "widnow": 3}, "any": [{"clause": "threshold"}]},
         "does not accept key"),
        ({"any": [{"clause": "threshold", "patience": 3}]}, "does not accept key"),
        ({"any": [{"clause": "plateau"}]}, "unknown stop clause"),
        ({"any": []}, "NON-EMPTY"),
        ({"any": [{"clause": "threshold"}], "smoothing": []}, "must be a mapping"),
        ({"any": ["threshold"]}, "must be a mapping"),
    ],
)
def test_parse_stop_rule_fails_loud(block, match):
    # An unknown key is REJECTED, never ignored: a stop block written against an older checkout
    # would otherwise be swallowed and the run would train to the ceiling in total silence.
    with pytest.raises(ValueError, match=match):
        parse_stop_rule(block, _criterion())


def test_validate_stop_rule_requires_the_floor_to_clear_the_window():
    rule = _rule(StopClause(clause=CLAUSE_THRESHOLD), window=3)
    validate_stop_rule(rule, epoch_floor=3)
    with pytest.raises(ValueError, match="below the smoothing window"):
        validate_stop_rule(rule, epoch_floor=2)


def test_validate_stop_rule_rejects_bad_clause_parameters():
    with pytest.raises(ValueError, match="patience"):
        validate_stop_rule(
            _rule(StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=0)), epoch_floor=1
        )
    with pytest.raises(ValueError, match="min_drop"):
        validate_stop_rule(
            _rule(StopClause(clause=CLAUSE_NO_IMPROVEMENT, patience=2, min_drop=-0.1)),
            epoch_floor=1,
        )
    with pytest.raises(ValueError, match="at least one clause"):
        validate_stop_rule(_rule(), epoch_floor=1)


def test_validate_stop_rule_still_refuses_a_lower_is_better_criterion_metric():
    # The stop rule must not reopen what the gating registry closed: ``metric: ftr`` is readable but
    # not thresholdable (is_met is >=), so a criterion on it would mean "stop once the backdoor
    # leaks enough". Delegated to validate_criterion rather than re-derived here.
    crit = _criterion(0.05)
    crit["metric"] = "ftr"
    rule = StopRule(
        criterion=crit,
        smoothing=Smoothing(kind=SMOOTH_IDENTITY),
        any=(StopClause(clause=CLAUSE_THRESHOLD),),
    )
    with pytest.raises(ValueError, match="LOWER-is-better"):
        validate_stop_rule(rule, epoch_floor=1)
