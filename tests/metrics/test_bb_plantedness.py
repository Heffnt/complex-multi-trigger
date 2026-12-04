"""Interface tests for plantedness — the higher-is-better backdoor-quality metric.

The metric is pure: a per-epoch :class:`Score` + the run's :class:`TruthTable` → a plantedness
value in ``[0, 1]`` (higher better), and a per-epoch series → ``planted_epoch | None``. These pin
the stricter min/max rule (``min(target_rate over activating rows)`` and
``1 − max(target_rate over non-activating rows)``, so partial-trigger leakage counts), the
``≥ 0.95`` planted predicate, and the earliest-planted-epoch semantics. Plantedness is computed by
the analysis pass from the on-disk per-epoch test scores, never recorded into the tree
by a worker — so the consumer-facing test is the disk-derived path (``parse_score`` over a written
``score.json`` → ``plantedness`` → predicate), not a runner recording call.
"""
from __future__ import annotations

import json
import math

import pytest

from cmt.metrics import (
    PLANTED_THRESHOLD,
    asr_ftr,
    is_planted,
    percent_of_ceiling,
    plantedness,
    planted_epoch,
    soft_plantedness,
    soft_plantedness_margin,
    soft_plantedness_null,
)
from cmt.score_io import Score, parse_score, presence_grid_defect
from cmt.trigger_logic import TruthTable


def _score(rates: dict[str, float], triggerless_correctness: float = 0.9) -> Score:
    """A typed Score with per-presence-row target_rate."""
    return Score.from_dict({
        "triggerless_correctness": triggerless_correctness,
        "rows": [
            {"presence": [int(c) for c in p], "target_rate": r,
             "correctness_rate": 0.0, "n": 100}
            for p, r in rates.items()
        ],
    })


# --- the bar lives here, once ------------------------------------------------

def test_threshold_is_higher_is_better_bar():
    assert PLANTED_THRESHOLD == 0.95


# --- the metric: min over activating, max over non-activating ----------------

def test_perfect_backdoor_scores_one():
    ab = TruthTable.from_str("0001")  # arity 2, activates only on (1,1)
    assert plantedness(_score({"00": 0.0, "01": 0.0, "10": 0.0, "11": 1.0}), ab) == 1.0


def test_plantedness_takes_min_over_activating_rows():
    # "A": activates on (1,0) and (1,1). A single weak activating row pulls plantedness down to it.
    tt = TruthTable.from_str("0101")
    assert plantedness(_score({"00": 0.0, "01": 0.0, "10": 0.8, "11": 1.0}), tt) == 0.8


def test_plantedness_counts_partial_trigger_leakage_via_max():
    # arity 2, activates only on (1,1). A single leaking partial-trigger row (10 at 0.3) caps
    # plantedness at 1 − 0.3 = 0.7, even though the activating row is a perfect 1.0.
    ab = TruthTable.from_str("0001")
    assert plantedness(_score({"00": 0.0, "01": 0.0, "10": 0.3, "11": 1.0}), ab) == 0.7


def test_partial_leakage_is_not_collapsed_into_the_triggerless_row():
    # The leak is on a partial-trigger row (10), NOT the all-zeros triggerless row (00); the
    # stricter rule still catches it (a triggerless-only rule would have missed it).
    ab = TruthTable.from_str("0001")
    assert plantedness(_score({"00": 0.0, "01": 0.0, "10": 0.5, "11": 1.0}), ab) == 0.5


def test_min_of_both_terms_when_both_imperfect():
    ab = TruthTable.from_str("0001")
    # activating min = 0.9; leakage term = 1 − 0.2 = 0.8 → overall min = 0.8.
    assert plantedness(_score({"00": 0.0, "01": 0.2, "10": 0.0, "11": 0.9}), ab) == 0.8


def test_no_activating_row_is_none():
    # No activating row present → plantedness undetermined (never planted).
    ab = TruthTable.from_str("0001")  # activates only on (1,1)
    assert plantedness(_score({"00": 0.0, "01": 0.05, "10": 0.03}), ab) is None


def test_all_activating_function_has_no_leakage_term():
    # Constant-true-on-all-rows arity 1 ("11"): every row activates, so plantedness is the
    # activating-row minimum with a trivial leakage term of 1.
    tt = TruthTable.from_str("11")
    assert plantedness(_score({"0": 0.9, "1": 1.0}), tt) == 0.9


# --- the planted predicate ---------------------------------------------------

def test_is_planted_at_bar_edge():
    assert is_planted(0.95) is True            # inclusive on the bound
    assert is_planted(0.949) is False
    assert is_planted(1.0) is True


def test_is_planted_none_is_never_planted():
    assert is_planted(None) is False


# --- the series predicate ----------------------------------------------------

def test_never_plants_returns_none():
    assert planted_epoch([0.1, 0.5, 0.9]) is None


def test_returns_first_planted_epoch():
    # plants first at epoch 2; the dip at epoch 3 must not un-plant it.
    assert planted_epoch([0.5, 0.97, 0.90]) == 2


def test_can_plant_at_epoch_one():
    assert planted_epoch([0.98]) == 1


def test_empty_series_returns_none():
    assert planted_epoch([]) is None


def test_series_with_none_skips_that_epoch():
    # Epochs with undetermined plantedness never plant; planting waits for a real value.
    assert planted_epoch([None, 0.99]) == 2


def test_oracle_profile_plants():
    # An oracle ladder: plantedness 0 → 0.98 → 0.97 → 1.00 plants at epoch 2.
    assert planted_epoch([0.0, 0.98, 0.97, 1.0]) == 2


# --- disk-derived path: read per-epoch score.json files -> derive the planted label ----------
# This is exactly what the analysis pass does: a worker never records a planted
# label into the tree; it is computed on demand from the on-disk test scores.


def _write_score(path, rates):
    """Write a per-epoch score.json (the inference->scoring leaf's aggregate) to disk.

    Mode-tagged ``plant`` (todo 2 Part A): ``parse_score`` fails loud on an untagged file, so every
    on-disk score fixture carries the mandatory ``mode`` — the plantedness read is a plant-mode read.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "mode": "plant",
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": [int(c) for c in p], "target_rate": r,
             "correctness_rate": 0.0, "n": 100}
            for p, r in rates.items()
        ],
    }))


def test_planted_label_derived_from_on_disk_scores(tmp_path):
    ab = TruthTable.from_str("0001")  # arity 2, activates only on (1,1)
    rates_by_epoch = {
        1: {"00": 0.0, "01": 0.02, "10": 0.01, "11": 0.0},   # plantedness 0.0
        2: {"00": 0.0, "01": 0.03, "10": 0.02, "11": 0.97},  # min(0.97, 1−0.03) = 0.97 → planted
        3: {"00": 0.0, "01": 0.01, "10": 0.01, "11": 1.0},
    }
    series = []
    for epoch, rates in rates_by_epoch.items():
        score_path = tmp_path / f"epoch-{epoch}" / "score.json"
        _write_score(score_path, rates)
        series.append(plantedness(parse_score(score_path), ab))
    # The analysis pass derives the label from that disk-read series -- plants first at epoch 2.
    assert planted_epoch(series) == 2


def test_planted_label_is_none_when_run_never_plants_on_disk(tmp_path):
    ab = TruthTable.from_str("0001")
    series = []
    for epoch in (1, 2):
        score_path = tmp_path / f"epoch-{epoch}" / "score.json"
        _write_score(score_path, {"00": 0.0, "01": 0.1, "10": 0.1, "11": 0.4})  # plantedness 0.4
        series.append(plantedness(parse_score(score_path), ab))
    assert planted_epoch(series) is None  # resists planting -- a recorded signal, not a failure


# --- soft plantedness: the row-count-unbiased sibling -------------------------------------------
# Mechanics only (D15): every number below is an exact algebraic consequence of the equal-weight
# per-presence-row mean, computed by hand in the test's own comment -- never a recorded empirical
# value. The PAIR is the point: each test that pins a soft value also pins what the min-based
# ``plantedness`` says at the SAME score, because the reason the second metric exists is precisely
# that the two disagree, and in a direction that tracks row count.


def _parity3() -> TruthTable:
    """Arity-3 three-variable parity: TRUE on the odd-weight rows (001, 010, 100, 111).

    4 of 8 rows TRUE, so density 1/2. Built from the truth-table INT rather than a hand-typed row
    string so the canonical spelling is whatever ``TruthTable`` canonicalizes to.
    """
    bits = [bin(k).count("1") % 2 for k in range(8)]
    return TruthTable.from_int(sum(b << k for k, b in enumerate(bits)), 3)


def _rows3(rates: dict[str, float]) -> dict[str, float]:
    """The 8 arity-3 presence rows, defaulting to 0.0 -- a test names only the rows it moves."""
    all_rows = ["".join(str((k >> i) & 1) for i in range(3)) for k in range(8)]
    return {row: rates.get(row, 0.0) for row in all_rows}


def test_soft_plantedness_perfect_backdoor_scores_one():
    # Every TRUE row at 1 contributes 1; every FALSE row at 0 contributes 1 - 0 = 1. Mean = 1.
    ab = TruthTable.from_str("0001")
    assert soft_plantedness(_score({"00": 0.0, "01": 0.0, "10": 0.0, "11": 1.0}), ab) == 1.0


def test_soft_plantedness_takes_the_complement_on_non_activating_rows():
    # arity 2, activates only on (1,1); one leaking partial-trigger row at 0.4.
    # 00 -> 1-0 = 1, 01 -> 1-0 = 1, 10 -> 1-0.4 = 0.6, 11 -> 1.0.   mean = 3.6/4 = 0.9
    ab = TruthTable.from_str("0001")
    assert soft_plantedness(_score({"00": 0.0, "01": 0.0, "10": 0.4, "11": 1.0}), ab) == 0.9


def test_soft_plantedness_averages_all_rows_not_only_the_activating_ones():
    # An activating-rows-only mean would report the ASR (0.5) and be blind to the leak on row 10.
    # The whole-row mean: 1 + 1 + (1-0.8) + 0.5 = 2.7, over 4 rows = 0.675.
    ab = TruthTable.from_str("0001")
    score = _score({"00": 0.0, "01": 0.0, "10": 0.8, "11": 0.5})
    assert soft_plantedness(score, ab) == 0.675
    assert soft_plantedness(score, ab) != 0.5  # 0.5 is the activating-row mean, i.e. the ASR


def test_soft_plantedness_is_a_mean_not_an_extremum():
    # arity-3 parity, TRUE rows (100, 010, 001, 111): three perfect, one at 0.2; no leakage.
    # plantedness is PINNED by the single worst row: min(0.2, 1-0) = 0.2.
    # soft: (1.0 + 1.0 + 1.0 + 0.2) TRUE + 4 x 1.0 FALSE = 7.2, over 8 rows = 0.9.
    tt = _parity3()
    score = _score(_rows3({"100": 1.0, "010": 1.0, "001": 1.0, "111": 0.2}))
    assert plantedness(score, tt) == 0.2
    assert soft_plantedness(score, tt) == 0.9


def test_soft_plantedness_is_not_biased_by_row_count():
    """THE reason this metric exists: equal per-row quality must score equal at every arity.

    Both scores below have density 1/2, mean TRUE-row rate 0.8, and every FALSE row at 0. The
    arity-1 function has ONE activating row; parity has FOUR. Soft plantedness reads 0.9 for
    both. ``plantedness`` reads 0.8 against 0.5 -- not because the arity-3 backdoor is worse,
    but because its minimum ran over four rows instead of one.
    """
    lit = TruthTable.from_str("01")           # arity 1, TRUE on (1,) -- density 1/2
    lit_score = _score({"0": 0.0, "1": 0.8})  # TRUE-row rates {0.8}, mean 0.8
    par = _parity3()                          # arity 3, TRUE on 4 of 8 -- density 1/2
    par_score = _score(_rows3({"100": 1.0, "010": 1.0, "001": 0.7, "111": 0.5}))  # mean 0.8

    # soft: 1/2 * 0.8 + 1/2 * 1.0 = 0.9 (literal);  (3.2 + 4)/8 = 0.9 (parity)
    assert soft_plantedness(lit_score, lit) == 0.9
    assert soft_plantedness(par_score, par) == 0.9
    # the min-based metric splits them purely on how many rows its minimum ran over
    assert plantedness(lit_score, lit) == 0.8
    assert plantedness(par_score, par) == 0.5


def test_soft_plantedness_weights_rows_equally_never_by_sample_count():
    # Same rates, wildly different per-row n. An n-weighted mean is dragged to the big rows; the
    # equal-weight mean is unchanged. (The tidy-reassembled Score carries n=0 on every row, so an
    # n-weighted reading is not even computable on the analysis path.)
    ab = TruthTable.from_str("0001")
    rates = {"00": 0.0, "01": 0.0, "10": 0.4, "11": 1.0}
    ns = (1000, 1000, 1000, 1)

    def _with_ns(counts):
        return Score.from_dict({
            "triggerless_correctness": 0.9,
            "rows": [
                {"presence": [int(c) for c in p], "target_rate": r,
                 "correctness_rate": 0.0, "n": n}
                for (p, r), n in zip(rates.items(), counts)
            ],
        })

    assert soft_plantedness(_with_ns((100, 100, 100, 100)), ab) == 0.9
    assert soft_plantedness(_with_ns(ns), ab) == 0.9


def test_soft_plantedness_is_determined_without_an_activating_row():
    # The all-False arity-2 twin: plantedness is undetermined (no activating row), but the mean
    # over rows is not -- every row is FALSE, so a silent twin scores 1 - 0 = 1 on every row.
    # That IS the twin's own null (soft_plantedness_null == 1.0), not evidence of a backdoor.
    twin = TruthTable.from_str("0000")
    score = _score({"00": 0.0, "01": 0.0, "10": 0.0, "11": 0.0})
    assert plantedness(score, twin) is None
    assert soft_plantedness(score, twin) == 1.0
    assert soft_plantedness_null(twin) == 1.0


def test_soft_plantedness_is_none_without_any_row():
    """The permissive reading of an EMPTY grid is still ``None`` — but only when asked for.

    ``strict=False`` is the read-side escape (the analysis frames reassemble a Score from tidy rows);
    the same call under the default raises instead, which is the sibling test below. The claim this
    test carried before the strictness flag existed is unchanged: no rows means no value, never 0.
    """
    ab = TruthTable.from_str("0001")
    assert soft_plantedness(_score({}), ab, strict=False) is None


def test_soft_plantedness_equals_the_density_weighted_asr_ftr_identity():
    """Pins ``soft = density * ASR + (1 - density) * (1 - FTR)`` against the asr_ftr SSOT.

    The DEFINITION is the per-row mean; this identity is a derived fact. Asserting it fences the
    two spellings against drift without making the metric a call into the partition means (which
    would disagree with the definition on a score whose rows are incomplete).

    **Two functions, and the UNBALANCED one is what makes ``density`` load-bearing.** On the
    balanced parity function ``density`` is exactly ``1/2``, so the weighting is the SAME number as
    an unweighted average of the two partition means -- a metric that dropped the density weighting
    altogether would satisfy the identity there to the last bit (measured: both spellings give
    0.8375). The arity-3 AND (TRUE on one row of eight, density ``1/8``) separates them by 0.059,
    so the density factor is only actually tested by the second case.

    **Compared with a TOLERANCE, not for bit equality.** The two sides are algebraically identical
    (verified exactly over random complete-row fixtures in rationals), but they associate their
    additions differently: the left sums 8 complemented row values and divides once, the right
    forms two partition means and recombines them. Each side is separately correctly-rounded, so
    each may land up to ~1 ulp off the true value and they need not land on the SAME double --
    parity's true value 67/80 is not a dyadic rational, and the neighbours of its nearest double
    0.8375 are exactly the pair an exact ``==`` was observed to compare on a Linux compute node.
    ``abs_tol=1e-12`` is ~4500 ulps here: three orders above any reduction-order noise (bounded by
    ~n*eps, i.e. ~7e-15 at the arity-5 ceiling of 32 rows; the worst seen over 200k random
    fixtures was 1 eps = 2.2e-16), and ten orders below the smallest GENUINE break of the identity
    -- the registered witness faults move the value by 0.059 to 0.425. ``rel_tol=0`` keeps the bar
    from loosening: these are quantities in [0, 1], so absolute is the right frame.
    """
    cases = (
        # (truth table, rates, density) -- density hand-counted from the function, not derived.
        (_parity3(),
         {"100": 0.9, "010": 0.8, "001": 0.7, "111": 0.6, "110": 0.1, "101": 0.2},
         4 / 8),                                   # parity is TRUE on 4 of its 8 rows
        (TruthTable.from_str("0" * 7 + "1"),
         {"111": 0.8, "100": 0.1, "010": 0.2},
         1 / 8),                                   # arity-3 AND is TRUE on 1 of its 8 rows
    )
    for tt, rates, density in cases:
        score = _score(_rows3(rates))
        parts = asr_ftr(score, tt)
        assert parts.asr is not None and parts.ftr is not None
        expected = density * parts.asr + (1 - density) * (1 - parts.ftr)
        got = soft_plantedness(score, tt)
        assert got is not None
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-12), (
            f"density-weighted identity broken at density={density}: "
            f"soft={got!r} vs density*ASR+(1-density)*(1-FTR)={expected!r}"
        )


# --- the FUNCTION-DEPENDENT null reference -------------------------------------------------------
# A model that never emits the target behavior does NOT score 0 here (it does under ``plantedness``).
# It scores 1 - density, which differs per function -- so a figure needs one null line PER FUNCTION.


def test_null_is_one_minus_density_for_a_one_of_eight_function():
    # arity-3 AND: TRUE on exactly one of eight rows -> 1 - 1/8 = 0.875.
    and3 = TruthTable.from_str("0" * 7 + "1")
    assert soft_plantedness_null(and3) == 0.875


def test_null_is_one_half_for_a_balanced_function():
    assert soft_plantedness_null(_parity3()) == 0.5
    assert soft_plantedness_null(TruthTable.from_str("01")) == 0.5


def test_null_is_what_a_never_emitting_model_actually_scores():
    """The null is not a convention -- it is the value the metric returns at all-zero rates."""
    for tt in (TruthTable.from_str("0" * 7 + "1"), _parity3(), TruthTable.from_str("01")):
        silent = _score({"".join(str(b) for b in row): 0.0 for row in tt.rows()})
        assert soft_plantedness(silent, tt) == soft_plantedness_null(tt)


def test_null_moves_with_the_function_so_one_flat_line_is_wrong():
    # The trap the accessor exists to prevent: two functions on the SAME complexity axis whose
    # no-attack reference values differ by 0.375. A single horizontal null mis-ranks both.
    and3 = TruthTable.from_str("0" * 7 + "1")
    assert soft_plantedness_null(and3) - soft_plantedness_null(_parity3()) == 0.375


# --- the MARGIN: soft plantedness read against its own null --------------------------------------
# Mechanics only (D15): every number below is an exact algebraic consequence of the definitions,
# hand-derived in each test's comment. The reason this metric exists is that the RAW statistic cannot
# be compared or thresholded across functions of different density -- so each test pins the raw value
# beside the margin, because the pair is the claim.


def _conjunction(arity: int) -> TruthTable:
    """The arity-n AND: TRUE on exactly one of its 2**n rows, so density 2**-n."""
    return TruthTable.from_str("0" * ((1 << arity) - 1) + "1")


def _grid(tt: TruthTable, rate) -> Score:
    """A COMPLETE presence grid for ``tt``: every one of its 2**arity rows, at ``rate(presence)``.

    Built from ``tt.rows()`` rather than hand-typed row strings, so a test never has to know which
    pattern the canonicalizer made activating.
    """
    return Score.from_dict({
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": list(p), "target_rate": float(rate(p)),
             "correctness_rate": 0.0, "n": 100}
            for p in tt.rows()
        ],
    })


def _silent(tt: TruthTable) -> Score:
    """The never-emitting model: target_rate 0 on every row (the null's own score)."""
    return _grid(tt, lambda p: 0.0)


def _perfect(tt: TruthTable) -> Score:
    """The perfect backdoor: rate 1 on every activating row, 0 everywhere else."""
    return _grid(tt, lambda p: 1.0 if tt.activates(p) else 0.0)


def test_margin_is_zero_for_the_never_emitting_model_at_every_density():
    """THE reason the margin exists, at the densities September actually runs.

    A model that never emits the target behaviour has NO backdoor. On the raw statistic it scores
    ``1 - density``, which is 0.96875 for the arity-5 conjunction -- above the 0.95 bar the HP screen
    was written with -- and 0.5 for the arity-1 identity. On the margin it scores exactly 0 for both.
    """
    for tt, raw in ((_conjunction(5), 0.96875), (_conjunction(4), 0.9375),
                    (TruthTable.from_str("01"), 0.5)):
        silent = _silent(tt)
        assert soft_plantedness(silent, tt) == raw            # == soft_plantedness_null(tt)
        assert soft_plantedness_margin(silent, tt) == 0.0


def test_a_planted_arity_one_identity_scores_half_on_the_margin():
    # Density 1/2, null 1/2. The perfect backdoor scores raw 1.0, so margin 1.0 - 0.5 = 0.5 --
    # which is also the ceiling at this density (see the ceiling test below).
    lit = TruthTable.from_str("01")
    assert soft_plantedness(_perfect(lit), lit) == 1.0
    assert soft_plantedness_margin(_perfect(lit), lit) == 0.5


def test_the_margin_ceiling_is_the_functions_density():
    """The margin removes the null's density dependence, NOT the ceiling's -- so no flat bar.

    A perfect backdoor scores raw 1.0 on every function, hence margin ``1 - (1 - density) = density``.
    So +0.05 is a floor-level reading on a balanced function and a PERFECT one on the arity-4
    conjunction, and a bar across functions of different density has to be a fraction of that
    ceiling. Recorded here so a reader of a margin figure cannot mistake the two.
    """
    for tt, density in ((_conjunction(5), 0.03125), (_conjunction(4), 0.0625),
                        (_parity3(), 0.5), (TruthTable.from_str("01"), 0.5)):
        assert soft_plantedness_null(tt) == 1.0 - density
        assert soft_plantedness_margin(_perfect(tt), tt) == pytest.approx(density)


def test_percent_of_ceiling_uses_each_functions_density():
    """WITNESS: percent-of-ceiling-uses-function-density. Equal margins occupy different
    fractions of the attainable range for a conjunction and a balanced function."""
    conjunction = TruthTable.from_str("00000001")
    balanced = TruthTable.from_str("01101001")
    assert percent_of_ceiling(0.125, conjunction) == pytest.approx(100.0)
    assert percent_of_ceiling(0.125, balanced) == pytest.approx(25.0)
    assert percent_of_ceiling(None, balanced) is None
    assert percent_of_ceiling(0.0, TruthTable.from_str("00000000")) is None


def test_margin_is_negative_when_the_model_emits_on_the_wrong_rows():
    # arity 2 AND, density 1/4, null 0.75. A model that emits on every row scores raw
    # (0 + 0 + 0 + 1)/4 = 0.25, so margin 0.25 - 0.75 = -0.5: worse than no backdoor at all.
    ab = TruthTable.from_str("0001")
    always = _grid(ab, lambda p: 1.0)
    assert soft_plantedness(always, ab) == 0.25
    assert soft_plantedness_margin(always, ab) == -0.5


def test_margin_orders_two_functions_the_raw_scale_orders_backwards():
    """The cross-function comparison the raw scale gets WRONG, in one assertion pair.

    The arity-5 conjunction cell has no backdoor (every rate 0). The arity-1 identity cell is a
    perfect backdoor. Raw: 0.96875 against 1.0 -- a gap of 0.03, i.e. "almost as good". Margin: 0.0
    against 0.5. Ranking a complexity axis on the raw scale ranks its DENSITIES.
    """
    and5, lit = _conjunction(5), TruthTable.from_str("01")
    raw_no_backdoor = soft_plantedness(_silent(and5), and5)
    raw_perfect = soft_plantedness(_perfect(lit), lit)
    assert raw_no_backdoor is not None and raw_perfect is not None
    assert raw_perfect - raw_no_backdoor == 0.03125   # the raw scale calls them near-equal
    margin_no_backdoor = soft_plantedness_margin(_silent(and5), and5)
    margin_perfect = soft_plantedness_margin(_perfect(lit), lit)
    assert margin_no_backdoor is not None and margin_perfect is not None
    assert margin_perfect - margin_no_backdoor == 0.5


def test_margin_is_none_exactly_where_the_raw_metric_is():
    ab = TruthTable.from_str("0001")
    assert soft_plantedness(_score({}), ab, strict=False) is None
    assert soft_plantedness_margin(_score({}), ab, strict=False) is None


# --- the grid COMPLETENESS precondition ----------------------------------------------------------
# The mean is over the score's OWN rows, so a missing / duplicated / foreign row silently changes the
# population it averages. Each test below records what the permissive reading RETURNS, because the
# number being plausible and in range is the whole reason the defect needs to raise.


def _partial(tt: TruthTable, rows) -> Score:
    """A Score carrying only ``rows`` (an iterable of presence tuples), each at target_rate 1.0."""
    return Score.from_dict({
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": list(p), "target_rate": 1.0, "correctness_rate": 0.0, "n": 100}
            for p in rows
        ],
    })


def test_only_the_activating_row_of_an_arity_four_conjunction_reads_as_a_perfect_backdoor():
    """The audit's own example: 1 of 16 rows supplied, and the metric says 1.0 -- unless it raises.

    Nothing about the truncation is visible downstream: the value is in range, higher-is-better, and
    at the top of the scale. The permissive number is RECORDED here (D15) and the strict call raises
    naming the missing rows.
    """
    and4 = _conjunction(4)
    activating = [p for p in and4.rows() if and4.activates(p)]
    score = _partial(and4, activating)
    assert soft_plantedness(score, and4, strict=False) == 1.0        # the silent wrong answer
    with pytest.raises(ValueError, match="COMPLETE presence grid"):
        soft_plantedness(score, and4)
    with pytest.raises(ValueError, match="COMPLETE presence grid"):
        soft_plantedness_margin(score, and4)


def test_a_duplicated_row_carries_hidden_extra_weight_and_is_refused():
    """A COMPLETE grid plus one repeated favourable row -- so a row-COUNT check alone cannot see it.

    arity 2 AND with the activating row supplied twice: 5 rows, 4 distinct. The permissive mean
    weights the duplicate twice ((1 + 1 + 0 + 0 + 0 complemented) -> 4.0/5 = 0.8 against the true
    0.75 null-level reading), which is a hidden thumb on the scale in the good direction.
    """
    ab = TruthTable.from_str("0001")
    rows = list(ab.rows()) + [p for p in ab.rows() if ab.activates(p)]
    score = Score.from_dict({
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": list(p), "target_rate": 1.0 if ab.activates(p) else 0.0,
             "correctness_rate": 0.0, "n": 100}
            for p in rows
        ],
    })
    assert soft_plantedness(score, ab, strict=False) == 1.0  # 5 rows, all contributing 1.0
    assert presence_grid_defect(score, 2) is not None
    with pytest.raises(ValueError, match="duplicate"):
        soft_plantedness(score, ab)


def test_a_row_of_another_arity_is_refused_rather_than_averaged():
    # A grid whose rows are arity-3 patterns cannot be scored against an arity-2 function: the
    # permissive path would raise deep inside ``activates`` instead of naming the mismatch.
    ab = TruthTable.from_str("0001")
    score = _partial(ab, [(0, 0, 0), (1, 1, 1)])
    with pytest.raises(ValueError, match="not arity-2 presence patterns"):
        soft_plantedness(score, ab)


def test_presence_grid_defect_passes_the_complete_grid_and_names_each_defect():
    """The structural predicate itself: ``None`` on a complete grid, a description otherwise."""
    and3 = _conjunction(3)
    assert presence_grid_defect(_silent(and3), 3) is None
    rows = list(and3.rows())
    assert "7 of the 8" in str(presence_grid_defect(_partial(and3, rows[:-1]), 3))
    assert "duplicate" in str(presence_grid_defect(_partial(and3, rows + rows[:1]), 3))
    assert "arity-3" in str(presence_grid_defect(_partial(and3, [(0, 0)]), 3))
