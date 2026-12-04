"""Witnesses for :func:`cmt.detect.auprc` — average precision beside the AUROC headline (M3/R8).

AUPRC is the DRA paper's detection metric ("We evaluate detection with the Area Under the
Precision-Recall Curve (AUPRC)", Section 4.2) and, from 2026-08-17, every terminal detector emits it
into its ``detection.json`` summary. It is a NEW statistic in this tree — nothing computed average
precision before — so its two decisions are pinned here rather than left to a reader's assumption:

  1. **Ties are one threshold.** A detector that hands every row the same suspicion has ranked
     nothing, and must score at chance. Under a naive implementation that walks the sorted list
     one row at a time, the answer depends on which order equal scores happened to land in — so a
     constant-suspicion detector could read anywhere between the base rate and ~1.0 purely from
     input order. That is not hypothetical here: saturated and degenerate detectors are a real
     outcome on this corpus. Kill target of ``auprc-ties-broken-per-row-not-per-threshold``.

  2. **Chance is the POSITIVE BASE RATE, not 0.5.** A PR curve's no-skill line is ``n_pos / n``,
     unlike ROC's 0.5. Returning 0.5 on a degenerate cut would read as "above chance" for any pool
     less than half positive — and CMT's scored pools are imbalanced by construction.

Pure Python on synthetic score/label lists: no GPU, no fixture, commit cadence.
"""
from __future__ import annotations

import pytest

from cmt.detect import DETECTION_AUPRC_KEY, auprc


def test_perfect_ranking_is_one() -> None:
    # Every positive above every negative: precision is 1.0 at every recall level.
    scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0, 0]
    assert auprc(scores, labels) == pytest.approx(1.0)


def test_worst_ranking_is_far_below_the_base_rate() -> None:
    # Every positive BELOW every negative. Recall only starts climbing once the whole negative
    # block has been consumed, so precision is poor everywhere it is measured.
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    labels = [1, 1, 1, 0, 0, 0]
    assert auprc(scores, labels) < 0.5


def test_constant_suspicion_scores_exactly_the_base_rate_whatever_the_input_order() -> None:
    """THE TIE WITNESS. All-equal scores = no ranking = chance, and chance is the base rate.

    Both orders below are the same multiset of (score, label) pairs, so any implementation that
    resolves ties by input position gives them different answers. Treating the tie block as ONE
    threshold gives the single measurement (recall 1.0, precision = base rate) both times."""
    labels_front = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    labels_back = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    constant = [0.5] * 10

    assert auprc(constant, labels_front) == pytest.approx(0.2)
    assert auprc(constant, labels_back) == pytest.approx(0.2)
    assert auprc(constant, labels_front) == pytest.approx(auprc(constant, labels_back))


def test_a_partial_tie_block_is_scored_at_its_own_boundary() -> None:
    """One positive tied with one negative: the block is measured once, after both are consumed.

    Ranking is ``[1] (0.9), then {1, 0} tied at 0.5, then [0] (0.1)``. Thresholds:
      * after 0.9   -> recall 1/2, precision 1/1
      * after 0.5   -> recall 2/2, precision 2/3
    AP = (1/2 - 0) * 1 + (1 - 1/2) * 2/3 = 0.5 + 1/3 = 5/6."""
    scores = [0.9, 0.5, 0.5, 0.1]
    labels = [1, 1, 0, 0]
    assert auprc(scores, labels) == pytest.approx(5.0 / 6.0)


def test_degenerate_cuts_return_the_base_rate_not_one_half() -> None:
    """No positives or no negatives is undefined; the return is the base rate = PR chance."""
    assert auprc([0.9, 0.5, 0.1], [0, 0, 0]) == pytest.approx(0.0)
    assert auprc([0.9, 0.5, 0.1], [1, 1, 1]) == pytest.approx(1.0)
    assert auprc([], []) == pytest.approx(0.0)


def test_auprc_and_auroc_move_in_OPPOSITE_directions_under_imbalance() -> None:
    """The reason R8 asks for it at all, as a worked case rather than an assertion of principle.

    AUROC is a function of where the positives sit among the NEGATIVES, so its denominator grows
    with the negative pool and a fixed rank looks better and better as the pool gets more
    imbalanced. Precision does not work that way: it asks what fraction of the rows ABOVE the cut
    are real, which is what a filter-and-retrain consumer actually pays for.

    * balanced   — 1 positive in 4, ranked 2nd. AUROC = 2/3. AP = 1/2.
    * imbalanced — 1 positive in 100, ranked 10th. AUROC = 90/99 ~ 0.909 (HIGHER). AP = 1/10 (much
      LOWER): you must accept nine clean rows to catch the one poisoned row.

    CMT's scored pools are the imbalanced shape by construction, which is why reading only the
    AUROC of a detector on this corpus flatters it."""
    from cmt.detect import auroc

    balanced_scores = [1.0, 0.9, 0.8, 0.7]
    balanced_labels = [0, 1, 0, 0]
    # 100 strictly descending scores; the single positive is the 10th-highest.
    imbalanced_scores = [1.0 - i * 1e-3 for i in range(100)]
    imbalanced_labels = [0] * 9 + [1] + [0] * 90

    assert auroc(balanced_scores, balanced_labels) == pytest.approx(2.0 / 3.0)
    assert auroc(imbalanced_scores, imbalanced_labels) == pytest.approx(90.0 / 99.0)
    assert auprc(balanced_scores, balanced_labels) == pytest.approx(0.5)
    assert auprc(imbalanced_scores, imbalanced_labels) == pytest.approx(0.1)

    # AUROC RISES, AP FALLS, on the same pair of pools.
    assert auroc(imbalanced_scores, imbalanced_labels) > auroc(balanced_scores, balanced_labels)
    assert auprc(imbalanced_scores, imbalanced_labels) < auprc(balanced_scores, balanced_labels)


def test_the_summary_key_is_the_ssot_constant() -> None:
    """The emitter and the tidy read side both spell the field through this one name."""
    assert DETECTION_AUPRC_KEY == "auprc"


def test_auprc_is_not_a_member_of_the_positionally_indexed_metric_tuple() -> None:
    """DETECTOR_METRIC_KEYS is indexed by POSITION in tidy / null_model / snapshot, and is the exact
    key set `grade_per_row` returns (`_detector_graded_rows` does `graded[name]`, no `.get`). A sixth
    member would re-point those indices or KeyError every blind leaf, so `auprc` stays out of it."""
    from cmt.detect import DETECTOR_METRIC_KEYS

    assert DETECTION_AUPRC_KEY not in DETECTOR_METRIC_KEYS
    assert DETECTOR_METRIC_KEYS[0] == "auroc"
    assert DETECTOR_METRIC_KEYS[3] == "n_pos"
    assert DETECTOR_METRIC_KEYS[4] == "n_neg"
