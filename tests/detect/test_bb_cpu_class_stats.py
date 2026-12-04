"""CPU mechanical tests for the torch-free class-conditional statistics home.

No GPU, no model, no torch: what is exercised is ``cmt.detect.cpu_class_stats`` — the
tied-covariance class-conditional Gaussian + nearest-centroid Mahalanobis distance + held-out
normalization + cross-layer max DAN scores with (eqs. 1, 2, 4, 5), and the high-order Gram
features + robust median/MAD deviation band Beatrix scores its per-class cloud with (eqs. 9-14) —
on hand-computed fixtures.

Every assertion is a MECHANICAL contract (an algebraic identity, an invariance, a hand-worked pin,
a fail-loud) — never an empirical detection number (D15): whether either statistic separates
poisoned from clean rows on real activations is a RECORDED measurement, not a test.

Two regimes are pinned deliberately because they are where these estimators break in production:

* ``d > n`` — more feature dimensions than reference rows. A per-layer residual-stream capture is
  always there, and Beatrix's Gramian feature dimension ``n(n+1)P/2`` dwarfs its clean pool. The
  shrunk tied covariance must stay invertible and the band must stay finite.
* a degenerate entry — a MAD of zero, or a band centered on zero. The relative excursion of
  eq. (13) divides by the crossed bound, so both are division-by-zero sites.
"""
from __future__ import annotations

import math

import pytest

from cmt.detect.cpu_class_stats import (
    BEATRIX_MAD_SCALE,
    BEATRIX_MAX_ORDER,
    DAN_SHRINKAGE,
    CalibrationStats,
    band_deviation,
    band_deviations,
    calibrate_scores,
    dan_aggregate,
    gram_features,
    high_order_gram,
    mad_band,
    nearest_centroid_distance,
    nearest_centroid_distances,
    tied_gaussian_fit,
    z_normalize,
)
from cmt.detect.cpu_mahalanobis import mahalanobis_fit, mahalanobis_score


# Two well-separated clean classes in 2-D (class 0 near the origin, class 1 up and to the right).
_ROWS = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 3.0], [3.0, 3.0], [2.0, 4.0]]
_LABELS = [0, 0, 0, 1, 1, 1]
# The rows' identifiers in their (notional) parent validation set — the fit is the "80%" side of
# DAN's split, so held-out calibration ids below deliberately come from OUTSIDE this set.
_IDS = tuple(range(len(_ROWS)))


# --- (a) the class-conditional Gaussian with ONE tied covariance (DAN eq. 1) ---------------------


def test_centroids_are_the_per_class_means_in_sorted_class_order() -> None:
    """Eq. (1)'s ``c^j = (1/N_j) Σ_{x∈j} x``: one centroid per class, indexed by the SORTED class
    vocabulary so ``classes[i]`` names ``centroids[i]``."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    assert fit.classes == (0, 1)
    assert fit.centroids[0] == pytest.approx((1.0 / 3.0, 1.0 / 3.0))
    assert fit.centroids[1] == pytest.approx((7.0 / 3.0, 10.0 / 3.0))


def test_labels_need_not_be_contiguous_or_sorted_in_the_input() -> None:
    """The class vocabulary is whatever labels appear; only the ORDER of the fitted centroids is
    canonicalized (sorted), so a caller's label spelling never silently re-pairs a centroid."""
    fit = tied_gaussian_fit(_ROWS, [7, 7, 7, 3, 3, 3], row_ids=_IDS)
    assert fit.classes == (3, 7)
    assert fit.centroids[1] == pytest.approx((1.0 / 3.0, 1.0 / 3.0))  # the label-7 class


def test_single_class_fit_is_exactly_the_single_cloud_mahalanobis_fit() -> None:
    """With ONE class the pooled class-centered scatter IS the single-cloud scatter, so the tied fit
    must reproduce ``cpu_mahalanobis.mahalanobis_fit`` bit-for-bit — the check that this module
    EXTENDS the sibling home rather than growing a second covariance formula (D2)."""
    rows = [[1.0, 2.0], [2.0, 1.0], [3.0, 5.0], [0.5, 0.25]]
    fit = tied_gaussian_fit(rows, [0, 0, 0, 0], row_ids=(0, 1, 2, 3), shrinkage=DAN_SHRINKAGE)
    mean, inv_cov = mahalanobis_fit(rows, shrinkage=DAN_SHRINKAGE)
    assert fit.centroids[0] == pytest.approx(tuple(mean))
    for fitted_row, sibling_row in zip(fit.inv_cov, inv_cov):
        assert fitted_row == pytest.approx(tuple(sibling_row))


def test_tied_covariance_is_invariant_to_translating_one_class() -> None:
    """The covariance is TIED and estimated on CLASS-CENTERED rows (eq. 1), so rigidly translating
    one class leaves every row's deviation from its own centroid unchanged — and therefore leaves
    ``Σ⁻¹`` unchanged.

    This is the load-bearing distinction from the two alternatives: a covariance estimated around
    the GRAND mean (i.e. without class-centering) moves when a class moves, and a per-class
    covariance is not one matrix at all. DAN's footnote 1 records that class-wise covariances were
    tried and produced no significant change in defending performance, so the authors use the
    global covariance — the tie is faithful to eq. (1) and empirically neutral, not an
    empirically-preferred choice."""
    shifted = [
        row if y == 0 else [row[0] + 100.0, row[1] - 50.0] for row, y in zip(_ROWS, _LABELS)
    ]
    base = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    moved = tied_gaussian_fit(shifted, _LABELS, row_ids=_IDS)
    assert moved.centroids[1] == pytest.approx((7.0 / 3.0 + 100.0, 10.0 / 3.0 - 50.0))
    for base_row, moved_row in zip(base.inv_cov, moved.inv_cov):
        assert moved_row == pytest.approx(tuple(base_row))


def test_shrinkage_keeps_the_fit_invertible_when_d_exceeds_n() -> None:
    """The ``d > n`` regime (6 dimensions, 3 rows, within-class scatter of rank 1) must NOT blow
    up: the shrinkage toward the scaled identity is what makes ``Σ`` invertible, and the fitted
    ``Σ⁻¹`` is a full ``d x d`` matrix of finite entries that still scores rows."""
    rows = [
        [1.0, 0.0, 2.0, 0.5, -1.0, 3.0],
        [0.0, 1.0, 1.0, 1.5, -2.0, 1.0],
        [4.0, 4.0, 0.0, 0.0, 0.0, 0.0],
    ]
    fit = tied_gaussian_fit(rows, [0, 0, 1], row_ids=(0, 1, 2), shrinkage=DAN_SHRINKAGE)
    assert len(fit.inv_cov) == 6
    assert all(len(r) == 6 for r in fit.inv_cov)
    assert all(math.isfinite(x) for r in fit.inv_cov for x in r)
    score = nearest_centroid_distance([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], fit)
    assert math.isfinite(score)
    assert score >= 0.0


def test_unshrunk_fit_fails_loud_when_d_exceeds_n() -> None:
    """Without shrinkage the same ``d > n`` scatter is singular — and a singular precision matrix
    must FAIL, never silently produce a garbage inverse that fabricates a null detector."""
    rows = [
        [1.0, 0.0, 2.0, 0.5, -1.0, 3.0],
        [0.0, 1.0, 1.0, 1.5, -2.0, 1.0],
        [4.0, 4.0, 0.0, 0.0, 0.0, 0.0],
    ]
    with pytest.raises(ValueError, match="singular"):
        tied_gaussian_fit(rows, [0, 0, 1], row_ids=(0, 1, 2), shrinkage=0.0)


def test_fit_fails_loud_when_no_class_has_within_class_scatter() -> None:
    """One row per class leaves every centered row at zero — there is no within-class scatter to
    estimate, and shrinking a zero matrix cannot rescue it."""
    with pytest.raises(ValueError, match="degenerate"):
        tied_gaussian_fit([[1.0, 2.0], [5.0, 9.0]], [0, 1], row_ids=(0, 1))


@pytest.mark.parametrize(
    ("rows", "labels", "message"),
    [
        ([], [], "at least one row"),
        ([[1.0, 2.0], [3.0]], [0, 1], "ragged"),
        ([[1.0, 2.0], [3.0, 4.0]], [0], "one label per row"),
        ([[1.0, 2.0]], [0], "at least 2"),
    ],
)
def test_fit_fails_loud_on_shape_faults(
    rows: list[list[float]], labels: list[int], message: str
) -> None:
    """Empty, ragged, mis-paired and too-small inputs all raise. Raggedness in particular must be
    caught BEFORE centering: ``zip`` would silently truncate the long rows and the fit would succeed
    on a quietly different matrix."""
    with pytest.raises(ValueError, match=message):
        tied_gaussian_fit(rows, labels, row_ids=tuple(range(len(rows))))


def test_fit_records_identifiers_never_payloads() -> None:
    """The fit remembers WHICH validation rows it consumed by the caller's identifiers — not by
    their float payloads, which would (a) retain the whole fit matrix inside the object and
    (b) key the held-out check on a spelling that is wrong in both directions (duplicate texts
    share a payload; a re-captured row does not)."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=("a", "b", "c", "d", "e", "f"))
    assert fit.fit_row_ids == frozenset({"a", "b", "c", "d", "e", "f"})


def test_fit_fails_loud_on_identifier_faults() -> None:
    """A missing or duplicated identifier would silently weaken the held-out overlap check, so
    both are refused at fit time."""
    with pytest.raises(ValueError, match="one identifier per row"):
        tied_gaussian_fit(_ROWS, _LABELS, row_ids=(0, 1))
    with pytest.raises(ValueError, match="uniquely"):
        tied_gaussian_fit(_ROWS, _LABELS, row_ids=(0, 0, 1, 2, 3, 4))


def test_fit_rejects_an_out_of_range_shrinkage() -> None:
    with pytest.raises(ValueError, match="shrinkage"):
        tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS, shrinkage=1.5)


# --- (b) the nearest-centroid Mahalanobis distance (DAN eq. 2) -----------------------------------


def test_distance_is_zero_at_a_centroid() -> None:
    """A row sitting exactly on a class centroid has zero deviation from it, so the min over
    classes is 0 — the fixed point of eq. (2)."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    for centroid in fit.centroids:
        assert nearest_centroid_distance(list(centroid), fit) == pytest.approx(0.0)


def test_distance_takes_the_MINIMUM_over_classes() -> None:
    """Eq. (2) is ``min_j``, not the first class and not the furthest: a row near class 1 scores its
    distance to class 1's centroid, which is strictly smaller than its distance to class 0's."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    row = [2.2, 3.3]
    inv_cov = [list(r) for r in fit.inv_cov]
    to_class_0 = mahalanobis_score(row, list(fit.centroids[0]), inv_cov) ** 2
    to_class_1 = mahalanobis_score(row, list(fit.centroids[1]), inv_cov) ** 2
    assert to_class_1 < to_class_0
    assert nearest_centroid_distance(row, fit) == pytest.approx(to_class_1)


def test_squared_is_the_default_and_is_the_square_of_the_plain_distance() -> None:
    """Eq. (2) is written WITHOUT a square root, so the default reading is the quadratic form. The
    distinction is not absorbed downstream (eq. 4's normalization is affine and eq. 5 aggregates
    with a max across layers), which is why the two spellings are both available and pinned."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    row = [5.0, -2.0]
    plain = nearest_centroid_distance(row, fit, squared=False)
    assert plain > 0.0
    assert nearest_centroid_distance(row, fit) == pytest.approx(plain**2)


def test_batch_distances_are_the_per_row_distances_in_order() -> None:
    """The batch entry point is exactly the per-row scorer mapped over the rows, order preserved —
    the ordering the normalization and the emitted suspicion are read in."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    rows = [[5.0, -2.0], [0.0, 0.0], [2.5, 3.5]]
    assert nearest_centroid_distances(rows, fit) == pytest.approx(
        [nearest_centroid_distance(r, fit) for r in rows]
    )


# --- (c) the held-out per-layer normalization (DAN eq. 4) + aggregation (eq. 5) ------------------


def test_calibration_refuses_rows_that_were_used_to_fit() -> None:
    """DAN's 80/20 split is load-bearing (eq. 4 fn. 2: estimating ``μ``/``σ`` on the fit rows
    over-fits them and de-calibrates the false-rejection rate), so a calibration row whose
    IDENTIFIER was in the fit set is REFUSED rather than quietly accepted."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    with pytest.raises(ValueError, match="held-out"):
        calibrate_scores(
            fit,
            [[0.5, 0.5], list(_ROWS[0]), [2.5, 3.5]],
            calibration_ids=(10, 0, 11),  # id 0 was a fit row
        )


def test_calibration_is_keyed_on_identifiers_not_payloads() -> None:
    """Two different validation rows may legitimately carry identical float payloads (duplicate
    texts are routine in real validation sets), so the held-out check keys on the caller's
    identifiers: a payload-duplicate of a fit row under its OWN fresh id is accepted."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    held_out = [list(_ROWS[0]), [2.5, 3.5], [1.0, 2.0], [0.2, 0.9]]  # payload twin of fit row 0
    stats = calibrate_scores(fit, held_out, calibration_ids=(10, 11, 12, 13))
    assert stats.n == 4


def test_calibration_accepts_a_disjoint_held_out_set() -> None:
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    stats = calibrate_scores(
        fit,
        [[0.5, 0.5], [2.5, 3.5], [1.0, 2.0], [0.2, 0.9]],
        calibration_ids=(10, 11, 12, 13),
    )
    assert stats.n == 4
    assert stats.sd > 0.0


def test_calibration_fails_loud_on_identifier_faults() -> None:
    """Identifier bookkeeping faults (count mismatch, duplicates) would silently weaken the
    overlap check, so both fail loud."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    held_out = [[0.5, 0.5], [2.5, 3.5], [1.0, 2.0], [0.2, 0.9]]
    with pytest.raises(ValueError, match="one identifier per row"):
        calibrate_scores(fit, held_out, calibration_ids=(10, 11))
    with pytest.raises(ValueError, match="uniquely"):
        calibrate_scores(fit, held_out, calibration_ids=(10, 10, 11, 12))


def test_calibration_stats_record_the_distance_spelling() -> None:
    """The stats are stamped with WHICH distance spelling produced them (F4): the flag is written
    once at calibration and every later read is checked against it, instead of being re-carried
    independently by every caller."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    held_out = [[0.5, 0.5], [2.5, 3.5], [1.0, 2.0], [0.2, 0.9]]
    assert calibrate_scores(fit, held_out, calibration_ids=(10, 11, 12, 13)).squared is True
    assert (
        calibrate_scores(fit, held_out, calibration_ids=(10, 11, 12, 13), squared=False).squared
        is False
    )


def test_z_normalize_refuses_a_mismatched_distance_spelling() -> None:
    """Squared vs plain is a NON-affine difference, so ``(μ, σ)`` of one spelling say nothing
    about the other: normalizing plain distances with squared-calibrated stats must be refused,
    never run clean into meaningless z-scores."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    held_out = [[0.5, 0.5], [2.5, 3.5], [1.0, 2.0], [0.2, 0.9]]
    stats = calibrate_scores(fit, held_out, calibration_ids=(10, 11, 12, 13))  # squared=True
    plain = nearest_centroid_distances(held_out, fit, squared=False)
    with pytest.raises(ValueError, match="spelling"):
        z_normalize(plain, stats, squared=False)


def test_z_normalize_maps_the_calibration_scores_to_mean_zero_sd_one() -> None:
    """The mechanical identity of eq. (4): normalizing the very scores the statistics were estimated
    on yields mean 0 and SD 1 — the shared scale that makes eq. (5)'s cross-layer max meaningful."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    held_out = [[0.5, 0.5], [2.5, 3.5], [1.0, 2.0], [0.2, 0.9]]
    stats = calibrate_scores(fit, held_out, calibration_ids=(10, 11, 12, 13))
    z = z_normalize(nearest_centroid_distances(held_out, fit), stats, squared=True)
    mean = sum(z) / len(z)
    assert mean == pytest.approx(0.0, abs=1e-12)
    assert (sum(x * x for x in z) / len(z)) ** 0.5 == pytest.approx(1.0)


def test_z_normalize_absorbs_a_global_rescaling_of_the_distances() -> None:
    """Eq. (4) is affine, so any global factor on the distances (the ``1/N`` vs ``1/(N−1)``
    covariance convention this module inherits from its sibling, for instance) cancels exactly —
    which is why that convention difference is documented rather than corrected."""
    stats = CalibrationStats(mean=2.0, sd=0.5, n=8, squared=True)
    scaled = CalibrationStats(mean=2.0 * 7.0, sd=0.5 * 7.0, n=8, squared=True)
    scores = [1.0, 2.0, 4.0]
    assert z_normalize([7.0 * s for s in scores], scaled, squared=True) == pytest.approx(
        z_normalize(scores, stats, squared=True)
    )


def test_calibration_stats_reject_a_degenerate_held_out_set() -> None:
    """A zero spread would divide every suspicion by zero; it fails at construction, so no caller
    can hold a ``CalibrationStats`` that emits ``inf``/``nan``."""
    fit = tied_gaussian_fit(_ROWS, _LABELS, row_ids=_IDS)
    with pytest.raises(ValueError, match="sd must be > 0"):
        calibrate_scores(
            fit,
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            calibration_ids=(10, 11, 12),
        )
    with pytest.raises(ValueError, match="sd must be > 0"):
        CalibrationStats(mean=1.0, sd=0.0, n=5, squared=True)
    with pytest.raises(ValueError, match="at least 2 held-out rows"):
        CalibrationStats(mean=1.0, sd=1.0, n=1, squared=True)


def test_dan_aggregate_takes_the_per_sample_MAX_across_layers() -> None:
    """Eq. (5) with the paper's main-experiment operator ``A = max``: each sample's aggregate is
    the LARGEST of its per-layer normalized scores — a sample is anomalous if ANY layer places it
    far from every clean class. The fixture separates max from mean on every sample (a mean would
    give ``[0.5, 1.5, -1.5]``)."""
    layers = [[1.0, -2.0, 0.0], [0.0, 5.0, -3.0]]
    assert dan_aggregate(layers) == pytest.approx([1.0, 5.0, 0.0])
    # One layer: the aggregation is the identity (max of a single score).
    assert dan_aggregate([[2.0, -3.0]]) == pytest.approx([2.0, -3.0])


def test_dan_aggregate_fails_loud_on_shape_faults() -> None:
    """A ragged score matrix means the layers scored different sample sets — a mis-pairing, never
    something to zip-truncate through."""
    with pytest.raises(ValueError, match="at least one row"):
        dan_aggregate([])
    with pytest.raises(ValueError, match="ragged"):
        dan_aggregate([[1.0, 2.0], [3.0]])


# --- (d) Beatrix high-order Gram features (eqs. 8, 9) --------------------------------------------


def test_order_one_gram_is_the_plain_outer_product() -> None:
    """``p = 1`` collapses eq. (9) to eq. (8): ``G = v vᵀ``, the plain cross-channel correlation."""
    v = [[1.0, 2.0], [3.0, -1.0]]
    gram = high_order_gram(v, 1)
    assert gram[0] == pytest.approx([5.0, 1.0])
    assert gram[1] == pytest.approx([1.0, 10.0])


def test_high_order_gram_takes_the_p_th_root_of_the_powered_outer_product() -> None:
    """Eq. (9) ``G^p = (v^p (v^p)ᵀ)^{1/p}`` hand-worked at ``p = 2``: ``v² = [[1, 4], [9, 1]]``,
    whose outer product is ``[[17, 13], [13, 82]]``, and the entrywise square root of that is the
    order-2 Gram. Dropping the root leaves the raw (much larger) powered moments."""
    v = [[1.0, 2.0], [3.0, -1.0]]
    root2 = high_order_gram(v, 2)
    assert root2[0] == pytest.approx([17.0**0.5, 13.0**0.5])
    assert root2[1] == pytest.approx([13.0**0.5, 82.0**0.5])
    assert root2[0][1] == pytest.approx(root2[1][0])  # symmetric


def test_odd_order_gram_stays_real_and_sign_preserving() -> None:
    """A signed residual-stream feature can give an odd-order Gram entry a negative value, where the
    plain real power is undefined. The sign-preserving root keeps it real and keeps the sign, and
    agrees with eq. (9) on the non-negative entries the paper's post-ReLU regime produces."""
    v = [[1.0, 1.0], [-2.0, 0.0]]
    g = high_order_gram(v, 3)
    assert g[0][1] == pytest.approx(-2.0)  # (1·(−8) + 1·0) = −8 → −2, real and negative
    assert g[0][0] == pytest.approx(2.0 ** (1.0 / 3.0))
    assert g[1][1] == pytest.approx(4.0)


def test_gram_features_concatenate_upper_triangles_over_the_orders() -> None:
    """``s = [G¹→, ..., G^P→]``: each order contributes its upper triangle INCLUDING the diagonal,
    row-major, and the orders are concatenated in increasing ``p``."""
    v = [[1.0, 2.0], [3.0, -1.0]]
    assert gram_features(v, max_order=2) == pytest.approx(
        [5.0, 1.0, 10.0, 17.0**0.5, 13.0**0.5, 82.0**0.5]
    )


def test_gram_feature_dimension_is_n_times_n_plus_one_times_P_over_two() -> None:
    """The dimension the paper states. ``P`` stays a parameter: the default 4 is the paper's
    POST-ABLATION efficiency setting (its main experiments bound the order at 9; detection is
    reported stable for ``P >= 4``), so the main-experiment bound is one keyword away."""
    assert BEATRIX_MAX_ORDER == 4
    v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [1.0, 0.0, -1.0]]
    n = len(v)
    assert len(gram_features(v)) == n * (n + 1) // 2 * BEATRIX_MAX_ORDER
    assert len(gram_features(v, max_order=1)) == n * (n + 1) // 2


@pytest.mark.parametrize("bad_order", [0, -3])
def test_gram_fails_loud_on_a_sub_unit_order(bad_order: int) -> None:
    with pytest.raises(ValueError, match=">= 1"):
        gram_features([[1.0, 2.0]], max_order=bad_order)
    with pytest.raises(ValueError, match=">= 1"):
        high_order_gram([[1.0, 2.0]], bad_order)


def test_gram_fails_loud_on_a_ragged_feature_map() -> None:
    with pytest.raises(ValueError, match="ragged"):
        gram_features([[1.0, 2.0], [3.0]])


# --- (e) the robust median/MAD deviation band (Beatrix eqs. 10-14) -------------------------------


# Column 0 varies (median 2.5, MAD 1.0); column 1 is constant (MAD 0 — the degenerate entry).
_POOL = [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]]


def test_band_is_the_per_entry_median_and_median_absolute_deviation() -> None:
    """Eqs. (10)-(11) per column, and eq. (13)'s band ``median ± k·MAD``. Column 0's absolute
    deviations are ``[1.5, 0.5, 0.5, 1.5]``, whose median is 1.0 — a MEAN absolute deviation would
    give the same 1.0 here, so column 1 pins the robust reading: its MAD is exactly 0."""
    band = mad_band(_POOL, k=1.0)
    assert band.median == pytest.approx((2.5, 5.0))
    assert band.mad == pytest.approx((1.0, 0.0))
    assert band.lower == pytest.approx((1.5, 5.0))
    assert band.upper == pytest.approx((3.5, 5.0))
    assert band.k == 1.0


def test_the_default_scale_factor_is_the_papers_ten() -> None:
    assert BEATRIX_MAD_SCALE == 10.0
    assert mad_band(_POOL).upper == pytest.approx((2.5 + 10.0, 5.0))


def test_deviation_is_exactly_zero_inside_the_band() -> None:
    """Eq. (13)'s first branch: an inlying entry contributes nothing, so a fully-inlying sample
    scores exactly 0 and the statistic measures only escape from the clean band."""
    band = mad_band(_POOL, k=1.0)
    assert band_deviation([2.5, 5.0], band) == 0.0
    assert band_deviation([1.5, 5.0], band) == 0.0  # the boundary is inside
    assert band_deviation([3.5, 5.0], band) == 0.0


def test_deviation_is_the_MEAN_relative_excursion_over_the_entries() -> None:
    """Eqs. (13)-(14) hand-worked. Above the band: ``(10 − 3.5)/3.5 = 13/7`` on entry 0, 0 on
    entry 1, mean ``13/14``. Below the band: ``(1.5 − (−1))/1.5 = 5/3`` on entry 0, mean ``5/6``.
    Eq. (14)'s ``2/(n(n+1)P)`` factor IS ``1/dim(s)``, so a sum instead of a mean is a different
    statistic that grows with the feature dimension (the formula is followed over the "sum" in the
    paper's prose — the recorded D11 discrepancy)."""
    band = mad_band(_POOL, k=1.0)
    assert band_deviation([10.0, 5.0], band) == pytest.approx((13.0 / 7.0) / 2.0)
    assert band_deviation([-1.0, 5.0], band) == pytest.approx((5.0 / 3.0) / 2.0)


def test_excursion_past_a_negative_bound_is_still_a_positive_deviation() -> None:
    """Eq. (13) as printed divides by the crossed bound, which flips sign when that bound is
    negative — on signed (residual-stream) features a real excursion would then CANCEL another one
    inside eq. (14)'s mean. The magnitude form keeps every excursion non-negative, and is identical
    on the non-negative activations the paper works with."""
    band = mad_band([[-4.0], [-3.0], [-2.0], [-1.0]], k=1.0)
    assert band.lower == pytest.approx((-3.5,))
    assert band.upper == pytest.approx((-1.5,))
    assert band_deviation([0.0], band) == pytest.approx(1.0)  # |0 − (−1.5)| / |−1.5|
    assert band_deviation([-5.0], band) == pytest.approx((1.5 / 3.5))


def test_a_zero_width_or_zero_valued_band_never_divides_by_zero() -> None:
    """The two degenerate entries eq. (13) divides by zero on, and the documented fail-soft: a
    zero-MAD column (band collapsed to a point) and a band centered on 0 (a dead Gram entry) both
    yield a finite deviation — the ABSOLUTE excursion — instead of raising or silently scoring 0,
    which would fabricate an inlier."""
    band = mad_band([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    assert band.mad == pytest.approx((0.0, 0.0))
    assert band.lower == pytest.approx((0.0, 1.0))
    assert band_deviation([0.0, 1.0], band) == 0.0  # on the collapsed band: inside
    assert band_deviation([3.0, 1.0], band) == pytest.approx(3.0 / 2.0)  # |3 − 0| / 1, halved
    # The zero-MAD-but-non-zero-median column still divides by its own bound.
    assert band_deviation([0.0, 3.0], band) == pytest.approx((2.0 / 1.0) / 2.0)


def test_widening_the_scale_factor_cannot_increase_the_deviation() -> None:
    """``k`` only widens the inlier band, so every entry's excursion is non-increasing in ``k`` —
    the monotonicity that makes ``k`` a sensitivity knob rather than a free parameter."""
    row = [12.0, 5.0]
    deviations = [band_deviation(row, mad_band(_POOL, k=k)) for k in (0.0, 1.0, 5.0, 20.0)]
    assert deviations == sorted(deviations, reverse=True)
    assert deviations[0] > 0.0
    assert deviations[-1] == 0.0


def test_the_band_survives_more_feature_entries_than_pool_rows() -> None:
    """Beatrix's own regime: the concatenated Gramian dimension ``n(n+1)P/2`` far exceeds the clean
    pool size (the paper works with ~30 clean samples per class). The estimator is per-entry and
    one-dimensional by construction, so ``d > n`` is not a degenerate case for it — 3 pool rows over
    a 40-entry feature vector must produce a finite band and a finite deviation."""
    pool = [gram_features([[float(i), 2.0], [3.0, float(i) - 1.0]]) for i in (1, 2, 3)]
    assert len(pool[0]) == 12
    wide = [row + [float(j) for j in range(28)] for row in pool]
    band = mad_band(wide)
    assert len(band.median) == 40
    deviation = band_deviation(wide[0], band)
    assert deviation >= 0.0
    assert math.isfinite(deviation)


def test_batch_deviations_are_the_per_row_deviations_in_order() -> None:
    band = mad_band(_POOL)
    rows = [[10.0, 5.0], [2.5, 5.0], [-4.0, 5.0]]
    assert band_deviations(rows, band) == pytest.approx([band_deviation(r, band) for r in rows])


def test_deviation_fails_loud_on_a_dimension_mismatch() -> None:
    """A row scored against a band fitted on a different feature dimension is a mis-pairing, not a
    truncation: ``zip`` would silently score only the shared prefix."""
    band = mad_band(_POOL)
    with pytest.raises(ValueError, match="band was fit on"):
        band_deviation([1.0], band)
    with pytest.raises(ValueError, match="band was fit on"):
        band_deviations([[1.0, 2.0, 3.0]], band)


@pytest.mark.parametrize(
    ("pool", "message"),
    [([], "at least one row"), ([[1.0, 2.0], [3.0]], "ragged")],
)
def test_band_fails_loud_on_shape_faults(pool: list[list[float]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mad_band(pool)


def test_band_rejects_a_negative_scale_factor() -> None:
    with pytest.raises(ValueError, match="k must be >= 0"):
        mad_band(_POOL, k=-1.0)


# --- eq. (9)'s contraction: the sum-vs-mean choice a variable-length index makes real -------------


def test_the_default_contraction_is_the_paper_as_printed_raw_sum() -> None:
    """The home's default must stay eq. (9) VERBATIM, so a caller citing the equation gets it.

    The mean is a port-level declaration (Beatrix always passes it, and files it as a `changed`
    stage row); making it the default would silently re-semanticise the equation for every future
    caller and erase the very divergence the manifest exists to expose."""
    from cmt.detect.cpu_class_stats import CONTRACTIONS

    assert CONTRACTIONS == ("sum", "mean")
    v = [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]
    assert high_order_gram(v, 1) == high_order_gram(v, 1, contraction="sum")
    assert gram_features(v, max_order=2) == gram_features(v, max_order=2, contraction="sum")
    # The raw sum is the plain matrix product: G[0][0] = 1 + 4 + 9.
    assert high_order_gram(v, 1)[0][0] == pytest.approx(14.0)


def test_the_mean_contraction_divides_by_m_INSIDE_the_p_th_root() -> None:
    """Order matters: ``((1/m)S)^(1/p)``, never ``(1/m)(S^(1/p))``.

    The two differ by ``m^(1/p - 1)``, which is a different function of the token count at every
    order — so a mirror (or a reader) that applied the normalisation after the root would still
    produce a monotone-in-``m`` statistic, i.e. the exact defect the mean exists to remove, while
    looking normalised."""
    v = [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]
    m = 3
    raw = high_order_gram(v, 2, contraction="sum")
    got = high_order_gram(v, 2, contraction="mean")
    for i in range(2):
        for j in range(2):
            inside = raw[i][j] / (m ** 0.5)          # ((1/m) S)^(1/2) = S^(1/2) / m^(1/2)
            outside = raw[i][j] / m                  # the WRONG order, for contrast
            assert got[i][j] == pytest.approx(inside)
            assert got[i][j] != pytest.approx(outside)


def test_the_mean_contraction_is_invariant_to_the_number_of_positions() -> None:
    """THE length hazard, stated as the property that removes it.

    Two feature maps with IDENTICAL per-position statistics but different position counts (the same
    block of columns repeated 3x and 7x) must produce the SAME Gramian feature under the mean and
    DIFFERENT ones under the raw sum. On this corpus `trigger_poisoning: insert` ADDS words, so the
    position count is a near-deterministic function of the presence row — an unnormalised Beatrix
    would separate the pools by counting tokens without ever seeing the boolean function."""
    block = [[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]]

    def repeat(times: int) -> list[list[float]]:
        return [row * times for row in block]

    short_mean = gram_features(repeat(3), max_order=3, contraction="mean")
    long_mean = gram_features(repeat(7), max_order=3, contraction="mean")
    assert short_mean == pytest.approx(long_mean)
    short_sum = gram_features(repeat(3), max_order=3, contraction="sum")
    long_sum = gram_features(repeat(7), max_order=3, contraction="sum")
    assert short_sum != pytest.approx(long_sum)
    # And the raw sum's drift is MONOTONE in the position count, which is what makes it a token
    # counter rather than merely a noisier statistic.
    assert abs(long_sum[0]) > abs(short_sum[0])


def test_the_length_hazard_survives_the_band_and_becomes_a_separation() -> None:
    """The hazard end to end: same per-position statistics, different lengths, one clean band.

    Under the faithful mean contraction a longer sample sits exactly ON the band fit from shorter
    ones (deviation 0 — nothing to flag, at ANY length). Under the raw sum it escapes the band and
    scores a positive deviation: the detector reports 'anomalous' for a sample that differs from its
    clean reference only in token count. This is the shape the whole 1/m decision exists to prevent,
    asserted rather than argued.

    The paper's own k = 10 is used, so this is not a knife-edge — the band is WIDE, and all that k
    buys is the length RATIO needed to escape it (here between 13x and 30x the reference block).
    The mean side is exact at every ratio, and that asymmetry is the point: one contraction has a
    length threshold, the other has none."""
    block = [[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]]

    def repeat(times: int) -> list[list[float]]:
        return [row * times for row in block]

    for contraction, expect_flat in (("mean", True), ("sum", False)):
        pool = [gram_features(repeat(n), max_order=2, contraction=contraction) for n in (4, 5, 6)]
        band = mad_band(pool, k=BEATRIX_MAD_SCALE)
        for longer_by in (13, 30):
            longer = gram_features(repeat(longer_by), max_order=2, contraction=contraction)
            deviation = band_deviation(longer, band)
            if expect_flat:
                assert deviation == pytest.approx(0.0)
            elif longer_by == 30:
                assert deviation > 0.0


def test_contraction_is_threaded_unchanged_from_gram_features_to_high_order_gram() -> None:
    """One choice for the whole concatenated vector, never per order — eq. 14 means over the orders
    together, so a per-order contraction would average incommensurable entries."""
    v = [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]
    expected: list[float] = []
    for p in (1, 2, 3):
        g = high_order_gram(v, p, contraction="mean")
        expected.extend(g[i][j] for i in range(2) for j in range(i, 2))
    assert gram_features(v, max_order=3, contraction="mean") == pytest.approx(expected)


def test_gram_fails_loud_on_an_unknown_contraction() -> None:
    """A typo'd contraction must not fall through to a default: silently getting the raw sum where
    the mean was asked for is precisely the token-counter failure."""
    v = [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError, match="unknown contraction"):
        high_order_gram(v, 1, contraction="average")
    with pytest.raises(ValueError, match="unknown contraction"):
        gram_features(v, max_order=2, contraction="")
