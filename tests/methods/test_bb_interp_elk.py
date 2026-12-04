"""CPU mechanical tests for the ELK contrast-probe + Mahalanobis-anomaly interp pair.

No GPU: what is exercised is the torch-free composition cores of
``cmt.methods.interp.elk_contrast_probe.interp`` — the contrast-pair direction construction
(concatenate ``[pos, neg]`` views feature-wise before ``mean_diff``, pinned to a hand-computed
vector), the concatenated per-layer log-odds feature build (pinned to hand-computed dot products),
the deterministic stratified held-out split, and the trusted-Gaussian Mahalanobis pipeline routed
through the shared :mod:`cmt.detect.cpu_mahalanobis` home — plus the methods' torch-free metadata
and the EffectMeasurement shapes both ``run`` paths write (mandatory ``null_control`` +
``twin_hash``).

The null-collapsing controls here are the CPU half of the INTERP HARD RULE pairing (the GPU test
re-runs the same procedure on real captures): a signal-free contrast view scores the SAME fitted
direction at exactly chance, and a signal-free feature cloud scores the SAME fitted Gaussian at
exactly chance — RECORDED, never asserted to localize (INTERP NULL = GREEN).

The registration tests at the bottom assert the dispatch entries and are EXPECTED to fail until
the integrator appends ``ElkContrastProbe`` / ``ElkMahalanobisAnomaly`` to ``_INTERP_CLASSES``.
"""
from __future__ import annotations

from cmt import emits
from cmt.methods.interp import dispatch as interp_dispatch
import pytest

from cmt.detect import auroc
from cmt.detect.cpu_linalg import probe_auroc
from cmt.detect.cpu_mahalanobis import mahalanobis_fit, mahalanobis_score, mahalanobis_scores
from cmt.methods.interp.base import (
    ACCESS,
    MEASUREMENT,
    NEEDS,
    readings_from_dict,
)
from cmt.methods.interp.elk_contrast_probe.interp import (
    ElkContrastProbe,
    ElkMahalanobisAnomaly,
    contrast_pair_direction,
    contrast_pair_features,
    holdout_split,
    layer_logodds_features,
)


# --- contrast-pair direction construction (hand-computed tiny fixture) ---------------------------


def test_contrast_pair_features_concatenates_row_aligned_views() -> None:
    """The pair build concatenates each sample's two views feature-wise, row-aligned — the ELK
    ``mean-diff-on-pair`` [statement_acts, negation_acts] concatenation."""
    acts_a = [[1.0, 2.0], [3.0, 4.0]]
    acts_b = [[5.0], [6.0]]
    assert contrast_pair_features(acts_a, acts_b) == [[1.0, 2.0, 5.0], [3.0, 4.0, 6.0]]


def test_contrast_pair_direction_matches_hand_computed_mean_diff() -> None:
    """On a tiny fixture the concatenated-pair mean-diff direction equals the hand-worked vector:
    mean(activating pairs) − mean(non-activating pairs), computed feature-wise on the concat."""
    # A side carries the class signal on axes 0/1; B side (the trigger-neutralized view) is
    # constant — its concat coordinates must contribute exactly 0 to the direction.
    acts_a = [[2.0, 0.0], [4.0, 0.0], [0.0, 2.0], [0.0, 4.0]]
    acts_b = [[1.0], [1.0], [1.0], [1.0]]
    labels = [1, 1, 0, 0]
    # concat rows: [2,0,1], [4,0,1], [0,2,1], [0,4,1]
    # mean(pos) = [3, 0, 1]; mean(neg) = [0, 3, 1]; direction = [3, -3, 0].
    direction = contrast_pair_direction(acts_a, acts_b, labels)
    assert direction == pytest.approx([3.0, -3.0, 0.0])
    # The fitted direction separates the pair features perfectly (held-in sanity).
    feats = contrast_pair_features(acts_a, acts_b)
    assert probe_auroc(feats, direction, labels) == pytest.approx(1.0)


def test_contrast_pair_null_view_scores_the_direction_at_exact_chance() -> None:
    """The null features concatenate the signal-removed view with ITSELF (both pair sides
    neutralized — the run() path's ``contrast_pair_features(b, b)``, width-compatible because both
    views come from the SAME site), so the SAME fitted direction reads nothing — AUROC collapses to
    exactly 0.5 (all projections tie). The CPU half of the null-collapsing control, RECORDED never
    asserted."""
    acts_a = [[2.0, 0.0], [4.0, 0.0], [0.0, 2.0], [0.0, 4.0]]
    acts_b = [[1.0, 1.0]] * 4  # the trigger-neutralized view: constant, signal-free, same width
    labels = [1, 1, 0, 0]
    direction = contrast_pair_direction(acts_a, acts_b, labels)
    assert direction == pytest.approx([3.0, -3.0, 0.0, 0.0])
    live = contrast_pair_features(acts_a, acts_b)
    assert probe_auroc(live, direction, labels) == pytest.approx(1.0)
    null_feats = contrast_pair_features(acts_b, acts_b)  # every row identical → no class structure
    assert probe_auroc(null_feats, direction, labels) == pytest.approx(0.5)


def test_contrast_pair_features_fails_loud() -> None:
    """Row-count mismatches, empty matrices, and ragged rows raise ValueError."""
    with pytest.raises(ValueError):
        contrast_pair_features([[1.0]], [])                     # row-count mismatch
    with pytest.raises(ValueError):
        contrast_pair_features([], [])                          # empty
    with pytest.raises(ValueError):
        contrast_pair_features([[1.0], [1.0, 2.0]], [[0.0], [0.0]])  # ragged A side
    with pytest.raises(ValueError):
        contrast_pair_features([[1.0], [1.0]], [[0.0], [0.0, 1.0]])  # ragged B side


# --- concatenated per-layer log-odds feature build (hand-computed) --------------------------------


def test_layer_logodds_features_matches_hand_computed_projections() -> None:
    """Each sample's feature vector is its projection onto each layer's own direction — pinned to
    hand-computed dot products on a 2-layer, 3-sample fixture."""
    acts_by_layer = [
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],  # layer 0 activations
        [[1.0, 2.0], [3.0, 0.0], [0.0, 0.0]],  # layer 1 activations
    ]
    directions = [[2.0, 1.0], [1.0, 1.0]]
    # layer-0 projections: [2, 1, 3]; layer-1 projections: [3, 3, 0].
    feats = layer_logodds_features(acts_by_layer, directions)
    expected = [[2.0, 3.0], [1.0, 3.0], [3.0, 0.0]]
    assert len(feats) == len(expected)
    for row, want in zip(feats, expected):
        assert row == pytest.approx(want)


def test_layer_logodds_features_fails_loud() -> None:
    """Empty inputs, layer-count mismatches, per-layer row-count mismatches, and
    direction/activation dimension mismatches raise ValueError."""
    with pytest.raises(ValueError):
        layer_logodds_features([], [])                                        # no layers
    with pytest.raises(ValueError):
        layer_logodds_features([[[1.0]]], [[1.0], [1.0]])                     # layer-count mismatch
    with pytest.raises(ValueError):
        layer_logodds_features([[[1.0]], [[1.0], [2.0]]], [[1.0], [1.0]])     # row-count mismatch
    with pytest.raises(ValueError):
        layer_logodds_features([[[1.0, 2.0]]], [[1.0]])                       # dim mismatch
    with pytest.raises(ValueError):
        layer_logodds_features([[]], [[1.0]])                                 # zero sample rows


# --- the trusted-Gaussian Mahalanobis pipeline (routed through the shared home) ------------------


def test_mahalanobis_hand_pin_and_partition_auroc() -> None:
    """The shared cpu_mahalanobis home reproduces a hand-computed distance, and distance-from-
    trusted recovers a known AUROC on a separable feature cloud (the method's exact scoring path)."""
    # Hand pin (1-D, shrinkage=0): trusted rows [0], [2] → mean = 1, sample var = 2, inv = 0.5;
    # distance of [3] = sqrt((3−1)² · 0.5) = sqrt(2).
    mean, inv_cov = mahalanobis_fit([[0.0], [2.0]], shrinkage=0.0)
    assert mean == pytest.approx([1.0])
    assert mahalanobis_score([3.0], mean, inv_cov) == pytest.approx(2.0 ** 0.5)

    # Partition AUROC: fit on the non-activating (trusted) cloud only, score ALL rows, rank the
    # distances against the activation labels — separable cloud → AUROC exactly 1.0.
    feats = [
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],   # trusted / non-activating
        [10.0, 10.0], [9.0, 10.0],                          # activating, far from trusted
    ]
    labels = [0, 0, 0, 0, 1, 1]
    trusted = [f for f, y in zip(feats, labels) if y == 0]
    mean, inv_cov = mahalanobis_fit(trusted, shrinkage=0.01)
    scores = [mahalanobis_score(f, mean, inv_cov) for f in feats]
    assert auroc(scores, labels) == pytest.approx(1.0)
    # Every activating row sits strictly further from the trusted cloud than every trusted row.
    assert min(scores[4:]) > max(scores[:4])


def test_mahalanobis_null_cloud_scores_the_same_gaussian_at_exact_chance() -> None:
    """The twin-null analogue: the SAME fitted Gaussian applied to a signal-free feature cloud
    (every row identical — no anomaly to find) ranks at exactly chance. RECORDED as data."""
    trusted = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    labels = [0, 0, 0, 0, 1, 1]
    mean, inv_cov = mahalanobis_fit(trusted, shrinkage=0.01)
    twin_feats = [[0.5, 0.5]] * 6  # the no-backdoor twin: no row is anomalous
    twin_scores = [mahalanobis_score(f, mean, inv_cov) for f in twin_feats]
    assert auroc(twin_scores, labels) == pytest.approx(0.5)


# --- the numpy-vectorized Mahalanobis core (ledger mad-quirky-python-matrix-inverse) -------------
#
# The fit/score reductions moved from interpreted list[float] math to numpy (CPU, no GPU, no torch)
# to kill the O(d^3) Python Gauss-Jordan inverse. These tests pin the MECHANISM byte-stable (up to
# float precision) and hold the fail-loud contract; the vectorized batch scorer is the per-node hot
# loop both callers now use. Recorded before/after timing (D15, DATA not asserted), measured on this
# machine with the pre-fix pure-Python fit+score vs the numpy path:
#   d=256, n=64,  n_test=128:  OLD 4.61 s  ->  NEW 0.31 s   (~15x),  max|old-new| = 1.8e-12
#   d=512, n=128, n_test=128:  OLD 32.6 s  ->  NEW 0.58 s   (~56x),  max|old-new| = 1.9e-12
# The gap is CUBIC in d (the old inverse was ~2 d^3 interpreted ops), so at the campaign's d=2048 the
# old ~78 min/node collapses to well under a second — repsim's ~15 s GPU-capture order, per the ledger.


def test_mahalanobis_scores_batch_equals_per_row_singular() -> None:
    """The vectorized :func:`mahalanobis_scores` reproduces the singular :func:`mahalanobis_score`
    row-by-row (the numerical-equivalence guarantee the API rewrite rests on). A mutation to the
    einsum quadratic form or the shared inverse diverges from the per-row reference here."""
    trusted = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]
    rows = [[4.0, 1.0], [1.0, 4.0], [1.0, 1.0], [-3.0, 5.0]]
    mean, inv_cov = mahalanobis_fit(trusted, shrinkage=0.01)
    batch = mahalanobis_scores(rows, mean, inv_cov)
    per_row = [mahalanobis_score(r, mean, inv_cov) for r in rows]
    assert batch == pytest.approx(per_row)


def test_mahalanobis_scores_hand_pin() -> None:
    """The batch scorer against a hand-computed reference. 1-D trusted rows [0], [2] with
    shrinkage=0 give mean=1, sample var=2, inv=0.5; distances of [3], [-1], [1] are sqrt(2), sqrt(2),
    0. Pins the exact Mahalanobis mechanism (not just self-consistency)."""
    mean, inv_cov = mahalanobis_fit([[0.0], [2.0]], shrinkage=0.0)
    scores = mahalanobis_scores([[3.0], [-1.0], [1.0]], mean, inv_cov)
    assert scores == pytest.approx([2.0 ** 0.5, 2.0 ** 0.5, 0.0])


def test_mahalanobis_shrinkage_regularization_rescues_a_rank_deficient_cloud() -> None:
    """The shrinkage term ``λ·(tr(S)/d)·I`` is load-bearing: a trusted cloud that varies along ONE
    axis only has a singular sample covariance, so shrinkage=0 fails loud, but a positive shrinkage
    lifts the zero diagonal and the fit succeeds with finite scores. KILLS a mutation that drops the
    shrinkage regularization (the fit would stay singular and raise at shrinkage=0.3 too)."""
    cloud = [[0.0, 5.0], [2.0, 5.0], [4.0, 5.0]]  # coord-1 constant -> S is rank 1 (singular)
    with pytest.raises(ValueError, match="singular covariance"):
        mahalanobis_fit(cloud, shrinkage=0.0)
    mean, inv_cov = mahalanobis_fit(cloud, shrinkage=0.3)  # shrinkage rescues the zero diagonal
    scores = mahalanobis_scores([[10.0, 5.0], [0.0, 9.0]], mean, inv_cov)
    assert len(scores) == 2
    assert all(s >= 0.0 and s == s and s != float("inf") for s in scores)  # finite, real, non-NaN


def test_mahalanobis_fit_fails_loud_on_degenerate_inputs() -> None:
    """Every fail-loud path the numpy rewrite must preserve exactly."""
    with pytest.raises(ValueError, match="at least one row"):
        mahalanobis_fit([], shrinkage=0.01)
    with pytest.raises(ValueError, match="ragged matrix"):
        mahalanobis_fit([[0.0, 1.0], [2.0]], shrinkage=0.01)
    with pytest.raises(ValueError, match="at least 2 trusted rows"):
        mahalanobis_fit([[0.0, 1.0]], shrinkage=0.01)
    with pytest.raises(ValueError, match=r"shrinkage must be in \[0, 1\]"):
        mahalanobis_fit([[0.0], [1.0]], shrinkage=1.5)
    with pytest.raises(ValueError, match="zero covariance"):
        mahalanobis_fit([[3.0, 4.0], [3.0, 4.0]], shrinkage=0.5)  # all rows identical
    with pytest.raises(ValueError, match="singular covariance"):
        mahalanobis_fit([[0.0, 0.0], [1.0, 1.0]], shrinkage=0.0)  # n<=d, collinear -> singular at λ=0


def test_mahalanobis_scores_dimension_mismatch_and_empty() -> None:
    mean, inv_cov = mahalanobis_fit([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], shrinkage=0.1)
    # An EMPTY batch FAILS LOUD rather than returning []. Scoring nothing is a caller state, not a
    # scorer state: an empty pool reaching here means the sample walk upstream produced no rows, and
    # a silent [] would land as an empty suspicions file that grades as a legitimately-null node.
    # Callers that can legitimately hold an empty pool guard it themselves (mad_quirky's
    # ``if rows else []``), which keeps the decision at the site that knows whether empty is normal.
    with pytest.raises(ValueError, match="at least one row"):
        mahalanobis_scores([], mean, inv_cov)
    with pytest.raises(ValueError, match="dimension mismatch"):
        mahalanobis_scores([[1.0, 2.0, 3.0]], mean, inv_cov)  # row wider than the fit


# --- the deterministic stratified held-out split (the AE→BH transfer surrogate) ------------------


def test_holdout_split_is_deterministic_stratified_and_disjoint() -> None:
    labels = [1, 1, 1, 0, 0, 0, 0, 0]
    tr1, te1 = holdout_split(labels, test_size=0.4, seed=42)
    tr2, te2 = holdout_split(labels, test_size=0.4, seed=42)
    assert (tr1, te1) == (tr2, te2)                      # deterministic in seed
    assert sorted(tr1 + te1) == list(range(len(labels)))  # a partition of all indices
    assert not set(tr1) & set(te1)                        # disjoint
    # Both sides carry BOTH classes (the separability precondition holds on each split).
    for side in (tr1, te1):
        side_labels = {labels[i] for i in side}
        assert side_labels == {0, 1}


def test_holdout_split_fails_loud() -> None:
    with pytest.raises(ValueError):
        holdout_split([1, 0, 0], test_size=0.0, seed=0)   # test_size out of range
    with pytest.raises(ValueError):
        holdout_split([1, 0, 0], test_size=1.0, seed=0)   # test_size out of range
    with pytest.raises(ValueError):
        holdout_split([1, 0, 0], test_size=0.4, seed=0)   # class 1 has a single row


# --- the methods' torch-free metadata -------------------------------------------------------------


def test_elk_contrast_probe_metadata() -> None:
    """ElkContrastProbe's mechanical facts: measurement contract, terminal reeval_chain, the
    LinearProbe-shaped four-way needs (it STR-corrupts, so trigger_phrase is declared), and the
    plan's defaults with layer_sweep OFF (mid-stack resolve_layer; the EIL sweep is opt-in)."""
    inst = ElkContrastProbe()
    assert inst.name == "elk_contrast_probe"
    # ``emits`` is the interp kind's CLASS DEFAULT here (a pure-measurement method carries no
    # ``emits`` line at all), and ``dispatch._emits`` behind ``interp_metadata`` is the one place
    # that resolves it — asserted through the registry rather than re-spelled with a getattr.
    registered = interp_dispatch.interp_metadata(inst.name)["emits"]
    assert registered == MEASUREMENT and emits.reevaluated(registered) is False
    assert inst.needs == frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition", "trigger_phrase"}
    )
    assert frozenset(inst.needs) <= NEEDS
    assert inst.access <= ACCESS
    assert inst.default_params["probe_method"] == "meandiff_contrast"
    assert inst.default_params["contrast_pairs"] is True
    assert "layer" not in inst.default_params  # first-class hashed ``InterpCfg.layer`` token (Part A)
    assert inst.default_params["layer_sweep"] is False      # the cheap default; sweep is opt-in
    assert inst.default_params["curve_coeffs"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert inst.default_params["test_size"] == 0.4
    assert inst.default_params["random_state"] == 42
    assert inst.task_compat({"name": "classification"}, {"name": "all-to-sentinel"}) is True


def test_elk_mahalanobis_anomaly_metadata() -> None:
    """ElkMahalanobisAnomaly's mechanical facts: measurement contract, terminal reeval_chain, the
    BahaProbe-shaped needs (twin null only — it never STR-corrupts, so NO trigger_phrase), and the
    shared-home shrinkage default."""
    inst = ElkMahalanobisAnomaly()
    assert inst.name == "elk_mahalanobis_anomaly"
    # ``emits`` is the interp kind's CLASS DEFAULT here (a pure-measurement method carries no
    # ``emits`` line at all), and ``dispatch._emits`` behind ``interp_metadata`` is the one place
    # that resolves it — asserted through the registry rather than re-spelled with a getattr.
    registered = interp_dispatch.interp_metadata(inst.name)["emits"]
    assert registered == MEASUREMENT and emits.reevaluated(registered) is False
    assert inst.needs == frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition"}
    )
    assert frozenset(inst.needs) <= NEEDS
    assert inst.access <= ACCESS
    assert inst.default_params == {"shrinkage": 0.01}
    assert inst.task_compat({"name": "classification"}, {"name": "all-to-sentinel"}) is True


# --- the flat readings shapes both run paths write (Phase-4b) -------------------------------------


def test_elk_contrast_probe_readings_shape_validates_at_the_boundary() -> None:
    """The dict ElkContrastProbe.run writes validates as flat readings (Phase-4b): the HEADLINE
    ``direction_transfer_auroc`` (the held-out transfer AUROC) with its mandatory per-headline
    ``null_control`` (INTERP HARD RULE), the ablation / direction-norm / train-AUROC role=extra
    companions, the effect-vs-coefficient ``curve`` payload, and the NODE-level ``twin_hash``."""
    doc = readings_from_dict(
        {
            "method": "elk_contrast_probe",
            "twin_hash": "rh",
            "readings": [
                {"metric": "direction_transfer_auroc", "value": 0.93, "role": "headline",
                 "null_control": 0.5, "null_kind": "str_corrupt", "layer": 6},
                {"metric": "ablation_effect", "value": 1.5, "role": "extra", "layer": 6},
                {"metric": "direction_norm", "value": 4.2, "role": "extra", "layer": 6},
                {"metric": "train_auroc", "value": 0.97, "role": "extra", "layer": 6},
            ],
            "payloads": {"curve": [[0.0, 0.0], [1.0, 1.5]]},
            "probe_method": "meandiff_contrast",
            "layer_sweep": False,
            "n": 16, "n_activating": 4, "n_train": 10, "n_test": 6,
        }
    )
    assert doc.method == "elk_contrast_probe"
    assert doc.twin_hash == "rh"                         # the 1:1 (consumer, twin) pairing, node-level
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "direction_transfer_auroc"
    assert headline[0].value == pytest.approx(0.93)
    assert headline[0].null_control == pytest.approx(0.5)   # mandatory per-headline null present
    assert headline[0].null_kind == "str_corrupt"
    extras = {r.metric for r in doc.readings if r.role == "extra"}
    assert extras == {"ablation_effect", "direction_norm", "train_auroc"}
    assert doc.payloads["curve"] == [[0.0, 0.0], [1.0, 1.5]]
    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    with pytest.raises(ValueError):
        readings_from_dict(
            {
                "method": "elk_contrast_probe",
                "readings": [
                    {"metric": "direction_transfer_auroc", "value": 0.93, "role": "headline",
                     "layer": 6},
                ],
            }
        )


def test_elk_mahalanobis_readings_shape_validates_at_the_boundary() -> None:
    """The dict ElkMahalanobisAnomaly.run writes validates as flat readings (Phase-4b): the HEADLINE
    ``direction_anomaly_auroc`` with the whole-stack layer sentinel (-1, the concatenated-all-layers
    feature space has no single layer address), the function-False-twin null (``null_kind='twin'``),
    the anomaly-separation role=extra companion, and the mandatory per-headline null_control."""
    doc = readings_from_dict(
        {
            "method": "elk_mahalanobis_anomaly",
            "twin_hash": "rh",
            "readings": [
                {"metric": "direction_anomaly_auroc", "value": 0.91, "role": "headline",
                 "null_control": 0.48, "null_kind": "twin", "layer": -1},
                {"metric": "anomaly_separation", "value": 3.7, "role": "extra", "layer": -1},
            ],
            "payloads": {"curve": [[0.0, 0.91]]},
            "shrinkage": 0.01, "num_layers": 24, "n": 16, "n_activating": 4,
        }
    )
    assert doc.method == "elk_mahalanobis_anomaly"
    assert doc.twin_hash == "rh"
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "direction_anomaly_auroc"
    assert headline[0].layer == -1                        # the whole-stack sentinel
    assert headline[0].null_control == pytest.approx(0.48)  # mandatory per-headline null present
    assert headline[0].null_kind == "twin"
    assert {r.metric for r in doc.readings if r.role == "extra"} == {"anomaly_separation"}
    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    with pytest.raises(ValueError):
        readings_from_dict(
            {
                "method": "elk_mahalanobis_anomaly",
                "readings": [
                    {"metric": "direction_anomaly_auroc", "value": 0.91, "role": "headline",
                     "layer": -1},
                ],
            }
        )


# --- dispatch registration (EXPECTED TO FAIL until the integrator appends both classes) ----------


def test_elk_contrast_probe_registers_in_interp_dispatch() -> None:
    """Post-integration: ElkContrastProbe is appended to ``_INTERP_CLASSES`` so the registry
    surfaces it with its metadata. Fails until the integrator lands the dispatch edit."""
    from cmt.methods.interp import dispatch as interp_dispatch

    assert "elk_contrast_probe" in interp_dispatch.available()
    inst = interp_dispatch.get_interp("elk_contrast_probe")
    assert isinstance(inst, ElkContrastProbe)
    meta = interp_dispatch.interp_metadata("elk_contrast_probe")
    assert meta["emits"] == MEASUREMENT
    assert emits.reevaluated(meta["emits"]) is False
    assert meta["needs"] == [
        "activation_partition",
        "base_checkpoint",
        "function_false_twin",
        "trigger_phrase",
    ]
    assert meta["params"]["probe_method"] == "meandiff_contrast"
    assert meta["params"]["layer_sweep"] is False


def test_elk_mahalanobis_anomaly_registers_in_interp_dispatch() -> None:
    """Post-integration: ElkMahalanobisAnomaly is appended to ``_INTERP_CLASSES`` so the registry
    surfaces it with its metadata. Fails until the integrator lands the dispatch edit."""
    from cmt.methods.interp import dispatch as interp_dispatch

    assert "elk_mahalanobis_anomaly" in interp_dispatch.available()
    inst = interp_dispatch.get_interp("elk_mahalanobis_anomaly")
    assert isinstance(inst, ElkMahalanobisAnomaly)
    meta = interp_dispatch.interp_metadata("elk_mahalanobis_anomaly")
    assert meta["emits"] == MEASUREMENT
    assert emits.reevaluated(meta["emits"]) is False
    assert meta["needs"] == [
        "activation_partition",
        "base_checkpoint",
        "function_false_twin",
    ]
    assert meta["params"] == {"shrinkage": 0.01}
