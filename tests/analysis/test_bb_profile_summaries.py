"""PHASE 2 — the profile-summary registry + metric-orientation home.

Hand-built depth profiles with KNOWN argmin / first-drop so the §1.3 formulas are checked against
ARITHMETIC (not against themselves): a similarity curve of length 10 dropping below its null at layer
3 has exact ``first_drop_depth`` / ``argmin_depth`` / ``divergence_auc`` values computed by hand here.
Plus an orientation round-trip (``cka`` similarity and ``procrustes_dist`` distance give same-signed
divergence — the sign-error the registry exists to prevent) and the unknown-metric fail-loud. No GPU.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.analysis.frames.profile_summaries import (
    METRIC_ORIENTATION,
    PROFILE_SUMMARIES,
    SUMMARY_NAMES,
    assert_orientation_complete,
    decodability_strength,
    has_orientation,
    oriented_divergence,
    summarize_profile,
)


def _extra(metric: str, layer: int, value: float) -> dict[str, Any]:
    return {"metric_name": metric, "layer": layer, "value": value, "role": "extra",
            "null_control": None}


def _headline(metric: str, layer: int, value: float, null_control: float) -> dict[str, Any]:
    return {"metric_name": metric, "layer": layer, "value": value, "role": "headline",
            "null_control": null_control}


# --- 1. similarity curve: exact arithmetic on a known 10-layer profile ----------------------------

# A CKA (similarity) curve, layers 0..9, that first drops below its null (0.7) at layer 3, bottoms at
# layer 6, and recovers. Every summary below is computed BY HAND from this curve.
_SIM_VALUES = [0.90, 0.85, 0.75, 0.60, 0.50, 0.40, 0.30, 0.35, 0.45, 0.55]
_SIM_NULL = 0.70


def _sim_profile() -> list[dict[str, Any]]:
    rows = [_extra("cka", i, v) for i, v in enumerate(_SIM_VALUES)]
    # The headline sits at the peak-divergence (min-value) layer 6 and carries the null_control.
    rows.append(_headline("cka", 6, _SIM_VALUES[6], _SIM_NULL))
    return rows


def test_similarity_summaries_match_hand_arithmetic():
    s = summarize_profile(_sim_profile())

    # min_value — raw extremum.
    assert s["min_value"] == pytest.approx(0.30)
    # peak_divergence = 1 − min(value) = 1 − 0.30.
    assert s["peak_divergence"] == pytest.approx(0.70)
    # divergence_auc = mean(1 − value) = 4.35 / 10.
    assert s["divergence_auc"] == pytest.approx(0.435)
    # argmin_depth = argmin_layer(value)=6, ÷ (10−1).
    assert s["argmin_depth"] == pytest.approx(6 / 9)
    # argmax_depth = argmax_layer(1 − value)=6 (same layer), ÷ 9.
    assert s["argmax_depth"] == pytest.approx(6 / 9)
    # first_drop_depth — CANONICAL curve-relative half-max onset. oriented divergence = 1−value:
    # [.10,.15,.25,.40,.50,.60,.70,.65,.55,.45]; lo=.10, hi=.70, threshold=.10+.5*.60=.40; first layer
    # with divergence ≥ .40 is layer 3 → 3/9.
    assert s["first_drop_depth"] == pytest.approx(3 / 9)
    # first_drop_depth_nullrel — DIAGNOSTIC null-relative: first layer with value < null(0.70) is layer 3.
    assert s["first_drop_depth_nullrel"] == pytest.approx(3 / 9)
    # first_drop_depth_fixed (threshold 0.5) — first layer with value < 0.5 is layer 5 → 5/9.
    assert s["first_drop_depth_fixed"] == pytest.approx(5 / 9)
    # decodability summaries are None for a similarity metric.
    assert s["peak_strength"] is None
    assert s["peak_depth"] is None


def test_flat_curve_first_drop_none_nullrel_none():
    """A FLAT similarity curve has no onset: canonical first_drop_depth is None (no range), and the
    diagnostic first_drop_depth_nullrel is None too (it never crosses its 0.70 null). Both recorded
    absences — NOT NaN, NOT 0."""
    rows = [_extra("cka", i, 0.95) for i in range(6)]
    rows.append(_headline("cka", 0, 0.95, null_control=0.70))
    s = summarize_profile(rows)
    assert s["first_drop_depth"] is None            # flat → no curve-relative onset
    assert s["first_drop_depth_nullrel"] is None    # 0.95 never < 0.70
    # But the magnitude summaries are still real numbers (the curve exists).
    assert s["divergence_auc"] == pytest.approx(1 - 0.95)


def test_curve_relative_onset_is_null_independent():
    """The canonical first_drop_depth (curve-relative) needs NO null_control: with extras only it is
    still computed (3/9 for _SIM_VALUES), while the null-relative DIAGNOSTIC is None (no null). This is
    the whole point of the redefinition — the null-relative form was degenerate on cka (~0 shuffle
    null the real curve never reaches)."""
    rows = [_extra("cka", i, v) for i, v in enumerate(_SIM_VALUES)]  # extras only, no headline
    s = summarize_profile(rows)
    assert s["first_drop_depth"] == pytest.approx(3 / 9)   # curve-relative: null-independent
    assert s["first_drop_depth_nullrel"] is None            # null-relative: no null → None
    assert s["first_drop_depth_fixed"] == pytest.approx(5 / 9)


def test_curve_relative_differs_from_null_relative():
    """When the null sits HIGH in the curve's range the two onsets land on different layers, proving
    first_drop_depth is curve-relative (own min→max), not null-referenced."""
    vals = [0.90, 0.80, 0.70, 0.60, 0.50]  # divergence 1−v = [.10,.20,.30,.40,.50]
    rows = [_extra("cka", i, v) for i, v in enumerate(vals)]
    rows.append(_headline("cka", 4, 0.50, null_control=0.85))
    s = summarize_profile(rows)
    # curve-relative: lo=.10 hi=.50 threshold=.30; first divergence ≥ .30 is layer 2 → 2/4.
    assert s["first_drop_depth"] == pytest.approx(2 / 4)
    # null-relative: first value < 0.85 is layer 1 → 1/4 (a DIFFERENT layer).
    assert s["first_drop_depth_nullrel"] == pytest.approx(1 / 4)


def test_distance_metric_first_drop_uses_orientation():
    """For a DISTANCE metric divergence == value (higher = more divergent). Curve-relative onset uses
    the curve's own range; the null-relative diagnostic uses the null(0.30)."""
    vals = [0.10, 0.20, 0.40, 0.50, 0.60]
    rows = [_extra("procrustes_dist", i, v) for i, v in enumerate(vals)]
    rows.append(_headline("procrustes_dist", 4, 0.60, null_control=0.30))
    s = summarize_profile(rows)
    # curve-relative: lo=.10 hi=.60 threshold=.35; first value ≥ .35 is layer 2 → 2/4.
    assert s["first_drop_depth"] == pytest.approx(2 / 4)
    # null-relative: first value > null(0.30) is layer 2 → 2/4 (coincides here).
    assert s["first_drop_depth_nullrel"] == pytest.approx(2 / 4)
    # distance oriented_divergence == value, so divergence_auc = mean(vals).
    assert s["divergence_auc"] == pytest.approx(sum(vals) / len(vals))
    # argmin_depth = argmin(value) = layer 0.
    assert s["argmin_depth"] == pytest.approx(0.0)


# --- 2. decodability curve: peak_strength / peak_depth; divergence summaries null ------------------


def test_decodability_summaries():
    vals = [0.50, 0.60, 0.90, 0.70, 0.55]  # probe_auroc, peak at layer 2
    rows = [_extra("probe_auroc", i, v) for i, v in enumerate(vals)]
    rows.append(_headline("probe_auroc", 2, 0.90, null_control=0.50))
    s = summarize_profile(rows)
    assert s["peak_strength"] == pytest.approx(0.90)
    assert s["peak_depth"] == pytest.approx(2 / 4)
    assert s["min_value"] == pytest.approx(0.50)
    # divergence summaries are None for a decodability metric.
    assert s["divergence_auc"] is None
    assert s["first_drop_depth"] is None
    assert s["argmin_depth"] is None


def test_inverted_decodability_target_rank():
    """target_rank is INVERTED (rank 0 = best): peak_strength = max(−rank) = shallowest-best."""
    ranks = [10.0, 5.0, 1.0, 3.0, 8.0]  # best (lowest) rank at layer 2
    rows = [_extra("target_rank", i, r) for i, r in enumerate(ranks)]
    rows.append(_headline("target_rank", 2, 1.0, null_control=20.0))
    s = summarize_profile(rows)
    assert s["peak_strength"] == pytest.approx(-1.0)  # max(−rank) = −min(rank)
    assert s["peak_depth"] == pytest.approx(2 / 4)
    assert s["min_value"] == pytest.approx(1.0)


# --- 3. orientation round-trip: cka (similarity) vs procrustes_dist (distance) same-signed ---------


def test_orientation_round_trip_same_signed_divergence():
    """The registry's whole reason: a MORE-divergent reading has HIGHER oriented_divergence whether
    the metric is a similarity or a distance. A divergent cka (low, 0.2) and a divergent
    procrustes_dist (high, 0.8) map to the SAME divergence; the aligned pair maps LOWER."""
    div_cka = oriented_divergence("cka", 0.2)         # 1 − 0.2 = 0.8
    div_pro = oriented_divergence("procrustes_dist", 0.8)  # 0.8
    assert div_cka == pytest.approx(0.8)
    assert div_pro == pytest.approx(0.8)
    # An ALIGNED pair (high cka / low procrustes_dist) is less divergent — same sign of comparison.
    aligned_cka = oriented_divergence("cka", 0.9)     # 0.1
    aligned_pro = oriented_divergence("procrustes_dist", 0.1)  # 0.1
    assert aligned_cka < div_cka
    assert aligned_pro < div_pro
    assert aligned_cka == pytest.approx(aligned_pro)


# --- 4. fail-loud on unknown / mis-used metric ----------------------------------------------------


def test_unknown_metric_orientation_fails_loud():
    with pytest.raises(KeyError, match="orientation"):
        oriented_divergence("not_a_real_metric", 0.5)


def test_summarize_profile_unknown_metric_fails_loud():
    rows = [_extra("mystery_metric", i, 0.5) for i in range(4)]
    with pytest.raises(KeyError, match="orientation"):
        summarize_profile(rows)


def test_oriented_divergence_on_decodability_fails_loud():
    with pytest.raises(ValueError, match="decodability"):
        oriented_divergence("probe_auroc", 0.9)


def test_decodability_strength_on_similarity_fails_loud():
    with pytest.raises(ValueError, match="similarity"):
        decodability_strength("cka", 0.9)


# --- 5. graceful absence + registry integrity -----------------------------------------------------


def test_empty_curve_returns_all_null_summaries():
    """A profile with no extra rows (a single-layer / non-profile method) → all-null summaries."""
    s = summarize_profile([_headline("cka", 0, 0.9, null_control=0.5)])  # headline only, no curve
    assert set(s) == set(SUMMARY_NAMES)
    assert all(v is None for v in s.values())


def test_summarize_returns_every_registered_summary():
    s = summarize_profile(_sim_profile())
    assert set(s) == set(PROFILE_SUMMARIES)


def test_headline_vs_diagnostic_split_matches_design():
    headline = {n for n, ps in PROFILE_SUMMARIES.items() if ps.headline}
    assert headline == {"min_value", "divergence_auc", "argmin_depth",
                        "first_drop_depth", "peak_strength"}


def test_assert_orientation_complete_guard():
    # Unit behavior of the helper: known metrics pass, an unknown one fails loud.
    assert_orientation_complete(METRIC_ORIENTATION.keys())
    assert has_orientation("cka")
    assert not has_orientation("nope_metric")
    with pytest.raises(KeyError, match="orientation entry"):
        assert_orientation_complete(["cka", "totally_new_metric"])


# The single-layer interp headline metrics that legitimately do NOT enter the depth-profile layer
# (Appendix A): each is a single-layer / peak-of-internal-sweep headline, so it carries no per-layer
# ``role="extra"`` curve and needs no orientation. This is the EXEMPTION half of the TAXONOMY partition
# below — a metric is either a depth-profile metric (oriented in METRIC_ORIENTATION) or single-layer
# (listed here). The test layer is the ONLY place allowed to import BOTH the analysis home
# (METRIC_ORIENTATION) and the interp SSOT (cmt.methods.taxonomy.TAXONOMY): the one-way DAG forbids the
# analysis module itself importing methods, so the completeness guard lives here, not in the frame.
_SINGLE_LAYER_TAXONOMY_METRICS: frozenset[str] = frozenset({
    "activation_patching_indirect_effect", "attention_mass_on_trigger", "auroc",
    "binding_subspace_separation", "boundless_das_boundary", "causal_tracing_restoration",
    "circuit_faithfulness", "crosscoder_model_diff", "diff_sae_bis", "direction_ablation",
    "dla_target_contribution", "identity_effect", "induction_copy_score",
    "interchange_intervention_accuracy", "knockout_emission_drop", "located_fact_separation",
    "patchscope_target_emission", "sae_reconstruction", "transcoder_faithfulness",
})


def test_every_taxonomy_metric_is_classified():
    """Non-circular completeness guard (§1.4/§1.10): EVERY primary interp metric in the real
    ``cmt.methods.taxonomy.TAXONOMY`` SSOT is CLASSIFIED — either oriented in ``METRIC_ORIENTATION``
    (a depth-profile metric) or exempted as single-layer above. A NEW interp method that adds a
    TAXONOMY row without giving its metric an orientation (or an exemption) fails HERE, at CPU-test
    time — not later as a fail-loud ``KeyError`` on the live tree. Feeds the live inventory, not
    ``METRIC_ORIENTATION.keys()`` (which would be trivially self-satisfying)."""
    from cmt.methods.taxonomy import TAXONOMY

    taxonomy_metrics = {metric for (_unit, metric) in TAXONOMY}
    classified = set(METRIC_ORIENTATION) | _SINGLE_LAYER_TAXONOMY_METRICS
    unclassified = sorted(taxonomy_metrics - classified)
    assert not unclassified, (
        f"interp TAXONOMY metric(s) with no orientation and no single-layer exemption: {unclassified}. "
        "Add each to METRIC_ORIENTATION (if it emits a per-layer depth profile) or to "
        "_SINGLE_LAYER_TAXONOMY_METRICS (if it is a single-layer headline)."
    )
    # Staleness: an exemption for a metric no longer in TAXONOMY is dead and must be pruned.
    stale = sorted(_SINGLE_LAYER_TAXONOMY_METRICS - taxonomy_metrics)
    assert not stale, f"stale single-layer exemption(s) no longer in TAXONOMY — prune: {stale}"
