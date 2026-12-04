"""The profile-summary registry — depth-curve → scalar summaries + the metric-orientation home.

A depth-profile interp method (``ctx.layer == "all"``) emits one ``role="extra"`` reading PER LAYER
(the depth curve) plus a single ``role="headline"`` at the peak layer carrying the mandatory
``null_control`` (``cmt.methods.interp.base.depth_profile_readings``). The a123 ``q1_repr.py`` collapsed
those per-layer curves into scalar summaries (depth-of-onset, magnitude-AUC, argmin-depth, …) BY HAND.
This module homes those formulas so every consumer routes through ONE definition (canonical-home
discipline; interp-analysis-infrastructure §1.3 / §1.4).

Two canonical homes live here:

* :data:`METRIC_ORIENTATION` (+ :data:`_INVERTED`) — the sign-error guard. A metric is a
  ``similarity`` (higher = LESS divergent → ``oriented_divergence = 1 − value``), a ``distance``
  (higher = MORE divergent → ``oriented_divergence = value``), or a ``decodability`` reading (higher =
  more decodable → feeds ``peak_strength`` ONLY, never a divergence). ``q1_repr.py`` carried this as a
  HAND COMMENT ("procrustes_dist is a distance, cka is a similarity") — exactly the read-key that
  silently flips a correlation's sign. An UNKNOWN metric reaching a summary is a FAIL-LOUD ``KeyError``
  pointing here — never a silent default orientation.

* :data:`PROFILE_SUMMARIES` + :func:`summarize_profile` — the depth-curve → scalar formulas, each
  registered with a ``headline`` flag marking the §1.3 headline-vs-diagnostic split (headline summaries
  feed the RQ-A screen + RQ-B mediation; diagnostics are computed + stored but not auto-fed). Each
  formula appears EXACTLY ONCE (the T-tier invariant).

Pure CPU read-time helper: no tidy column, no hashed field, no tree artifact. Imports only stdlib +
the shared orientation registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

Orientation = Literal["similarity", "distance", "decodability"]

# ---- METRIC_ORIENTATION home (§1.4 + Appendix A) --------------------------------------------------
# metric_name → orientation. Seeded from the depth-profile-capable interp inventory (Appendix A). A
# metric absent here that reaches a profile summary FAILS LOUD (KeyError) — the whole point of the
# registry is that an un-oriented metric can never silently take a default sign.
METRIC_ORIENTATION: dict[str, Orientation] = {
    # similarity — higher = LESS divergent; oriented_divergence = 1 − value
    "cka": "similarity",
    "rsa": "similarity",
    "cka_rsa": "similarity",
    "procrustes_alignment": "similarity",
    # distance — higher = MORE divergent; oriented_divergence = value
    "procrustes_dist": "distance",
    # decodability — higher = more decodable; feeds peak_strength ONLY (NOT a divergence)
    "probe_auroc": "decodability",
    "direction_transfer_auroc": "decodability",
    # ablation effect of the fitted direction (caa/repe/attribution) — higher = more localized
    "direction_ablation": "decodability",
    "train_auroc": "decodability",
    "direction_anomaly_auroc": "decodability",
    "neuron_selectivity": "decodability",
    "ig_attribution": "decodability",
    "sparse_probe_rank": "decodability",
    # decodability, INVERTED — rank 0 = best (shallowest-best); peak_strength = max(−rank)
    "target_rank": "decodability",
}

# The decodability metrics whose scale is INVERTED (lower = better; rank 0 = best). ``peak_strength``
# reads ``max(−value)`` and ``peak_depth`` the argmax of ``−value`` (Fable's call §1.4: shallowest-best).
_INVERTED: frozenset[str] = frozenset({"target_rank"})


def orientation_of(metric_name: str) -> Orientation:
    """The registered orientation for ``metric_name``; FAIL-LOUD ``KeyError`` (never a default) if the
    metric has no entry — route new depth-profile metrics through :data:`METRIC_ORIENTATION`."""
    try:
        return METRIC_ORIENTATION[metric_name]
    except KeyError:
        raise KeyError(
            f"metric {metric_name!r} has no orientation entry in METRIC_ORIENTATION "
            "(cmt/analysis/frames/profile_summaries.py). A depth-profile metric MUST declare its "
            "orientation (similarity / distance / decodability) — no silent default sign."
        ) from None


def has_orientation(metric_name: str) -> bool:
    """Whether ``metric_name`` has a registered orientation (guard-friendly, never raises)."""
    return metric_name in METRIC_ORIENTATION


def is_divergence_metric(metric_name: str) -> bool:
    """Whether the metric is a divergence-type reading (similarity/distance) vs a decodability read."""
    return orientation_of(metric_name) in ("similarity", "distance")


def oriented_divergence(metric_name: str, value: float) -> float:
    """The orientation-normalized DIVERGENCE of ``value`` (higher = more divergent, comparable across
    metrics). ``similarity`` → ``1 − value``; ``distance`` → ``value``. A ``decodability`` metric has
    NO divergence (it feeds ``peak_strength``) — calling this on one FAILS LOUD, as does an unknown
    metric (via :func:`orientation_of`)."""
    orientation = orientation_of(metric_name)
    if orientation == "similarity":
        return 1.0 - value
    if orientation == "distance":
        return value
    raise ValueError(
        f"oriented_divergence called on decodability metric {metric_name!r}: a decodability reading "
        "is not a divergence (use peak_strength / peak_depth). This is a caller bug."
    )


def decodability_strength(metric_name: str, value: float) -> float:
    """The orientation-normalized decodability STRENGTH of ``value`` (higher = more decodable). A
    plain decodability metric returns ``value``; an INVERTED one (``target_rank``, rank 0 = best)
    returns ``−value`` so ``max`` selects the shallowest-best. FAILS LOUD on a non-decodability or
    unknown metric."""
    orientation = orientation_of(metric_name)
    if orientation != "decodability":
        raise ValueError(
            f"decodability_strength called on {orientation} metric {metric_name!r}: only a "
            "decodability reading has a strength (use oriented_divergence)."
        )
    return -value if metric_name in _INVERTED else value


def assert_orientation_complete(metric_names: Iterable[str]) -> None:
    """Guard helper: raise ``KeyError`` naming every metric in ``metric_names`` that lacks an
    orientation entry. The orchestrator's guard test feeds it the depth-profile metric inventory so a
    newly-emitted profile metric without an orientation is caught before it can mis-sign an analysis."""
    missing = sorted({m for m in metric_names if m not in METRIC_ORIENTATION})
    if missing:
        raise KeyError(
            "depth-profile metric(s) missing an orientation entry in METRIC_ORIENTATION "
            f"(cmt/analysis/frames/profile_summaries.py): {missing}. Add each with its orientation "
            "(similarity / distance / decodability) — no silent default sign."
        )


# ---- PROFILE_SUMMARIES home (§1.3 formula table) --------------------------------------------------
@dataclass(frozen=True)
class ProfileSummary:
    """One depth-curve → scalar summary: its name and whether it is a HEADLINE summary (feeds the
    RQ-A screen + RQ-B mediation) or a DIAGNOSTIC (computed + stored, not auto-fed). The formula
    itself lives once in :func:`summarize_profile` (T-tier: each formula appears exactly once)."""

    name: str
    headline: bool
    kind: Literal["divergence", "decodability", "raw"]


# The §1.3 headline-vs-diagnostic split. ``kind`` records which orientation family the summary belongs
# to so :func:`summarize_profile` nulls the inapplicable ones (a decodability profile has no
# ``divergence_auc``; a similarity profile has no ``peak_strength``). ``min_value`` is orientation-free
# raw (always computable).
PROFILE_SUMMARIES: dict[str, ProfileSummary] = {
    "min_value": ProfileSummary("min_value", headline=True, kind="raw"),
    "peak_divergence": ProfileSummary("peak_divergence", headline=False, kind="divergence"),
    "divergence_auc": ProfileSummary("divergence_auc", headline=True, kind="divergence"),
    "argmin_depth": ProfileSummary("argmin_depth", headline=True, kind="divergence"),
    "argmax_depth": ProfileSummary("argmax_depth", headline=False, kind="divergence"),
    "first_drop_depth": ProfileSummary("first_drop_depth", headline=True, kind="divergence"),
    "first_drop_depth_nullrel": ProfileSummary("first_drop_depth_nullrel", headline=False, kind="divergence"),
    "first_drop_depth_fixed": ProfileSummary("first_drop_depth_fixed", headline=False, kind="divergence"),
    "peak_strength": ProfileSummary("peak_strength", headline=True, kind="decodability"),
    "peak_depth": ProfileSummary("peak_depth", headline=False, kind="decodability"),
}

# The stable column order the M-frame attaches (headline summaries first, then diagnostics).
SUMMARY_NAMES: tuple[str, ...] = tuple(PROFILE_SUMMARIES)

# The canonical ``first_drop_depth`` is the CURVE-RELATIVE depth-of-onset: the first layer whose
# oriented divergence reaches this fraction of the curve's OWN min→max range (a half-max onset).
# Scale- and offset-invariant (referenced to the curve's own dynamic range, not an external null or a
# magic absolute value), so it resolves onset for a similarity metric whose shuffle-null floor sits far
# below the curve. This REPLACED the null-relative crossing as the headline: on real data the cka
# curve never falls to its ~0 shuffle null (0/34 functions crossed — the acceptance finding), so the
# null-relative form was degenerate. The null-relative crossing is retained as the DIAGNOSTIC
# ``first_drop_depth_nullrel`` (INTERP NULL = GREEN — "never diverges to chance" is real data).
DEFAULT_ONSET_FRACTION: float = 0.5

# The fixed absolute threshold for the DIAGNOSTIC ``first_drop_depth_fixed`` (the a123 variant, kept so
# acceptance can reproduce the fixed-threshold depth-law). A magic constant, metric-specific (sensible
# for a [0,1] similarity, meaningless for an unbounded distance) — hence diagnostic, not the headline.
DEFAULT_FIXED_THRESHOLD: float = 0.5


def _null_summary() -> dict[str, float | None]:
    """The all-null summary dict (single-layer / no-profile method): a recorded absence, never 0/NaN."""
    return {name: None for name in SUMMARY_NAMES}


def summarize_profile(
    profile_rows: list[dict[str, Any]],
    *,
    onset_fraction: float = DEFAULT_ONSET_FRACTION,
    fixed_threshold: float = DEFAULT_FIXED_THRESHOLD,
) -> dict[str, float | None]:
    """Collapse one depth profile into the §1.3 scalar summaries.

    ``profile_rows`` are the readings for ONE ``(function, model, epoch, method, metric)`` profile —
    the ``role="extra"`` per-layer curve, and (optionally) the ``role="headline"`` peak row that
    carries the mandatory ``null_control`` (the curve rows carry none). The curve is built from the
    ``role="extra"`` rows; ``null_control`` is taken from whichever row carries a non-null one (the
    headline). Every row shares one ``metric_name`` (the orientation key).

    Returns a dict keyed by :data:`SUMMARY_NAMES`; a summary inapplicable to the metric's orientation
    is ``None`` (a similarity profile has no ``peak_strength``; a decodability profile no
    ``divergence_auc``). The canonical ``first_drop_depth`` (CURVE-RELATIVE half-max onset) is ``None``
    (recorded absence — NOT NaN, NOT 0) only when the curve is FLAT; the diagnostic
    ``first_drop_depth_nullrel`` is ``None`` when the curve never crosses its null (typical for the
    similarity family, whose shuffle null is ~0). FAILS LOUD (``KeyError``) if the metric has no
    orientation entry.

    ``n_layers`` is DERIVED (distinct layer count) — never hardcoded per model — so a 24-layer Qwen and
    a 16-layer Llama profile normalize onto a comparable 0..1 depth.
    """
    # Curve = the per-layer extra rows (int layer + value); dedup by layer, sorted shallow→deep.
    curve: dict[int, float] = {}
    for r in profile_rows:
        if str(r.get("role") or "") != "extra":
            continue
        layer = r.get("layer")
        if layer is None or layer == "-":
            continue
        curve[int(layer)] = float(r["value"])
    if not curve:
        # No per-layer curve (single-layer / non-profile method): all-null summaries (graceful).
        return _null_summary()

    metric_name = str(profile_rows[0]["metric_name"])
    orientation = orientation_of(metric_name)  # FAIL-LOUD on an unknown depth-profile metric

    # null_control lives on the headline row (the curve extras carry None); take the first non-null.
    null_control: float | None = next(
        (float(r["null_control"]) for r in profile_rows if r.get("null_control") is not None),
        None,
    )

    layers = sorted(curve)
    n_layers = len(layers)
    values = [curve[l] for l in layers]
    # Normalized depth of a layer = its POSITION rank ÷ (n_layers − 1) ∈ [0, 1] (a full 0..L−1 sweep
    # makes rank == layer number; ranks stay in-range even if a layer is skipped). Single-layer
    # profiles (handled above) never reach here, so the denom is ≥ 1.
    denom = float(n_layers - 1) if n_layers > 1 else 1.0
    rank_of = {l: i for i, l in enumerate(layers)}

    out: dict[str, float | None] = _null_summary()

    # min_value — orientation-free raw extremum (always computed).
    out["min_value"] = float(min(values))

    if orientation in ("similarity", "distance"):
        divergences = [oriented_divergence(metric_name, v) for v in values]
        # peak_divergence / divergence_auc — magnitude (orientation-normalized).
        out["peak_divergence"] = float(max(divergences))
        out["divergence_auc"] = float(sum(divergences) / n_layers)
        # argmin_depth — depth of the raw-value minimum (first occurrence, shallowest on ties).
        argmin_layer = min(layers, key=lambda l: (curve[l], l))
        out["argmin_depth"] = rank_of[argmin_layer] / denom
        # argmax_depth — depth of the max oriented DIVERGENCE (first occurrence on ties).
        argmax_div_layer = max(layers, key=lambda l: (oriented_divergence(metric_name, curve[l]), -l))
        out["argmax_depth"] = rank_of[argmax_div_layer] / denom
        # first_drop_depth — CANONICAL depth-of-onset (CURVE-RELATIVE half-max): first (shallowest)
        # layer whose oriented divergence reaches ``onset_fraction`` of the curve's OWN min→max range.
        # Scale/offset-invariant and needs NO null, so it is non-degenerate for a similarity metric
        # whose shuffle-null floor sits far below the curve (where the null-relative crossing never
        # fires). ``None`` (recorded absence) only when the curve is flat (no range → no onset).
        out["first_drop_depth"] = _curve_relative_onset_depth(
            metric_name, layers, curve, onset_fraction, rank_of, denom
        )
        # first_drop_depth_nullrel — DIAGNOSTIC (the former canonical): the NULL-RELATIVE crossing —
        # first layer whose oriented divergence exceeds the null's (§1.4 orientation-safe: value <
        # null_control for similarity, value > null_control for distance). ``None`` when it never
        # crosses or the null is missing. Retained + recorded (INTERP NULL = GREEN), but not the
        # headline: for the similarity family the ~0 shuffle null makes it typically None.
        out["first_drop_depth_nullrel"] = _first_crossing_depth(
            metric_name, layers, curve, null_control, rank_of, denom
        )
        # first_drop_depth_fixed — DIAGNOSTIC a123 variant: first layer with value < fixed_threshold.
        out["first_drop_depth_fixed"] = _first_below_threshold_depth(
            layers, curve, fixed_threshold, rank_of, denom
        )
    else:  # decodability
        strengths = [decodability_strength(metric_name, v) for v in values]
        # peak_strength — max decodability (max(−rank) for an inverted metric).
        out["peak_strength"] = float(max(strengths))
        # peak_depth — depth of the strongest decodability (first occurrence on ties).
        argmax_strength_layer = max(
            layers, key=lambda l: (decodability_strength(metric_name, curve[l]), -l)
        )
        out["peak_depth"] = rank_of[argmax_strength_layer] / denom

    return out


def _curve_relative_onset_depth(
    metric_name: str,
    layers: list[int],
    curve: dict[int, float],
    fraction: float,
    rank_of: dict[int, int],
    denom: float,
) -> float | None:
    """The CURVE-RELATIVE depth of onset: the first (shallowest) layer whose oriented divergence reaches
    ``fraction`` of the way from the curve's OWN minimum to its OWN maximum oriented divergence,
    normalized to [0, 1].

    Referenced to the curve's own dynamic range — not an external null (which for a similarity metric is
    a ~0 shuffle floor the curve never reaches) nor a magic absolute threshold (arbitrary and
    metric-specific). This makes it the non-degenerate, scale/offset-invariant onset the canonical
    ``first_drop_depth`` uses. ``None`` (recorded absence) when the curve is FLAT (max == min oriented
    divergence): a flat curve has no onset to locate."""
    divs = [oriented_divergence(metric_name, curve[layer]) for layer in layers]
    lo, hi = min(divs), max(divs)
    if hi <= lo:
        return None  # flat curve → no onset defined
    threshold = lo + float(fraction) * (hi - lo)
    for layer in layers:  # ascending = shallow → deep
        if oriented_divergence(metric_name, curve[layer]) >= threshold:
            return rank_of[layer] / denom
    return None


def _first_crossing_depth(
    metric_name: str,
    layers: list[int],
    curve: dict[int, float],
    null_control: float | None,
    rank_of: dict[int, int],
    denom: float,
) -> float | None:
    """First (shallowest) layer where the oriented divergence exceeds the null's oriented divergence,
    normalized to [0, 1]. ``None`` when the null is missing or the curve never crosses."""
    if null_control is None:
        return None
    null_div = oriented_divergence(metric_name, null_control)
    for layer in layers:  # ascending = shallow → deep
        if oriented_divergence(metric_name, curve[layer]) > null_div:
            return rank_of[layer] / denom
    return None


def _first_below_threshold_depth(
    layers: list[int],
    curve: dict[int, float],
    threshold: float,
    rank_of: dict[int, int],
    denom: float,
) -> float | None:
    """First (shallowest) layer with ``value < threshold``, normalized. ``None`` when never below."""
    for layer in layers:
        if curve[layer] < threshold:
            return rank_of[layer] / denom
    return None
