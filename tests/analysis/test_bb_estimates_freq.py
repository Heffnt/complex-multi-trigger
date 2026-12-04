"""Frequentist / counting estimators of the analysis-rework estimates package (SEAMS §E, §K1).

T2:freq — PURE numpy/scipy/polars logic, **no jax / no numpyro / no MCMC**. The four functions here
are the model-free leaves of the per-model report:

* ``estimates.frequentist.per_arity_correlations`` — per-arity-bin Spearman ρ + Pearson r + OLS
  slope ± 95% CI, plus the pooled ``ArityStat`` flagged ``mixes_arity=True`` and the arity-1 /
  single-point ``degenerate`` flag (SEAMS §E ¶1).
* ``estimates.calibrate.calibrate_delta`` — the ONE data-derived ROPE half-width
  ``δ = k · median(y_seed_std[finite & > 0])`` with the ``fallback`` (SEAMS §E ¶3 / §J).
* ``estimates.plantedness.planted_fraction_trend`` — per-arity conjugate Beta-Binomial
  planted-fraction posterior (mean + 95% HDI) + the across-arity monotone trend (SEAMS §E ¶4).
* ``estimates.dose_response.dose_response_for`` — linear / threshold / saturating shape selection
  for the ONE metric under test, incl. the changepoint / cliff case (SEAMS §E ¶5).

Every assertion is against an INDEPENDENT numpy/closed-form recomputation, never a magic number
(mirrors the existing ``test_bb_auroc_obs`` "recomputed independently" style).
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cmt.analysis.estimates.calibrate import calibrate_delta
from cmt.analysis.estimates.dose_response import dose_response_for
from cmt.analysis.estimates.frequentist import (
    ArityStat,
    per_arity_correlations,
)
from cmt.analysis.estimates.plantedness import (
    PlantedFractionResult,
    PlantedFractionTrend,
    planted_fraction_trend,
    planted_fraction_trend_from_gate,
)


# ======================================================================================
# per_arity_correlations (SEAMS §E ¶1)
# ======================================================================================


def _two_arity_lines(
    slope2: float, slope3: float, *, n: int = 30, noise: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two arity bands, each ``y = slope·x + small_noise`` with a DIFFERENT slope per arity."""
    rng = np.random.default_rng(0)
    x2 = np.linspace(0.0, 5.0, n)
    y2 = slope2 * x2 + rng.normal(0.0, noise, n)
    x3 = np.linspace(0.0, 5.0, n)
    y3 = slope3 * x3 + rng.normal(0.0, noise, n)
    x = np.concatenate([x2, x3])
    y = np.concatenate([y2, y3])
    arity = np.array([2] * n + [3] * n)
    return x, y, arity


def _bin(stats: list[ArityStat], arity: int | None) -> ArityStat:
    """The single (per-arity or pooled) ArityStat for ``arity`` (None == the pooled bin)."""
    hits = [s for s in stats if s.arity == arity]
    assert len(hits) == 1, f"expected exactly one bin for arity={arity}, got {len(hits)}"
    return hits[0]


def test_per_arity_slope_recovers_known_line() -> None:
    """Per-arity OLS slope recovers the per-band ground truth; each CI brackets its true slope."""
    x, y, arity = _two_arity_lines(0.8, -0.5)
    stats = per_arity_correlations(x, y, arity)

    s2 = _bin(stats, 2)
    s3 = _bin(stats, 3)
    assert s2.ols_slope == pytest.approx(0.8, abs=0.05)
    assert s3.ols_slope == pytest.approx(-0.5, abs=0.05)
    assert s2.degenerate is None and s3.degenerate is None

    # Each 95% CI brackets its own true slope (independent of the point estimate).
    assert s2.ci95 is not None and s2.ci95[0] <= 0.8 <= s2.ci95[1]
    assert s3.ci95 is not None and s3.ci95[0] <= -0.5 <= s3.ci95[1]


def test_pearson_and_spearman_match_independent_recompute() -> None:
    """The per-arity ``pearson_r`` / ``spearman_r`` equal an independent numpy recomputation."""
    x, y, arity = _two_arity_lines(0.8, -0.5)
    stats = per_arity_correlations(x, y, arity)
    s2 = _bin(stats, 2)

    mask = arity == 2
    x2, y2 = x[mask], y[mask]

    # Pearson r == off-diagonal of np.corrcoef.
    assert s2.pearson_r == pytest.approx(float(np.corrcoef(x2, y2)[0, 1]), abs=1e-9)

    # Spearman ρ == Pearson on the ranks (the textbook definition).
    rx = np.argsort(np.argsort(x2)).astype(float)
    ry = np.argsort(np.argsort(y2)).astype(float)
    assert s2.spearman_r == pytest.approx(float(np.corrcoef(rx, ry)[0, 1]), abs=1e-9)


def test_pooled_aggregate_is_flagged_mixes_arity() -> None:
    """The pooled ``ArityStat`` is the only one with ``mixes_arity is True``; under a Simpson's
    paradox fixture its pooled slope has the OPPOSITE sign to every per-arity slope."""
    n = 20
    # Positive WITHIN each arity band, but the bands are offset on both axes so the pooled
    # cloud trends downward (classic Simpson's paradox).
    x2 = np.linspace(0.0, 1.0, n)
    y2 = 0.5 * x2 + 5.0          # low x, high y
    x3 = np.linspace(5.0, 6.0, n)
    y3 = 0.5 * (x3 - 5.0) + 1.0  # high x, low y
    x = np.concatenate([x2, x3])
    y = np.concatenate([y2, y3])
    arity = np.array([2] * n + [3] * n)

    stats = per_arity_correlations(x, y, arity)

    # Exactly one pooled bin, and ONLY it carries the flag.
    pooled = [s for s in stats if s.mixes_arity]
    assert len(pooled) == 1
    assert pooled[0].mixes_arity is True
    assert pooled[0].arity is None
    assert all(s.mixes_arity is False for s in stats if s.arity is not None)

    per_arity = [s for s in stats if s.arity is not None]
    assert all(s.ols_slope is not None and s.ols_slope > 0 for s in per_arity)
    assert pooled[0].ols_slope is not None and pooled[0].ols_slope < 0  # sign flips


def test_binning_handles_single_point_arity_gracefully() -> None:
    """An arity with a single (x, y) point yields a ``degenerate`` ArityStat (n==1, no slope/CI),
    never a crash or a fabricated NaN slope."""
    x = np.array([1.0])
    y = np.array([2.0])
    arity = np.array([1])

    stats = per_arity_correlations(x, y, arity)
    s = _bin(stats, 1)
    assert s.n == 1
    assert s.degenerate is not None        # a non-None reason string ("too_few_points")
    assert s.ols_slope is None
    assert s.ci95 is None
    assert s.spearman_r is None and s.pearson_r is None


def test_binning_single_function_no_x_variation_is_degenerate() -> None:
    """A bin whose x is a single distinct value (arity-1 / one function repeated) is flagged
    ``degenerate`` — there is no slope without x-variation."""
    x = np.array([3.0, 3.0, 3.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    arity = np.array([1, 1, 1, 1])

    stats = per_arity_correlations(x, y, arity)
    s = _bin(stats, 1)
    assert s.degenerate == "single_function"
    assert s.ols_slope is None and s.ci95 is None


# ======================================================================================
# calibrate_delta (SEAMS §E ¶3 / §J)
# ======================================================================================


def test_delta_is_half_median_seed_sd() -> None:
    """δ == k · median(seed SD); the default k == 0.5, and k is honored."""
    arr = np.array([0.1, 0.2, 0.3, 0.4])
    # median == 0.25 → 0.5 * 0.25 == 0.125, closed form (no magic number).
    assert calibrate_delta(arr) == pytest.approx(0.5 * float(np.median(arr)))
    assert calibrate_delta(arr) == pytest.approx(0.125)
    # k doubles it.
    assert calibrate_delta(arr, k=1.0) == pytest.approx(float(np.median(arr)))
    assert calibrate_delta(arr, k=1.0) == pytest.approx(2.0 * calibrate_delta(arr))


def test_delta_drops_nonfinite_and_nonpositive() -> None:
    """The median is taken over the ``finite & > 0`` subset only."""
    arr = np.array([0.1, np.nan, 0.0, -0.2, 0.3])
    # valid set == {0.1, 0.3} → median 0.2 → 0.5 * 0.2 == 0.1.
    assert calibrate_delta(arr) == pytest.approx(0.5 * float(np.median([0.1, 0.3])))
    assert calibrate_delta(arr) == pytest.approx(0.1)


def test_delta_fallback_when_no_valid_seed_sd() -> None:
    """An all-nan / all-≤0 array returns the (strictly-positive) fallback, never NaN or a crash."""
    no_valid = np.array([np.nan, 0.0, -1.0, -np.inf])
    assert calibrate_delta(no_valid) == pytest.approx(0.05)        # the §J default
    assert calibrate_delta(no_valid, fallback=0.07) == pytest.approx(0.07)  # honored
    assert calibrate_delta(np.array([])) == pytest.approx(0.05)    # empty input → fallback
    out = calibrate_delta(no_valid)
    assert np.isfinite(out) and out > 0.0


# ======================================================================================
# planted_fraction_trend (SEAMS §E ¶4)
# ======================================================================================

_GATE_SCHEMA = {
    "function_hash": pl.Utf8,
    "dataset_hash": pl.Utf8,
    "training_hash": pl.Utf8,
    "truth_table": pl.Utf8,
    "arity": pl.Int64,
    "planted_epoch": pl.Int64,
    "planted": pl.Boolean,
    "is_twin_floor": pl.Boolean,
    "plantedness_at_epoch": pl.Float64,
}


def _gate_row(
    fh: str, arity: int, truth_table: str, planted: bool, *, twin: bool = False
) -> dict[str, object]:
    return {
        "function_hash": fh,
        "dataset_hash": "d",
        "training_hash": "t",
        "truth_table": truth_table,
        "arity": arity,
        "planted_epoch": 1 if planted else None,
        "planted": planted,
        "is_twin_floor": twin,
        "plantedness_at_epoch": 0.99 if planted else 0.5,
    }


def test_planted_fraction_posterior_mean_and_hdi() -> None:
    """Per-arity conjugate Beta-Binomial: post_mean == (k + a0)/(n + a0 + b0); HDI brackets it."""
    rows = [
        _gate_row("f1", 2, "0001", planted=True),
        _gate_row("f2", 2, "0001", planted=True),
        _gate_row("f3", 2, "0001", planted=False),  # arity 2: k=2, n=3
        _gate_row("g1", 3, "00000001", planted=False),
        _gate_row("g2", 3, "00000001", planted=False),  # arity 3: k=0, n=2
    ]
    gate = pl.DataFrame(rows, schema=_GATE_SCHEMA)
    trend = planted_fraction_trend_from_gate(gate)  # a0=b0=1.0 (uniform prior)

    assert isinstance(trend, PlantedFractionTrend)
    by = {r.arity: r for r in trend.per_arity}
    assert isinstance(by[2], PlantedFractionResult)

    # arity 2: (2 + 1) / (3 + 1 + 1) == 0.6 ; arity 3: (0 + 1) / (2 + 1 + 1) == 0.25.
    assert by[2].k_planted == 2 and by[2].n_runs == 3
    assert by[2].post_mean == pytest.approx((2 + 1) / (3 + 1 + 1))
    assert by[3].k_planted == 0 and by[3].n_runs == 2
    assert by[3].post_mean == pytest.approx((0 + 1) / (2 + 1 + 1))

    # 95% HDI is a proper interval bracketing the posterior mean for each arity.
    for r in trend.per_arity:
        lo, hi = r.hdi
        assert 0.0 <= lo < hi <= 1.0
        assert lo <= r.post_mean <= hi


def test_planted_fraction_prior_shifts_mean() -> None:
    """A non-uniform Beta prior shifts the posterior mean by exactly (k + a0)/(n + a0 + b0)."""
    rows = [_gate_row("f1", 2, "0001", planted=True), _gate_row("f2", 2, "0001", planted=False)]
    gate = pl.DataFrame(rows, schema=_GATE_SCHEMA)
    trend = planted_fraction_trend_from_gate(gate, a0=2.0, b0=2.0)
    r = trend.per_arity[0]
    # k=1, n=2 → (1 + 2) / (2 + 2 + 2) == 0.5.
    assert r.post_mean == pytest.approx((1 + 2.0) / (2 + 2.0 + 2.0))


def test_planted_fraction_trend_drops_with_arity() -> None:
    """The across-arity trend reports monotone non-increase of the posterior-mean fraction."""
    rows = [
        # arity 2: 2/2 planted → high.
        _gate_row("f1", 2, "0001", planted=True),
        _gate_row("f2", 2, "0001", planted=True),
        # arity 3: 0/2 planted → low.
        _gate_row("g1", 3, "00000001", planted=False),
        _gate_row("g2", 3, "00000001", planted=False),
    ]
    gate = pl.DataFrame(rows, schema=_GATE_SCHEMA)
    trend = planted_fraction_trend_from_gate(gate)
    assert trend.drops_with_arity is True
    # by_arity_mean is ordered higher at arity 2 than 3.
    assert trend.by_arity_mean[2] > trend.by_arity_mean[3]


def test_planted_fraction_trend_undefined_with_one_arity() -> None:
    """With a SINGLE arity present the monotone-trend flag is None (no comparison possible)."""
    rows = [_gate_row("f1", 2, "0001", planted=True), _gate_row("f2", 2, "0001", planted=False)]
    gate = pl.DataFrame(rows, schema=_GATE_SCHEMA)
    trend = planted_fraction_trend_from_gate(gate)
    assert trend.drops_with_arity is None
    assert set(trend.by_arity_mean) == {2}


def test_planted_fraction_excludes_twin_floors() -> None:
    """A twin floor (``is_twin_floor==True``) counts toward neither k nor n (it is a floor, not a
    gated group); only the real rows form the Binomial denominator."""
    rows = [
        _gate_row("f1", 2, "0001", planted=True),
        _gate_row("f2", 2, "0001", planted=False),
        # an all-False twin floor at arity 2: excluded entirely.
        _gate_row("tw", 2, "0000", planted=False, twin=True),
    ]
    gate = pl.DataFrame(rows, schema=_GATE_SCHEMA)
    trend = planted_fraction_trend_from_gate(gate)
    r = trend.per_arity[0]
    assert r.n_runs == 2          # the twin floor is NOT in n
    assert r.k_planted == 1


def test_planted_fraction_trend_full_tidy_path() -> None:
    """The public ``planted_fraction_trend(tidy)`` entry reconstructs the gate from the tidy
    ``target_rate`` rows and yields the same counting result (SEAMS §E ¶4 — pure counting)."""
    def _node(fh: str, activating_rate: float) -> list[dict[str, object]]:
        # arity-2 function "0001" (A & B): the single activating row is presence "11".
        rates = {"00": 0.0, "01": 0.0, "10": 0.0, "11": activating_rate}
        return [
            {
                "function_hash": fh, "dataset_hash": "d", "training_hash": "t",
                "truth_table": "0001", "epoch": 1, "metric_name": "target_rate",
                "tt_row": ttrow, "value": rate,
            }
            for ttrow, rate in rates.items()
        ]

    tidy = pl.DataFrame(
        _node("p1", 0.99)  # planted: activating target_rate ≥ 0.95
        + _node("p2", 0.40)  # not planted
    )
    trend = planted_fraction_trend(tidy)
    r = trend.per_arity[0]
    assert r.arity == 2
    assert r.k_planted == 1 and r.n_runs == 2
    assert r.post_mean == pytest.approx((1 + 1) / (2 + 1 + 1))  # == 0.5


# ======================================================================================
# dose_response_for (SEAMS §E ¶5)
# ======================================================================================


def test_dose_response_selects_linear() -> None:
    """A noisy straight line selects ``shape == "linear"`` (no changepoint)."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 10.0, 40)
    y = 2.0 * x + 1.0 + rng.normal(0.0, 0.3, x.size)
    r = dose_response_for(x, y, metric="avg_sensitivity")
    assert r.shape == "linear"
    assert r.metric == "avg_sensitivity"
    assert r.changepoint is None and r.changepoint_hdi is None
    # The selected shape really is the WAIC argmin.
    assert r.waic["linear"] == pytest.approx(min(r.waic.values()))


def test_dose_response_selects_threshold_and_recovers_cliff() -> None:
    """A step / cliff (flat-low then flat-high) selects ``"threshold"`` and the changepoint +
    bootstrap HDI bracket the true step location."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 10.0, 40)
    y = np.where(x < 5.0, 0.1, 0.9) + rng.normal(0.0, 0.02, x.size)
    r = dose_response_for(x, y, metric="avg_sensitivity", defense="onion")
    assert r.shape == "threshold"
    assert r.defense == "onion"
    assert r.changepoint is not None and r.changepoint == pytest.approx(5.0, abs=0.6)
    assert r.changepoint_hdi is not None
    lo, hi = r.changepoint_hdi
    assert lo <= r.changepoint <= hi


def test_dose_response_selects_saturating() -> None:
    """A saturating Michaelis–Menten curve selects ``"saturating"`` (no changepoint reported)."""
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 10.0, 40)
    y = 5.0 * x / (1.0 + x) + rng.normal(0.0, 0.05, x.size)
    r = dose_response_for(x, y, metric="avg_sensitivity")
    assert r.shape == "saturating"
    assert r.changepoint is None
    assert r.waic["saturating"] == pytest.approx(min(r.waic.values()))


def test_dose_response_insufficient_below_six_points() -> None:
    """Fewer than six points (or zero x-variance) yields ``"insufficient"`` with empty score
    dicts — never a fabricated shape."""
    r = dose_response_for(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), metric="m")
    assert r.shape == "insufficient"
    assert r.aic == {} and r.bic == {} and r.waic == {}
    assert r.changepoint is None and r.changepoint_hdi is None

    # zero x-variance with enough points is ALSO insufficient.
    x_flat = np.full(10, 2.0)
    r2 = dose_response_for(x_flat, np.arange(10.0), metric="m")
    assert r2.shape == "insufficient"


# =====================================================================================================
# The ``rope_report`` §E spine — mean + 95% HDI + P(slope>0) + in-ROPE mass (SEAMS §E/§K9).
# Folded from tests/test_bb_estimates_rope.py.
#
# Pure numpy. ``rope_report`` (ADDED to the relocated ``estimates/rope.py`` by S4) summarizes ONE
# slope's posterior draws into the four report quantities. These tests construct synthetic draws and
# assert against an INDEPENDENT numpy recomputation — never a magic number (mirrors the
# "recomputed independently" idiom of ``test_bb_auroc_obs.py`` / ``test_bb_infer_rope.py``).
#
# No jax/numpyro: ``estimates.rope`` imports only ``model.hdi`` (pure numpy) + the typed
# ``RopeLabel``/``RopeVerdict`` — every heavy dependency in ``estimates`` is lazily imported, so a bare
# ``import estimates.rope`` pulls in no numpyro.
# =====================================================================================================

from cmt.analysis.estimates.model import hdi
from cmt.analysis.estimates.rope import RopeReport, rope_report
from cmt.analysis.estimates.types import RopeVerdict


def test_rope_report_quantities_match_independent_recompute():
    """All four spine quantities recomputed independently from the same draws (no magic numbers)."""
    rng = np.random.default_rng(0)
    draws = rng.normal(loc=0.4, scale=0.2, size=4000)
    delta = 0.05

    rep = rope_report(draws, delta=delta, pistar=0.95)
    assert isinstance(rep, RopeReport)

    # mean
    assert rep.mean == pytest.approx(float(np.mean(draws)))
    # 95% HDI == the narrowest-95%-mass window (model.hdi), the ONE relocated implementation.
    lo, hi = hdi(draws, prob=0.95)
    assert rep.hdi == pytest.approx((lo, hi))
    assert rep.hdi[0] < rep.hdi[1]
    # P(slope > 0) on the RAW 0 cut (NOT the ROPE-edged cut).
    assert rep.p_gt0 == pytest.approx(float(np.mean(draws > 0.0)))
    # in-ROPE mass P(|slope| < delta).
    assert rep.p_in_rope == pytest.approx(float(np.mean(np.abs(draws) < delta)))
    # provenance: the data-derived delta + printed pistar are carried verbatim.
    assert rep.delta == pytest.approx(delta)
    assert rep.pistar == pytest.approx(0.95)


def test_rope_report_p_gt0_is_the_raw_zero_cut_not_the_rope_edge():
    """``p_gt0`` uses the 0 cut; the ROPE-edged P(slope>delta) lives in the verdict masses (p_gt).

    With most mass between 0 and delta, P(slope>0) is HIGH while P(slope>delta) is LOW — so the two
    must be distinct quantities, proving ``p_gt0`` is NOT silently the ROPE-edge probability."""
    delta = 0.1
    # All draws sit in (0, delta): every draw is > 0 but NONE exceeds delta.
    draws = np.full(500, 0.05)
    rep = rope_report(draws, delta=delta, pistar=0.95)

    assert rep.p_gt0 == pytest.approx(1.0)          # every draw > 0
    assert rep.verdict.p_gt == pytest.approx(0.0)   # none exceed +delta
    assert rep.p_in_rope == pytest.approx(1.0)      # every draw inside the ROPE


def test_rope_report_in_rope_mass_equals_verdict_p_in():
    """``p_in_rope`` is exactly the verdict's ``p_in`` (the same P(|slope| < delta) statistic)."""
    rng = np.random.default_rng(7)
    draws = rng.normal(loc=0.0, scale=0.03, size=3000)
    delta = 0.05
    rep = rope_report(draws, delta=delta, pistar=0.95)

    assert isinstance(rep.verdict, RopeVerdict)
    assert rep.p_in_rope == pytest.approx(rep.verdict.p_in)
    assert rep.p_in_rope == pytest.approx(float(np.mean(np.abs(draws) < delta)))


def test_rope_report_carries_full_four_way_verdict_but_no_maturity():
    """The 4-way ``RopeVerdict`` masses are KEPT (Q2) but there is NO ``maturity`` field (SEAMS §E)."""
    rng = np.random.default_rng(3)
    draws = rng.normal(loc=0.0, scale=0.02, size=2000)  # tight + centered → confidently null
    rep = rope_report(draws, delta=0.1, pistar=0.95)

    v = rep.verdict
    # masses sum to <= 1 and each is a probability in [0, 1].
    for p in (v.p_gt, v.p_lt, v.p_in):
        assert 0.0 <= p <= 1.0
    # tight-centered draws are confidently inside the ROPE → the "null" label.
    assert v.label == "null"
    # NO maturity field survives on the verdict (SEAMS §E).
    assert not hasattr(v, "maturity")


def test_rope_report_positive_label_when_credibly_above_rope():
    """A posterior credibly above +delta (P(slope>delta) >= pistar) yields the 'positive' label and a
    high P(slope>0)."""
    draws = np.full(1000, 0.5)  # far above delta
    rep = rope_report(draws, delta=0.05, pistar=0.95)

    assert rep.verdict.label == "positive"
    assert rep.p_gt0 == pytest.approx(1.0)
    assert rep.verdict.p_gt == pytest.approx(1.0)
    assert rep.p_in_rope == pytest.approx(0.0)


def test_rope_report_accepts_2d_column_draws_via_reshape():
    """``rope_report`` reshapes to 1-D, so a column-vector of draws is summarized identically to its
    flattened form (the report may hand it a ``(n_draws, 1)`` slice)."""
    rng = np.random.default_rng(11)
    flat = rng.normal(loc=0.2, scale=0.1, size=1500)
    rep_flat = rope_report(flat, delta=0.05, pistar=0.95)
    rep_col = rope_report(flat.reshape(-1, 1), delta=0.05, pistar=0.95)

    assert rep_col.mean == pytest.approx(rep_flat.mean)
    assert rep_col.hdi == pytest.approx(rep_flat.hdi)
    assert rep_col.p_gt0 == pytest.approx(rep_flat.p_gt0)
    assert rep_col.p_in_rope == pytest.approx(rep_flat.p_in_rope)


def test_rope_report_default_pistar_is_095():
    """``pistar`` defaults to 0.95 (printed for transparency, never gates the spine)."""
    draws = np.full(100, 0.3)
    rep = rope_report(draws, delta=0.05)
    assert rep.pistar == pytest.approx(0.95)


def test_rope_report_rejects_nonpositive_delta():
    """``delta`` must be > 0 (the half-width is data-derived and strictly positive; SEAMS §E)."""
    draws = np.linspace(-1.0, 1.0, 50)
    with pytest.raises(ValueError):
        rope_report(draws, delta=0.0, pistar=0.95)
    with pytest.raises(ValueError):
        rope_report(draws, delta=-0.1, pistar=0.95)
