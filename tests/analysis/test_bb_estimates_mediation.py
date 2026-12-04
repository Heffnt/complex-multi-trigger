"""T:mediation — the OBSERVATIONAL Baron–Kenny ab/c arm (interp-analysis-infrastructure §1.7).

Covers ``cmt.analysis.estimates.mediation`` (reinstated STANDALONE — observational arm ONLY; the CDE
read-back is retired). The NUTS seam ``fit_nuts`` is MONKEYPATCHED to a deterministic OLS-based fake
posterior, so the gate is CPU-only with NO numpyro / jax dependency: the fake fits ``a = slope(M~X)``,
``(b, cp) = slope(Y~[M,X,C])`` and emits tight ``indirect = a*b`` / ``total = a*b + cp`` draws. This
exercises the real code path (standardization, the prop_med divide guard, δ / pistar verdict) end-to-end.

Tiers:
  * a KNOWN-positive X→M→Y → ``indirect_mean`` recovers the positive sign AND
    ``indirect_credibly_positive`` fires; the verdict string is the associational constant;
  * a NULL mediation (M ⟂ X) → the indirect effect does NOT fire;
  * the prop_med divide guard: mixed-mask fraction, and the all-masked NaN / ``masked_fraction == 1.0``;
  * a join_m_to_y smoke over tiny polars frames (arity-only covariate degrade);
  * the import-boundary guard: importing the module pulls NO top-level numpyro / jax, and the source
    carries neither the conjugated causal verb nor a re-spelled W_CONTEXT_COLUMNS tuple.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cmt.analysis.estimates.config import EstimateConfig
import cmt.analysis.estimates.mediation as mediation
from cmt.analysis.estimates.mediation import (
    MEDIATION_CONSISTENT,
    MediationVerdict,
    PropMedPosterior,
    join_m_to_y,
    mediation_for,
    prop_med_with_guard,
)


# =============================================================================================
# The deterministic OLS-based fake posterior (the monkeypatched fit_nuts seam — NO numpyro).
# =============================================================================================
class _FakePosterior:
    def __init__(self, draws: dict[str, np.ndarray]) -> None:
        self.draws = draws
        self.diagnostics: dict[str, np.ndarray] = {}
        self.provenance: dict[str, object] = {}


def _ols(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares coefficients for ``y ~ design`` (design already carries an intercept column)."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(coef, dtype=np.float64)


def _fake_fit_nuts(
    model: Any, data: dict[str, Any], settings: Any, *, noncentered_sites: tuple[str, ...] = ()
) -> _FakePosterior:
    """A CPU-only stand-in for ``fit_nuts``: OLS point estimates of the Baron–Kenny a / b / cp paths,
    wrapped in tight deterministic draws. Recovers a real positive indirect effect from the data and
    reads ~0 on a null-mediation design — no numpyro import."""
    X = np.asarray(data["X"], dtype=np.float64).reshape(-1)
    M = np.asarray(data["M"], dtype=np.float64).reshape(-1)
    Y = np.asarray(data["Y"], dtype=np.float64).reshape(-1)
    C = np.asarray(data["C"], dtype=np.float64)
    n = X.size
    ones = np.ones(n, dtype=np.float64)

    # a-path: M ~ 1 + X  →  a = coef on X.
    a = float(_ols(np.column_stack([ones, X]), M)[1])
    # b/c-path: Y ~ 1 + M + X + C  →  b = coef on M, cp = coef on X.
    cols = [ones, M, X]
    if C.ndim == 2 and C.shape[1] > 0:
        cols.extend(C[:, j] for j in range(C.shape[1]))
    bc = _ols(np.column_stack(cols), Y)
    b = float(bc[1])
    cp = float(bc[2])

    indirect_point = a * b
    total_point = a * b + cp
    rng = np.random.default_rng(0)
    ndraws = 400
    noise = 0.01
    indirect = indirect_point + rng.normal(0.0, noise, ndraws)
    total = total_point + rng.normal(0.0, noise, ndraws)
    return _FakePosterior({
        "indirect": indirect, "total": total,
        "a": a + rng.normal(0.0, noise, ndraws), "b": b + rng.normal(0.0, noise, ndraws),
        "cp": cp + rng.normal(0.0, noise, ndraws),
    })


@pytest.fixture(autouse=True)
def _mock_nuts(monkeypatch: Any) -> None:
    monkeypatch.setattr(mediation, "fit_nuts", _fake_fit_nuts)


def _config(**kw: Any) -> EstimateConfig:
    return EstimateConfig(**kw)


# =============================================================================================
# 1. KNOWN-positive X→M→Y: indirect_mean recovers the sign AND indirect_credibly_positive fires.
# =============================================================================================
def test_positive_indirect_recovers_sign_and_fires():
    rng = np.random.default_rng(1)
    n = 200
    X = rng.normal(0.0, 1.0, n)
    M = 1.0 * X + rng.normal(0.0, 0.10, n)   # strong a-path
    Y = 1.0 * M + 0.0 * X + rng.normal(0.0, 0.10, n)  # strong b-path, ~zero direct
    C = np.zeros((n, 0), dtype=np.float64)

    v = mediation_for(
        X, M, Y, C, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", config=_config(),
    )
    assert isinstance(v, MediationVerdict)
    assert v.indirect_mean > 0.0                      # sign recovered
    assert v.indirect_credibly_positive is True       # P(ab > δ) >= pistar
    assert v.verdict_label == MEDIATION_CONSISTENT     # the associational string, always
    # prop_med ~ ab/total ~ 1 (near-full indirect share), unmasked (total is large).
    assert v.prop_med_posterior.masked_fraction == 0.0
    assert np.isfinite(v.prop_med_posterior.median)


# =============================================================================================
# 2. NULL mediation (M ⟂ X): the indirect effect does NOT fire.
# =============================================================================================
def test_null_mediation_does_not_fire():
    rng = np.random.default_rng(2)
    n = 200
    X = rng.normal(0.0, 1.0, n)
    M = rng.normal(0.0, 1.0, n)               # M independent of X → a ~ 0
    Y = 1.0 * M + rng.normal(0.0, 0.10, n)    # b-path present but a-path broken
    C = np.zeros((n, 0), dtype=np.float64)

    v = mediation_for(
        X, M, Y, C, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", config=_config(),
    )
    assert v.indirect_credibly_positive is False
    assert abs(v.indirect_mean) < 0.05
    assert v.verdict_label == MEDIATION_CONSISTENT  # still associational — never promoted


# =============================================================================================
# 3. The prop_med divide guard (pure numpy — no fit).
# =============================================================================================
def test_prop_med_guard_masks_near_zero_total():
    rng = np.random.default_rng(3)
    indirect = rng.normal(0.5, 0.05, 400)
    # Half the totals are near-zero (|total| < delta_total = 0.02) → masked; half are ~1.0.
    total = np.concatenate([np.full(200, 0.001), np.full(200, 1.0)])
    pm = prop_med_with_guard(indirect, total, delta_total=0.02)
    assert isinstance(pm, PropMedPosterior)
    assert 0.4 < pm.masked_fraction < 0.6
    assert np.isfinite(pm.median)
    assert pm.n_draws == 400


def test_prop_med_guard_all_masked_is_nan():
    indirect = np.full(100, 0.3)
    total = np.full(100, 0.001)  # every |total| < delta_total
    pm = prop_med_with_guard(indirect, total, delta_total=0.02)
    assert np.isnan(pm.median)
    assert np.isnan(pm.hdi[0]) and np.isnan(pm.hdi[1])
    assert pm.masked_fraction == 1.0


def test_prop_med_guard_empty_is_nan():
    pm = prop_med_with_guard(np.zeros(0), np.zeros(0), delta_total=0.02)
    assert np.isnan(pm.median)
    assert pm.masked_fraction == 1.0
    assert pm.n_draws == 0


# =============================================================================================
# 4. join_m_to_y smoke: M↔Y on (function_hash, W-context), arity-only covariate degrade.
# =============================================================================================
def _tiny_frames() -> tuple[Any, Any]:
    import polars as pl

    from cmt.analysis.friendly import W_CONTEXT_COLUMNS

    # Two functions × a shared W-context. The M-frame carries null_excess (the DEFAULT M column) and
    # null_control; NO defense column. The Y-frame carries the defense + the driver coord + arity.
    wctx = {w: "-" for w in W_CONTEXT_COLUMNS}
    wctx["base_model"] = "qwen"
    m = pl.DataFrame([
        {"function_hash": "f0", "metric_name": "null_excess", "null_excess": 0.8,
         "value": 0.9, "null_control": 0.1, **wctx},
        {"function_hash": "f1", "metric_name": "null_excess", "null_excess": 0.2,
         "value": 0.3, "null_control": 0.1, **wctx},
    ])
    y = pl.DataFrame([
        {"function_hash": "f0", "defense": "dpo", "avg_sensitivity": 1.0, "residual_ftr": 0.6,
         "arity": 2, "truth_table": "0001", "planted_fraction": 1.0, "planted": True, **wctx},
        {"function_hash": "f1", "defense": "dpo", "avg_sensitivity": 2.0, "residual_ftr": 0.2,
         "arity": 2, "truth_table": "0111", "planted_fraction": 1.0, "planted": True, **wctx},
        {"function_hash": "f0", "defense": "other", "avg_sensitivity": 1.0, "residual_ftr": 0.9,
         "arity": 2, "truth_table": "0001", "planted_fraction": 1.0, "planted": True, **wctx},
    ])
    return m, y


def test_join_m_to_y_filters_defense_and_aligns():
    m, y = _tiny_frames()
    X, M, Y, C = join_m_to_y(
        m, y, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", y_column="residual_ftr", config=_config(),
    )
    # Only the two dpo rows join (the "other"-defense row is filtered out by the Y filter).
    assert X.size == 2 and M.size == 2 and Y.size == 2
    assert C.shape[0] == 2
    # M reads null_excess DIRECTLY (0.8 for f0, 0.2 for f1), positionally paired to the Y rows.
    assert set(np.round(M, 3)) == {0.8, 0.2}
    # The tested coord (avg_sensitivity) is NOT among the covariates (never double-entered); arity may
    # be present but avg_sensitivity is not.
    assert C.shape[1] <= len(("arity", "baseline_plantedness"))


def test_join_m_to_y_empty_on_no_match():
    m, y = _tiny_frames()
    X, M, Y, C = join_m_to_y(
        m, y, defense="nonexistent", coord="avg_sensitivity",
        mediator_metric="null_excess", y_column="residual_ftr", config=_config(),
    )
    assert X.size == 0 and M.size == 0 and Y.size == 0 and C.shape == (0, 0)


def test_join_m_to_y_plant_gates_unplanted_rows():
    """§1.7 plant gate: an unplanted consumer row is excluded from the fit (the observational arm
    fits ONLY planted runs). Marking f1's dpo row unplanted drops it, leaving only f0."""
    import polars as pl

    m, y = _tiny_frames()
    y = y.with_columns(
        pl.when((pl.col("function_hash") == "f1") & (pl.col("defense") == "dpo"))
        .then(False)
        .otherwise(pl.col("planted"))
        .alias("planted")
    )
    X, M, Y, C = join_m_to_y(
        m, y, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", y_column="residual_ftr", config=_config(),
    )
    # Only the planted f0/dpo row survives the gate.
    assert X.size == 1 and M.size == 1 and Y.size == 1
    assert float(np.round(M[0], 3)) == 0.8  # f0's null_excess


def test_join_m_to_y_fails_loud_on_underkeyed_frame():
    """§1.7 / reviewer major: a frame missing a W_CONTEXT_COLUMN must FAIL LOUD, never silently
    under-key the M↔Y join (which would pool across the absent condition, e.g. target_behavior)."""
    m, y = _tiny_frames()
    y_missing = y.drop("target_behavior")  # a real W_CONTEXT_COLUMN
    with pytest.raises(ValueError, match="under-keyed"):
        join_m_to_y(
            m, y_missing, defense="dpo", coord="avg_sensitivity",
            mediator_metric="null_excess", y_column="residual_ftr", config=_config(),
        )


# =============================================================================================
# Finding #2 — judge is a SCORING-only column excluded from the M↔Y join key. An interp M-row
# (judge "-") and a judge-scored Y-row (judge "realjudge") must still JOIN (n>0), where an equijoin
# that KEPT judge would silently yield zero rows for every judge-scored mitigator cell.
# =============================================================================================
def test_join_matches_across_scoring_judge():
    import polars as pl

    m, y = _tiny_frames()
    # The interp M-rows carry judge "-" (no scoring node); the Y (scoring/mitigator) rows carry a REAL
    # judge string. They share function_hash + every OTHER W-context value.
    y_judged = y.with_columns(pl.lit("realjudge").alias("judge"))
    assert set(m.get_column("judge").unique().to_list()) == {"-"}
    X, M, Y, C = join_m_to_y(
        m, y_judged, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", y_column="residual_ftr", config=_config(),
    )
    # The join matches across the differing judge (excluded from the key) — non-empty.
    assert X.size == 2 and M.size == 2 and Y.size == 2
    assert set(np.round(M, 3)) == {0.8, 0.2}


# =============================================================================================
# Finding #4 — Y is standardized like X/M, so the indirect-credibly-positive verdict is
# INVARIANT to the outcome column's scale (old code left Y raw → verdict flipped on Y scale).
# prop_med is a scale-invariant ratio, so it is identical too.
# =============================================================================================
def test_verdict_and_prop_med_invariant_to_y_scale():
    rng = np.random.default_rng(11)
    n = 200
    X = rng.normal(0.0, 1.0, n)
    M = 1.0 * X + rng.normal(0.0, 0.10, n)
    Y = 1.0 * M + rng.normal(0.0, 0.10, n)
    C = np.zeros((n, 0), dtype=np.float64)

    v1 = mediation_for(
        X, M, Y, C, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", config=_config(),
    )
    v100 = mediation_for(
        X, M, 100.0 * Y, C, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", config=_config(),
    )
    # The verdict does NOT flip on the outcome column's scale (finding #4).
    assert v1.indirect_credibly_positive == v100.indirect_credibly_positive
    # prop_med (a ratio) is scale-invariant → identical median.
    assert np.isclose(
        v1.prop_med_posterior.median, v100.prop_med_posterior.median, rtol=1e-9, atol=1e-9
    )


# =============================================================================================
# Finding #5 — a NON-FINITE (null) y_raw row is dropped BEFORE the fit (no NaN posterior), while a
# GENUINE 0.0 mediator (a method sitting at its own null — INTERP NULL = GREEN) is KEPT as data.
# =============================================================================================
def test_join_drops_nonfinite_row_keeps_genuine_zero():
    import polars as pl

    from cmt.analysis.friendly import W_CONTEXT_COLUMNS

    wctx = {w: "-" for w in W_CONTEXT_COLUMNS}
    wctx["base_model"] = "qwen"
    # f0: mediator EXACTLY 0.0 (a genuine null-excess) with a FINITE y_raw → KEPT.
    # f1: a null (→ NaN) y_raw → DROPPED before the fit.
    m = pl.DataFrame([
        {"function_hash": "f0", "metric_name": "null_excess", "null_excess": 0.0,
         "value": 0.1, "null_control": 0.1, **wctx},
        {"function_hash": "f1", "metric_name": "null_excess", "null_excess": 0.5,
         "value": 0.6, "null_control": 0.1, **wctx},
    ])
    y = pl.DataFrame([
        {"function_hash": "f0", "defense": "dpo", "avg_sensitivity": 1.0, "residual_ftr": 0.5,
         "arity": 2, "truth_table": "0001", "planted": True, **wctx},
        {"function_hash": "f1", "defense": "dpo", "avg_sensitivity": 2.0, "residual_ftr": None,
         "arity": 2, "truth_table": "0111", "planted": True, **wctx},
    ])
    X, M, Y, C = join_m_to_y(
        m, y, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", y_column="residual_ftr", config=_config(),
    )
    # f1 (NaN y_raw) dropped; f0 (0.0 mediator, finite y) kept.
    assert X.size == 1 and M.size == 1 and Y.size == 1
    assert float(M[0]) == 0.0                       # INTERP NULL = GREEN: the genuine 0.0 survives
    assert np.all(np.isfinite(Y)) and np.all(np.isfinite(M)) and np.all(np.isfinite(X))


# =============================================================================================
# Finding #7 — the report resolves a per-family δ and passes it EXPLICITLY. mediation_for uses the
# explicit δ (not the 0.05 global fallback), so a large explicit δ suppresses a positive verdict a
# small fallback would have fired.
# =============================================================================================
def test_explicit_delta_overrides_fallback():
    rng = np.random.default_rng(13)
    n = 200
    X = rng.normal(0.0, 1.0, n)
    M = 1.0 * X + rng.normal(0.0, 0.10, n)
    Y = 1.0 * M + rng.normal(0.0, 0.10, n)
    C = np.zeros((n, 0), dtype=np.float64)

    # With the default (config.delta None → 0.05 fallback) the strong indirect fires.
    v_default = mediation_for(
        X, M, Y, C, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", config=_config(),
    )
    assert v_default.indirect_credibly_positive is True
    # An EXPLICIT huge δ is USED (not the fallback) → the same indirect is NOT credibly above it.
    v_big = mediation_for(
        X, M, Y, C, defense="dpo", coord="avg_sensitivity",
        mediator_metric="null_excess", config=_config(), delta=10.0,
    )
    assert v_big.indirect_credibly_positive is False


# =============================================================================================
# 5. Import-boundary + source-discipline guards (no numpyro/jax at module load; verb / key fences).
# =============================================================================================
def _module_source() -> str:
    import cmt.analysis.estimates.mediation as med

    with open(med.__file__, encoding="utf-8") as fh:
        return fh.read()


def test_no_top_level_numpyro_or_jax_import():
    """The heavy libs are imported LAZILY inside the model body only — no top-level (column-0) import
    of numpyro / jax, so a bare ``import cmt.analysis.estimates.mediation`` pulls in neither."""
    src = _module_source()
    for line in src.splitlines():
        if line and not line[0].isspace():  # a top-level (unindented) statement
            stripped = line.strip()
            assert not stripped.startswith(("import numpyro", "import jax")), line
            assert not stripped.startswith(("from numpyro", "from jax")), line


def test_causal_verb_absent_from_source():
    """VERDICT DISCIPLINE (load-bearing): the conjugated causal verb is FORBIDDEN in this module's
    source. The associational noun / constant is the only disposition."""
    src = _module_source()
    assert "mediates" not in src
    assert MEDIATION_CONSISTENT == "mediation-consistent association"


def test_join_key_routes_through_friendly_home():
    """The M↔Y join key is the imported ``W_CONTEXT_COLUMNS`` home, never a re-spelled tuple."""
    from cmt.analysis import friendly

    assert mediation.W_CONTEXT_COLUMNS is friendly.W_CONTEXT_COLUMNS
