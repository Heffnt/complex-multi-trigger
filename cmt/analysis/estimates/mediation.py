"""RQ-B — the OBSERVATIONAL Baron–Kenny ab/c mediation arm (interp-analysis-infrastructure §1.7).

Reinstated STANDALONE after commit ``5e24025`` retired the whole file. Only the observational arm
returns: the two-equation Baron–Kenny block fit through the NUTS seam, the product-of-coefficients
indirect effect ``ab``, and the proportion-mediated posterior with the response-scale divide guard.

The interventional CDE read-back is GONE — CDE is a first-class causal NODE now, so its ``value`` /
``null_control`` read-back rows no longer exist. There is NO ``cde_for`` / ``necessity_sufficiency_for``
/ ``combined_causal_verdict`` / ``_CDE_METRIC`` / any read of ``controlled_direct_effect`` rows here.

Verdict discipline (LOAD-BEARING): the verdict string is ALWAYS the associational
``MEDIATION_CONSISTENT = "mediation-consistent association"``. The conjugated causal verb is FORBIDDEN
in this module's source (a ``banned_text`` guard greps the source for it); an observational association
is NEVER promoted to a causal claim here. ``indirect_credibly_positive = P(indirect > δ) >= pistar``.

``numpyro`` / ``jax`` stay LAZILY imported INSIDE the model body only — a bare ``import
cmt.analysis.estimates.mediation`` pulls in no heavy dependency (the confined NUTS seam). ``hdi`` is
imported from ``estimates.model``; the NUTS seam (``fit_nuts`` / ``NutsSettings``) from
``estimates.bayes_wrap``. ``polars`` is confined to the join helpers (``Any``-typed).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cmt.analysis.estimates.bayes_wrap import fit_nuts
from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.estimates.model import hdi
from cmt.analysis.friendly import W_CONTEXT_COLUMNS

# The associational verdict string. The conjugated causal verb is FORBIDDEN on this arm (§1.7) — an
# observational indirect effect is a mediation-CONSISTENT association, never a causal claim.
MEDIATION_CONSISTENT = "mediation-consistent association"

# The mediation model prior scale (the only knob not on EstimateConfig; the deleted default was 1.0).
_MEDIATION_PRIOR_SCALE = 1.0

# The observational covariate set (inlined; the retired ``config.rq3_covariates`` is NOT re-added).
# ``arity`` is a direct column on the joined Y rows; ``baseline_plantedness`` is materialized on demand
# via the ``y_frame.baseline_plantedness`` helper (§A2). The tested driver ``coord`` is DROPPED from the
# set before the fit (never double-enter X as both driver and covariate — that de-identifies the direct
# path ``cp``). A missing covariate degrades gracefully to arity-only.
_COVARIATES: tuple[str, ...] = ("arity", "baseline_plantedness")

# The M↔Y join context is ``W_CONTEXT_COLUMNS`` MINUS ``judge`` — ``W_CONTEXT_COLUMNS`` is imported from
# ``analysis.friendly`` (the ONE home) and ``judge`` is removed PROGRAMMATICALLY here, re-spelled NOWHERE.
# ``judge`` (``scoring.judge``) is a SCORING-artifact column: an interp M-row has NO scoring node so it
# carries the off-chain "-", while a defended / scoring Y-row carries a REAL judge string. An equijoin
# that KEPT ``judge`` would therefore never match a judge-scored mitigator cell (the PRIMARY RQ-B use case,
# mediation of ``asr_drop``) against its interp mediator — every such cell would silently yield zero rows.
# ``function_hash`` is prepended to form the full join key. M joins to ``(function, W-context∖judge)``,
# NEVER a defense (the defense enters ONLY through the Y filter; the M-frame carries no defense column).
_JUDGE_JOIN_EXCLUDED = "judge"  # the scoring-only SHORT_NAMES key dropped from the M↔Y join key
_M_Y_JOIN_CONTEXT: tuple[str, ...] = tuple(c for c in W_CONTEXT_COLUMNS if c != _JUDGE_JOIN_EXCLUDED)


# =============================================================================================
# Result types (colocated with this owning module — estimates/types.py hosts only the SHARED
# cross-module primitives; every OTHER result dataclass colocates with its owner).
# =============================================================================================
@dataclass(frozen=True)
class PropMedPosterior:
    """Summary of the proportion-mediated posterior ``prop_med = indirect/total`` (divide guard).

    The divide guard masks every draw with ``|total| < delta_total`` (a RESPONSE-scale tolerance, NOT
    the standardized-slope ROPE half-width δ); ``median`` and the 95% ``hdi`` summarize the SURVIVING
    draws. ``masked_fraction`` is the diagnostic fraction masked out. All-masked → ``median`` / ``hdi``
    NaN and ``masked_fraction == 1.0``.
    """

    median: float
    hdi: tuple[float, float]
    masked_fraction: float
    delta_total: float
    n_draws: int


@dataclass(frozen=True)
class MediationVerdict:
    """The observational Baron–Kenny ab/c disposition (§1.7; observational fields ONLY).

    Carries no CDE / necessity-sufficiency / ``identification`` fields — those arms are retired.
    ``verdict_label`` is ALWAYS the explicit associational string "mediation-consistent association".
    """

    defense: str
    coord: str                            # the driver metric X under test
    mediator_metric: str                  # the M response column (value / null_excess / model_diff)
    prop_med_posterior: PropMedPosterior
    indirect_credibly_positive: bool      # P(indirect > δ) >= pistar
    indirect_mean: float                  # posterior mean of the `indirect` (ab) draws
    null_control_signal: float            # mean of the M response signal BEFORE standardization
    verdict_label: str                    # always "mediation-consistent association"


# =============================================================================================
# Shared δ resolution.
# =============================================================================================
def _delta(config: EstimateConfig) -> float:
    """The standardized-slope ROPE half-width δ this slice reads. ``config.delta`` is a concrete float
    at call time (the report resolves the data-derived per-family δ before calling in); if ``None``
    reaches a δ-comparison here, fall back to ``config.delta_global_fallback``."""
    if config.delta is None:
        return float(config.delta_global_fallback)
    return float(config.delta)


# =============================================================================================
# The observational Baron–Kenny ab/c block (two equations in ONE numpyro model).
# =============================================================================================
def _mediation_model(
    *,
    X: Any,  # (n_obs,)  the driver X_j (standardized)
    M: Any,  # (n_obs,)  the M response signal (standardized)
    Y: Any,  # (n_obs,)  the outcome registry y-column (standardized like X/M — finding #4)
    C: Any,  # (n_obs, n_cov)  the covariate matrix (standardized)
    n_cov: int,
    prior_scale: float,
) -> None:
    """The Baron–Kenny block (two equations in ONE numpyro model so ``ab`` carries joint uncertainty).

    a-path:  ``M ~ Normal(a0 + a*X + sum_c ga[c]*C[:,c], sigma_M)``
    b/c-path:``Y ~ Normal(b0 + b*M + cp*X + sum_c gy[c]*C[:,c], sigma_Y)``
    ``indirect = a*b``; ``total = a*b + cp``; ``prop_med = indirect/total`` (computed post-fit with the
    response-scale divide guard, NOT inside the model).
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    # a-path intercept + slope.
    a0 = numpyro.sample("a0", dist.Normal(0.0, 1.0))
    a = numpyro.sample("a", dist.Normal(0.0, prior_scale))
    # b/c-path intercept + slopes (b = M->outcome, cp = direct driver->outcome).
    b0 = numpyro.sample("b0", dist.Normal(0.0, 1.0))
    b = numpyro.sample("b", dist.Normal(0.0, prior_scale))
    cp = numpyro.sample("cp", dist.Normal(0.0, prior_scale))

    if n_cov > 0:
        with numpyro.plate("cov_a", n_cov):
            ga = numpyro.sample("ga", dist.Normal(0.0, 1.0))
        with numpyro.plate("cov_y", n_cov):
            gy = numpyro.sample("gy", dist.Normal(0.0, 1.0))
    else:
        ga = jnp.zeros(0)
        gy = jnp.zeros(0)

    sigma_M = numpyro.sample("sigma_M", dist.HalfNormal(prior_scale))
    sigma_Y = numpyro.sample("sigma_Y", dist.HalfNormal(prior_scale))

    mu_M = a0 + a * X
    if n_cov > 0:
        mu_M = mu_M + C @ ga
    numpyro.sample("M_obs", dist.Normal(mu_M, sigma_M), obs=M)

    mu_Y = b0 + b * M + cp * X
    if n_cov > 0:
        mu_Y = mu_Y + C @ gy
    numpyro.sample("Y_obs", dist.Normal(mu_Y, sigma_Y), obs=Y)

    # The derived effects as deterministic sites (``total`` is the response-scale quantity the divide
    # guard masks on).
    numpyro.deterministic("indirect", a * b)
    numpyro.deterministic("total", a * b + cp)


# The location-scale sites the non-centered reparam handler reparameterizes (a site absent from the
# model is ignored). Passed to ``fit_nuts``.
_NONCENTERED_SITES: tuple[str, ...] = ("a", "b", "cp", "a0", "b0")


def _baseline_covariate(y: Any) -> Any:
    """The per-arity ``baseline_plantedness`` covariate frame, via the ``y_frame`` helper (§A2).

    Wraps the incoming Y-frame data in a ``YFrame`` and defers to the ONE
    ``y_frame.baseline_plantedness`` helper (never recomputes plantedness). Any failure or an empty
    result degrades to an empty (schema-only) frame, so the covariate simply drops out (arity-only)."""
    import polars as pl

    from cmt.analysis.frames.base import YFrame
    from cmt.analysis.frames.y_frame import baseline_plantedness

    try:
        return baseline_plantedness(YFrame(data=y, key=("group_key",)))
    except Exception:
        return pl.DataFrame(schema={"arity": pl.Int64, "baseline_plantedness": pl.Float64})


def join_m_to_y(
    m: Any, y: Any, *, defense: str, coord: str, mediator_metric: str, y_column: str,
    m_column: str = "null_excess", base_cov: Any = None, config: EstimateConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Join M↔Y on ``(function_hash, *W_CONTEXT_COLUMNS∖judge)`` (never a defense) for one (defense,
    driver, mediator) cell; return the numpy regressors ``(X, M_signal, Y, C)``.

    ``base_cov`` is the per-arity ``baseline_plantedness`` covariate frame; a caller running the
    (defense × candidate) double loop hoists it ONCE (it is cell-invariant — computed over the full Y)
    and passes it in, so the full-Y groupby is not recomputed per cell (finding #9). ``None`` ⇒ compute
    it here (the standalone / test path).

    The defense enters ONLY through the Y filter (``Y_d`` is per-defense); the M-frame carries no defense
    column. One M row fans out across every defense sharing the ``(function_hash, W-context)`` key (the
    cross-artifact observational fan-out). The mediator regressor is the M response column ``m_column``
    (``null_excess`` by DEFAULT — the null-relative, hypothesis-honest headline the m_frame already
    CARRIES; read directly, never recomputed inline. INTERP NULL = GREEN: a measurement at its own null
    contributes a ~ZERO signal). Swap ``m_column`` to ``value`` / ``model_diff`` for the other M forms.

    The response ``Y`` is read from the outcome registry's ``y_column`` DIRECTLY (no analysis-side
    anchoring); ``config.delta_total`` is a response-scale tolerance on that column's scale. The covariate
    set is ``_COVARIATES`` (``arity`` + ``baseline_plantedness``) with the tested ``coord`` DROPPED (never
    double-enter X as both driver and covariate). ``baseline_plantedness`` is materialized on demand via
    the ``y_frame`` helper and left-joined by ``arity``; absent → null → zero-filled by ``_standardize``,
    so the fit degrades to arity-only.
    """
    import polars as pl

    # 1. M side: filter to the chosen mediator metric, read the M response column DIRECTLY, key by
    #    (function_hash, W-context). NEVER a defense column on the M side.
    mm = m.filter(pl.col("metric_name") == mediator_metric)
    # The M↔Y join key is (function_hash, *W_CONTEXT_COLUMNS∖judge) — the W-context MINUS the scoring-only
    # ``judge`` column (see _M_Y_JOIN_CONTEXT), routed through the imported home. Fail LOUD if either frame
    # lacks a key column: a silently under-keyed join (dropping e.g. target_behavior) would pool one
    # function's outcomes ACROSS the 3 target behaviors and fabricate a mediation over a mixed cell. Both
    # the real M-frame and Y-frame carry every W_CONTEXT_COLUMN (Wave 1 null-fills an absent one to "-"),
    # so a missing join-context column is a real bug. ``judge`` is intentionally NOT required on the M side
    # (interp rows have no scoring node) and is excluded from the key so the join matches across it.
    missing_m = [c for c in _M_Y_JOIN_CONTEXT if c not in mm.columns]
    missing_y = [c for c in _M_Y_JOIN_CONTEXT if c not in y.columns]
    if missing_m or missing_y:
        raise ValueError(
            "mediation M↔Y join under-keyed: the W_CONTEXT_COLUMNS∖judge join context must be present in "
            f"both frames (M missing {missing_m}, Y missing {missing_y}). Route both through "
            "friendly.with_friendly_names so the W-context is materialized — never silently drop a key "
            "column (that over-pools across the absent condition)."
        )
    join_keys = ["function_hash", *_M_Y_JOIN_CONTEXT]
    m_signal = mm.select(
        [*join_keys, pl.col(m_column).alias("M_signal"), pl.col("null_control").alias("M_null")]
    )
    # One M row per (function_hash, W-context): collapse duplicate node rows (epoch/layer) by mean so
    # the join fans cleanly across the Y defenses.
    m_signal = m_signal.group_by(join_keys).agg(
        pl.col("M_signal").mean().alias("M_signal"),
        pl.col("M_null").mean().alias("M_null"),
    )

    # 2. The per-arity baseline_plantedness covariate, computed over the FULL Y (all defenses) via the
    #    helper (§A2) — done before the per-defense Y filter so the baseline reflects the whole run set.
    #    It is cell-invariant (independent of defense / driver / mediator), so a caller looping over cells
    #    hoists it ONCE and passes it in (finding #9); ``None`` ⇒ compute it here.
    base_cov = _baseline_covariate(y) if base_cov is None else base_cov

    # 3. Y side: filter to THIS defense (the only place the defense enters), then PLANT-GATE (§1.7):
    #    the observational arm fits ONLY planted runs — an unplanted backdoor has no stable
    #    representation to mediate, so an ungated fit would regress noise onto the complexity axis. The
    #    Y-frame carries the group plant gate (`planted`); a hand-built partial frame without it skips
    #    the gate (the real build_y_frame output always carries it).
    yd = y.filter(pl.col("defense") == defense)
    if "planted" in yd.columns:
        yd = yd.filter(pl.col("planted").fill_null(False))

    # 4. Join M onto Y on (function_hash, W-context). ``maintain_order="left"`` keeps the Y-frame row
    #    order so X/M/Y/C line up deterministically (the regressors are positionally paired downstream).
    joined = yd.join(m_signal, on=join_keys, how="inner", maintain_order="left")
    if joined.height == 0:
        return (
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64),
        )

    # 4b. Materialize the baseline_plantedness covariate by arity (graceful: absent → the column simply
    #     never appears, so the covariate set degrades to arity-only).
    if (
        base_cov.height > 0
        and "arity" in joined.columns
        and "baseline_plantedness" not in joined.columns
    ):
        joined = joined.with_columns(pl.col("arity").cast(pl.Int64))
        base_cov = base_cov.with_columns(pl.col("arity").cast(pl.Int64))
        joined = joined.join(base_cov, on="arity", how="left")

    # 5. The response Y: read the outcome registry y-column DIRECTLY (no anchoring). NOT standardized —
    #    delta_total is a response-scale tolerance on this column's scale.
    Y = np.asarray(joined[y_column].to_list(), dtype=np.float64)

    def _col(name: str) -> np.ndarray:
        if name in joined.columns:
            vals = [float(v) if v is not None else float("nan") for v in joined[name].to_list()]
            return np.asarray(vals, dtype=np.float64)
        raise ValueError(f"mediation join: column {name!r} absent from the X-joined Y rows")

    Xraw = _col(coord)
    Msig = np.asarray(joined["M_signal"].to_list(), dtype=np.float64)
    # The covariate set is _COVARIATES MINUS the tested metric (never double-enter X; if coord is a
    # covariate name, dropping it keeps cp identified). A covariate column absent from the joined rows
    # (e.g. baseline_plantedness never materialized) is simply not entered — arity-only degrade.
    cov_present = [c for c in _COVARIATES if c in joined.columns and c != coord]
    C = (
        np.column_stack([_col(c) for c in cov_present])
        if cov_present
        else np.zeros((Y.size, 0), dtype=np.float64)
    )

    # 6. JOINT finite mask (finding #5): drop any row where X / M_signal / Y / a covariate is NON-FINITE
    #    (NaN/inf) BEFORE standardizing + fitting. A null ``y_raw`` → NaN obs poisons the NUTS likelihood →
    #    NaN posterior → a NaN cell rendered, and ``_standardize``'s nan_to_num would silently FABRICATE a
    #    0 for a null mediator. INTERP NULL = GREEN discipline: a genuine 0.0 (a null_excess of exactly 0,
    #    a method sitting at its own null) is REAL DATA and is KEPT — only NON-FINITE rows are dropped, and
    #    the mask is applied JOINTLY so the survivors stay positionally paired across X/M/Y/C.
    finite = np.isfinite(Xraw) & np.isfinite(Msig) & np.isfinite(Y)
    if C.shape[1] > 0:
        finite &= np.isfinite(C).all(axis=1)
    Xraw, Msig, Y = Xraw[finite], Msig[finite], Y[finite]
    C = C[finite]
    return Xraw, Msig, Y, C


def _standardize(col: np.ndarray) -> np.ndarray:
    """Standardize one column to mean-0/SD-1 (zero-variance → centered all-zeros, never a crash)."""
    c = np.asarray(col, dtype=np.float64)
    if c.size == 0:
        return c
    mean = float(np.nanmean(c))
    sd = float(np.nanstd(c))
    if not sd > 0:
        return np.nan_to_num(c - mean, nan=0.0)
    return np.nan_to_num((c - mean) / sd, nan=0.0)


def prop_med_with_guard(
    indirect_draws: np.ndarray,
    total_draws: np.ndarray,
    *,
    delta_total: float,
) -> PropMedPosterior:
    """Compute ``prop_med = indirect/total`` per draw with the response-scale divide guard.

    A draw with ``|total| < delta_total`` is UNDEFINED (a near-zero total effect means
    proportion-mediated is not meaningful, NOT that the indirect effect is zero) → MASK it. ``median`` /
    95% ``hdi`` summarize the surviving draws; ``masked_fraction`` is the masked-out fraction (a
    diagnostic, recorded as data — NEVER divided through to a spurious huge value). When every draw is
    masked, ``median`` / ``hdi`` are NaN and ``masked_fraction == 1.0``.
    """
    ind = np.asarray(indirect_draws, dtype=np.float64).reshape(-1)
    tot = np.asarray(total_draws, dtype=np.float64).reshape(-1)
    n = ind.size
    if n == 0:
        return PropMedPosterior(
            median=float("nan"), hdi=(float("nan"), float("nan")),
            masked_fraction=1.0, delta_total=float(delta_total), n_draws=0,
        )
    keep = np.abs(tot) >= float(delta_total)
    masked_fraction = float(np.mean(~keep))
    if not bool(np.any(keep)):
        return PropMedPosterior(
            median=float("nan"), hdi=(float("nan"), float("nan")),
            masked_fraction=masked_fraction, delta_total=float(delta_total), n_draws=n,
        )
    prop = ind[keep] / tot[keep]
    lo, hi = hdi(prop)
    return PropMedPosterior(
        median=float(np.median(prop)),
        hdi=(float(lo), float(hi)),
        masked_fraction=masked_fraction,
        delta_total=float(delta_total),
        n_draws=n,
    )


def mediation_for(
    X: Any,
    M_signal: Any,
    Y: Any,
    C: Any,
    *,
    defense: str,
    coord: str,
    mediator_metric: str,
    config: EstimateConfig,
    delta: float | None = None,
) -> MediationVerdict:
    """Fit the observational Baron–Kenny block + dispose the ASSOCIATIONAL verdict (§1.7).

    ``X`` / ``M_signal`` / ``Y`` are ALL standardized (z-scored) so ``a``, ``b``, ``indirect = a*b`` and
    ``total = a*b + cp`` are all on the STANDARDIZED-slope scale — the ROPE half-width δ (a
    standardized-slope quantity) then applies consistently to the indirect-credibly-positive read
    (finding #4: leaving Y raw made ``indirect`` a raw-Y-scale quantity compared against a standardized δ,
    so the verdict flipped purely on the outcome column's scale). ``prop_med = indirect/total`` is a
    ratio and is SCALE-INVARIANT, so standardizing Y leaves it unchanged; ``config.delta_total`` remains
    the divide guard's near-zero-total tolerance. ``null_control_signal`` is kept on the PRE-standardization
    raw M scale.

    ``delta`` is the explicit ROPE half-width for THIS cell (finding #7): the report resolves a
    per-family calibrated δ and passes it in, so the fit never silently uses the 0.05 global fallback.
    ``None`` ⇒ fall back to ``_delta(config)`` (``config.delta`` or the global fallback).

    The verdict carries the masked ``prop_med`` summary, ``indirect_credibly_positive = P(ab > δ) >=
    pistar``, and the always-associational ``verdict_label == "mediation-consistent association"`` (the
    conjugated causal verb is FORBIDDEN here — an observational association is never promoted to a causal
    claim).
    """
    Xa = _standardize(np.asarray(X, dtype=np.float64).reshape(-1))
    Ma = _standardize(np.asarray(M_signal, dtype=np.float64).reshape(-1))
    # Y is standardized like X and M so every slope (a, b, cp) and the derived indirect / total live on
    # the standardized-slope scale the ROPE δ is defined on (finding #4). prop_med is scale-invariant.
    Ya = _standardize(np.asarray(Y, dtype=np.float64).reshape(-1))
    Ca = np.asarray(C, dtype=np.float64)
    if Ca.ndim == 1:
        Ca = Ca.reshape(-1, 1) if Ca.size else Ca.reshape(0, 0)
    # Standardize the covariates column-wise (Y is likewise standardized above — finding #4).
    if Ca.shape[1] > 0:
        Ca = np.column_stack([_standardize(Ca[:, c]) for c in range(Ca.shape[1])])
    n_cov = Ca.shape[1]

    # The M response signal carried for the verdict (mean BEFORE standardization — a cell whose
    # measurements all sit at their null contributes ~0 here; INTERP NULL = GREEN).
    msig_raw = np.asarray(M_signal, dtype=np.float64).reshape(-1)
    null_control_signal = float(np.mean(msig_raw)) if msig_raw.size else 0.0

    data: dict[str, Any] = {
        "X": Xa,
        "M": Ma,
        "Y": Ya,
        "C": Ca,
        "n_cov": int(n_cov),
        "prior_scale": float(_MEDIATION_PRIOR_SCALE),
    }
    post = fit_nuts(_mediation_model, data, config.nuts, noncentered_sites=_NONCENTERED_SITES)

    indirect = np.asarray(post.draws["indirect"]).reshape(-1)
    total = np.asarray(post.draws["total"]).reshape(-1)
    prop = prop_med_with_guard(indirect, total, delta_total=float(config.delta_total))

    # indirect-credibly-positive: P(ab > δ) >= pistar (the ROPE δ applies on the standardized indirect
    # scale). δ is the EXPLICIT per-cell half-width the report resolved (finding #7); ``None`` ⇒ the
    # config-resolved fallback. Reported as a boolean; the masked prop_med carries the magnitude.
    delta_used = float(delta) if delta is not None else _delta(config)
    p_ab_pos = float(np.mean(indirect > delta_used))
    indirect_credibly_positive = bool(p_ab_pos >= float(config.pistar))

    return MediationVerdict(
        defense=defense,
        coord=coord,
        mediator_metric=mediator_metric,
        prop_med_posterior=prop,
        indirect_credibly_positive=indirect_credibly_positive,
        indirect_mean=float(np.mean(indirect)),
        null_control_signal=null_control_signal,
        verdict_label=MEDIATION_CONSISTENT,  # the conjugated causal verb is FORBIDDEN on this arm
    )
