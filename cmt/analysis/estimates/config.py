"""The ONE statistical-knobs SSOT for the estimates package (SEAMS §C).

A plain frozen config the human passes (CLI flags / a small JSON) or defaults. NOT pre-registered,
NOT content-hashed, NOT an artifact: there is no round, no ledger, no provenance gate, no FreezeView.
δ is normally DATA-DERIVED by the calibration pass (calibrate_delta, SEAMS §E) and overrides `delta`;
an explicit `delta` pins it.

The nested ``nuts: NutsSettings`` references the relocated ``estimates/bayes_wrap.py::NutsSettings``
(SEAMS §K5 — there is ONE NutsSettings type; the relocated ``fit_nuts`` maps its
``warmup``/``draws``/``chains``/``seed``/``target_accept`` fields to numpyro's
``num_warmup``/``num_samples``/``num_chains``/``target_accept_prob``). There is NO separate
``config.NutsSettings``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from cmt.analysis.estimates.bayes_wrap import NutsSettings


@dataclass(frozen=True)
class EstimateConfig:
    """The statistical knobs for one estimate pass (SEAMS §C SSOT)."""
    # --- δ-calibration / ROPE / posterior thresholds (SEAMS §C, §E, §J) ---
    delta: float | None = None          # ROPE half-width; None => data-derived per family (calibrate_delta)
    delta_k: float = 0.5                 # δ_family = delta_k * median(seed-noise SD)
    pistar: float = 0.95                 # the P-mass bar P(slope>0)/P(|slope|<δ) is read against
    delta_global_fallback: float = 0.05  # calibrate_delta fallback when no finite y_seed_std
    epsilon: float = 1e-6                # logit-link n-aware squeeze / clamp for exact 0/1
    delta_total: float = 0.02            # RQ-B mediation response-scale divide guard (prop_med)
    # --- the J=1 model knobs (SEAMS §B/§C) ---
    arity_mode: str = "control"          # "control" (per-arity intercepts, default) | "predictor"
    min_arity_levels_for_predictor: int = 4  # auto-emit predictor mode only at >= this many arity levels
    alpha_prior_scale: float = 10.0      # Normal(0, alpha_prior_scale) per-arity intercept prior
    beta_prior_scale: float = 2.5        # Normal(0, beta_prior_scale) per-arity slope prior
    sigma_global_scale: float = 1.0      # HalfNormal(sigma_global_scale) single fitted global noise (SEAMS §K7)
    # --- seed-noise weighting (SEAMS §B, Q10) ---
    min_seeds_for_band: int = 2          # known seed-band SE when n_seeds >= this; else one global sigma
    # --- RQ4 W-interaction axis (SEAMS §G) ---
    w_axis: str = "source"               # default W moderator axis
    # --- MCMC (nested, SEAMS §C/§K5 — the ONE NutsSettings, from estimates/bayes_wrap.py) ---
    nuts: NutsSettings = field(
        default_factory=lambda: NutsSettings(
            warmup=1000, draws=1000, chains=2, seed=0, target_accept=0.9
        )
    )
