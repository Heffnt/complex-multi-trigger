"""Continuous-plantedness regression (plantedness FORM a, PRIMARY; SEAMS §E ¶6/§K1).

The ONE producer of FORM a — a THIN wrapper over the §B fit seam (``model.build_design`` + ``model.fit``)
with the ``plantedness`` family (``y_column="plantedness_at_epoch"``, ``link="logit"``). It does NOT
define its own model, its own ε-squeeze, or its own sigma logic (those live in ``model.build_design``,
§B). It only: resolves ``arity_mode``, computes δ via ``calibrate_delta``, calls ``build_design`` + ``fit``,
and packages the §E ROPE spine + per-arity summary.

``jax``/``numpyro`` are pulled in ONLY transitively through ``model.fit`` — so ``model.build_design`` /
``model.fit`` are imported LAZILY inside the function body (the §I guard (c) discipline: a bare
``import analysis.estimates.plantedness_regression`` must leak no sampler module).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cmt.analysis.estimates.calibrate import calibrate_delta
from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.estimates.diagnostics import convergence_warning
from cmt.analysis.estimates.rope import RopeReport, _hdi, rope_report
from cmt.analysis.frames.base import XFrame, YFrame


@dataclass(frozen=True)
class PerAritySlopeSummary:
    """One per-arity plantedness-slope summary (the Q8 per-arity slopes + signs block)."""

    arity: int
    mean: float
    hdi: tuple[float, float]        # 95%
    p_gt0: float                    # P(slope > 0) within this arity
    sign: int                       # sign(mean): -1 / 0 / +1


@dataclass(frozen=True)
class PlantednessRegressionResult:
    """The PRIMARY plantedness-quality-vs-complexity read (logit-Normal; plantedness FORM a, §E ¶6)."""

    metric: str
    link: str                       # always "logit" (Q6/§E ¶6)
    arity_mode: str                 # the RESOLVED mode ("control" | "predictor")
    n_obs: int
    n_squeezed: int                 # rows hitting the ε-squeeze (read from post.provenance, §B)
    spine: RopeReport               # mean + 95% HDI + P(slope>0) + P(|slope|<δ)  (the §E spine)
    delta: float                    # the δ used (provenance — the ROPE half-width)
    per_arity: tuple[PerAritySlopeSummary, ...]   # control mode; empty in predictor mode
    arity_coef_mean: float | None   # predictor mode only (post.arity_coef_draws() mean); None in control
    arity_coef_hdi: tuple[float, float] | None
    rhat: dict[str, float]          # post.rhat — recorded, never asserted (Q8 R̂/ESS)
    ess: dict[str, float]           # post.ess
    diagnostics_warning: str        # convergence_warning over the headline slope's R̂/ESS (recorded)


def plantedness_regression(
    yframe: YFrame,
    xframe: XFrame,
    *,
    metric: str,
    config: EstimateConfig,
    arity_mode: str = "auto",          # "auto" | "control" | "predictor" (DECISIONS Q9)
) -> PlantednessRegressionResult:
    """The PRIMARY plantedness-quality-vs-complexity read (logit-Normal; plantedness FORM a, §E ¶6).

    The ONE producer of FORM a — wires the §B seam; the only MCMC-using estimator in this slice.

    ``yframe`` is the plantedness-scoped Y-frame (one row per group carrying ``plantedness_at_epoch`` +
    its seed-band ``y_seed_std`` / ``n_seeds`` + ``arity``; the report dedups it per group, SEAMS §K3 /
    §7 OQ-1). The plantedness family is NOT plant-gated (§D: it IS the gate), so every group row with a
    defined ``plantedness_at_epoch`` enters; ``build_design`` applies the ε-squeeze + logit.
    """
    # Lazily pull the §B seam INSIDE the body (the §I guard-(c) discipline — keeps a bare import clean).
    from cmt.analysis.estimates.model import build_design, fit

    ydf = yframe.data

    # --- (2) resolve arity_mode (Q9): predictor only at >= min_arity_levels_for_predictor levels ---
    if "arity" in ydf.columns:
        arity_levels = sorted(
            {int(a) for a in ydf.get_column("arity").drop_nulls().to_list()}
        )
    else:
        arity_levels = []
    n_levels = len(arity_levels)
    if arity_mode == "auto":
        resolved_mode = (
            "predictor" if n_levels >= config.min_arity_levels_for_predictor else "control"
        )
    elif arity_mode in ("control", "predictor"):
        resolved_mode = arity_mode
    else:
        raise ValueError(
            f"arity_mode must be 'auto'|'control'|'predictor', got {arity_mode!r}"
        )

    # --- (3) δ: the plantedness family's own y_seed_std array (the ONE calibrate_delta) ---
    if config.delta is not None:
        delta = float(config.delta)
    elif "y_seed_std" in ydf.columns:
        seed_std = np.asarray(
            [float(v) if v is not None else float("nan")
             for v in ydf.get_column("y_seed_std").to_list()],
            dtype=np.float64,
        )
        delta = calibrate_delta(
            seed_std, k=config.delta_k, fallback=config.delta_global_fallback
        )
    else:
        delta = float(config.delta_global_fallback)

    # --- (4) build_design + fit ---
    # The plantedness family carries method_family=None (SEAMS §K3) — a per-group read, no defense cut.
    # The report hands a plantedness-scoped (deduped) Y-frame, so the cut is empty (read every row).
    cut: dict[str, str] = {}
    spec = build_design(
        yframe,
        xframe,
        cut=cut,
        metric=metric,
        y_column="plantedness_at_epoch",   # §E ¶6 VERBATIM
        link="logit",                      # §E ¶6 VERBATIM (Q6)
        family="plantedness",
        covariate_coords=[],               # plantedness is the gate; no plant covariate (§A2 is RQ3-only)
        arity_mode=resolved_mode,          # type: ignore[arg-type]
        config=config,
    )
    post = fit(spec, config)

    # --- (5) the §E ROPE spine over the headline slope ---
    spine = rope_report(post.pooled_slope_draws(), delta=delta, pistar=config.pistar)

    # --- (6) per-arity summaries (control) / arity-coef (predictor) ---
    per_arity: list[PerAritySlopeSummary] = []
    arity_coef_mean: float | None = None
    arity_coef_hdi: tuple[float, float] | None = None
    if resolved_mode == "control":
        slope_draws = post.per_arity_slope_draws()  # (n_draws, A)
        for k, a in enumerate(post.arity_levels):
            col = np.asarray(slope_draws[:, k], dtype=np.float64)
            mean = float(np.mean(col))
            lo, hi = _hdi(col, prob=0.95)
            per_arity.append(
                PerAritySlopeSummary(
                    arity=int(a),
                    mean=mean,
                    hdi=(lo, hi),
                    p_gt0=float(np.mean(col > 0.0)),
                    sign=int(np.sign(mean)),
                )
            )
    else:
        coef = post.arity_coef_draws()
        if coef is not None and coef.size > 0:
            arr = np.asarray(coef, dtype=np.float64)
            arity_coef_mean = float(np.mean(arr))
            arity_coef_hdi = _hdi(arr, prob=0.95)

    # --- diagnostics over the headline slope's site (recorded, never asserted) ---
    headline_site = "beta" if resolved_mode == "control" else "beta_metric"
    rhat_v = post.rhat.get(headline_site, float("nan"))
    ess_v = post.ess.get(headline_site, float("nan"))
    warning = convergence_warning(rhat_v, ess_v)

    # n_squeezed: build_design records the ε-squeeze count in provenance (§B); read defensively (0 when
    # the provenance key is absent — estimator 5 never recomputes the squeeze itself).
    squeezed_raw = post.provenance.get("n_squeezed", 0)
    n_squeezed = int(squeezed_raw) if isinstance(squeezed_raw, (int, float)) else 0

    return PlantednessRegressionResult(
        metric=metric,
        link="logit",
        arity_mode=resolved_mode,
        n_obs=spec.n_obs,
        n_squeezed=n_squeezed,
        spine=spine,
        delta=delta,
        per_arity=tuple(per_arity),
        arity_coef_mean=arity_coef_mean,
        arity_coef_hdi=arity_coef_hdi,
        rhat=dict(post.rhat),
        ess=dict(post.ess),
        diagnostics_warning=warning,
    )
