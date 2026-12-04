"""The ROPE / pi* verdict algebra (relocated verbatim; SEAMS §E/§I/§K9).

Pure numpy. ``delta`` and ``pistar`` are explicit arguments (data-derived per family via
``calibrate_delta``, SEAMS §E) — there are NO module-level numeric constants for them here. S1 moves
this file verbatim (the import of ``RopeLabel``/``RopeVerdict`` re-points to ``estimates.types``); S4
ADDS ``rope_report`` here (strictly additive).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cmt.analysis.estimates.model import hdi as _model_hdi
from cmt.analysis.estimates.types import RopeLabel, RopeVerdict


@dataclass(frozen=True)
class RopeReport:
    """The §E ROPE spine for one slope's posterior (mean + 95% HDI + P(slope>0) + in-ROPE mass).

    ``verdict`` carries the full 4-way ``RopeVerdict`` masses (KEPT, Q2) but NO label is promoted to a
    headline in the report. ``pistar`` is printed for transparency, never used to gate the spine.
    """

    mean: float
    hdi: tuple[float, float]   # 95%
    p_gt0: float               # P(slope > 0)        — ALWAYS (§E ¶2), on the raw 0 cut
    p_in_rope: float           # P(|slope| < delta)  — the "confidently flat / robust defense" readout
    delta: float               # the data-derived ROPE half-width used (provenance)
    pistar: float              # printed, never gates the spine (Q2)
    verdict: RopeVerdict       # the 4-way masses KEPT (Q2), NEVER promoted to a headline label


def _hdi(draws: np.ndarray, *, prob: float = 0.95) -> tuple[float, float]:
    """Narrowest ``prob``-mass HDI of 1-D draws (SEAMS §E ¶2). Thin alias over ``model.hdi`` (the ONE
    relocated ``_rq_shared.hdi``) so estimator 4's ``_changepoint_hdi`` and the report builder share a
    single implementation — do not duplicate."""
    return _model_hdi(draws, prob=prob)


def rope_verdict(
    draws: np.ndarray,  # 1-D posterior draws of ONE standardized scalar effect
    *,
    delta: float,  # ROPE half-width (data-derived; an explicit arg)
    pistar: float,  # posterior-probability threshold
) -> RopeVerdict:
    """Four-way ROPE / pi* label for a vector of posterior draws of one scalar effect.

    The label is the first match (in order) of: positive, negative, null; else undecided.
    ``null`` (confidently flat) and ``undecided`` (data insufficient) are kept distinct.
    """
    draws = np.asarray(draws)
    if draws.ndim != 1:
        raise ValueError(f"draws must be 1-D, got ndim={draws.ndim}")
    if draws.size == 0:
        raise ValueError("draws must be non-empty")
    if not delta > 0:
        raise ValueError(f"delta must be > 0, got {delta}")
    if not (0 < pistar <= 1):
        raise ValueError(f"pistar must be in (0, 1], got {pistar}")

    p_gt = float(np.mean(draws > delta))
    p_lt = float(np.mean(draws < -delta))
    p_in = float(np.mean(np.abs(draws) < delta))

    label: RopeLabel
    if p_gt >= pistar:
        label = "positive"
    elif p_lt >= pistar:
        label = "negative"
    elif p_in >= pistar:
        label = "null"
    else:
        label = "undecided"

    return RopeVerdict(
        label=label,
        p_gt=p_gt,
        p_lt=p_lt,
        p_in=p_in,
        delta=float(delta),
        pistar=float(pistar),
    )


def joint_in_rope(
    basis_draws: np.ndarray,  # shape (n_draws, J): joint draws of J effects
    *,
    delta: float,
) -> float:
    """P( ALL J coordinates inside the ROPE simultaneously ) from the JOINT draws.

    This is the 'confidently-null defense' statistic: P(max_j |beta_j| < delta). It must be computed
    from the joint draws (one row = one posterior sample across all J coords), NOT as a product of
    per-coordinate marginal probabilities — the coords are correlated and the product is wrong.
    """
    basis_draws = np.asarray(basis_draws)
    if basis_draws.ndim != 2:
        raise ValueError(f"basis_draws must be 2-D, got ndim={basis_draws.ndim}")
    if basis_draws.shape[0] == 0 or basis_draws.shape[1] < 1:
        raise ValueError(
            f"basis_draws must be non-empty with J >= 1, got shape={basis_draws.shape}"
        )
    if not delta > 0:
        raise ValueError(f"delta must be > 0, got {delta}")

    inside_each = np.abs(basis_draws) < delta  # (n_draws, J)
    all_inside = inside_each.all(axis=1)  # (n_draws,)
    return float(np.mean(all_inside))


def rope_report(
    draws: np.ndarray,   # (n_draws,) posterior draws of ONE slope — e.g. FitResult.pooled_slope_draws()
    *,
    delta: float,        # the data-derived ROPE half-width (calibrate_delta); explicit arg, no constant
    pistar: float = 0.95,
) -> RopeReport:
    """The §E spine for one slope's posterior draws (SEAMS §E ¶2; Q2: print numbers, no headline label).

      mean      = mean(draws)
      hdi       = narrowest 95% HDI
      p_gt0     = P(slope > 0)             — ALWAYS, on the raw 0 cut
      p_in_rope = P(|slope| < delta)       == rope_verdict(...).p_in

    Also carries the full 4-way ``RopeVerdict`` (masses) so the masses stay available (Q2 KEEP), but NO
    label is promoted in the report. ``pistar`` is printed (transparency), never gates the spine.
    """
    arr = np.asarray(draws, dtype=np.float64).reshape(-1)
    verdict = rope_verdict(arr, delta=delta, pistar=pistar)
    return RopeReport(
        mean=float(np.mean(arr)),
        hdi=_hdi(arr, prob=0.95),
        p_gt0=float(np.mean(arr > 0.0)),
        p_in_rope=verdict.p_in,
        delta=float(delta),
        pistar=float(pistar),
        verdict=verdict,
    )
