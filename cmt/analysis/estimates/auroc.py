"""The detector AUROC observation model (relocated; SEAMS §A3/§I).

Pure python/math. Converts one detector AUROC row (plus its ``n_pos``/``n_neg``) into a logit-scale
``(mean, sigma)`` observation for the J=1 likelihood, excluding empty-class definitional-0.5 rows. The
detector / scan ``auroc``-link families consume ``auroc_logit_obs`` (the Hanley–McNeil delta-method SE).

The legacy DeLong difference-of-AUROC variance helper (``delong_diff_var``) and its private ``_midrank``
were the twin-anchor (TIER-B) path; the analysis-side anchoring is gone (SEAMS §A1), so they are DELETED
here (SEAMS §A3). Only ``auroc_logit_obs`` survives.

No numpyro, no jax, no GPU, no tree reads — scalars in, scalars out.
"""

from __future__ import annotations

import math

from cmt.analysis.estimates.types import AurocObs

_EPS = 1e-6


def auroc_logit_obs(
    auroc: float,
    n_pos: int,
    n_neg: int,
    *,
    detector_degenerate: bool | None = None,
) -> AurocObs:
    """Convert one detector AUROC into a logit-scale observation for the likelihood.

    Steps:
      1. Exclude empty-class rows (the grader's definitional 0.5) — never fit them.
      2. Continuity-correct the AUROC strictly inside (0, 1).
      3. Hanley–McNeil SE on the probability scale, delta-method onto the logit scale.
    """
    # 1. Degeneracy exclusion.
    degenerate = (n_pos == 0) or (n_neg == 0)
    if detector_degenerate is not None:
        assert detector_degenerate == degenerate, (
            f"detector_degenerate={detector_degenerate} disagrees with "
            f"(n_pos={n_pos}, n_neg={n_neg}) -> {degenerate}"
        )
    if degenerate:
        reason = "empty_positive_class" if n_pos == 0 else "empty_negative_class"
        return AurocObs(
            mean_logit=float("nan"),
            sigma_logit=float("nan"),
            auroc_cc=float("nan"),
            excluded=True,
            reason=reason,
        )

    # 2. Continuity correction: count-based shrink toward 0.5, then clamp off {0, 1}.
    m = n_pos * n_neg  # number of pos/neg comparisons
    auroc_cc = (auroc * m + 0.5) / (m + 1)
    auroc_cc = min(max(auroc_cc, _EPS), 1.0 - _EPS)

    a = auroc_cc

    # 3. Hanley–McNeil variance on the probability scale (use the corrected AUROC for A).
    q1 = a / (2.0 - a)
    q2 = 2.0 * a**2 / (1.0 + a)
    var_a = (
        a * (1.0 - a) + (n_pos - 1) * (q1 - a**2) + (n_neg - 1) * (q2 - a**2)
    ) / (n_pos * n_neg)
    se_a = math.sqrt(var_a)

    # Delta-method onto the logit scale: d/dA logit(A) = 1 / (A*(1-A)).
    sigma_logit = se_a / (a * (1.0 - a))
    mean_logit = math.log(a / (1.0 - a))

    return AurocObs(
        mean_logit=float(mean_logit),
        sigma_logit=float(sigma_logit),
        auroc_cc=float(a),
        excluded=False,
        reason="",
    )
