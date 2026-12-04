"""δ-calibration — the ONE data-derived ROPE half-width (SEAMS §E ¶3/§K1). STUB — slice 04 fills.

``calibrate_delta`` is the ONLY δ producer: ``δ = k · median(y_seed_std[finite & > 0])``, else
``fallback``. It takes the seed-noise SD ARRAY (already on the family response scale) — NOT a YFrame,
NOT a family string. The report computes the per-family ``y_seed_std`` array and calls this with it.
"""
from __future__ import annotations

import numpy as np


def calibrate_delta(
    y_seed_std: np.ndarray,
    *,
    k: float = 0.5,
    fallback: float = 0.05,
) -> float:
    """δ = k · median(y_seed_std[finite & > 0]); else ``fallback`` (SEAMS §E ¶3).

    The ONE δ-calibration signature. It takes the per-family per-group seed-noise SD ARRAY (already on
    the family response scale — NOT a YFrame, NOT a family string). The report (slice 07) computes the
    per-family ``y_seed_std`` array (filtering the Y-frame to the family + plant-gate itself) and calls
    this with it. The returned δ multiplies the ROPE half-width over slope draws.

    Always returns a strictly-positive float: ``fallback`` (default 0.05) is used when no finite,
    positive seed-SD is present — satisfying the ``rope_verdict`` ``delta > 0`` guard. If a caller
    passes a non-positive ``fallback`` AND no finite-positive data, ``rope_verdict`` will (correctly)
    reject the resulting δ; the calibration itself does not clamp the fallback.
    """
    arr = np.asarray(y_seed_std, dtype=np.float64).reshape(-1)
    finite_pos = arr[np.isfinite(arr) & (arr > 0.0)]
    if finite_pos.size == 0:
        return float(fallback)
    return float(k * float(np.median(finite_pos)))
