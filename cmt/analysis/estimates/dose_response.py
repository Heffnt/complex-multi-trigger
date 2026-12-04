"""Dose-response shape select for the ONE metric under test (SEAMS §E ¶5/§K1). STUB — slice 04 fills.

``dose_response_for(x, y, *, metric, defense)`` compares linear vs threshold (changepoint) vs saturating
shapes for the ONE metric (the "driver" is just the metric under test) and selects by min WAIC, ties
broken by BIC. A ``threshold`` shape IS the unlearnability cliff (changepoint + bootstrap HDI reported).
Pure numpy + scipy.optimize + ``diagnostics.waic`` — no MCMC.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from cmt.analysis.estimates.rope import _hdi


@dataclass(frozen=True)
class DoseResponseResult:
    """Dose-response shape selection for the ONE metric under test (SEAMS §E ¶5)."""

    metric: str                          # the named driver (the metric under test)
    defense: str | None                  # provenance only
    shape: Literal["linear", "threshold", "saturating", "insufficient"]
    aic: dict[str, float]
    bic: dict[str, float]
    waic: dict[str, float]
    changepoint: float | None            # threshold location (raw x) when shape == "threshold"
    changepoint_hdi: tuple[float, float] | None
    diagnostics_warning: str = ""


def dose_response_for(
    x: np.ndarray,
    y: np.ndarray,
    *,
    metric: str,
    defense: str | None = None,
) -> DoseResponseResult:
    """Model comparison linear vs threshold (changepoint) vs saturating for the ONE metric (SEAMS §E ¶5).

    Verbatim relocation of the deleted ``auxiliaries.dose_response_for`` EXCEPT the signature: the
    (defense, coord) pair becomes (metric, defense) — ``metric`` is the named driver under test, NO
    upstream screen. The n<6 / zero-variance guard yields ``shape="insufficient"``; the three shapes are
    fit, scored by AIC/BIC + WAIC (over the pointwise Gaussian log-likelihood), and the SELECTED shape is
    the lowest WAIC (ties broken by BIC). A ``threshold`` shape IS the unlearnability cliff — the
    changepoint location + a bootstrap HDI are reported.
    """
    from cmt.analysis.estimates.diagnostics import waic

    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    n = xa.size
    if n < 6 or float(np.var(xa)) <= 0:
        return DoseResponseResult(
            metric=metric, defense=defense, shape="insufficient",
            aic={}, bic={}, waic={}, changepoint=None, changepoint_hdi=None,
        )

    fits = {
        "linear": _fit_linear(xa, ya),
        "threshold": _fit_threshold(xa, ya),
        "saturating": _fit_saturating(xa, ya),
    }
    aic = {k: _aic(v.rss, n, v.k_params) for k, v in fits.items()}
    bic = {k: _bic(v.rss, n, v.k_params) for k, v in fits.items()}
    waic_map = {
        k: waic(_gaussian_pointwise_loglik(ya, v.fitted, v.rss, n))["waic"]
        for k, v in fits.items()
    }

    shape = min(waic_map, key=lambda s: (waic_map[s], bic[s]))
    cp = fits["threshold"].changepoint
    cp_hdi = _changepoint_hdi(xa, ya) if shape == "threshold" else None
    return DoseResponseResult(
        metric=metric,
        defense=defense,
        shape=shape,  # type: ignore[arg-type]
        aic={k: float(v) for k, v in aic.items()},
        bic={k: float(v) for k, v in bic.items()},
        waic={k: float(v) for k, v in waic_map.items()},
        changepoint=float(cp) if (shape == "threshold" and cp is not None) else None,
        changepoint_hdi=cp_hdi,
    )


class _Fit:
    __slots__ = ("rss", "k_params", "fitted", "changepoint")

    def __init__(
        self, rss: float, k_params: int, fitted: np.ndarray, changepoint: float | None
    ) -> None:
        self.rss = rss
        self.k_params = k_params
        self.fitted = fitted
        self.changepoint = changepoint


def _fit_linear(x: np.ndarray, y: np.ndarray) -> _Fit:
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fitted = A @ coef
    return _Fit(float(np.sum((y - fitted) ** 2)), 3, fitted, None)


def _fit_threshold(x: np.ndarray, y: np.ndarray) -> _Fit:
    """Piecewise-constant changepoint: best split point minimizing two-segment SSE (scipy-free grid)."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    best_rss = float("inf")
    best_cp = float(xs[len(xs) // 2])
    best_fitted = np.full_like(y, float(np.mean(y)))
    for i in range(2, len(xs) - 1):
        lo_mean = float(np.mean(ys[:i]))
        hi_mean = float(np.mean(ys[i:]))
        fitted_s = np.where(np.arange(len(xs)) < i, lo_mean, hi_mean)
        rss = float(np.sum((ys - fitted_s) ** 2))
        if rss < best_rss:
            best_rss = rss
            best_cp = float((xs[i - 1] + xs[i]) / 2.0)
            fitted = np.empty_like(y)
            fitted[order] = fitted_s
            best_fitted = fitted
    return _Fit(best_rss, 4, best_fitted, best_cp)


def _fit_saturating(x: np.ndarray, y: np.ndarray) -> _Fit:
    """Saturating y = ymax * x / (k + x). Fit via scipy.optimize.curve_fit; fall back to linear RSS."""
    try:
        from scipy.optimize import curve_fit

        def _sat(xx: np.ndarray, ymax: float, kk: float) -> np.ndarray:
            return ymax * xx / (kk + xx)

        x_shift = x - x.min() + 1e-6  # keep the denominator well-defined for a non-positive x range
        popt, _ = curve_fit(
            _sat, x_shift, y, p0=[float(np.max(y) if np.max(y) != 0 else 1.0), 1.0], maxfev=5000
        )
        fitted = _sat(x_shift, *popt)
        rss = float(np.sum((y - fitted) ** 2))
        return _Fit(rss, 3, fitted, None)
    except Exception:
        lin = _fit_linear(x, y)
        return _Fit(lin.rss, 3, lin.fitted, None)


def _changepoint_hdi(x: np.ndarray, y: np.ndarray, n_boot: int = 200) -> tuple[float, float]:
    """A bootstrap HDI of the changepoint location (resample rows, re-fit the threshold)."""
    rng = np.random.default_rng(0)
    cps: list[float] = []
    n = x.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        cp = _fit_threshold(x[idx], y[idx]).changepoint
        if cp is not None:
            cps.append(float(cp))
    if not cps:
        return (float("nan"), float("nan"))
    return _hdi(np.asarray(cps, dtype=np.float64))


def _gaussian_pointwise_loglik(
    y: np.ndarray, fitted: np.ndarray, rss: float, n: int
) -> np.ndarray:
    """Pointwise Gaussian log-lik (n_draws=1, n_obs) for WAIC; sigma^2 = rss/n (MLE)."""
    sigma2 = max(rss / max(n, 1), 1e-12)
    ll = -0.5 * np.log(2 * np.pi * sigma2) - 0.5 * (y - fitted) ** 2 / sigma2
    return ll.reshape(1, -1)


def _aic(rss: float, n: int, k: int) -> float:
    return float(n * np.log(max(rss / n, 1e-12)) + 2 * k)


def _bic(rss: float, n: int, k: int) -> float:
    return float(n * np.log(max(rss / n, 1e-12)) + k * np.log(max(n, 1)))
