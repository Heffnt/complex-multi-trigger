"""Frequentist per-arity correlation stats (SEAMS §E ¶1/§K1). STUB — slice 04 fills the body.

``per_arity_correlations(x, y, arity)`` returns one ``ArityStat`` per distinct arity present (ascending)
plus ONE pooled ``ArityStat`` flagged ``mixes_arity=True`` LAST. Pure numpy/scipy, no MCMC. The report
builder does the Y-frame filtering + the X→Y join and hands in the ``(x, y, arity)`` arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArityStat:
    """One frequentist per-arity (or pooled) correlation row (SEAMS §E ¶1)."""

    arity: int | None                 # None for the pooled aggregate
    n: int                            # usable (post-degenerate-filter) point count
    mixes_arity: bool                 # True for the pooled bin ONLY
    degenerate: str | None            # None | "single_function" | "too_few_points" | "no_variation"
    spearman_r: float | None          # ρ (rank); None when degenerate
    pearson_r: float | None           # r (linear); None when degenerate
    ols_slope: float | None           # OLS slope on RAW x; None when degenerate
    ci95: tuple[float, float] | None  # 95% CI on the slope; None when degenerate


def per_arity_correlations(
    x: np.ndarray,
    y: np.ndarray,
    arity: np.ndarray,
    *,
    min_points: int = 3,
) -> list[ArityStat]:
    """Per-arity-bin Spearman ρ + Pearson r + OLS slope ± 95% CI for ``x`` vs ``y``, plus one pooled
    ``ArityStat`` flagged ``mixes_arity=True`` (SEAMS §E ¶1).

    Returns ``[bin(arity=a0), bin(arity=a1), …, pooled]`` — one ``ArityStat`` per distinct arity present
    (ascending), then the pooled aggregate LAST (``arity=None``, ``mixes_arity=True``). Each bin runs
    ``_freq_one_bin`` on the rows with that arity after dropping non-finite ``(x, y)`` pairs; the pooled
    bin runs it on every finite row. A bin with one distinct ``x`` value (a single function) or fewer
    than ``min_points`` usable rows is returned ``degenerate`` (the stat fields ``None``), never a NaN
    slope masquerading as data.
    """
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    aa = np.asarray(arity).reshape(-1)
    if not (xa.size == ya.size == aa.size):
        raise ValueError(
            f"x/y/arity length mismatch: {xa.size} / {ya.size} / {aa.size}"
        )

    finite = np.isfinite(xa) & np.isfinite(ya)
    levels = sorted({int(a) for a in aa[finite]})

    out: list[ArityStat] = []
    for a in levels:
        mask = finite & (aa.astype(np.int64) == a)
        out.append(
            _freq_one_bin(
                xa[mask], ya[mask], arity=a, mixes_arity=False, min_points=min_points
            )
        )
    # The pooled aggregate (all finite rows; the ONLY bin with mixes_arity=True).
    out.append(
        _freq_one_bin(
            xa[finite], ya[finite], arity=None, mixes_arity=True, min_points=min_points
        )
    )
    return out


def _freq_one_bin(
    x: np.ndarray,
    y: np.ndarray,
    *,
    arity: int | None,
    mixes_arity: bool,
    min_points: int,
) -> ArityStat:
    """Spearman ρ + Pearson r + OLS slope ± 95% CI for one (x, y) vector pair. Pure numpy/scipy.

    Degenerate guards (checked in order, first match wins; set ``degenerate`` and leave the stat fields
    ``None``):
      * ``x.size < min_points``                       -> "too_few_points"
      * ``np.unique(x).size < 2``                     -> "single_function" (no x-variation; arity-1)
      * ``np.unique(y).size < 2`` or ``var(x) == 0``  -> "no_variation"
    """
    from scipy import stats as _stats

    n = int(x.size)
    if n < min_points:
        return ArityStat(
            arity=arity, n=n, mixes_arity=mixes_arity, degenerate="too_few_points",
            spearman_r=None, pearson_r=None, ols_slope=None, ci95=None,
        )
    if int(np.unique(x).size) < 2:
        return ArityStat(
            arity=arity, n=n, mixes_arity=mixes_arity, degenerate="single_function",
            spearman_r=None, pearson_r=None, ols_slope=None, ci95=None,
        )
    if int(np.unique(y).size) < 2 or float(np.var(x)) == 0.0:
        return ArityStat(
            arity=arity, n=n, mixes_arity=mixes_arity, degenerate="no_variation",
            spearman_r=None, pearson_r=None, ols_slope=None, ci95=None,
        )

    spearman_r = float(_stats.spearmanr(x, y).statistic)
    pearson_r = float(_stats.pearsonr(x, y).statistic)

    slope, intercept = np.polyfit(x, y, 1)  # degree-1 OLS on RAW x (§7 Q2)
    slope = float(slope)
    resid = y - (slope * x + float(intercept))
    sxx = float(np.sum((x - float(np.mean(x))) ** 2))
    se_slope = float(np.sqrt((float(np.sum(resid ** 2)) / (n - 2)) / sxx))
    t = float(_stats.t.ppf(0.975, df=n - 2))
    ci95 = (slope - t * se_slope, slope + t * se_slope)

    return ArityStat(
        arity=arity, n=n, mixes_arity=mixes_arity, degenerate=None,
        spearman_r=spearman_r, pearson_r=pearson_r,
        ols_slope=slope, ci95=(float(ci95[0]), float(ci95[1])),
    )
