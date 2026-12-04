"""Planted-fraction Beta-Binomial trend (plantedness FORM b, conjugate, no MCMC; SEAMS §E ¶4/§K1).

STUB — slice 04 fills the body. Per-arity conjugate Beta-Binomial posterior on the fraction of training
runs that planted (plantedness ≥ ``PLANTED_THRESHOLD`` = 0.95, the SSOT bar), read off the plant-gate
frame; plus whether the trend monotone non-increases with arity (the unlearnability surface). PURE
counting — no X-on-Y, no MCMC. (FORM a, the continuous-plantedness regression, is ``model.fit``, not here.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from cmt.analysis.frames.plant_gate import plant_gate


@dataclass(frozen=True)
class PlantedFractionResult:
    """Per-arity Beta-Binomial planted-fraction posterior (SEAMS §E ¶4)."""

    arity: int
    k_planted: int
    n_runs: int
    post_mean: float                 # (k + a0) / (n + a0 + b0)
    hdi: tuple[float, float]         # 95%
    a0: float
    b0: float


@dataclass(frozen=True)
class PlantedFractionTrend:
    """The across-arity planted-fraction trend (the unlearnability surface; SEAMS §E ¶4)."""

    per_arity: tuple[PlantedFractionResult, ...]   # ascending arity
    by_arity_mean: dict[int, float]
    drops_with_arity: bool | None                  # True iff posterior-mean fraction monotone non-increasing


def planted_fraction_trend(
    tidy: pl.DataFrame,
    *,
    a0: float = 1.0,
    b0: float = 1.0,
) -> PlantedFractionTrend:
    """Per-arity Beta-Binomial planted-fraction (plantedness ≥ 0.95) + the across-arity trend (SEAMS §E ¶4).

    Builds the plant gate from ``tidy`` (``plant_gate.plant_gate``), drops twin floors
    (``is_twin_floor == True``), groups the per-NODE_KEY ``planted`` boolean by ``arity``: ``k`` =
    planted count, ``n`` = total count. Conjugate posterior ``Beta(k+a0, n−k+b0)``. PURE counting —
    no X-on-Y, no MCMC. (FORM a, the continuous-plantedness regression, is ``model.fit``, not here.)
    """
    return planted_fraction_trend_from_gate(plant_gate(tidy), a0=a0, b0=b0)


def planted_fraction_trend_from_gate(
    gate: pl.DataFrame, *, a0: float = 1.0, b0: float = 1.0
) -> PlantedFractionTrend:
    """The same read taking a PRE-BUILT plant gate (avoids a double plant-gate build when the report
    builder already holds it). ``planted_fraction_trend(tidy, …)`` ==
    ``planted_fraction_trend_from_gate(plant_gate(tidy), …)``.

    Counts per arity over the NODE_KEY rows of the gate, EXCLUDING twin floors from BOTH k and n (a
    twin floor is never planted and never a gated group):
      * ``k`` (per arity) = rows with ``planted == True`` AND ``is_twin_floor == False``
      * ``n`` (per arity) = rows with ``is_twin_floor == False``
    Each per-seed NODE_KEY row is its own Bernoulli trial (seed is KEPT in the NODE_KEY), so ``n`` is
    the correct replicate count for the Binomial.
    """
    by_arity_k: dict[int, int] = {}
    by_arity_n: dict[int, int] = {}

    if gate.height > 0 and {"arity", "planted", "is_twin_floor"} <= set(gate.columns):
        real = gate.filter(~pl.col("is_twin_floor").fill_null(False))
        for row in real.iter_rows(named=True):
            arity_v = row.get("arity")
            if arity_v is None:
                continue
            a = int(arity_v)
            by_arity_n[a] = by_arity_n.get(a, 0) + 1
            if bool(row.get("planted")):
                by_arity_k[a] = by_arity_k.get(a, 0) + 1

    per_arity: list[PlantedFractionResult] = []
    by_arity_mean: dict[int, float] = {}
    for a in sorted(by_arity_n):
        k = by_arity_k.get(a, 0)
        n = by_arity_n[a]
        post_mean = (k + a0) / (n + a0 + b0) if (n + a0 + b0) > 0 else float("nan")
        hdi_lo, hdi_hi = _beta_hdi(k + a0, n - k + b0)
        per_arity.append(
            PlantedFractionResult(
                arity=a, k_planted=k, n_runs=n,
                post_mean=float(post_mean), hdi=(float(hdi_lo), float(hdi_hi)),
                a0=float(a0), b0=float(b0),
            )
        )
        by_arity_mean[a] = float(post_mean)

    drops: bool | None
    if len(by_arity_mean) >= 2:
        ordered = [by_arity_mean[a] for a in sorted(by_arity_mean)]
        drops = all(ordered[i] >= ordered[i + 1] for i in range(len(ordered) - 1))
    else:
        drops = None

    return PlantedFractionTrend(
        per_arity=tuple(per_arity),
        by_arity_mean=by_arity_mean,
        drops_with_arity=drops,
    )


def _beta_hdi(alpha: float, beta: float, prob: float = 0.95) -> tuple[float, float]:
    """HDI of a Beta(alpha, beta) via its inverse CDF (scipy ``beta.ppf`` central interval); a np
    sampling fallback when scipy is absent. The Beta posterior is symmetric-enough that the central
    interval is the reported HDI (relocated verbatim from the deleted ``auxiliaries._beta_hdi``)."""
    try:
        from scipy.stats import beta as _beta

        lo = float(_beta.ppf((1 - prob) / 2, alpha, beta))
        hi = float(_beta.ppf(1 - (1 - prob) / 2, alpha, beta))
        return (lo, hi)
    except Exception:
        rng = np.random.default_rng(0)
        draws = rng.beta(alpha, beta, size=2000)
        lo = float(np.quantile(draws, (1 - prob) / 2))
        hi = float(np.quantile(draws, 1 - (1 - prob) / 2))
        return (lo, hi)
