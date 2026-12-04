"""In-numpy MCMC diagnostics: split-R-hat / bulk-ESS / WAIC (relocated verbatim; SEAMS §I).

Pure numpy — NO arviz dependency (the repo's mypy + no-new-dep bar). ``split_rhat`` and ``ess``
operate on a chain-grouped draw array ``(n_chains, n_samples)`` for ONE scalar parameter; ``waic``
operates on the model's pointwise log-likelihood ``(n_draws, n_obs)``.

CONVERGENCE CAVEAT discipline (the INTERP NULL = GREEN analogue): a non-converged fit is DATA ABOUT THE
FIT, not a crash. ``convergence_warning`` RECORDS (never raises) when a reported coordinate's
split-R-hat > ``rhat_max`` (default 1.01) or bulk-ESS < ``ess_min`` (default 400). The caller attaches
the string to its result's ``diagnostics_warning`` field.
"""
from __future__ import annotations

import numpy as np

RHAT_MAX_DEFAULT = 1.01
ESS_MIN_DEFAULT = 400.0


def split_rhat(chain_draws: np.ndarray) -> float:
    """Split-R-hat for ONE scalar parameter from ``(n_chains, n_samples)`` draws.

    Each chain is split in half so even a single chain yields a 2-chain diagnostic (the standard
    split-R-hat). Returns NaN when the within-chain variance is undefined (constant draws).
    """
    cd = np.asarray(chain_draws, dtype=np.float64)
    if cd.ndim != 2:
        raise ValueError(f"chain_draws must be 2-D (n_chains, n_samples), got ndim={cd.ndim}")
    n_chains, n_samples = cd.shape
    half = n_samples // 2
    if half < 2:
        return float("nan")

    a = cd[:, :half]
    b = cd[:, half : 2 * half]
    splits = np.concatenate([a, b], axis=0)  # (2*n_chains, half)
    m, n = splits.shape

    chain_means = splits.mean(axis=1)  # (m,)
    chain_vars = splits.var(axis=1, ddof=1)  # (m,)

    between = n * float(np.var(chain_means, ddof=1))  # B
    within = float(chain_vars.mean())  # W
    if not within > 0:
        return float("nan")

    var_hat = (n - 1) / n * within + between / n
    return float(np.sqrt(var_hat / within))


def ess(chain_draws: np.ndarray) -> float:
    """Bulk effective sample size for ONE scalar parameter from ``(n_chains, n_samples)`` draws.

    Split chains + the combined within/between autocorrelation (Vehtari et al.) summed via the Geyer
    initial-positive-sequence truncation. Returns the raw count when too few samples to estimate the
    autocorrelation or the chain is constant.
    """
    cd = np.asarray(chain_draws, dtype=np.float64)
    if cd.ndim != 2:
        raise ValueError(f"chain_draws must be 2-D (n_chains, n_samples), got ndim={cd.ndim}")
    n_chains, n_samples = cd.shape
    half = n_samples // 2
    if half < 4:
        return float(n_chains * n_samples)

    a = cd[:, :half]
    b = cd[:, half : 2 * half]
    splits = np.concatenate([a, b], axis=0)  # (m, n)
    m, n = splits.shape

    chain_means = splits.mean(axis=1)
    chain_vars = splits.var(axis=1, ddof=1)
    within = float(chain_vars.mean())
    if not within > 0:
        return float(m * n)
    between = n * float(np.var(chain_means, ddof=1))
    var_plus = (n - 1) / n * within + between / n

    acov_sum = np.zeros(n, dtype=np.float64)
    for c in range(m):
        xc = splits[c] - chain_means[c]
        f = np.fft.rfft(xc, n=2 * n)
        acov = np.fft.irfft(f * np.conjugate(f), n=2 * n)[:n].real / n
        acov_sum += acov
    mean_acov = acov_sum / m
    if mean_acov[0] <= 0:
        return float(m * n)

    rho = 1.0 - (within - mean_acov) / var_plus
    rho[0] = 1.0

    tau = 1.0
    t = 1
    while t + 1 < n:
        pair = float(rho[t] + rho[t + 1])
        if pair <= 0:
            break
        tau += 2.0 * pair
        t += 2
    return float(m * n) / tau if tau > 0 else float(m * n)


def waic(pointwise_loglik: np.ndarray) -> dict[str, float]:
    """WAIC from the model's pointwise log-likelihood ``(n_draws, n_obs)`` (in-numpy, no arviz).

    Returns ``{"waic", "lppd", "p_waic", "waic_se"}`` on the deviance scale (lower WAIC = better fit).
    ``lppd = sum_i log mean_s exp(ll[s,i])`` (log-sum-exp over draws); ``p_waic = sum_i var_s ll[s,i]``;
    ``waic = -2*(lppd - p_waic)``; ``waic_se`` is the across-obs SE of the pointwise WAIC contributions.
    """
    ll = np.asarray(pointwise_loglik, dtype=np.float64)
    if ll.ndim != 2:
        raise ValueError(f"pointwise_loglik must be 2-D (n_draws, n_obs), got ndim={ll.ndim}")
    n_draws, n_obs = ll.shape
    if n_draws < 1 or n_obs < 1:
        raise ValueError(f"pointwise_loglik must be non-empty, got shape={ll.shape}")

    # lppd_i = logsumexp_s ll[s,i] - log(n_draws)
    max_per_obs = ll.max(axis=0)
    lppd_i = max_per_obs + np.log(np.mean(np.exp(ll - max_per_obs), axis=0))  # (n_obs,)
    p_waic_i = ll.var(axis=0, ddof=1) if n_draws > 1 else np.zeros(n_obs)  # (n_obs,)

    elpd_i = lppd_i - p_waic_i  # pointwise expected log pointwise predictive density
    waic_i = -2.0 * elpd_i  # deviance-scale pointwise contributions
    waic_total = float(waic_i.sum())
    waic_se = float(np.sqrt(n_obs) * np.std(waic_i, ddof=1)) if n_obs > 1 else 0.0
    return {
        "waic": waic_total,
        "lppd": float(lppd_i.sum()),
        "p_waic": float(p_waic_i.sum()),
        "waic_se": waic_se,
    }


def convergence_warning(
    rhat: float,
    ess_value: float,
    *,
    rhat_max: float = RHAT_MAX_DEFAULT,
    ess_min: float = ESS_MIN_DEFAULT,
) -> str:
    """RECORD (never raise) a convergence caveat string; "" when the fit is clean.

    A NaN R-hat (constant draws) is treated as a caveat, never a pass. Mirrors INTERP NULL = GREEN: a
    degenerate diagnostic is recorded as data about the fit, not a failure.
    """
    parts: list[str] = []
    if not (rhat == rhat) or rhat > rhat_max:  # NaN-or-above
        parts.append(f"split_rhat={rhat:.4f} > {rhat_max}")
    if ess_value < ess_min:
        parts.append(f"ess={ess_value:.1f} < {ess_min}")
    return "; ".join(parts)
