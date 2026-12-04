"""The typed numpyro/jax seam (relocated from experiment_loop/infer/bayes_wrap.py; SEAMS §I).

This is the ONLY module in ``analysis/estimates`` where ``Any`` from the untyped ``numpyro``/``jax``
libraries is allowed to enter. ``model.py`` builds PURE numpyro models (plain functions of sample
sites) and the design matrices; ``fit_nuts`` here runs the NUTS sampler, optionally applies NON-CENTERED
reparameterization for any named location-scale block, pulls the draws back into plain ``numpy`` arrays,
and computes split-R-hat / ESS in-numpy (NO arviz dependency).

The rest of ``estimates/`` sees only the typed :class:`Posterior` facade — flat parameter name →
``numpy`` array of draws, plus diagnostics + provenance. The ROPE algebra lives in ``rope.py`` and is
consumed by the report layer, not here (the ROPE convenience methods the legacy ``Posterior`` carried
are STRIPPED — the J=1 ``FitResult`` in ``model.py`` supersedes them).

``numpyro``/``jax`` are imported LAZILY inside ``fit_nuts``'s body (never at module load) so a bare
``import analysis.estimates`` pulls in no heavy dependency (SEAMS §I guard (c)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class NutsSettings:
    """MCMC settings (SEAMS §C/§K5 pinned defaults; the ONE NutsSettings type).

    ``EstimateConfig.nuts`` IS this type. ``fit_nuts`` maps the fields to numpyro's
    ``num_warmup``/``num_samples``/``num_chains``/``target_accept_prob`` at the sampler call site.
    """

    warmup: int = 1000
    draws: int = 1000
    chains: int = 2
    seed: int = 0
    target_accept: float = 0.9


@dataclass(frozen=True)
class Posterior:
    """A typed facade over the numpyro MCMC result. The ONLY object the rest of estimates/ sees.

    ``draws`` maps a flat parameter name -> a numpy array of posterior draws,
    shape ``(n_draws, *param_event_shape)``. ``diagnostics`` carries split-R-hat / ESS
    per parameter (recorded, never asserted). ``provenance`` carries any per-fit metadata
    the caller stamps (the relocated facade keeps ONLY draws/diagnostics/provenance — the
    legacy ROPE/slope convenience methods are gone, superseded by model.FitResult).
    """

    draws: dict[str, np.ndarray]
    diagnostics: dict[str, np.ndarray]
    provenance: dict[str, object]


def _split_rhat(chain_draws: np.ndarray) -> np.ndarray:
    """Split-R-hat per scalar parameter, in-numpy (no arviz).

    ``chain_draws`` is ``(n_chains, n_samples, *event_shape)``. Each chain is split in half so a
    single chain still yields a 2-chain diagnostic (the standard split-R-hat). Returns an array of
    R-hat with the parameter event shape. NaN where the variance is undefined (constant draws).
    """
    n_chains, n_samples = chain_draws.shape[0], chain_draws.shape[1]
    event_shape = chain_draws.shape[2:]
    half = n_samples // 2
    if half < 2:
        return np.full(event_shape, np.nan, dtype=np.float64)

    # Split each chain into two halves -> 2*n_chains pseudo-chains of length `half`.
    a = chain_draws[:, :half, ...]
    b = chain_draws[:, half : 2 * half, ...]
    splits = np.concatenate([a, b], axis=0)  # (2*n_chains, half, *event)

    m = splits.shape[0]  # number of (split) chains
    n = half  # samples per split chain

    chain_means = splits.mean(axis=1)  # (m, *event)
    chain_vars = splits.var(axis=1, ddof=1)  # (m, *event)

    between = n * np.var(chain_means, axis=0, ddof=1)  # B
    within = chain_vars.mean(axis=0)  # W

    var_hat = (n - 1) / n * within + between / n
    with np.errstate(invalid="ignore", divide="ignore"):
        rhat = np.sqrt(var_hat / within)
    rhat = np.where(within > 0, rhat, np.nan)
    return np.asarray(rhat, dtype=np.float64)


def _ess_bulk(chain_draws: np.ndarray) -> np.ndarray:
    """Bulk effective sample size per scalar parameter, in-numpy (no arviz).

    A standard multi-chain ESS from the combined within/between autocorrelation estimate. The
    chains are split (as for R-hat) and the autocorrelation is summed via the Geyer initial-positive
    sequence truncation. Returns an array with the parameter event shape.
    """
    n_chains, n_samples = chain_draws.shape[0], chain_draws.shape[1]
    half = n_samples // 2
    if half < 4:
        # Too few samples for a meaningful autocorrelation estimate; report the raw count.
        return np.full(chain_draws.shape[2:], float(n_chains * n_samples), dtype=np.float64)

    a = chain_draws[:, :half, ...]
    b = chain_draws[:, half : 2 * half, ...]
    splits = np.concatenate([a, b], axis=0)  # (m, n, *event)
    m, n = splits.shape[0], splits.shape[1]
    event_shape = splits.shape[2:]

    # Flatten event dims to iterate scalar params.
    flat = splits.reshape(m, n, -1)  # (m, n, P)
    n_params = flat.shape[2]
    ess = np.empty(n_params, dtype=np.float64)

    for p in range(n_params):
        x = flat[:, :, p]  # (m, n)
        chain_means = x.mean(axis=1)
        chain_vars = x.var(axis=1, ddof=1)
        within = float(chain_vars.mean())
        if not within > 0:
            ess[p] = float(m * n)
            continue
        between = n * np.var(chain_means, ddof=1)
        var_plus = (n - 1) / n * within + between / n

        # Mean (unnormalized) autocovariance across chains via FFT per chain.
        acov_sum = np.zeros(n, dtype=np.float64)
        for c in range(m):
            xc = x[c] - chain_means[c]
            f = np.fft.rfft(xc, n=2 * n)
            acov = np.fft.irfft(f * np.conjugate(f), n=2 * n)[:n].real / n
            acov_sum += acov
        mean_acov = acov_sum / m  # (n,)
        if mean_acov[0] <= 0:
            ess[p] = float(m * n)
            continue
        # Combined (within + between) autocorrelation estimate (Vehtari et al.).
        rho = 1.0 - (within - mean_acov) / var_plus
        rho[0] = 1.0

        # Geyer initial-positive sequence: sum paired correlations while positive.
        tau = 1.0
        t = 1
        while t + 1 < n:
            pair = rho[t] + rho[t + 1]
            if pair <= 0:
                break
            tau += 2.0 * pair
            t += 2
        ess[p] = float(m * n) / tau if tau > 0 else float(m * n)

    return ess.reshape(event_shape)


def fit_nuts(
    model: Callable[..., None],
    data: dict[str, Any],
    settings: NutsSettings,
    *,
    noncentered_sites: tuple[str, ...] = (),
) -> Posterior:
    """Run numpyro NUTS on ``model(**data)`` and return the typed ``Posterior``.

    Applies NON-CENTERED reparameterization for every named location-scale block via numpyro
    ``LocScaleReparam`` handlers (a centered nested-slope funnel silently fails to mix). Computes
    split-R-hat / ESS in-numpy (NO arviz dep). Confines all numpyro/jax ``Any`` here (imported lazily).

    ``noncentered_sites`` names the location-scale sample sites to reparameterize; a site absent from
    the model is simply not present and the reparam handler ignores it. The J=1 base model is called
    with ``noncentered_sites=()`` (flat priors, no funnel); the RQ4 W-interaction body passes its
    ``beta_int ~ Normal(0, omega)`` funnel site.
    """
    import jax  # local import: keeps the jax/numpyro Any confined to this seam
    import numpyro
    from numpyro.handlers import reparam
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.reparam import LocScaleReparam

    numpyro.set_host_device_count(max(1, int(settings.chains)))

    reparam_config: dict[str, Any] = {name: LocScaleReparam(0) for name in noncentered_sites}
    reparametrized = reparam(model, config=reparam_config)

    kernel = NUTS(reparametrized, target_accept_prob=float(settings.target_accept))
    mcmc = MCMC(
        kernel,
        num_warmup=int(settings.warmup),
        num_samples=int(settings.draws),
        num_chains=int(settings.chains),
        progress_bar=False,
        chain_method="sequential",
    )
    rng_key = jax.random.PRNGKey(int(settings.seed))
    mcmc.run(rng_key, **data)

    # Flat draws (n_draws, *event) for the public facade.
    flat_samples: dict[str, Any] = mcmc.get_samples(group_by_chain=False)
    # Chain-grouped draws (n_chains, n_samples, *event) for the in-numpy diagnostics.
    chain_samples: dict[str, Any] = mcmc.get_samples(group_by_chain=True)

    draws: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in flat_samples.items()}
    diagnostics: dict[str, np.ndarray] = {}
    for name, v in chain_samples.items():
        cd = np.asarray(v)
        diagnostics[f"{name}__rhat"] = _split_rhat(cd)
        diagnostics[f"{name}__ess"] = _ess_bulk(cd)

    return Posterior(draws=draws, diagnostics=diagnostics, provenance={})
