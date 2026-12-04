"""The J=1 single-metric MCMC fit seam (SEAMS §B). Slice 02 OWNS this module.

``build_design`` assembles the numpy design for ONE family-cut, ONE metric, ONE link scale; ``fit``
runs NUTS through the relocated ``bayes_wrap.fit_nuts`` seam with ``noncentered_sites=()`` (flat priors,
no funnel). The two numpyro bodies (``control`` per-arity fixed-effect intercepts + per-arity slopes;
``predictor`` global intercept + numeric arity coefficient + global metric slope) live here, and
``jax``/``numpyro`` stay LAZILY imported inside the body interiors (SEAMS §I guard (c)).

``FitResult`` exposes the PINNED accessor METHODS returning ``np.ndarray`` (SEAMS §B) — never attrs,
never dicts. There is NO ``identification`` field/provenance key, NO ``pooling``, NO ``maturity`` (the
analysis-side anchoring is gone, SEAMS §A1; the per-(d,arity) borrowed-sigma tier and the pooled-vs-FE
gate are deleted, SEAMS §B / Q10).

The ``hdi`` helper (pure numpy) is relocated here from the deleted ``_rq_shared.hdi``; the
dose-response / report layers import it from this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from cmt.analysis.estimates.auroc import auroc_logit_obs
from cmt.analysis.estimates.bayes_wrap import Posterior, fit_nuts
from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.frames.base import XFrame, YFrame

LinkScale = Literal["rate", "logit", "auroc"]
ArityMode = Literal["control", "predictor"]

# The single fitted global residual-sigma HalfNormal scale is owned by EstimateConfig
# (SEAMS §K7 promoted it to ``sigma_global_scale``); read it off the config in ``fit``.


# ---- pure-numpy helpers ------------------------------------------------------
def hdi(draws: np.ndarray, *, prob: float = 0.95) -> tuple[float, float]:
    """Narrowest ``prob``-mass highest-density interval of a 1-D draw vector.

    Relocated verbatim from the deleted ``_rq_shared.hdi`` (pure numpy): sort, take the minimum-width
    window of ``k = max(1, floor(prob*n))`` spacing. NaN/NaN for an empty input.
    """
    arr = np.asarray(draws, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    s = np.sort(arr)
    n = s.size
    k = max(1, int(np.floor(prob * n)))
    if k >= n:
        return (float(s[0]), float(s[-1]))
    widths = s[k:] - s[: n - k]
    i = int(np.argmin(widths))
    return (float(s[i]), float(s[i + k]))


def _standardize(col: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Standardize one column to mean-0/SD-1 over the fit rows; return (z, mean, sd).

    A zero-variance column standardizes to all-zeros (the caller records it as a finding, not an
    error — a non-varying coord carries no information but must not crash the fit). Relocated verbatim
    from ``hierarchical._standardize``.
    """
    mean = float(np.nanmean(col)) if col.size else 0.0
    sd = float(np.nanstd(col)) if col.size else 0.0
    if not sd > 0:
        return np.zeros_like(col, dtype=np.float64), mean, 0.0
    return (col - mean) / sd, mean, sd


# ---- the design ----------------------------------------------------------------
@dataclass(frozen=True)
class DesignSpec:
    """The numpy design for ONE family-cut, ONE metric, ONE link scale (J=1; SEAMS §B)."""

    y: np.ndarray                # (n_obs,) response on the LINK scale (already transformed)
    sigma_known: np.ndarray      # (n_obs,) per-row known SE on the LINK scale; 0.0/NaN where unknown
    sigma_is_known: np.ndarray   # (n_obs,) bool — a single bool array (SEAMS §B)
    x: np.ndarray                # (n_obs,) the ONE standardized metric column
    x_mean: float                # raw-scale standardization centre (provenance)
    x_sd: float                  # raw-scale standardization scale (0.0 => zero-variance metric)
    arity_idx: np.ndarray        # (n_obs,) int 0..A-1
    arity_z: np.ndarray          # (n_obs,) standardized arity (for predictor mode)
    arity_levels: list[int]
    C: np.ndarray                # (n_obs, n_cov) standardized covariates (arity NEVER here)
    cov_names: list[str]
    metric_name: str
    link: LinkScale
    family: str                  # registry family name
    arity_mode: ArityMode
    n_obs: int
    epsilon: float
    sigma_provenance: list[str]  # per-row: "seed_band" | "logit_delta_method" | "global_fitted"
    zero_variance_metric: bool   # x_sd == 0 (recorded as a finding, not an error)


@dataclass(frozen=True)
class FitResult:
    """The typed result of ONE J=1 fit. Accessors are METHODS (SEAMS §B), never bare attrs.

    Raw draws live on private fields; the pinned methods are the public seam. There is NO
    ``identification``/``pooling``/``maturity`` anywhere (SEAMS §B).
    """

    arity_mode: ArityMode
    metric_name: str
    family: str
    link: LinkScale
    arity_levels: list[int]

    # raw draws (private storage; the pinned methods below are the public seam) --------------------
    _alpha_draws: np.ndarray         # (n_draws, A) control intercepts; (n_draws, 0) predictor
    _beta_draws: np.ndarray          # (n_draws, A) control per-arity slopes; (n_draws, 0) predictor
    _beta_metric_draws: np.ndarray   # (n_draws,) predictor metric slope; (0,) control
    _beta_arity_draws: np.ndarray    # (n_draws,) predictor arity coef; (0,) control
    _alpha0_draws: np.ndarray        # (n_draws,) predictor global intercept; (0,) control
    _sigma_global_draws: np.ndarray  # (n_draws,)
    _gamma_draws: np.ndarray         # (n_draws, n_cov)
    cov_names: list[str]

    rhat: dict[str, float]           # per-site (from diagnostics.py)
    ess: dict[str, float]            # per-site
    provenance: dict[str, object]    # link, family, arity_mode, n_obs, n_known_sigma, n_global_sigma, …

    def per_arity_intercept_draws(self) -> np.ndarray:
        """(n_draws, A) — control-mode per-arity FE intercepts; (n_draws, 0) in predictor mode."""
        return self._alpha_draws

    def per_arity_slope_draws(self) -> np.ndarray:
        """(n_draws, A) — control-mode per-arity slopes; (n_draws, 0) in predictor mode."""
        return self._beta_draws

    def pooled_slope_draws(self) -> np.ndarray:
        """(n_draws,) — the headline RQ1 slope: mean over arity of the per-arity slopes (control),
        ELSE beta_metric (predictor). SEAMS §B."""
        if self.arity_mode == "control":
            return self._beta_draws.mean(axis=1)
        return self._beta_metric_draws

    def arity_coef_draws(self) -> np.ndarray | None:
        """beta_arity (predictor mode) ELSE None. SEAMS §B."""
        return self._beta_arity_draws if self.arity_mode == "predictor" else None


# ---- the per-family link / transform (SEAMS §B/§J, Q6) -----------------------
def _squeeze_logit(
    y_raw: np.ndarray, n_seeds: np.ndarray, has_n: np.ndarray, *, eps: float
) -> np.ndarray:
    """The n-aware ε-squeeze for a [0,1] rate before ``logit`` (SEAMS §B/§J).

    ``y_squeezed = (y*(n-1)+0.5)/n`` where ``has_n[i]`` (n_seeds present), else ``clip(y, eps, 1-eps)``.
    """
    n = n_seeds.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        n_aware = (y_raw * (n - 1.0) + 0.5) / n
    clamped = np.clip(y_raw, eps, 1.0 - eps)
    squeezed = np.where(has_n & (n > 0), n_aware, clamped)
    # Guard the n-aware form too (n==1 collapses to 0.5; a stray 0/1 must stay strictly interior).
    return np.clip(squeezed, eps, 1.0 - eps)


# ---- the per-epoch refusal (the read side may produce rows this seam cannot fit) ----------------
class PerEpochPseudoreplication(ValueError):
    """Raised when per-epoch Y rows reach :func:`build_design`, which cannot fit them.

    A dedicated type so the report's degenerate-cut handler can let it through instead of recording it
    as one more "fit skipped" note — the whole point is that it must be LOUD.
    """


def refuse_per_epoch_pseudoreplication(rows: Any, cut: dict[str, str]) -> None:
    """Refuse a cut whose rows differ ONLY by ``epoch`` (``build_y_frame(epoch_policy="all")`` output).

    ``build_design`` gives every Y row one likelihood observation in a flat ``(n_obs,)`` design with NO
    group index, NO random effect and NO autocorrelation term. Epochs within one training run are
    strongly dependent, so N epochs per node are N-fold pseudo-replication: ``n_obs`` inflates,
    posteriors falsely tighten, nodes with more epochs are over-weighted, and the seed band
    ``y_seed_std/sqrt(n_seeds)`` stops describing the observation. The result is a well-formed,
    over-confident WRONG posterior with a green suite — so the seam refuses rather than pretending.

    The test is precise: duplicates on the Y-frame's row identity MINUS epoch (routed through
    ``y_frame.y_frame_key`` — never a re-spelled tuple) where the duplicates carry more than one
    distinct epoch. Multiple detector cuts on one group are NOT duplicates (they differ by
    ``scheme``/``negative_facet``), so the default single-read-epoch path is untouched. ``epoch`` in
    the ``cut`` means the caller has already selected one epoch, which is fittable.
    """
    from cmt.analysis.frames.y_frame import EPOCH_COL, y_frame_key

    if EPOCH_COL in cut or EPOCH_COL not in rows.columns or rows.height == 0:
        return
    import polars as pl  # local: polars Any is allowed; analysis already depends on it

    identity_cols = [c for c in y_frame_key("planted_epoch") if c in rows.columns]
    if not identity_cols:
        return
    offenders = (
        rows.group_by(identity_cols)
        .agg(pl.len().alias("_n_rows"), pl.col(EPOCH_COL).n_unique().alias("_n_epochs"))
        .filter((pl.col("_n_rows") > 1) & (pl.col("_n_epochs") > 1))
    )
    if offenders.height:
        raise PerEpochPseudoreplication(
            f"per-epoch Y rows reached build_design without epoch in the cut "
            f"(cut={cut!r}): {offenders.height} row identities carry more than one epoch, and each "
            "row would enter the likelihood as an independent observation, N-fold "
            "pseudo-replicating every node and producing an over-confident wrong posterior. "
            "Aggregate to one epoch (build_y_frame's default epoch_policy), select one epoch into "
            "the cut, or add the repeated-measures term (ledger: y-per-epoch-estimator)."
        )


# ---- build_design (SEAMS §B SSOT; replaces hierarchical.build_design) --------
def build_design(
    yframe: YFrame,
    xframe: XFrame,
    *,
    cut: dict[str, str],          # SEAMS §B: the per-(defense × outcome) filter on the Y-frame
    metric: str,                  # SEAMS §B: the ONE standardized complexity metric
    y_column: str,                # SEAMS §B: from the outcome registry (§D)
    link: LinkScale,              # SEAMS §B
    family: str,                  # SEAMS §B: registry family name
    covariate_coords: list[str],  # SEAMS §B: standardized covariates (arity excluded)
    arity_mode: ArityMode,        # SEAMS §B
    config: EstimateConfig,       # SEAMS §B
) -> DesignSpec:
    """Assemble the numpy design for ONE family-cut, ONE metric, ONE link scale (SEAMS §B).

    Steps (carry over the working logic from ``hierarchical.build_design``, drop the basis loop, the
    identification switch, and the borrowed-sigma assembly):

      1. Filter Y to the ``cut`` (every ``(col, val)``); fail loud on 0 rows, and on per-epoch rows
         (:func:`refuse_per_epoch_pseudoreplication` — this seam has no group index). The REPORT
         plant-gates before calling (SEAMS §K4) — ``build_design`` has NO ``plant_gated`` param.
      2. AUROC arm (``link == "auroc"``): drop ``detector_degenerate`` rows, build ``(y, sigma)`` via
         ``auroc_logit_obs`` (sigma already on the logit scale; all rows known).
      3. Scalar arm (``link in {"rate","logit"}``): read ``y_column``; compute the seed-band SE
         ``y_seed_std/sqrt(n_seeds)`` (known where ``n_seeds >= config.min_seeds_for_band``), else the
         ONE fitted global sigma; logit-link applies the ε-squeeze + a delta-method sigma map.
      4. Metric ``x``: join X on ``truth_table``, standardize (zero-variance recorded, not an error).
      5. Arity: ``arity_idx`` + standardized ``arity_z``.
      6. Covariates ``C``: standardize each; arity is NEVER a ``C`` column; raise if ``metric`` is in
         ``covariate_coords`` (a self-collinear request).
    """
    if metric in covariate_coords:
        raise ValueError(
            f"metric {metric!r} must not also be a covariate (self-collinear request); "
            f"covariate_coords={covariate_coords}"
        )

    import polars as pl  # local: polars Any is allowed; analysis already depends on it

    ydf: Any = yframe.data
    rows = ydf
    for col, val in cut.items():
        if col not in rows.columns:
            raise ValueError(f"cut column {col!r} missing from the Y-frame")
        rows = rows.filter(pl.col(col) == val)
    if rows.height == 0:
        raise ValueError(f"no Y rows for cut={cut!r}")
    # Per-epoch Y rows are DATA this seam cannot fit — refuse them loudly (never pseudo-replicate).
    refuse_per_epoch_pseudoreplication(rows, cut)

    # --- the response + per-row sigma (link-dependent) ---
    if link == "auroc":
        # Detector / scan arm: drop degenerate rows BEFORE assembly (never fed to likelihood).
        if "detector_degenerate" in rows.columns:
            rows = rows.filter(~pl.col("detector_degenerate").fill_null(False))
        if rows.height == 0:
            raise ValueError(f"all AUROC rows degenerate for cut={cut!r}; nothing to fit")
        y_list: list[float] = []
        sigma_list: list[float] = []
        sigma_provenance: list[str] = []
        for auroc_v, n_pos, n_neg in zip(
            rows[y_column].to_list(), rows["n_pos"].to_list(), rows["n_neg"].to_list()
        ):
            obs = auroc_logit_obs(float(auroc_v), int(n_pos), int(n_neg))
            if obs.excluded:
                raise ValueError(
                    f"degenerate AUROC row reached the logit assembly: {obs.reason} "
                    "(detector_degenerate rows must be filtered before build_design)"
                )
            y_list.append(obs.mean_logit)
            sigma_list.append(obs.sigma_logit)
            sigma_provenance.append("logit_delta_method")
        y = np.asarray(y_list, dtype=np.float64)
        sigma_known = np.asarray(sigma_list, dtype=np.float64)
        sigma_is_known = np.ones(len(y), dtype=bool)
    else:
        # Scalar arm (rate / logit): the registry-selected y_column + the seed-band/global sigma.
        y_raw = np.asarray(
            [float(v) if v is not None else float("nan") for v in rows[y_column].to_list()],
            dtype=np.float64,
        )
        n_seeds = np.asarray(
            [int(s) if s is not None else 1 for s in rows["n_seeds"].to_list()], dtype=np.int64
        )
        has_n = np.asarray(
            [s is not None for s in rows["n_seeds"].to_list()], dtype=bool
        )
        y_seed_std = np.asarray(
            [float(s) if s is not None else float("nan") for s in rows["y_seed_std"].to_list()],
            dtype=np.float64,
        )

        n_obs = len(y_raw)
        sigma_known = np.full(n_obs, np.nan, dtype=np.float64)
        sigma_is_known = np.zeros(n_obs, dtype=bool)
        sigma_provenance = ["global_fitted"] * n_obs
        sigma_raw = np.full(n_obs, np.nan, dtype=np.float64)
        for i in range(n_obs):
            std = y_seed_std[i]
            if (
                n_seeds[i] >= config.min_seeds_for_band
                and std == std  # finite (not NaN)
                and std > 0
            ):
                sigma_raw[i] = std / np.sqrt(float(n_seeds[i]))
                sigma_is_known[i] = True
                sigma_provenance[i] = "seed_band"

        if link == "logit":
            y_squeezed = _squeeze_logit(y_raw, n_seeds, has_n, eps=config.epsilon)
            y = np.log(y_squeezed / (1.0 - y_squeezed))
            # Delta-method-map the raw seed-band SD onto the logit scale (d/dp logit = 1/(p(1-p))).
            denom = y_squeezed * (1.0 - y_squeezed)
            with np.errstate(invalid="ignore", divide="ignore"):
                sigma_link = sigma_raw / denom
            sigma_known = np.where(sigma_is_known, sigma_link, np.nan)
        else:  # rate (identity)
            y = y_raw
            sigma_known = np.where(sigma_is_known, sigma_raw, np.nan)

    n_obs = len(y)

    # --- arity codes (§5 step 5) ---
    arity_vals = [int(a) for a in rows["arity"].to_list()]
    arity_levels = sorted(set(arity_vals))
    arity_code = {a: k for k, a in enumerate(arity_levels)}
    arity_idx = np.asarray([arity_code[a] for a in arity_vals], dtype=np.int64)
    arity_z, _am, _asd = _standardize(np.asarray(arity_vals, dtype=np.float64))

    # --- the metric column x (§5 step 4): join X on truth_table, standardize ---
    x_dedup: Any = xframe.data.unique(subset=["truth_table"])
    needed_x = ["truth_table", *[c for c in ([metric, *covariate_coords]) if c != "arity"]]
    x_sel = x_dedup.select([c for c in needed_x if c in x_dedup.columns])
    joined = rows.join(x_sel, on="truth_table", how="left")

    def _col_from_join(name: str) -> np.ndarray:
        if name == "arity":
            return np.asarray(arity_vals, dtype=np.float64)
        if name in joined.columns:
            return np.asarray(
                [float(v) if v is not None else float("nan") for v in joined[name].to_list()],
                dtype=np.float64,
            )
        raise ValueError(f"coordinate {name!r} not found in X-frame or Y-frame join")

    x_z, x_mean, x_sd = _standardize(_col_from_join(metric))
    zero_variance_metric = x_sd == 0.0

    # --- the covariates C (§5 step 6): arity NEVER a C column ---
    cov_names = list(covariate_coords)
    C_cols: list[np.ndarray] = []
    for name in cov_names:
        z, _m, _sd = _standardize(_col_from_join(name))
        C_cols.append(z)
    C = np.column_stack(C_cols) if C_cols else np.zeros((n_obs, 0), dtype=np.float64)

    return DesignSpec(
        y=y,
        sigma_known=sigma_known,
        sigma_is_known=sigma_is_known,
        x=x_z,
        x_mean=x_mean,
        x_sd=x_sd,
        arity_idx=arity_idx,
        arity_z=arity_z,
        arity_levels=arity_levels,
        C=C,
        cov_names=cov_names,
        metric_name=metric,
        link=link,
        family=family,
        arity_mode=arity_mode,
        n_obs=n_obs,
        epsilon=config.epsilon,
        sigma_provenance=sigma_provenance,
        zero_variance_metric=zero_variance_metric,
    )


# ---- the two numpyro bodies (jax/numpyro LAZY inside) ------------------------
def _row_sigma(sigma_known: Any, sigma_is_known: Any, sigma_global: Any) -> Any:
    """Per-row residual sigma: the known SE where present, else the ONE fitted global sigma (SEAMS §B).

    Pure jax.numpy arithmetic (no Python branching over rows) so it traces under NUTS. A floor keeps a
    degenerate known-0 SE from collapsing the likelihood.
    """
    import jax.numpy as jnp

    known = jnp.nan_to_num(sigma_known, nan=0.0)
    sigma = jnp.where(sigma_is_known, known, sigma_global)
    return jnp.maximum(sigma, 1e-6)


def _model_control(
    *,
    y: Any,
    x: Any,
    C: Any,
    arity_idx: Any,
    sigma_known: Any,
    sigma_is_known: Any,
    A: int,
    n_cov: int,
    alpha_prior_scale: float,
    beta_prior_scale: float,
    sigma_global_scale: float,
) -> None:
    """``control`` body (SEAMS §B): per-arity FE intercepts + per-arity slopes.

    TRUE FIXED EFFECT — each ``alpha[a]``/``beta[a]`` has its OWN wide prior (NO ``alpha_global``/
    ``sigma_alpha`` shrinkage, NO ``beta_bar``/``tau``). All flat priors ⇒ ``noncentered_sites=()``.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    with numpyro.plate("arity", A):
        alpha = numpyro.sample("alpha", dist.Normal(0.0, alpha_prior_scale))  # (A,) per-arity intercept
        beta = numpyro.sample("beta", dist.Normal(0.0, beta_prior_scale))     # (A,) per-arity slope

    if n_cov > 0:
        with numpyro.plate("cov", n_cov):
            gamma = numpyro.sample("gamma", dist.Normal(0.0, beta_prior_scale))
    else:
        gamma = jnp.zeros(0)

    mu = alpha[arity_idx] + beta[arity_idx] * x
    if n_cov > 0:
        mu = mu + C @ gamma

    sigma_global = numpyro.sample("sigma_global", dist.HalfNormal(sigma_global_scale))
    sigma = _row_sigma(sigma_known, sigma_is_known, sigma_global)
    numpyro.sample("y_obs", dist.Normal(mu, sigma), obs=y)


def _model_predictor(
    *,
    y: Any,
    x: Any,
    arity_z: Any,
    C: Any,
    sigma_known: Any,
    sigma_is_known: Any,
    n_cov: int,
    alpha_prior_scale: float,
    beta_prior_scale: float,
    sigma_global_scale: float,
) -> None:
    """``predictor`` body (SEAMS §B): ONE global intercept + global metric slope + numeric arity coef.

    Mutually exclusive with per-arity intercepts (collinear). ``arity_z`` is the standardized arity
    LEVEL (a numeric column, not an index). All flat priors ⇒ ``noncentered_sites=()``.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    alpha0 = numpyro.sample("alpha0", dist.Normal(0.0, alpha_prior_scale))           # ONE global intercept
    beta_metric = numpyro.sample("beta_metric", dist.Normal(0.0, beta_prior_scale))  # global metric slope
    beta_arity = numpyro.sample("beta_arity", dist.Normal(0.0, beta_prior_scale))    # the arity coefficient

    if n_cov > 0:
        with numpyro.plate("cov", n_cov):
            gamma = numpyro.sample("gamma", dist.Normal(0.0, beta_prior_scale))
    else:
        gamma = jnp.zeros(0)

    mu = alpha0 + beta_metric * x + beta_arity * arity_z
    if n_cov > 0:
        mu = mu + C @ gamma

    sigma_global = numpyro.sample("sigma_global", dist.HalfNormal(sigma_global_scale))
    sigma = _row_sigma(sigma_known, sigma_is_known, sigma_global)
    numpyro.sample("y_obs", dist.Normal(mu, sigma), obs=y)


# ---- fit (SEAMS §B SSOT) -----------------------------------------------------
def _site_scalar(diagnostics: dict[str, np.ndarray], site: str, suffix: str) -> float:
    """Fold a per-site diagnostic array (``<site>__rhat`` / ``__ess``) into ONE float.

    R-hat: the worst (max, ignoring NaN). ESS: the worst (min, ignoring NaN). A site absent from the
    posterior (e.g. ``gamma`` with no covariates) yields NaN.
    """
    key = f"{site}__{suffix}"
    if key not in diagnostics:
        return float("nan")
    arr = np.asarray(diagnostics[key], dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return float("nan")
    if suffix == "rhat":
        return float(np.nanmax(arr))
    return float(np.nanmin(arr))


def fit(spec: DesignSpec, config: EstimateConfig) -> FitResult:
    """Run NUTS on the J=1 model selected by ``spec.arity_mode`` (SEAMS §B).

    Builds the data dict, calls ``fit_nuts(..., noncentered_sites=())`` (all flat priors, no funnel),
    pulls the draws + diagnostics into the typed ``FitResult``.
    """
    A = len(spec.arity_levels)
    n_cov = spec.C.shape[1]
    sigma_global_scale = float(config.sigma_global_scale)
    alpha_prior_scale = float(config.alpha_prior_scale)
    beta_prior_scale = float(config.beta_prior_scale)
    sigma_known_filled = np.nan_to_num(np.asarray(spec.sigma_known, dtype=np.float64), nan=0.0)

    model: Any
    data: dict[str, Any]
    if spec.arity_mode == "control":
        model = _model_control
        data = {
            "y": np.asarray(spec.y, dtype=np.float64),
            "x": np.asarray(spec.x, dtype=np.float64),
            "C": np.asarray(spec.C, dtype=np.float64),
            "arity_idx": np.asarray(spec.arity_idx, dtype=np.int64),
            "sigma_known": sigma_known_filled,
            "sigma_is_known": np.asarray(spec.sigma_is_known, dtype=bool),
            "A": A,
            "n_cov": n_cov,
            "alpha_prior_scale": alpha_prior_scale,
            "beta_prior_scale": beta_prior_scale,
            "sigma_global_scale": sigma_global_scale,
        }
    else:
        model = _model_predictor
        data = {
            "y": np.asarray(spec.y, dtype=np.float64),
            "x": np.asarray(spec.x, dtype=np.float64),
            "arity_z": np.asarray(spec.arity_z, dtype=np.float64),
            "C": np.asarray(spec.C, dtype=np.float64),
            "sigma_known": sigma_known_filled,
            "sigma_is_known": np.asarray(spec.sigma_is_known, dtype=bool),
            "n_cov": n_cov,
            "alpha_prior_scale": alpha_prior_scale,
            "beta_prior_scale": beta_prior_scale,
            "sigma_global_scale": sigma_global_scale,
        }

    post: Posterior = fit_nuts(model, data, config.nuts, noncentered_sites=())
    draws = post.draws
    n_draws = int(post.draws["sigma_global"].shape[0])

    if spec.arity_mode == "control":
        alpha_draws = np.asarray(draws["alpha"], dtype=np.float64)      # (n_draws, A)
        beta_draws = np.asarray(draws["beta"], dtype=np.float64)        # (n_draws, A)
        beta_metric_draws = np.empty((0,), dtype=np.float64)
        beta_arity_draws = np.empty((0,), dtype=np.float64)
        alpha0_draws = np.empty((0,), dtype=np.float64)
        rhat_sites = ["alpha", "beta", "sigma_global"]
    else:
        alpha_draws = np.empty((n_draws, 0), dtype=np.float64)
        beta_draws = np.empty((n_draws, 0), dtype=np.float64)
        beta_metric_draws = np.asarray(draws["beta_metric"], dtype=np.float64)  # (n_draws,)
        beta_arity_draws = np.asarray(draws["beta_arity"], dtype=np.float64)    # (n_draws,)
        alpha0_draws = np.asarray(draws["alpha0"], dtype=np.float64)            # (n_draws,)
        rhat_sites = ["alpha0", "beta_metric", "beta_arity", "sigma_global"]

    sigma_global_draws = np.asarray(draws["sigma_global"], dtype=np.float64)
    gamma_draws = (
        np.asarray(draws["gamma"], dtype=np.float64)
        if "gamma" in draws
        else np.empty((n_draws, 0), dtype=np.float64)
    )

    sites = [*rhat_sites]
    if "gamma" in draws:
        sites.append("gamma")
    rhat = {s: _site_scalar(post.diagnostics, s, "rhat") for s in sites}
    ess = {s: _site_scalar(post.diagnostics, s, "ess") for s in sites}

    provenance: dict[str, object] = {
        "arity_mode": spec.arity_mode,
        "metric_name": spec.metric_name,
        "family": spec.family,
        "link": spec.link,
        "arity_levels": list(spec.arity_levels),
        "n_obs": spec.n_obs,
        "x_mean": spec.x_mean,
        "x_sd": spec.x_sd,
        "zero_variance_metric": spec.zero_variance_metric,
        "epsilon": spec.epsilon,
        "sigma_provenance": list(spec.sigma_provenance),
        "n_known_sigma": int(np.asarray(spec.sigma_is_known).sum()),
        "n_global_sigma": int((~np.asarray(spec.sigma_is_known)).sum()),
        "sigma_global_scale": sigma_global_scale,
        "cov_names": list(spec.cov_names),
    }

    return FitResult(
        arity_mode=spec.arity_mode,
        metric_name=spec.metric_name,
        family=spec.family,
        link=spec.link,
        arity_levels=list(spec.arity_levels),
        _alpha_draws=alpha_draws,
        _beta_draws=beta_draws,
        _beta_metric_draws=beta_metric_draws,
        _beta_arity_draws=beta_arity_draws,
        _alpha0_draws=alpha0_draws,
        _sigma_global_draws=sigma_global_draws,
        _gamma_draws=gamma_draws,
        cov_names=list(spec.cov_names),
        rhat=rhat,
        ess=ess,
        provenance=provenance,
    )
