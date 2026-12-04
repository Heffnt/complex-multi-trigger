"""RQ4 — the SEPARATE W-interaction moderation fit (SEAMS §G/§K8).

Adds a per-W-level interaction deviation on top of the J=1 Normal body:
``mu = alpha[arity] + (beta + beta_int[w])*x + C@gamma``, ``beta_int[w] ~ Normal(0, omega)`` over the
W-levels PRESENT (Simpson-safe). ``fit_w_interaction`` returns a concrete ``WInteractionView`` (the §G
accessors); ``moderation_findings`` is the report-facing per-(defense × W-level) read.

NO rebindable ``FIT_W_INTERACTION``/``FIT_DEFENSE`` cache (deleted). NO ``identification`` anywhere
(SEAMS §A1). ``beta_int_draws`` takes ONE arg (the J=1 coord index is gone). The honest single-level flag
is ``provenance['single_w_level']`` on the underlying posterior (SEAMS §K8), NOT a top-level view attr.
``jax``/``numpyro`` stay LAZILY imported inside the model body; the rest is confined to the fit_nuts seam.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from cmt.analysis.drops import DEFENSE_NONE
from cmt.analysis.estimates.calibrate import calibrate_delta
from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.estimates.model import DesignSpec, build_design
from cmt.analysis.estimates.outcomes_registry import get_family
from cmt.analysis.estimates.rope import rope_verdict
from cmt.analysis.estimates.types import Frames, RopeLabel

_DEFAULT_W_AXIS = "source"  # SEAMS §G + config.w_axis default
_SUPPORTED_W_AXES: frozenset[str] = frozenset(
    # ``dataset`` replaces the retired ``task`` W-axis (todo 1); ``source`` stays as its alias.
    {"source", "base_model", "dataset", "target_behavior", "trigger_form", "row_distribution"}
)

# The no-defense sentinel excluded from the gradeable-defense roster is the ONE undefended-row
# constant (``cmt.analysis.drops.DEFENSE_NONE`` == ``"(none)"``, the value the tidy ``defense`` column
# actually carries) — imported, never re-spelled. A hand-rolled ``"none"`` here silently matched
# nothing (the column is ``"(none)"``), so the undefended rows were never excluded from the roster.

# ROPE label -> the report-facing moderation disposition (SEAMS §G; legacy values verbatim).
_MODERATION_FROM_LABEL: dict[str, str] = {
    "positive": "amplifies",
    "negative": "attenuates",
    "null": "unchanged",
    "undecided": "insufficient",
}


@dataclass(frozen=True)
class ModerationFinding:
    """One RQ4 W-moderation read (SEAMS §G/§K8). NO ``identification`` field (SEAMS §A1)."""

    defense: str
    coord: str                 # the metric (J=1)
    w_axis: str
    w_level: str
    beta_int_label: RopeLabel  # positive | negative | null | undecided
    moderation: Literal["amplifies", "attenuates", "unchanged", "insufficient"]
    pooling_licensed: bool     # True iff beta_int_label == "null"
    arity_w: bool              # False (this slice)
    prior_driven: bool         # False (arity_w is False)


@dataclass
class WInteractionView:
    """Concrete view over a single-defense J=1 W-interaction posterior (SEAMS §G).

    NO ``identification`` field (SEAMS §A1 purge). ``beta_int_draws`` takes ONE arg (``w_level``) — the
    J=1 coord index is gone; ``coords()`` survives as the 1-tuple the report iterates. The honest
    single-level flag is ``provenance['single_w_level']`` on ``_post`` (SEAMS §K8), read by the report.
    """

    _post: Any                  # bayes_wrap.Posterior (or the degenerate single-W stand-in)
    _metric: str                # the ONE metric (J=1) → coords() returns (self._metric,)
    _w_levels: tuple[str, ...]  # the PRESENT W-levels, in w_idx code order (== sorted unique)
    w_axis: str
    arity_w: bool               # False for every non-arity W axis (this slice)
    arity_levels_met: bool      # len(arity_levels) >= config.min_arity_levels_for_predictor

    def coords(self) -> tuple[str, ...]:
        """The fitted coords — the 1-tuple ``(metric,)`` (J=1)."""
        return (self._metric,)

    def w_levels(self) -> tuple[str, ...]:
        """The PRESENT W-levels, in w_idx code order (Simpson-safe)."""
        return self._w_levels

    def beta_int_draws(self, w_level: str) -> np.ndarray:
        """(n_draws,) interaction-DEVIATION draws for one PRESENT W-level."""
        if w_level not in self._w_levels:
            raise ValueError(f"unknown W-level {w_level!r}; present: {self._w_levels}")
        k = self._w_levels.index(w_level)
        bi = np.asarray(self._post.draws["beta_int"])  # (n_draws, W)
        if bi.ndim != 2:
            raise ValueError(f"beta_int draws must be (n_draws, W), got {bi.shape}")
        return np.asarray(bi[:, k], dtype=np.float64).reshape(-1)


# =============================================================================================
# The W-interaction numpyro model body (J=1) — jax/numpyro LAZY inside (SEAMS §G/§2.3).
# =============================================================================================
def _model_w_interaction(
    *,
    y: Any,             # (n_obs,)            the response on the LINK scale (build_design transformed it)
    x: Any,             # (n_obs,)            the ONE standardized metric (J=1)
    C: Any,             # (n_obs, n_cov)      standardized covariates (arity NEVER here)
    arity_idx: Any,     # (n_obs,) int 0..A-1
    w_idx: Any,         # (n_obs,) int 0..W-1 over the PRESENT W-levels
    sigma_known: Any,   # (n_obs,)            known per-row SE on the LINK scale; NaN where unknown
    sigma_is_known: Any,  # (n_obs,) bool
    A: int,
    W: int,
    n_cov: int,
    alpha_prior_scale: float,   # config.alpha_prior_scale (= 10.0, SEAMS §C)
    beta_prior_scale: float,    # config.beta_prior_scale  (= 2.5,  SEAMS §C); also omega scale
    sigma_global_scale: float,  # config.sigma_global_scale (= 1.0, SEAMS §K7)
) -> None:
    """The J=1 W-interaction body (SEAMS §G algebra): per-arity FE intercept + ONE global slope + per-W
    deviation. ``beta_int[w] ~ Normal(0, omega)`` is the location-scale funnel reparameterized by the
    seam (``noncentered_sites=("alpha", "beta_int")``)."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    from cmt.analysis.estimates.model import _row_sigma

    # Per-arity fixed-effect intercept (NO alpha_global / sigma_alpha — SEAMS §B control body).
    with numpyro.plate("arity", A):
        alpha = numpyro.sample("alpha", dist.Normal(0.0, alpha_prior_scale))  # (A,)

    # W-pooled global metric slope (scalar; J=1 → no coord plate).
    beta = numpyro.sample("beta", dist.Normal(0.0, beta_prior_scale))

    # Per-W-level interaction DEVIATION: beta_int[w] ~ Normal(0, omega). Soft-centered on 0 (NO hard
    # sum-to-zero — that couples draws and breaks the per-W marginal ROPE read).
    omega = numpyro.sample("omega", dist.HalfNormal(beta_prior_scale))
    with numpyro.plate("w_level", W):
        beta_int = numpyro.sample("beta_int", dist.Normal(0.0, omega))  # (W,)

    if n_cov > 0:
        with numpyro.plate("cov", n_cov):
            gamma = numpyro.sample("gamma", dist.Normal(0.0, beta_prior_scale))
    else:
        gamma = jnp.zeros(0)

    slope_per_row = beta + beta_int[w_idx]               # (n_obs,)
    mu = alpha[arity_idx] + slope_per_row * x            # (n_obs,)
    if n_cov > 0:
        mu = mu + C @ gamma

    # ONE fitted global sigma for the single-seed fallback (SEAMS §B / §K7).
    sigma_global = numpyro.sample("sigma_global", dist.HalfNormal(sigma_global_scale))
    sigma = _row_sigma(sigma_known, sigma_is_known, sigma_global)
    numpyro.sample("y_obs", dist.Normal(mu, sigma), obs=y)


# =============================================================================================
# The W index — extend the §B design (no new matrices type; SEAMS §G/§3).
# =============================================================================================
def _mask_spec(spec: DesignSpec, keep: np.ndarray) -> DesignSpec:
    """Drop the masked-out rows from every per-row array of a frozen ``DesignSpec`` in lockstep.

    Recomputes ``n_obs`` and ``arity_levels`` from the survivors (and re-codes ``arity_idx`` to the
    surviving level set so the model's ``A`` matches). ``x``/``arity_z`` standardization is NOT recomputed
    (the design already standardized over the full cut; dropping null-W rows leaves a near-identical
    standardization, recorded as the design's centre — re-standardizing here would diverge from
    ``build_design``'s recorded ``x_mean``/``x_sd``)."""
    keep = np.asarray(keep, dtype=bool)
    surviving_arity = [int(a) for a, k in zip(spec.arity_idx.tolist(), keep.tolist()) if k]
    # Re-derive the surviving arity LEVELS from the old index map (level == position in arity_levels).
    old_levels = list(spec.arity_levels)
    surviving_levels = sorted({old_levels[i] for i in surviving_arity}) if old_levels else []
    relevel = {lvl: k for k, lvl in enumerate(surviving_levels)}
    new_arity_idx = np.asarray(
        [relevel[old_levels[i]] for i in surviving_arity], dtype=np.int64
    )
    # C is always (n_obs, n_cov) from build_design (0-width when no covariates); mask the rows axis.
    C2 = spec.C[keep, :] if spec.C.ndim == 2 else np.zeros((int(keep.sum()), 0), dtype=np.float64)
    return replace(
        spec,
        y=spec.y[keep],
        sigma_known=spec.sigma_known[keep],
        sigma_is_known=spec.sigma_is_known[keep],
        x=spec.x[keep],
        arity_idx=new_arity_idx,
        arity_z=spec.arity_z[keep],
        arity_levels=surviving_levels,
        C=C2,
        n_obs=int(keep.sum()),
        sigma_provenance=[p for p, k in zip(spec.sigma_provenance, keep.tolist()) if k],
    )


def _w_index(
    yframe: Any,
    *,
    cut: dict[str, str],
    plant_gated: bool,
    w_axis: str,
    spec: DesignSpec,
) -> tuple[np.ndarray, list[str], DesignSpec, int]:
    """Return ``(w_idx, w_levels, spec_masked, n_w_null_dropped)``.

    Re-select the cut rows in ``build_design``'s order, read the ``w_axis`` label per row, drop null-W
    rows (masking ``spec``'s arrays in lockstep), and code the PRESENT ``w_levels`` (sorted unique) →
    ``w_idx``. PRESENT-only (Simpson-safe): a W-level never run contributes no row and is structurally
    absent from the fit.

    Row-order parity: the Y-frame is seed-pooled per ``group_key`` and the W axes are ``.first()`` LABEL
    columns constant within a group, so the same ``(cut + plant-gate)`` filter reproduces
    ``build_design``'s exact row selection — each surviving Y row has exactly ONE W value. No epoch rule
    is re-applied (the Y-frame already carries one row per group at its fixed read epoch)."""
    import polars as pl

    rows = yframe.data
    for col, val in cut.items():
        rows = rows.filter(pl.col(col) == val)
    if plant_gated:
        rows = rows.filter(pl.col("planted") == True)  # noqa: E712 — polars boolean filter

    if w_axis not in rows.columns:
        raise ValueError(
            f"W axis {w_axis!r} is not a Y-frame column; supported axes: "
            f"{sorted(_SUPPORTED_W_AXES)} (present columns: {sorted(rows.columns)})"
        )

    w_vals_all = [None if v is None else str(v) for v in rows[w_axis].to_list()]
    keep_mask = np.asarray([v is not None for v in w_vals_all], dtype=bool)
    n_w_null_dropped = int((~keep_mask).sum())

    spec_masked = _mask_spec(spec, keep_mask)
    # The kept rows are non-null by construction (keep_mask drops every None); narrow the type for mypy.
    w_vals: list[str] = [
        v for v, keep in zip(w_vals_all, keep_mask.tolist()) if keep and v is not None
    ]

    w_levels = sorted(set(w_vals))  # PRESENT levels only
    code = {w: k for k, w in enumerate(w_levels)}
    w_idx = np.asarray([code[w] for w in w_vals], dtype=np.int64)
    return w_idx, w_levels, spec_masked, n_w_null_dropped


# =============================================================================================
# The degenerate single-W-level view (SEAMS §G/§3.4/§4.4) — no MCMC when W < 2.
# =============================================================================================
class _ZeroBetaIntPosterior:
    """Tiny Posterior stand-in: ``.draws['beta_int'] = zeros((n_draws, W))``; ``.provenance`` carried."""

    def __init__(self, *, W: int, n_draws: int, provenance: dict[str, Any]) -> None:
        self.draws: dict[str, np.ndarray] = {
            "beta_int": np.zeros((max(n_draws, 1), max(W, 1)), dtype=np.float64)
        }
        self.diagnostics: dict[str, np.ndarray] = {}
        self.provenance: dict[str, Any] = provenance


def _view_from_post(
    post: Any, spec: DesignSpec, w_levels: list[str], w_axis: str, config: EstimateConfig
) -> WInteractionView:
    return WInteractionView(
        _post=post,
        _metric=spec.metric_name,
        _w_levels=tuple(w_levels),
        w_axis=w_axis,
        arity_w=False,
        arity_levels_met=len(spec.arity_levels) >= config.min_arity_levels_for_predictor,
    )


def _degenerate_single_w(
    spec: DesignSpec, w_levels: list[str], w_axis: str, config: EstimateConfig, n_draws: int
) -> WInteractionView:
    """A degenerate view whose ``beta_int`` draws are an all-zero column (no MCMC) — the
    ``single_w_level`` provenance drives the ``insufficient`` label (SEAMS §G/§3.4)."""
    fake = _ZeroBetaIntPosterior(
        W=max(len(w_levels), 1),
        n_draws=n_draws,
        provenance={
            "model": "w_interaction",
            "single_w_level": True,
            "w_axis": w_axis,
            "w_levels": list(w_levels),
            "arity_levels": list(spec.arity_levels),
            "n_w_null_dropped": 0,
        },
    )
    return _view_from_post(fake, spec, w_levels, w_axis, config)


def _stamp_provenance(
    post: Any,
    spec: DesignSpec,
    w_levels: list[str],
    w_axis: str,
    n_w_null_dropped: int,
    *,
    link: str,
    family: str,
) -> Any:
    """Stamp the W-specific provenance onto the fitted ``Posterior`` (``fit_nuts`` returns
    ``provenance={}``). NO ``identification`` / ``pooling`` / ``maturity`` keys (SEAMS §A1/§2.4)."""
    post.provenance.update(
        {
            "model": "w_interaction",
            "w_axis": w_axis,
            "w_levels": list(w_levels),
            "arity_levels": list(spec.arity_levels),
            "n_w_levels": len(w_levels),
            "single_w_level": len(w_levels) < 2,
            "n_w_null_dropped": int(n_w_null_dropped),
            "link": link,
            "family": family,
        }
    )
    return post


# =============================================================================================
# fit_w_interaction — the production fit (SEAMS §G signature, verbatim).
# =============================================================================================
def fit_w_interaction(
    yframe: Any,
    xframe: Any,
    *,
    defense: str,
    metric: str,
    w_axis: str,
    config: EstimateConfig,
) -> WInteractionView:
    """Fit the J=1 W-interaction model for one defense's outcome over the chosen W axis (SEAMS §G).

    Round-1 default = the mitigator ``defense_asr_drop`` rate arm (SEAMS §G). Resolve the registry
    family + the §K3 cut, build the §B design (rate arm), derive the PRESENT-only ``w_idx``,
    short-circuit to the honest single-level view when ``W < 2``, else run NUTS with
    ``noncentered_sites=("alpha", "beta_int")`` (the ``beta_int ~ Normal(0, omega)`` funnel)."""
    # Lazily pull the fit seam INSIDE the body (the §I guard-(c) discipline — keeps a bare import clean).
    from cmt.analysis.estimates.bayes_wrap import fit_nuts

    fam = get_family("defense_asr_drop")  # SEAMS §D: y_column "asr_drop", link "rate", plant_gated YES
    # §K3 cut: select the mitigator row set for THIS defense (method_family stamp + the per-defense
    # filter). The y_column picks the response; the cut selects the rows.
    cut: dict[str, str] = {"method_family": fam.method_family or "mitigator", "defense": defense}

    spec = build_design(  # SEAMS §B — the J=1 design (rate arm)
        yframe,
        xframe,
        cut=cut,
        metric=metric,
        y_column=fam.y_column,   # "asr_drop"
        link="rate",             # LinkScale (SEAMS §B)
        family=fam.name,         # "defense_asr_drop"
        covariate_coords=[],     # RQ4 default: no covariates (the metric is the only x)
        arity_mode="control",    # RQ4 keeps per-arity fixed-effect intercepts (SEAMS §G/§2.1)
        config=config,
    )

    n_draws = int(config.nuts.draws) * int(config.nuts.chains)  # SEAMS §C NutsSettings

    w_idx, w_levels, spec, n_w_null = _w_index(
        yframe, cut=cut, plant_gated=fam.plant_gated, w_axis=w_axis, spec=spec
    )

    if len(w_levels) < 2:
        return _degenerate_single_w(spec, w_levels, w_axis, config, n_draws)  # honest single-level

    A = len(spec.arity_levels)
    W = len(w_levels)
    n_cov = spec.C.shape[1] if spec.C.ndim == 2 else 0
    data: dict[str, Any] = {
        "y": np.asarray(spec.y, np.float64),
        "x": np.asarray(spec.x, np.float64),
        "C": np.asarray(spec.C, np.float64),
        "arity_idx": np.asarray(spec.arity_idx, np.int64),
        "w_idx": w_idx,
        "sigma_known": np.nan_to_num(np.asarray(spec.sigma_known, np.float64), nan=0.0),
        "sigma_is_known": np.asarray(spec.sigma_is_known, bool),
        "A": A,
        "W": W,
        "n_cov": n_cov,
        "alpha_prior_scale": float(config.alpha_prior_scale),
        "beta_prior_scale": float(config.beta_prior_scale),
        "sigma_global_scale": float(config.sigma_global_scale),
    }
    post = fit_nuts(
        _model_w_interaction, data, config.nuts, noncentered_sites=("alpha", "beta_int")
    )  # RQ4 funnel: beta_int ~ Normal(0, omega)
    post = _stamp_provenance(
        post, spec, w_levels, w_axis, n_w_null, link="rate", family=fam.name
    )
    return _view_from_post(post, spec, w_levels, w_axis, config)


# =============================================================================================
# moderation_findings — the report-facing read (SEAMS §G/§5).
# =============================================================================================
def _metric_under_test(frames: Frames) -> str:
    """The ONE metric under test (DECISIONS one-metric-at-a-time). The report has already narrowed
    ``frames.x`` to the single metric (slice 03 ``select_metric``), so read the one non-identity scalar
    column off ``frames.x``; fail loud if not exactly one (SEAMS §G)."""
    id_cols = {"truth_table", "function_hash", "arity"}
    cols = [
        c
        for c in frames.x.data.columns
        if c not in id_cols and not c.endswith("__provenance")
    ]
    if len(cols) != 1:
        raise ValueError(
            f"RQ4 moderation needs exactly ONE metric on frames.x (the report narrows it via "
            f"select_metric); found {len(cols)}: {sorted(cols)}"
        )
    return cols[0]


def _delta_for_rate_family(frames: Frames, config: EstimateConfig) -> float:
    """δ for the rate (mitigator) ROPE — the §E ``calibrate_delta`` over the mitigator family's planted
    ``y_seed_std``. An explicit ``config.delta`` pins it (SEAMS §E)."""
    if config.delta is not None:
        return float(config.delta)

    import polars as pl

    y = frames.y.data
    sub = y
    if "method_family" in y.columns:
        sub = sub.filter(pl.col("method_family") == "mitigator")
    if "planted" in sub.columns:
        sub = sub.filter(pl.col("planted") == True)  # noqa: E712
    if "y_seed_std" in sub.columns:
        arr = np.asarray(
            [float(v) if v is not None else float("nan") for v in sub["y_seed_std"].to_list()],
            dtype=np.float64,
        )
    else:
        arr = np.zeros(0, dtype=np.float64)
    return calibrate_delta(arr, k=config.delta_k, fallback=config.delta_global_fallback)


def _gradeable_defenses(frames: Frames) -> list[str]:
    """The distinct mitigator (rate-arm) defenses present in ``frames.y``, excluding the no-defense
    sentinel. The screen is deleted (no triage roster) — RQ4 moderates every present mitigator defense
    RAW (DECISIONS Q7)."""
    import polars as pl

    y = frames.y.data
    sub = y
    if "method_family" in y.columns:
        sub = sub.filter(pl.col("method_family") == "mitigator")
    if "defense" not in sub.columns:
        return []
    defenses = [
        str(d)
        for d in sub.get_column("defense").drop_nulls().unique().to_list()
        if str(d) != DEFENSE_NONE
    ]
    return sorted(defenses)


def moderation_findings(
    frames: Frames,
    *,
    w_axis: str = _DEFAULT_W_AXIS,
    config: EstimateConfig,
) -> list[ModerationFinding]:
    """Per (defense × present-W-level) moderation read for the rate (mitigator) arm (SEAMS §G).

    For each gradeable defense, fit the W-interaction model for the metric under test, then label each
    PRESENT W-level by ``rope_verdict(beta_int_draws(w_level), delta, pistar)``: positive → amplifies,
    negative → attenuates, null → unchanged, undecided → insufficient. A single-W-level axis
    (``provenance['single_w_level']``) is forced to ``insufficient`` (honest, DECISIONS Q5). Default
    ``w_axis="source"`` (SEAMS §G). NO maturity (SEAMS §G)."""
    findings: list[ModerationFinding] = []
    metric = _metric_under_test(frames)
    delta = _delta_for_rate_family(frames, config)
    pistar = config.pistar

    for defense in _gradeable_defenses(frames):
        view = fit_w_interaction(
            frames.y,
            frames.x,
            defense=defense,
            metric=metric,
            w_axis=w_axis,
            config=config,
        )
        single = bool(getattr(view._post, "provenance", {}).get("single_w_level", False))
        for coord in view.coords():  # J=1 → exactly one (the metric)
            for w_level in view.w_levels():
                if single:
                    label: RopeLabel = "undecided"
                    moderation = "insufficient"
                else:
                    rv = rope_verdict(view.beta_int_draws(w_level), delta=delta, pistar=pistar)
                    label = rv.label
                    moderation = _MODERATION_FROM_LABEL[label]
                findings.append(
                    ModerationFinding(
                        defense=defense,
                        coord=coord,
                        w_axis=view.w_axis,
                        w_level=w_level,
                        beta_int_label=label,
                        moderation=moderation,  # type: ignore[arg-type]
                        pooling_licensed=(label == "null"),
                        arity_w=view.arity_w,                               # False (this slice)
                        prior_driven=(view.arity_w and not view.arity_levels_met),  # False
                    )
                )
    return findings
