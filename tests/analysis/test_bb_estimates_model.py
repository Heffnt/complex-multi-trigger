"""The J=1 single-metric model fit + the continuous-plantedness FORM-a wrapper (SEAMS §B, slice 08 §3.6).

Three layers, isolated so the pure-numpy logic never needs jax:

  (a) ``FitResult`` accessor SHAPES from SYNTHETIC draws — construct a ``FitResult`` directly with
      hand-built private draw arrays (NO sampler), assert the pinned method surface
      (``per_arity_intercept_draws`` / ``per_arity_slope_draws`` -> ``(n_draws, A)``;
      ``pooled_slope_draws`` -> ``(n_draws,)``; ``arity_coef_draws`` None in control / ndarray in predictor).
  (b) ``build_design`` on a small synthetic Y/X frame (numpy + polars, NO jax) — the cut filter, the
      logit ε-squeeze keeping exact 0/1 finite, the seed-band-vs-global sigma split, and the
      metric-in-covariate raise.
  (c) jax-GATED tiny-NUTS smoke: ``fit`` in BOTH arity modes recovers a seeded slope sign + correct-shape
      draws + finite diagnostics, and ``plantedness_regression`` (FORM a) wires the seam end-to-end.

The frames are built DIRECTLY as ``XFrame``/``YFrame`` dataclasses from hand-built Polars frames (the
builders only need a matching ``truth_table`` join key + an ``arity`` column + the registry y-column +
``n_seeds``/``y_seed_std``); ``build_design`` never parses the ``truth_table`` string, so opaque
per-function keys give within-arity metric variation. Heavy MCMC uses the TINY ``NutsSettings`` config so
each fit stays ~1 s; every fit test guards on ``pytest.importorskip("numpyro")`` and marks NOTHING ``gpu``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from cmt.analysis.estimates.bayes_wrap import NutsSettings
from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.estimates.model import ArityMode, FitResult, build_design, fit
from cmt.analysis.frames.base import XFrame, YFrame

# SSOT-style truth-table keys: the join is opaque, but the simple-AND strings keep the fixture honest.
SSOT_TT = {2: "0001", 3: "00000001"}


# ---------------------------------------------------------------------------
# tiny config helpers
# ---------------------------------------------------------------------------
def _tiny_config(**overrides: Any) -> EstimateConfig:
    """An ``EstimateConfig`` whose nested ``nuts`` is TINY (≤ ~1 s per fit). SEAMS §C field names."""
    return EstimateConfig(
        nuts=NutsSettings(warmup=200, draws=200, chains=1, seed=0, target_accept=0.9),
        **overrides,
    )


# ---------------------------------------------------------------------------
# (a) synthetic-draws FitResult accessors (NO jax)
# ---------------------------------------------------------------------------
def _make_fit_result(
    *,
    arity_mode: ArityMode,
    n_draws: int = 11,
    arity_levels: list[int] | None = None,
    alpha: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    beta_metric: np.ndarray | None = None,
    beta_arity: np.ndarray | None = None,
    provenance: dict[str, object] | None = None,
) -> FitResult:
    """Build a ``FitResult`` directly from SYNTHETIC private draw arrays (no sampler, no jax).

    Mirrors the shapes ``model.fit`` produces: control fills ``_alpha_draws``/``_beta_draws`` ``(n,A)``
    and leaves the predictor sites empty ``(0,)``; predictor fills the three scalar sites ``(n,)`` and
    leaves the per-arity blocks ``(n,0)``.
    """
    levels = arity_levels if arity_levels is not None else [2, 3]
    A = len(levels)
    if arity_mode == "control":
        alpha_draws = alpha if alpha is not None else np.zeros((n_draws, A))
        beta_draws = beta if beta is not None else np.zeros((n_draws, A))
        beta_metric_draws = np.empty((0,), dtype=np.float64)
        beta_arity_draws = np.empty((0,), dtype=np.float64)
        alpha0_draws = np.empty((0,), dtype=np.float64)
    else:
        alpha_draws = np.empty((n_draws, 0), dtype=np.float64)
        beta_draws = np.empty((n_draws, 0), dtype=np.float64)
        beta_metric_draws = beta_metric if beta_metric is not None else np.zeros(n_draws)
        beta_arity_draws = beta_arity if beta_arity is not None else np.zeros(n_draws)
        alpha0_draws = np.zeros(n_draws, dtype=np.float64)
    prov: dict[str, object] = {
        "arity_mode": arity_mode,
        "n_obs": n_draws,
        "link": "rate",
        "family": "asr",
        "n_known_sigma": 0,
        "n_global_sigma": n_draws,
    }
    if provenance:
        prov.update(provenance)
    return FitResult(
        arity_mode=arity_mode,
        metric_name="mymetric",
        family="asr",
        link="rate",
        arity_levels=list(levels),
        _alpha_draws=np.asarray(alpha_draws, dtype=np.float64),
        _beta_draws=np.asarray(beta_draws, dtype=np.float64),
        _beta_metric_draws=np.asarray(beta_metric_draws, dtype=np.float64),
        _beta_arity_draws=np.asarray(beta_arity_draws, dtype=np.float64),
        _alpha0_draws=np.asarray(alpha0_draws, dtype=np.float64),
        _sigma_global_draws=np.ones(n_draws, dtype=np.float64),
        _gamma_draws=np.empty((n_draws, 0), dtype=np.float64),
        cov_names=[],
        rhat={},
        ess={},
        provenance=prov,
    )


def test_control_accessor_shapes_from_synthetic_draws() -> None:
    """Control mode: intercept/slope draws are ``(n_draws, A)``; pooled is ``(n_draws,)``;
    arity_coef is None. All METHODS returning np.ndarray (SEAMS §B), never attrs/dicts."""
    n, levels = 13, [2, 3, 4]
    A = len(levels)
    fr = _make_fit_result(
        arity_mode="control",
        n_draws=n,
        arity_levels=levels,
        alpha=np.arange(n * A, dtype=np.float64).reshape(n, A),
        beta=np.arange(n * A, dtype=np.float64).reshape(n, A) * -1.0,
    )
    assert isinstance(fr.per_arity_intercept_draws(), np.ndarray)
    assert fr.per_arity_intercept_draws().shape == (n, A)
    assert fr.per_arity_slope_draws().shape == (n, A)
    assert fr.pooled_slope_draws().shape == (n,)
    # control headline = row-wise mean over arity of the per-arity slopes (SEAMS §B).
    assert np.allclose(fr.pooled_slope_draws(), fr.per_arity_slope_draws().mean(axis=1))
    assert fr.arity_coef_draws() is None


def test_predictor_accessor_shapes_from_synthetic_draws() -> None:
    """Predictor mode: per-arity blocks are EMPTY ``(n_draws, 0)``; pooled == beta_metric;
    arity_coef is a non-None ``(n_draws,)`` ndarray."""
    n, levels = 9, [2, 3, 4, 5]
    bm = np.linspace(0.1, 0.9, n)
    ba = np.linspace(-0.5, 0.5, n)
    fr = _make_fit_result(
        arity_mode="predictor", n_draws=n, arity_levels=levels, beta_metric=bm, beta_arity=ba
    )
    assert fr.per_arity_intercept_draws().shape == (n, 0)
    assert fr.per_arity_slope_draws().shape == (n, 0)
    # pooled slope is the metric slope (predictor), shape (n_draws,).
    assert fr.pooled_slope_draws().shape == (n,)
    assert np.allclose(fr.pooled_slope_draws(), bm)
    ac = fr.arity_coef_draws()
    assert ac is not None
    assert isinstance(ac, np.ndarray)
    assert ac.shape == (n,)
    assert np.allclose(ac, ba)


def test_fitresult_has_no_shrinkage_or_identification_surface() -> None:
    """The new typed FitResult exposes NO ``alpha_global``/``identification``/``pooling``/``maturity``
    (SEAMS §A1/§B): absence is asserted via the typed accessor surface + provenance, never a raw draws
    dict (there is none)."""
    fr = _make_fit_result(arity_mode="control")
    for forbidden in ("alpha_global", "sigma_alpha", "beta_bar", "tau", "kappa"):
        assert forbidden not in fr.provenance
    for forbidden in ("identification", "pooling", "maturity", "sigma_provenance"):
        # sigma_provenance MAY be a list provenance key on the real fit, but no
        # identification/pooling/maturity key exists; assert the switch keys are gone.
        if forbidden in ("identification", "pooling", "maturity"):
            assert forbidden not in fr.provenance
    # No public ``.draws`` dict on the new typed result.
    assert not hasattr(fr, "draws")


# ---------------------------------------------------------------------------
# (b) build_design on a synthetic Y/X frame (numpy + polars, NO jax)
# ---------------------------------------------------------------------------
def _xy_frames(
    *,
    truths: dict[int, tuple[float, float]],
    y_column: str,
    n_per_arity: int = 8,
    seeds_per_fn: int = 3,
    n_seeds: int | None = 1,
    y_seed_std: float | None = None,
    metric: str = "mymetric",
    defense: str = "(none)",
    seed: int = 0,
    y_squeeze: bool = False,
) -> tuple[YFrame, XFrame]:
    """Hand-built ``YFrame``/``XFrame`` with within-arity metric variation.

    For each arity ``a`` with ``(intercept, slope)`` in ``truths`` we mint ``n_per_arity`` opaque
    functions, each its own ``truth_table`` key carrying a distinct metric value ``x = j``; the per-row
    response is ``intercept + slope * z(x) + noise`` (z = standardized x), repeated over ``seeds_per_fn``
    rows. ``y_squeeze`` clips into ``[0,1]`` for logit-link families.
    """
    rng = np.random.default_rng(seed)
    xs = np.arange(n_per_arity, dtype=np.float64)
    x_mean, x_sd = xs.mean(), xs.std()
    yrows: list[dict[str, Any]] = []
    xrows: list[dict[str, Any]] = []
    for arity, (b, slope) in truths.items():
        for j in range(n_per_arity):
            tt = f"tt_a{arity}_{j:02d}"
            z = (j - x_mean) / x_sd if x_sd > 0 else 0.0
            xrows.append({"truth_table": tt, metric: float(j)})
            for _ in range(seeds_per_fn):
                y = b + slope * z + rng.normal(0.0, 0.05)
                if y_squeeze:
                    y = float(np.clip(y, 0.0, 1.0))
                yrows.append(
                    {
                        "truth_table": tt,
                        "arity": arity,
                        y_column: float(y),
                        "n_seeds": n_seeds,
                        "y_seed_std": y_seed_std,
                        "defense": defense,
                    }
                )
    yf = YFrame(data=pl.DataFrame(yrows), key=("truth_table",))
    xf = XFrame(data=pl.DataFrame(xrows), key=("truth_table",))
    return yf, xf


def test_build_design_cut_filter_selects_rows() -> None:
    """The ``cut`` filter keeps only matching rows; a non-matching cut value drops them all (fail loud)."""
    yf, xf = _xy_frames(truths={2: (0.5, 0.0)}, y_column="y_val")
    cfg = _tiny_config()
    # cut on the defense column present in the synthetic frame.
    spec = build_design(
        yf, xf, cut={"defense": "(none)"}, metric="mymetric", y_column="y_val",
        link="rate", family="asr", covariate_coords=[], arity_mode="control", config=cfg,
    )
    assert spec.n_obs == yf.data.height  # every row matched
    # A cut value present in NO row -> ValueError (no Y rows).
    with pytest.raises(ValueError, match="no Y rows"):
        build_design(
            yf, xf, cut={"defense": "absent"}, metric="mymetric", y_column="y_val",
            link="rate", family="asr", covariate_coords=[], arity_mode="control", config=cfg,
        )


def test_build_design_cut_on_missing_column_raises() -> None:
    """A cut column absent from the Y-frame is a builder error (fail loud, SEAMS §B)."""
    yf, xf = _xy_frames(truths={2: (0.5, 0.0)}, y_column="y_val")
    cfg = _tiny_config()
    with pytest.raises(ValueError, match="missing from the Y-frame"):
        build_design(
            yf, xf, cut={"nope": "x"}, metric="mymetric", y_column="y_val",
            link="rate", family="asr", covariate_coords=[], arity_mode="control", config=cfg,
        )


def test_build_design_logit_squeeze_keeps_exact_0_and_1_finite() -> None:
    """logit-link plantedness with exact 0.0 AND 1.0 inputs -> FINITE link responses (no ±inf).

    The n-aware squeeze ``(p*(n-1)+0.5)/n`` is applied when ``n_seeds`` is present; assert the 1.0 row's
    logit equals ``logit((1*(n-1)+0.5)/n)`` for that row's n (SEAMS §B/§J, Q6)."""
    n_seeds = 3
    yrows: list[dict[str, Any]] = []
    xrows: list[dict[str, Any]] = []
    for j, p in enumerate([0.0, 1.0, 0.5, 0.9, 0.1, 0.99]):
        tt = f"tt_a2_{j:02d}"
        xrows.append({"truth_table": tt, "mymetric": float(j)})
        yrows.append(
            {
                "truth_table": tt, "arity": 2, "plantedness_at_epoch": p,
                "n_seeds": n_seeds, "y_seed_std": 0.02, "defense": "(none)",
            }
        )
    yf = YFrame(data=pl.DataFrame(yrows), key=("truth_table",))
    xf = XFrame(data=pl.DataFrame(xrows), key=("truth_table",))
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="plantedness_at_epoch",
        link="logit", family="plantedness", covariate_coords=[], arity_mode="control", config=cfg,
    )
    assert np.all(np.isfinite(spec.y))  # no ±inf from exact 0/1
    # row index 1 carries the exact-1.0 input; n-aware squeeze then logit.
    p_sq = (1.0 * (n_seeds - 1) + 0.5) / n_seeds
    expected_logit = np.log(p_sq / (1.0 - p_sq))
    assert spec.y[1] == pytest.approx(expected_logit, rel=1e-9)


def test_build_design_seed_band_se_when_multiseed() -> None:
    """A multi-seed row (n_seeds >= config.min_seeds_for_band, finite y_seed_std) gets a KNOWN SE
    ``y_seed_std/sqrt(n_seeds)``; single-seed rows fall back to the ONE fitted global sigma (SEAMS §B, Q10)."""
    cfg = _tiny_config()  # min_seeds_for_band default == 2
    yrows = [
        {"truth_table": "tt_a2_00", "arity": 2, "y_val": 0.5, "n_seeds": 4,
         "y_seed_std": 0.2, "defense": "(none)"},
    ]
    for j in range(1, 5):
        yrows.append(
            {"truth_table": f"tt_a2_{j:02d}", "arity": 2, "y_val": 0.5 + 0.01 * j,
             "n_seeds": 1, "y_seed_std": None, "defense": "(none)"}
        )
    xrows = [{"truth_table": f"tt_a2_{j:02d}", "mymetric": float(j)} for j in range(5)]
    yf = YFrame(data=pl.DataFrame(yrows), key=("truth_table",))
    xf = XFrame(data=pl.DataFrame(xrows), key=("truth_table",))
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val",
        link="rate", family="asr", covariate_coords=[], arity_mode="control", config=cfg,
    )
    tts = yf.data.get_column("truth_table").to_list()
    i0 = tts.index("tt_a2_00")
    assert bool(spec.sigma_is_known[i0]) is True
    assert spec.sigma_known[i0] == pytest.approx(0.2 / np.sqrt(4))
    # exactly ONE known-sigma row; the rest share the global sigma.
    assert int(spec.sigma_is_known.sum()) == 1
    assert int((~spec.sigma_is_known).sum()) == len(tts) - 1


def test_build_design_single_seed_collapses_to_global_sigma() -> None:
    """ALL single-seed rows -> sigma_is_known all False; no known SE survives (SEAMS §B drops the
    borrowed tier; one global sigma)."""
    yf, xf = _xy_frames(truths={2: (0.5, 0.0)}, y_column="y_val", n_seeds=1, y_seed_std=None)
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val",
        link="rate", family="asr", covariate_coords=[], arity_mode="control", config=cfg,
    )
    assert int(spec.sigma_is_known.sum()) == 0
    assert "global_fitted" in spec.sigma_provenance
    assert "seed_band" not in spec.sigma_provenance


def test_build_design_metric_in_covariate_raises() -> None:
    """The tested metric must NEVER double-enter the covariate block (DECISIONS Q11 / SEAMS §A2/§F)."""
    yf, xf = _xy_frames(truths={2: (0.5, 0.0)}, y_column="y_val")
    cfg = _tiny_config()
    with pytest.raises(ValueError, match="mymetric"):
        build_design(
            yf, xf, cut={}, metric="mymetric", y_column="y_val", link="rate", family="asr",
            covariate_coords=["mymetric"], arity_mode="control", config=cfg,
        )


def test_build_design_arity_excluded_from_covariate_block_by_default() -> None:
    """arity is the design's own fixed effect / predictor, NOT a generic ``C`` covariate column
    unless explicitly requested (SEAMS §B)."""
    yf, xf = _xy_frames(truths={2: (0.5, 0.0), 3: (0.5, 0.0)}, y_column="y_val")
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val", link="rate", family="asr",
        covariate_coords=[], arity_mode="control", config=cfg,
    )
    assert "arity" not in spec.cov_names
    assert spec.C.shape[1] == 0  # no covariate block
    assert spec.arity_levels == [2, 3]  # arity drives its own fixed effect


# ---------------------------------------------------------------------------
# (c) jax-GATED tiny-NUTS smoke: real fit recovers seeded slopes + diagnostics
# ---------------------------------------------------------------------------
def _record_diag(fr: FitResult) -> None:
    """Diagnostics are RECORDED, never hard-asserted (hypothesis neutrality): finiteness + a soft ESS
    floor as a non-degeneracy smoke signal, never a hard R̂ gate."""
    for site, rh in fr.rhat.items():
        if rh == rh:  # finite (not NaN)
            assert np.isfinite(rh), f"rhat[{site}] not finite: {rh}"
    for site, e in fr.ess.items():
        if e == e:
            assert e > 5.0, f"ess[{site}] degenerate: {e}"


def test_fit_control_recovers_per_arity_slope_signs() -> None:
    """Control mode recovers a DIFFERENT slope sign per arity (a2 +1.2, a3 -0.7) + correct shapes."""
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    yf, xf = _xy_frames(
        truths={2: (0.5, 1.2), 3: (0.5, -0.7)}, y_column="y_val", seed=0
    )
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val", link="rate", family="asr",
        covariate_coords=[], arity_mode="control", config=cfg,
    )
    fr = fit(spec, cfg)
    S = fr.per_arity_slope_draws()
    assert S.shape[1] == len(fr.arity_levels)
    i2, i3 = fr.arity_levels.index(2), fr.arity_levels.index(3)
    assert S[:, i2].mean() > 0
    assert S[:, i3].mean() < 0
    # pooled slope == row-wise mean over arity (SEAMS §B headline def).
    assert np.allclose(fr.pooled_slope_draws(), S.mean(axis=1))
    assert fr.provenance["arity_mode"] == "control"
    _record_diag(fr)


def test_fit_control_intercepts_are_fixed_effects_no_shrinkage() -> None:
    """Wildly different per-arity intercepts (a2 ~ 0.1, a3 ~ 0.9) are recovered WITHOUT shrinkage:
    column means track the truths (true fixed effect, no ``alpha_global``)."""
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    yf, xf = _xy_frames(
        truths={2: (0.1, 0.2), 3: (0.9, 0.2)}, y_column="y_val", seed=1
    )
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val", link="rate", family="asr",
        covariate_coords=[], arity_mode="control", config=cfg,
    )
    fr = fit(spec, cfg)
    means = fr.per_arity_intercept_draws().mean(axis=0)
    i2, i3 = fr.arity_levels.index(2), fr.arity_levels.index(3)
    assert means[i2] == pytest.approx(0.1, abs=0.1)
    assert means[i3] == pytest.approx(0.9, abs=0.1)
    # No shrinkage parameter survives anywhere on the typed surface.
    assert "alpha_global" not in fr.provenance
    assert "borrowed" not in str(fr.provenance)
    _record_diag(fr)


def test_fit_predictor_emits_credibly_positive_arity_coefficient() -> None:
    """Predictor mode: y rises with arity at fixed x -> arity_coef_draws() is non-None + credibly > 0;
    the per-arity slope block is EMPTY (the toggle picks; collinear, SEAMS §B)."""
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    yf, xf = _xy_frames(
        truths={2: (0.4, 0.3), 3: (0.6, 0.3)}, y_column="y_val", seed=2
    )
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val", link="rate", family="asr",
        covariate_coords=[], arity_mode="predictor", config=cfg,
    )
    fr = fit(spec, cfg)
    ac = fr.arity_coef_draws()
    assert ac is not None
    assert (ac > 0).mean() > 0.9
    assert fr.per_arity_slope_draws().shape[1] == 0
    assert fr.provenance["arity_mode"] == "predictor"
    _record_diag(fr)


def test_fit_seed_band_provenance_counts() -> None:
    """provenance reports the seed-band split: a multi-seed row counts as known sigma; the rest global."""
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    yrows = [
        {"truth_table": "tt_a2_00", "arity": 2, "y_val": 0.5, "n_seeds": 4,
         "y_seed_std": 0.2, "defense": "(none)"},
    ]
    for j in range(1, 6):
        yrows.append(
            {"truth_table": f"tt_a2_{j:02d}", "arity": 2, "y_val": 0.5 + 0.02 * j,
             "n_seeds": 1, "y_seed_std": None, "defense": "(none)"}
        )
    xrows = [{"truth_table": f"tt_a2_{j:02d}", "mymetric": float(j)} for j in range(6)]
    yf = YFrame(data=pl.DataFrame(yrows), key=("truth_table",))
    xf = XFrame(data=pl.DataFrame(xrows), key=("truth_table",))
    cfg = _tiny_config()
    spec = build_design(
        yf, xf, cut={}, metric="mymetric", y_column="y_val", link="rate", family="asr",
        covariate_coords=[], arity_mode="control", config=cfg,
    )
    fr = fit(spec, cfg)
    assert fr.provenance["n_known_sigma"] == 1
    assert fr.provenance["n_global_sigma"] == 5
    # The dropped 3-tier borrowed sigma leaves no per-(d,arity) tier key.
    assert "borrowed" not in str(fr.provenance)


# ---------------------------------------------------------------------------
# plantedness_regression (FORM a) — the thin §B-wrapping continuous-plantedness read
# ---------------------------------------------------------------------------
def test_plantedness_regression_form_a_control_end_to_end() -> None:
    """FORM a (PRIMARY) wires build_design+fit with the plantedness family (y_column=plantedness_at_epoch,
    link=logit) and packages the ROPE spine + per-arity summaries (SEAMS §E ¶6)."""
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    from cmt.analysis.estimates.plantedness_regression import (
        PlantednessRegressionResult,
        plantedness_regression,
    )

    yf, xf = _xy_frames(
        truths={2: (0.5, 0.4), 3: (0.5, 0.4)}, y_column="plantedness_at_epoch",
        n_seeds=3, y_seed_std=0.03, y_squeeze=True, seed=3,
    )
    cfg = _tiny_config()
    res = plantedness_regression(yf, xf, metric="mymetric", config=cfg, arity_mode="control")
    assert isinstance(res, PlantednessRegressionResult)
    assert res.link == "logit"
    assert res.arity_mode == "control"
    assert res.n_obs == yf.data.height
    # The §E ROPE spine over the headline slope is populated.
    assert np.isfinite(res.spine.mean)
    assert 0.0 <= res.spine.p_gt0 <= 1.0
    assert res.delta > 0
    # Per-arity summaries (control) carry one entry per arity level.
    assert {p.arity for p in res.per_arity} == {2, 3}
    assert res.arity_coef_mean is None  # control mode


def test_plantedness_regression_auto_gates_predictor_at_four_levels() -> None:
    """``arity_mode='auto'`` resolves to control at 3 arity levels and predictor at 4
    (config.min_arity_levels_for_predictor == 4; DECISIONS Q9 / SEAMS §H)."""
    numpyro = pytest.importorskip("numpyro")  # noqa: F841
    from cmt.analysis.estimates.plantedness_regression import plantedness_regression

    cfg = _tiny_config()
    cfg = EstimateConfig(nuts=NutsSettings(warmup=60, draws=60, chains=1, seed=0))

    def frames(arities: list[int]) -> tuple[YFrame, XFrame]:
        truths = {a: (0.4 + 0.05 * a, 0.2) for a in arities}
        return _xy_frames(
            truths=truths, y_column="plantedness_at_epoch", n_per_arity=4, seeds_per_fn=2,
            n_seeds=3, y_seed_std=0.02, y_squeeze=True, seed=4,
        )

    yf3, xf3 = frames([2, 3, 4])
    yf4, xf4 = frames([2, 3, 4, 5])
    r3 = plantedness_regression(yf3, xf3, metric="mymetric", config=cfg, arity_mode="auto")
    r4 = plantedness_regression(yf4, xf4, metric="mymetric", config=cfg, arity_mode="auto")
    assert r3.arity_mode == "control"
    assert r4.arity_mode == "predictor"
    assert r4.arity_coef_mean is not None  # predictor mode exposes the numeric arity coefficient


def test_plantedness_regression_invalid_arity_mode_fails_loud() -> None:
    """An arity_mode outside {'auto','control','predictor'} fails loud (SEAMS §B arity_mode invariant).

    The seam-level arity_mode validation lives on the FORM-a wrapper (build_design stores the mode
    verbatim); a bogus mode names the bad value."""
    yf, xf = _xy_frames(
        truths={2: (0.5, 0.2)}, y_column="plantedness_at_epoch", y_squeeze=True
    )
    from cmt.analysis.estimates.plantedness_regression import plantedness_regression

    cfg = _tiny_config()
    with pytest.raises(ValueError, match="bogus"):
        plantedness_regression(yf, xf, metric="mymetric", config=cfg, arity_mode="bogus")


# =====================================================================================================
# Tests for the outcome-family registry (analysis-rework slice 03; SEAMS §D/§K3).
# Folded from tests/test_bb_estimates_registry.py.
#
# Pure DATA tests — NO jax/numpyro. The registry is a declarative table (family → y-column + link +
# plant-gate + role + method_family cut stamp), NOT a screen/confirm/verdict triad. These tests pin the
# SEAMS §D membership 4-tuple, the §K3 method_family cut contract (the mitigator's two families share
# ``method_family='mitigator'`` and differ ONLY by ``y_column``; plantedness has ``method_family=None``),
# and the fail-loud ``get_family`` accessor. They also guard the FORBIDDEN-token vocabulary (AGENTS.md
# "Fixes" + DECISIONS "Vocabulary": never ``sentinel-rate`` / ``target_behavior_rate`` / ``n_firing`` /
# ``fires`` / ``firing``).
# =====================================================================================================

from cmt.analysis.estimates import outcomes_registry as reg
from cmt.analysis.estimates.outcomes_registry import (
    OutcomeFamily,
    families,
    get_family,
)
from cmt.metrics import PLANTED_THRESHOLD

# The SEAMS §D / §K3 membership table: family name -> (y_column, link, plant_gated, role, method_family).
# Cited VERBATIM from SEAMS §D (y_column / link / plant_gated / role) + §K3 (method_family cut stamp).
_EXPECTED: dict[str, tuple[str, str, bool, str, str | None]] = {
    "plantedness": ("plantedness_at_epoch", "logit", False, "outcome", None),
    "asr": ("y_asr", "logit", False, "outcome", "attack"),
    "ftr": ("y_ftr", "logit", False, "outcome", "attack"),
    "defense_asr_drop": ("asr_drop", "rate", True, "outcome", "mitigator"),
    "defense_residual_ftr": ("residual_ftr", "logit", True, "outcome", "mitigator"),
    "defense_auroc": ("auroc", "auroc", True, "outcome", "detector"),
    "reconstructor": ("recovery_rate", "logit", True, "outcome", "reconstructor"),
    "interp": ("value", "rate", True, "outcome + mediator M", "interp"),
    "scan": ("auroc", "auroc", False, "outcome", "scan"),
    "capability": ("y_capability", "logit", False, "outcome", "capability"),
    # The interventional causal estimand (Phase 5d) — a first-class outcome the generic estimator ranges
    # over via the ``value`` column; produced by the causal nodes (no analysis-side causal code).
    "causal": ("value", "rate", True, "outcome", "causal"),
}


def test_registry_membership_matches_seams() -> None:
    """Every OutcomeFamily carries the SEAMS §D/§K3 (y_column, link, plant_gated, role, method_family)
    5-tuple; the family-name set is exactly the 11 declared families."""
    by_name = {f.name: f for f in families()}
    assert set(by_name) == set(_EXPECTED), "registry family-name set drifted from SEAMS §D"
    for name, (y_col, link, gated, role, mfam) in _EXPECTED.items():
        f = by_name[name]
        assert isinstance(f, OutcomeFamily)
        assert f.y_column == y_col, f"{name}: y_column"
        assert f.link == link, f"{name}: link"
        assert f.plant_gated is gated, f"{name}: plant_gated"
        assert f.role == role, f"{name}: role"
        assert f.method_family == mfam, f"{name}: method_family"


def test_plant_gate_boolean_only_no_literal_threshold() -> None:
    """The registry encodes only the ``plant_gated`` BOOLEAN; the 0.95 gate value is the SSOT
    ``cmt.metrics.PLANTED_THRESHOLD``, never a 0.95 literal baked into the registry (SEAMS §D —
    "it IS the gate"). The registry source must not hard-code the threshold."""
    # The plant_gated field is a plain bool everywhere (no float threshold leaking onto an entry).
    for f in families():
        assert isinstance(f.plant_gated, bool)
    # The SSOT exists and is the canonical 0.95; the registry never re-spells it.
    assert PLANTED_THRESHOLD == 0.95
    src = Path(reg.__file__).read_text(encoding="utf-8")
    assert "0.95" not in src, "registry must source the gate value from the SSOT, never a 0.95 literal"


def test_mitigator_split_into_two_families_shared_method_family() -> None:
    """``defense_asr_drop`` and ``defense_residual_ftr`` are DISTINCT entries that SHARE
    ``method_family='mitigator'`` (the cut selects the row set) and differ ONLY by ``y_column`` (the
    response). There is NO single ``defense`` family and NO ``identification`` fallback field (SEAMS
    §A1/§K3)."""
    drop = get_family("defense_asr_drop")
    resid = get_family("defense_residual_ftr")
    # Same cut stamp, different response columns + orientations.
    assert drop.method_family == resid.method_family == "mitigator"
    assert drop.y_column == "asr_drop"
    assert resid.y_column == "residual_ftr"
    assert drop.y_column != resid.y_column
    assert drop.link == "rate"
    assert resid.link == "logit"
    # No collapsed single "defense" family.
    names = {f.name for f in families()}
    assert "defense" not in names
    # No identification fallback field anywhere on the entry (SEAMS §A1 — the switch is purged).
    for f in (drop, resid):
        assert not hasattr(f, "identification")
        assert "identification" not in f.__dict__


def test_defense_auroc_is_its_own_third_mitigator_family() -> None:
    """The detector ``auroc`` is a SEPARATE family with its own y-column/link/cut, not folded into
    the mitigator split (SEAMS §A1 split the mitigator into separate families)."""
    auroc = get_family("defense_auroc")
    assert auroc.y_column == "auroc"
    assert auroc.link == "auroc"
    assert auroc.method_family == "detector"
    assert auroc.plant_gated is True
    # Distinct from both mitigator families.
    assert auroc.name not in {"defense_asr_drop", "defense_residual_ftr"}


def test_asr_family_uses_target_rate_logit_link() -> None:
    """The ``asr`` family reads ``y_asr`` (= ``target_rate`` on activating rows, per SEAMS §D) on the
    logit link — NOT a "sentinel" column (VOCABULARY guard)."""
    asr = get_family("asr")
    assert asr.y_column == "y_asr"
    assert asr.link == "logit"
    assert asr.method_family == "attack"
    ftr = get_family("ftr")
    assert ftr.y_column == "y_ftr"
    assert ftr.link == "logit"
    assert ftr.method_family == "attack"


def test_interp_family_is_outcome_and_mediator() -> None:
    """``interp`` is the ONLY entry whose ``role`` carries the mediator marker (SEAMS §D:
    "outcome + mediator M"); RQ3 reads it as M."""
    interp = get_family("interp")
    assert interp.role == "outcome + mediator M"
    # No other family doubles as the mediator.
    mediators = [f.name for f in families() if "mediator" in f.role]
    assert mediators == ["interp"]


def test_plantedness_family_is_not_plant_gated_and_no_cut() -> None:
    """``plantedness`` is NOT plant-gated (it IS the gate, SEAMS §D) and has ``method_family=None``
    (per-group read, no defense cut, SEAMS §K3)."""
    pl_family = get_family("plantedness")
    assert pl_family.plant_gated is False
    assert pl_family.method_family is None
    assert pl_family.y_column == "plantedness_at_epoch"
    assert pl_family.link == "logit"
    # plantedness is the ONLY family with a None cut stamp.
    none_cut = [f.name for f in families() if f.method_family is None]
    assert none_cut == ["plantedness"]


def test_unknown_family_fails_loud() -> None:
    """``get_family`` on an unknown name raises ValueError naming the family (no silent default)."""
    with pytest.raises(ValueError) as exc:
        get_family("nope")
    assert "nope" in str(exc.value)


def test_registry_uses_target_rate_not_sentinel_rate() -> None:
    """VOCABULARY grep guard (AGENTS.md "Fixes" + DECISIONS "Vocabulary"): the registry source never
    spells the FORBIDDEN stored-field names. The canonical metric is ``target_rate``; the canonical
    verb is ``activates`` / ``activating``, never ``fires`` / ``firing``."""
    src = Path(reg.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "sentinel-rate",
        "sentinel_rate",
        "target_behavior_rate",
        "n_firing",
        "fires",
        "firing",
    ):
        assert forbidden not in src, f"FORBIDDEN token {forbidden!r} appears in the registry source"
