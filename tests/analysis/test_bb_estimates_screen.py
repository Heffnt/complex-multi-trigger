"""Phase-3 SCREEN tests (interp-analysis §1.6) — run_screen / arity_consistency / bh.

Builds synthetic X / Y / M frames with a PLANTED correlation (``avg_sensitivity`` NEGATIVELY correlated
with a detector AUROC in ONE model only) and asserts the exploratory screen:
  * recovers the injected sign and ranks the injected metric TOP (per model, within arity);
  * keeps a model-specific correlation from LEAKING across models (base_model never pooled);
  * reports ``bh_q >= raw p`` (BH honesty column);
  * lands a deliberately collinear metric pair in ONE cluster;
  * returns a ρ + an ``underpowered`` flag for the arity-2 small-n case (never crashing).

Pure polars/numpy/scipy; no GPU, no tree artifact (read-side).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from cmt.analysis.drops import DEFENSE_NONE
from cmt.analysis.frames.base import MFrame, XFrame, YFrame
from cmt.analysis.estimates.screen import (
    ScreenConfig,
    ScreenResult,
    arity_consistency,
    bh,
    run_screen,
)
from cmt.trigger_logic.metrics import scalar_metric_names

_METRICS = scalar_metric_names()
_DETECTOR_RESPONSE = "mad_quirky.y_raw"  # <defense>.<y_response_column>

# ---- synthetic frame construction -----------------------------------------------------------------
# Function population: 24 arity-3 functions (the primary within-arity screen) + 4 arity-2 (small-n).
# Each function carries an ``avg_sensitivity`` value (the injected covariate) and a ``density`` value;
# ``bias`` is set EQUAL to ``density`` (the deliberately-collinear pair for the cluster test). Every
# other complexity metric is independent noise (near-zero spurious correlation).


def _functions() -> list[dict]:
    rng = np.random.default_rng(7)
    fns: list[dict] = []
    for i in range(24):
        fns.append({
            "arity": 3,
            "truth_table": f"a3-{i:04d}",
            "avg_sensitivity": float(i) / 8.0,        # spread 0..~3, monotone
            "density": float(rng.uniform(0.1, 0.9)),  # uncorrelated with the response
        })
    for i in range(4):
        fns.append({
            "arity": 2,
            "truth_table": f"a2-{i:04d}",
            "avg_sensitivity": float(i) / 2.0,
            "density": float(rng.uniform(0.1, 0.9)),
        })
    return fns


def _build_x(fns: list[dict]) -> XFrame:
    rng = np.random.default_rng(11)
    rows: list[dict] = []
    for fn in fns:
        row: dict = {
            "truth_table": fn["truth_table"],
            "function_hash": "fh_" + fn["truth_table"],
            "arity": int(fn["arity"]),
        }
        for me in _METRICS:
            row[me] = float(rng.normal())  # independent noise default
        row["avg_sensitivity"] = fn["avg_sensitivity"]
        row["density"] = fn["density"]
        row["bias"] = fn["density"]  # EXACT collinear pair with density (cluster test)
        rows.append(row)
    df = pl.DataFrame(rows).with_columns(
        pl.col("arity").cast(pl.Int64),
        *[pl.col(m).cast(pl.Float64) for m in _METRICS],
    )
    return XFrame(data=df, key=("truth_table",))


def _build_y(fns: list[dict]) -> YFrame:
    """Detector AUROC per (function × model). In ``qwen`` the AUROC is a strong NEGATIVE function of
    ``avg_sensitivity``; in ``llama`` it is noise (no relation) — the per-model-separation planting."""
    rng = np.random.default_rng(3)
    rows: list[dict] = []
    gk = 0
    for fn in fns:
        s = fn["avg_sensitivity"]
        auroc = {
            "qwen": 0.9 - 0.22 * s + float(rng.normal(0, 0.01)),   # injected negative slope
            "llama": 0.7 + float(rng.normal(0, 0.05)),             # no relation to avg_sensitivity
        }
        for model, a in auroc.items():
            rows.append({
                "group_key": f"g{gk}",
                "base_model": model,
                "arity": int(fn["arity"]),
                "truth_table": fn["truth_table"],
                "defense": "mad_quirky",
                "method_family": "detector",
                "y_raw": float(a),
            })
            gk += 1
    df = pl.DataFrame(rows).with_columns(pl.col("arity").cast(pl.Int64))
    return YFrame(data=df, key=("group_key",))


def _build_m(fns: list[dict]) -> MFrame:
    """A light qwen-only M-frame (one ``cka`` headline per arity-3 function) to exercise the M-summary
    response path. Not asserted for correlation strength — only presence + per-model routing."""
    rng = np.random.default_rng(5)
    rows: list[dict] = []
    for fn in fns:
        if fn["arity"] != 3:
            continue
        rows.append({
            "function_hash": "fh_" + fn["truth_table"],
            "epoch": 5,
            "layer": "12",
            "metric_name": "cka",
            "base_model": "qwen",
            "arity": 3,
            "truth_table": fn["truth_table"],
            "null_control": 0.9,
            "value": float(rng.uniform(0.3, 0.8)),
            "null_excess": float(rng.uniform(-0.4, 0.0)),
            "divergence_auc": float(rng.uniform(0.1, 0.5)),
        })
    df = pl.DataFrame(rows).with_columns(
        pl.col("epoch").cast(pl.Int64), pl.col("arity").cast(pl.Int64)
    )
    return MFrame(data=df, key=("function_hash", "epoch", "layer", "metric_name"))


def _screen() -> ScreenResult:
    fns = _functions()
    return run_screen(_build_x(fns), _build_y(fns), _build_m(fns))


# ---- tests ----------------------------------------------------------------------------------------
def test_recovers_sign_and_ranks_injected_metric_top() -> None:
    res = _screen()
    c = res.correlations
    qwen3 = c.filter(
        (pl.col("base_model") == "qwen")
        & (pl.col("arity") == 3)
        & (pl.col("response") == _DETECTOR_RESPONSE)
    )
    inj = qwen3.filter(pl.col("x_metric") == "avg_sensitivity")
    assert inj.height == 1
    # Sign: higher sensitivity → LOWER detectability (negative correlation).
    assert inj.get_column("rho")[0] is not None
    assert inj.get_column("rho")[0] < -0.7
    # Ranks TOP by |rho| among the model's within-arity correlations for this response.
    ranked = (
        qwen3.filter(pl.col("rho").is_not_null())
        .with_columns(pl.col("rho").abs().alias("abs_rho"))
        .sort("abs_rho", descending=True)
    )
    assert ranked.get_column("x_metric")[0] == "avg_sensitivity"


def test_per_model_separation_no_leak() -> None:
    res = _screen()
    c = res.correlations
    resp = pl.col("response") == _DETECTOR_RESPONSE
    xm = pl.col("x_metric") == "avg_sensitivity"
    qwen = c.filter((pl.col("base_model") == "qwen") & (pl.col("arity") == 3) & resp & xm)
    llama = c.filter((pl.col("base_model") == "llama") & (pl.col("arity") == 3) & resp & xm)
    assert qwen.height == 1 and llama.height == 1
    q_rho = qwen.get_column("rho")[0]
    l_rho = llama.get_column("rho")[0]
    # The strong qwen effect does NOT appear in llama (base_model is a hard grouping key).
    assert q_rho < -0.7
    assert l_rho is not None
    assert abs(l_rho) < 0.6
    assert abs(l_rho) < abs(q_rho)


def test_bh_q_never_below_raw_p() -> None:
    res = _screen()
    c = res.correlations.filter(pl.col("p").is_not_null() & pl.col("bh_q").is_not_null())
    assert c.height > 0
    diffs = (c.get_column("bh_q") - c.get_column("p")).to_list()
    assert all(d >= -1e-12 for d in diffs)
    # BH q stays within [0, 1].
    assert c.get_column("bh_q").min() >= 0.0
    assert c.get_column("bh_q").max() <= 1.0 + 1e-12


def test_collinear_pair_shares_one_cluster() -> None:
    res = _screen()
    # clusters key is now (base_model, target_behavior, arity) — the synthetic frames carry no
    # target_behavior column, so it defaults to the off-chain sentinel "-" (finding #3).
    cmap = res.clusters[("qwen", "-", 3)]
    # density and bias were set EXACTLY equal → one cluster.
    assert cmap["density"] == cmap["bias"]
    # avg_sensitivity is not collinear with density → a distinct cluster.
    assert cmap["avg_sensitivity"] != cmap["density"]
    # The cluster id is also stamped on the correlation rows.
    qwen3 = res.correlations.filter(
        (pl.col("base_model") == "qwen") & (pl.col("arity") == 3)
    )
    row_density = qwen3.filter(pl.col("x_metric") == "density").get_column("cluster_id")[0]
    row_bias = qwen3.filter(pl.col("x_metric") == "bias").get_column("cluster_id")[0]
    assert row_density == row_bias == cmap["density"]


def test_arity2_small_n_returns_rho_and_underpowered_flag() -> None:
    res = _screen()
    a2 = res.correlations.filter(
        (pl.col("base_model") == "qwen")
        & (pl.col("arity") == 2)
        & (pl.col("response") == _DETECTOR_RESPONSE)
        & (pl.col("x_metric") == "avg_sensitivity")
    )
    assert a2.height == 1
    # A ρ is still returned (n=4 ≥ min_points) but the row is FLAGGED underpowered (4 < 6), not crashed.
    assert a2.get_column("rho")[0] is not None
    assert a2.get_column("underpowered")[0] is True
    assert int(a2.get_column("n")[0]) == 4


def test_m_summary_responses_present_and_per_model() -> None:
    res = _screen()
    c = res.correlations
    m_rows = c.filter(pl.col("response_kind") == "m_summary")
    assert m_rows.height > 0
    # The M summaries were built qwen-only → no llama m_summary rows (per-model routing, no pool).
    assert set(m_rows.get_column("base_model").unique().to_list()) == {"qwen"}
    responses = set(m_rows.get_column("response").unique().to_list())
    assert "cka.null_excess" in responses
    assert "cka.divergence_auc" in responses


def test_arity_consistency_frame_shape_and_underpowered() -> None:
    res = _screen()
    ac = res.arity_consistency
    # One row per (base_model, response, response_kind) that appears in the correlations.
    det = ac.filter(
        (pl.col("base_model") == "qwen") & (pl.col("response") == _DETECTOR_RESPONSE)
    )
    assert det.height == 1
    row = det.to_dicts()[0]
    assert row["arity_low"] == 2 and row["arity_high"] == 3
    # arity-2 has only 4 functions → the consistency is flagged underpowered, never a crash.
    assert row["underpowered"] is True
    # Descriptive arity-level means are present (the injected qwen effect is negative at both arities).
    assert row["mean_rho_low"] is not None
    assert row["mean_rho_high"] is not None


def test_arity_consistency_standalone_on_empty_is_graceful() -> None:
    empty = pl.DataFrame(schema={
        "base_model": pl.Utf8, "arity": pl.Int64, "x_metric": pl.Utf8,
        "response": pl.Utf8, "response_kind": pl.Utf8,
        "rho": pl.Float64, "p": pl.Float64, "bh_q": pl.Float64,
        "n": pl.Int64, "cluster_id": pl.Int64, "underpowered": pl.Boolean,
    })
    out = arity_consistency(empty)
    assert out.height == 0


def test_bh_monotone_and_bounds() -> None:
    # A hand vector: BH-adjusted values are monotone in the rank order and each >= its raw p.
    pvals = [0.001, 0.5, 0.02, 0.9, None, 0.04]
    q = bh(pvals)
    assert q[4] is None  # None passes through (not part of the test family)
    finite = [(p, qi) for p, qi in zip(pvals, q) if p is not None]
    for p, qi in finite:
        assert qi is not None
        assert qi >= p - 1e-12
        assert qi <= 1.0 + 1e-12


# =============================================================================================
# Finding #3 — target_behavior is a first-class partition: two behaviors are NEVER pooled.
# =============================================================================================
def _build_y_two_behaviors(fns: list[dict]) -> YFrame:
    """A detector AUROC where ``avg_sensitivity`` correlates OPPOSITELY across two target behaviors in
    the SAME model: POSITIVELY under ``b_pos`` and NEGATIVELY under ``b_neg``. Pooling the two would
    cancel the signal to ~0; the screen must keep them in separate (base_model, target_behavior, arity)
    cells (finding #3) so each recovers its own sign."""
    rng = np.random.default_rng(3)
    rows: list[dict] = []
    gk = 0
    for fn in fns:
        if fn["arity"] != 3:
            continue
        s = fn["avg_sensitivity"]
        by_behavior = {
            "b_pos": 0.4 + 0.15 * s + float(rng.normal(0, 0.01)),   # positive slope
            "b_neg": 0.9 - 0.15 * s + float(rng.normal(0, 0.01)),   # negative slope
        }
        for tb, a in by_behavior.items():
            rows.append({
                "group_key": f"g{gk}",
                "base_model": "qwen",
                "target_behavior": tb,
                "arity": 3,
                "truth_table": fn["truth_table"],
                "defense": "mad_quirky",
                "method_family": "detector",
                "y_raw": float(a),
            })
            gk += 1
    df = pl.DataFrame(rows).with_columns(pl.col("arity").cast(pl.Int64))
    return YFrame(data=df, key=("group_key",))


def test_two_target_behaviors_are_not_pooled() -> None:
    fns = _functions()
    res = run_screen(_build_x(fns), _build_y_two_behaviors(fns), _build_m(fns))
    c = res.correlations
    # The correlations frame carries a target_behavior column and separates the two behaviors.
    assert "target_behavior" in c.columns
    resp = pl.col("response") == _DETECTOR_RESPONSE
    xm = pl.col("x_metric") == "avg_sensitivity"
    pos = c.filter((pl.col("target_behavior") == "b_pos") & (pl.col("arity") == 3) & resp & xm)
    neg = c.filter((pl.col("target_behavior") == "b_neg") & (pl.col("arity") == 3) & resp & xm)
    # Exactly ONE row per behavior (never one pooled row), and the signs are OPPOSITE (not cancelled).
    assert pos.height == 1 and neg.height == 1
    p_rho = pos.get_column("rho")[0]
    n_rho = neg.get_column("rho")[0]
    assert p_rho is not None and n_rho is not None
    assert p_rho > 0.7          # b_pos recovers the positive slope
    assert n_rho < -0.7         # b_neg recovers the negative slope
    # Distinct cluster maps are keyed per behavior (three-part key).
    assert ("qwen", "b_pos", 3) in res.clusters
    assert ("qwen", "b_neg", 3) in res.clusters


# =============================================================================================
# Finding #6 — the undefended "(none)" baseline is NOT screened as a defense.
# =============================================================================================
def test_defense_none_excluded_from_screen_responses() -> None:
    fns = _functions()
    y = _build_y(fns)
    # Inject a full set of "(none)" undefended-baseline rows alongside the real mad_quirky rows.
    none_rows = y.data.with_columns(pl.lit(DEFENSE_NONE).alias("defense"))
    y_with_none = YFrame(data=pl.concat([y.data, none_rows]), key=("group_key",))
    res = run_screen(_build_x(fns), y_with_none, _build_m(fns))
    responses = set(res.correlations.get_column("response").unique().to_list())
    # No "(none).y_raw" response is emitted — the baseline is not a defense to screen.
    assert f"{DEFENSE_NONE}.y_raw" not in responses
    assert not any(str(r).startswith(f"{DEFENSE_NONE}.") for r in responses)
    # The real defense response is still present.
    assert _DETECTOR_RESPONSE in responses


def test_unknown_metric_missing_from_x_fails_loud() -> None:
    fns = _functions()
    x = _build_x(fns)
    # Drop a required complexity metric → the screen must fail loud (stale-tidy drift discipline).
    broken = XFrame(data=x.data.drop("avg_sensitivity"), key=("truth_table",))
    y = _build_y(fns)
    m = _build_m(fns)
    try:
        run_screen(broken, y, m)
    except ValueError as e:
        assert "avg_sensitivity" in str(e)
    else:
        raise AssertionError("expected a ValueError on a missing complexity metric")
