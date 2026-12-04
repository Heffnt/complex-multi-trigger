"""Phase-5 REPORT WIRING tests (interp-analysis-infrastructure §1.8 / §2 PHASE 5).

Covers ``cmt.analysis.estimates.report._render_rqa`` (the RQ-A representation-laws SCREEN block) and
``_render_rqb`` (the RQ-B observational-mediation block), on a small synthetic ``Frames`` bundle (X
complexity metrics + a detector Y outcome + an interp M-summary), plus the graceful-absence path and a
check that ``_render_rq3`` (the interventional causal-node pointer, untouched by this phase) still
renders. Pure polars/numpy; the RQ-B mediation fit is driven through a monkeypatched ``fit_nuts`` seam
(mirrors ``tests/analysis/test_bb_estimates_mediation.py``) so the gate stays CPU-only with no numpyro /
jax dependency.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.estimates.types import Frames
from cmt.analysis.frames.base import MFrame, XFrame, YFrame
from cmt.analysis.friendly import W_CONTEXT_COLUMNS
from cmt.trigger_logic.metrics import scalar_metric_names

_METRICS = scalar_metric_names()


# =============================================================================================
# Synthetic frame construction (mirrors tests/analysis/test_bb_estimates_screen.py +
# tests/analysis/test_bb_estimates_mediation.py's tiny-frame conventions).
# =============================================================================================
def _wctx(base_model: str) -> dict[str, str]:
    ctx = {w: "-" for w in W_CONTEXT_COLUMNS}
    ctx["base_model"] = base_model
    return ctx


def _functions() -> list[dict[str, Any]]:
    rng = np.random.default_rng(7)
    fns: list[dict[str, Any]] = []
    for i in range(10):
        fns.append({
            "arity": 3,
            "truth_table": f"a3-{i:04d}",
            "function_hash": f"fh_a3-{i:04d}",
            "avg_sensitivity": float(i) / 4.0,
            "density": float(rng.uniform(0.1, 0.9)),
        })
    return fns


def _build_x(fns: list[dict[str, Any]]) -> XFrame:
    rng = np.random.default_rng(11)
    rows: list[dict[str, Any]] = []
    for fn in fns:
        row: dict[str, Any] = {
            "truth_table": fn["truth_table"],
            "function_hash": fn["function_hash"],
            "arity": int(fn["arity"]),
        }
        for me in _METRICS:
            row[me] = float(rng.normal())
        row["avg_sensitivity"] = fn["avg_sensitivity"]
        row["density"] = fn["density"]
        rows.append(row)
    df = pl.DataFrame(rows).with_columns(
        pl.col("arity").cast(pl.Int64), *[pl.col(m).cast(pl.Float64) for m in _METRICS]
    )
    return XFrame(data=df, key=("truth_table",))


def _build_y(fns: list[dict[str, Any]]) -> YFrame:
    """A ``conf`` detector outcome, qwen with an injected negative slope on ``avg_sensitivity``, llama
    as noise (per-model separation) -- plus the full W-context + ``function_hash`` + ``planted`` so the
    RQ-B mediation join is exercisable."""
    rng = np.random.default_rng(3)
    rows: list[dict[str, Any]] = []
    gk = 0
    for fn in fns:
        s = fn["avg_sensitivity"]
        aurocs = {
            "qwen": 0.9 - 0.20 * s + float(rng.normal(0, 0.01)),
            "llama": 0.7 + float(rng.normal(0, 0.05)),
        }
        for model, a in aurocs.items():
            rows.append({
                "group_key": f"g{gk}",
                "function_hash": fn["function_hash"],
                "arity": int(fn["arity"]),
                "truth_table": fn["truth_table"],
                "defense": "conf",
                "method_family": "detector",
                "y_raw": float(a),
                "planted": True,
                **_wctx(model),
            })
            gk += 1
    df = pl.DataFrame(rows).with_columns(pl.col("arity").cast(pl.Int64))
    return YFrame(data=df, key=("group_key",))


def _build_m(fns: list[dict[str, Any]]) -> MFrame:
    """A qwen-only ``cka`` interp M-summary (headline ``null_excess`` + ``divergence_auc``), carrying
    the full W-context + ``function_hash`` (the RQ-B join key)."""
    rng = np.random.default_rng(5)
    rows: list[dict[str, Any]] = []
    for fn in fns:
        rows.append({
            "function_hash": fn["function_hash"],
            "epoch": 5,
            "layer": "12",
            "metric_name": "cka",
            "arity": int(fn["arity"]),
            "truth_table": fn["truth_table"],
            "null_control": 0.9,
            "value": float(rng.uniform(0.3, 0.8)),
            "null_excess": float(rng.uniform(-0.4, 0.0)),
            "divergence_auc": float(rng.uniform(0.1, 0.5)),
            **_wctx("qwen"),
        })
    df = pl.DataFrame(rows).with_columns(
        pl.col("epoch").cast(pl.Int64), pl.col("arity").cast(pl.Int64)
    )
    return MFrame(data=df, key=("function_hash", "epoch", "layer", "metric_name"))


def _frames() -> Frames:
    fns = _functions()
    return Frames(x=_build_x(fns), y=_build_y(fns), m=_build_m(fns))


def _empty_frames() -> Frames:
    """A frame set with no interp/detector rows (the graceful-absence path)."""
    x = XFrame(
        data=pl.DataFrame({"truth_table": [], "arity": []}, schema={"truth_table": pl.Utf8, "arity": pl.Int64}),
        key=("truth_table",),
    )
    y = YFrame(
        data=pl.DataFrame({"group_key": []}, schema={"group_key": pl.Utf8}), key=("group_key",)
    )
    return Frames(x=x, y=y, m=None)


# =============================================================================================
# The deterministic OLS-based fake NUTS posterior (mirrors test_bb_estimates_mediation.py).
# =============================================================================================
class _FakePosterior:
    def __init__(self, draws: dict[str, np.ndarray]) -> None:
        self.draws = draws
        self.diagnostics: dict[str, np.ndarray] = {}
        self.provenance: dict[str, object] = {}


def _ols(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(coef, dtype=np.float64)


def _fake_fit_nuts(
    model: Any, data: dict[str, Any], settings: Any, *, noncentered_sites: tuple[str, ...] = ()
) -> _FakePosterior:
    X = np.asarray(data["X"], dtype=np.float64).reshape(-1)
    M = np.asarray(data["M"], dtype=np.float64).reshape(-1)
    Y = np.asarray(data["Y"], dtype=np.float64).reshape(-1)
    C = np.asarray(data["C"], dtype=np.float64)
    n = X.size
    ones = np.ones(n, dtype=np.float64)

    a = float(_ols(np.column_stack([ones, X]), M)[1]) if n else 0.0
    cols = [ones, M, X]
    if C.ndim == 2 and C.shape[1] > 0:
        cols.extend(C[:, j] for j in range(C.shape[1]))
    bc = _ols(np.column_stack(cols), Y) if n else np.zeros(3)
    b = float(bc[1]) if bc.size > 1 else 0.0
    cp = float(bc[2]) if bc.size > 2 else 0.0

    indirect_point = a * b
    total_point = a * b + cp
    rng = np.random.default_rng(0)
    ndraws = 200
    noise = 0.01
    indirect = indirect_point + rng.normal(0.0, noise, ndraws)
    total = total_point + rng.normal(0.0, noise, ndraws)
    return _FakePosterior({"indirect": indirect, "total": total})


@pytest.fixture(autouse=True)
def _mock_nuts(monkeypatch: Any) -> None:
    import cmt.analysis.estimates.mediation as mediation

    monkeypatch.setattr(mediation, "fit_nuts", _fake_fit_nuts)


# =============================================================================================
# _render_rqa — the RQ-A representation-laws SCREEN block.
# =============================================================================================
def test_render_rqa_nonempty_with_per_model_split() -> None:
    from cmt.analysis.estimates.report import _render_rqa

    lines = _render_rqa(_frames(), config=EstimateConfig())
    assert lines
    body = "\n".join(lines)
    assert "RQ-A" in body
    assert "Representation laws" in body
    # BH-q honesty column present.
    assert "bh_q" in body
    # Per-model headline, never pooled: qwen appears (the model with M-summary data); the block is
    # structured PER base_model, not a single pooled table.
    assert "base_model = `qwen`" in body


def test_render_rqa_no_pooling_note_present() -> None:
    from cmt.analysis.estimates.report import _render_rqa

    body = "\n".join(_render_rqa(_frames(), config=EstimateConfig()))
    assert "NEVER pooled" in body or "never pooled" in body.lower()


def test_render_rqa_graceful_no_data() -> None:
    from cmt.analysis.estimates.report import _render_rqa

    lines = _render_rqa(_empty_frames(), config=EstimateConfig())
    assert lines  # still non-empty markdown (header + a "no data" note)
    body = "\n".join(lines)
    assert "not computed" in body.lower() or "no interp" in body.lower()


# =============================================================================================
# _render_rqb — the RQ-B observational-mediation block.
# =============================================================================================
def test_render_rqb_nonempty_with_observational_caveat() -> None:
    from cmt.analysis.estimates.mediation import MEDIATION_CONSISTENT
    from cmt.analysis.estimates.report import _render_rqb

    lines = _render_rqb(_frames(), config=EstimateConfig())
    assert lines
    body = "\n".join(lines)
    assert "RQ-B" in body
    assert "OBSERVATIONAL" in body
    assert "NOT a causal claim" in body
    # The rendered verdict cell(s) carry the always-associational label.
    assert "conf" in body  # the defense name
    assert MEDIATION_CONSISTENT in body


def test_render_rqb_graceful_no_data() -> None:
    from cmt.analysis.estimates.report import _render_rqb

    lines = _render_rqb(_empty_frames(), config=EstimateConfig())
    assert lines
    body = "\n".join(lines)
    assert "OBSERVATIONAL" in body  # the caveat still renders even with nothing to compute
    assert "not computed" in body.lower()


def test_render_rqa_partitions_by_target_behavior() -> None:
    """Finding #3: the RQ-A block headers by (base_model, target_behavior) so two behaviors never pool
    into one cell. The synthetic frames carry a single behavior "-", which appears in the header."""
    from cmt.analysis.estimates.report import _render_rqa

    body = "\n".join(_render_rqa(_frames(), config=EstimateConfig()))
    assert "target_behavior = `-`" in body


def test_render_rqb_excludes_defense_none() -> None:
    """Finding #6: the undefended ``(none)`` baseline is NOT a defense — it never enters the RQ-B
    roster / mediation output, even when present on the Y-frame."""
    from cmt.analysis.drops import DEFENSE_NONE
    from cmt.analysis.estimates.report import _render_rqb

    fns = _functions()
    y = _build_y(fns)
    # Add a full set of "(none)" undefended-baseline rows alongside the real conf detector rows
    # (fresh group_keys so the Y-frame key stays unique).
    none_rows = y.data.with_columns(pl.lit(DEFENSE_NONE).alias("defense"))
    none_rows = none_rows.with_columns(
        (pl.lit("gn") + pl.arange(0, none_rows.height).cast(pl.Utf8)).alias("group_key")
    )
    y_with_none = YFrame(data=pl.concat([y.data, none_rows]), key=("group_key",))
    frames = Frames(x=_build_x(fns), y=y_with_none, m=_build_m(fns))
    body = "\n".join(_render_rqb(frames, config=EstimateConfig()))
    # The "(none)" baseline never appears as a defense cell in the RQ-B table.
    assert f"| {DEFENSE_NONE} |" not in body
    assert "conf" in body  # the real defense still renders


def test_render_rqb_notes_explicit_delta_fallback() -> None:
    """Finding #7: when no calibratable per-family seed band exists (the synthetic frames carry no
    y_seed_std), the fit uses the EXPLICIT global fallback δ and SURFACES it — never a silent 0.05."""
    from cmt.analysis.estimates.report import _render_rqb

    body = "\n".join(_render_rqb(_frames(), config=EstimateConfig()))
    assert "EXPLICIT global fallback" in body


def test_render_rqb_no_defended_outcomes_is_graceful() -> None:
    """An M-frame present but a Y-frame with no ``defense`` column -> graceful "no data", not a crash."""
    from cmt.analysis.estimates.report import _render_rqb

    fns = _functions()
    m = _build_m(fns)
    y = YFrame(
        data=pl.DataFrame({"group_key": ["g0"]}, schema={"group_key": pl.Utf8}), key=("group_key",)
    )
    x = _build_x(fns)
    frames = Frames(x=x, y=y, m=m)
    lines = _render_rqb(frames, config=EstimateConfig())
    body = "\n".join(lines)
    assert "not computed" in body.lower()


# =============================================================================================
# _render_rq3 — the interventional causal-node pointer stays intact (Phase 5 must NOT touch it).
# =============================================================================================
def test_render_rq3_still_renders() -> None:
    from cmt.analysis.estimates.report import _render_rq3

    lines = _render_rq3()
    assert lines
    body = "\n".join(lines)
    assert "RQ3" in body
    assert "causal" in body.lower()


# =============================================================================================
# slope_headlines — the digest fold gains the screen headline lines (§1.8), never raises.
# =============================================================================================
def test_slope_headlines_includes_screen_line_or_stays_robust() -> None:
    from cmt.analysis.estimates.report import _screen_headlines

    lines = _screen_headlines(_frames())
    # Robust: either it found a top-|rho| M-summary headline per model, or (degenerate synthetic data)
    # returns [] without raising. Assert the shape/format when non-empty.
    for line in lines:
        assert line.startswith("- RQ-A screen ")
        assert "rho " in line


def test_screen_headlines_empty_on_no_m_frame() -> None:
    from cmt.analysis.estimates.report import _screen_headlines

    assert _screen_headlines(_empty_frames()) == []
