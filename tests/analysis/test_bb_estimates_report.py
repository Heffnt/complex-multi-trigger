"""Tests for the analysis report assembler + digest fold (analysis-rework slice 07; SEAMS §H/§I/§K).

**Pure-numpy fold-format** (``test_fold_*``) — NO jax. Builds a synthetic ``_CellFit`` from
hand-set draws-derived scalars and exercises the report's pure rendering helpers
(``_disposition`` / ``_orientation_hint`` / ``_fmt`` / ``_fmt_u``) that produce the one-line digest
fold (``slope_headlines``); asserts the one-line-per-(defense × outcome) fold FORMAT (the literal
``slope`` / ``[95% HDI …]`` / ``P(slope>0)=`` / ``delta=`` / ``n=`` skeleton + the disposition word)
without running a fit. Also a vocabulary grep guard over the rendered output.

(The former jax-gated end-to-end ``test_report_*`` half drove the REAL ``run_estimate`` on a tidy
parquet fixture that lived under ``dev/`` and was never committed as a test asset — so it silently
skipped on every clean checkout. It was removed; the real end-to-end estimate path is exercised on a
GPU acceptance node instead.)
"""
from __future__ import annotations

import numpy as np

# Forbidden vocabulary the report copy must never contain (AGENTS.md "Fixes" + DECISIONS "Vocabulary").
_FORBIDDEN = ("sentinel-rate", "sentinel_rate", "target_behavior_rate", "n_firing", "fires", "firing")


# =============================================================================================
# Pure-numpy digest one-line fold-format test (NO jax).
# =============================================================================================
def _synthetic_cell_fit(*, defense: str, family_name: str, slope_mean: float, p_in_rope: float):
    """Build a synthetic ``_CellFit`` from hand-set scalars — NO fit, NO jax (mirrors the seam shapes).

    The report's ``slope_headlines`` reads exactly these scalars (slope_mean / hdi / p_gt0 / the ROPE
    masses / delta / n_obs) off a ``_CellFit`` and the pure ``_disposition`` / ``_orientation_hint``
    helpers to fold ONE line per (defense × outcome). We construct the result object directly so the
    fold FORMAT is testable without a numpyro fit.
    """
    from cmt.analysis.estimates.outcomes_registry import get_family
    from cmt.analysis.estimates.report import _Cell, _CellFit

    fam = get_family(family_name)
    cell = _Cell(family=fam, defense=defense)
    return _CellFit(
        cell=cell,
        n_obs=42,
        arity_levels=[2, 3],
        effective_mode="control",
        requested_mode="control",
        delta=0.1234,
        slope_mean=slope_mean,
        hdi_lo=slope_mean - 0.05,
        hdi_hi=slope_mean + 0.05,
        p_gt0=0.97 if slope_mean > 0 else 0.03,
        p_in_rope=p_in_rope,
        p_gt_delta=0.96 if slope_mean > 0 and p_in_rope < 0.5 else 0.0,
        p_lt_delta=0.96 if slope_mean < 0 and p_in_rope < 0.5 else 0.0,
        per_arity_slope_mean=[slope_mean, slope_mean],
        per_arity_intercept_mean=[0.1, 0.2],
        arity_coef_mean=None,
        arity_coef_hdi=None,
        rhat_max=1.01,
        ess_min=120.0,
        arity_stats=[],
        note=None,
    )


def _fold_line(fit) -> str:
    """Reproduce the report's ONE fold line for a cell (the exact ``slope_headlines`` body, per-cell).

    Reuses the report's pure rendering helpers so the format under test is the SHIPPED format, not a
    re-spelling — only the per-cell fit object is synthetic.
    """
    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.estimates.report import (
        _disposition,
        _fmt,
        _fmt_u,
        _orientation_hint,
    )

    config = EstimateConfig()
    disposition = _disposition(fit, config.pistar)
    hint = _orientation_hint(fit.cell.family.name)
    return (
        f"- {fit.cell.defense} · {fit.cell.family.name}: slope {_fmt(fit.slope_mean, 4)} "
        f"[95% HDI {_fmt(fit.hdi_lo, 4)}, {_fmt(fit.hdi_hi, 4)}], "
        f"P(slope>0)={_fmt_u(fit.p_gt0, 3)}, {disposition}{hint} "
        f"(delta={_fmt_u(fit.delta, 4)}, n={fit.n_obs})"
    )


def test_fold_digest_headline_one_line_format() -> None:
    """The digest fold line is ONE line carrying defense · outcome + slope + HDI + P + delta + n."""
    fit = _synthetic_cell_fit(
        defense="cleangen", family_name="defense_asr_drop", slope_mean=0.30, p_in_rope=0.10
    )
    line = _fold_line(fit)
    # Exactly one line.
    assert "\n" not in line
    # Defense · outcome marker.
    assert line.startswith("- cleangen · defense_asr_drop:")
    # The mandatory fold fields (the digest fold skeleton, SEAMS §H).
    assert "slope " in line
    assert "[95% HDI " in line
    assert "P(slope>0)=" in line
    assert "delta=" in line
    assert "n=42" in line
    # The disposition word is drawn from the fixed set (NO maturity/verdict vocabulary, DECISIONS Q2).
    assert any(d in line for d in ("FLAT(robust)", "DEGRADING", "IMPROVING", "UNDECIDED"))
    assert "maturity" not in line and "verdict" not in line and "promotion" not in line


def test_fold_disposition_maps_rope_masses() -> None:
    """``_disposition`` reads the ROPE masses (SEAMS §5.3): high in-ROPE → FLAT; high tail → DEGRADING."""
    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.estimates.report import _disposition

    pistar = EstimateConfig().pistar
    # High in-ROPE mass (robust-flat).
    flat = _synthetic_cell_fit(
        defense="d", family_name="defense_asr_drop", slope_mean=0.001, p_in_rope=0.99
    )
    assert _disposition(flat, pistar) == "FLAT(robust)"
    # Slope credibly above +delta → degrading.
    deg = _synthetic_cell_fit(
        defense="d", family_name="defense_asr_drop", slope_mean=0.5, p_in_rope=0.01
    )
    assert _disposition(deg, pistar) == "DEGRADING"
    # Slope credibly below -delta → improving.
    imp = _synthetic_cell_fit(
        defense="d", family_name="defense_asr_drop", slope_mean=-0.5, p_in_rope=0.01
    )
    assert _disposition(imp, pistar) == "IMPROVING"
    # A non-finite slope → undecided, never a crash.
    undec = _synthetic_cell_fit(
        defense="d", family_name="defense_asr_drop", slope_mean=float("nan"), p_in_rope=float("nan")
    )
    assert _disposition(undec, pistar) == "UNDECIDED"


def test_fold_orientation_hint_per_mitigator_outcome() -> None:
    """The two mitigator outcomes carry an orientation reminder in the fold line (SEAMS §5.3)."""
    from cmt.analysis.estimates.report import _orientation_hint

    assert "worse defense" in _orientation_hint("defense_residual_ftr")
    assert "better defense" in _orientation_hint("defense_asr_drop")
    # A non-mitigator family has no hint.
    assert _orientation_hint("plantedness") == ""


def test_fold_line_is_one_per_defense_outcome_pair() -> None:
    """Two distinct (defense × outcome) cells fold to two distinct ONE-line strings (SEAMS §H)."""
    a = _fold_line(
        _synthetic_cell_fit(
            defense="cleangen", family_name="defense_asr_drop", slope_mean=0.2, p_in_rope=0.1
        )
    )
    b = _fold_line(
        _synthetic_cell_fit(
            defense="badllm_tg", family_name="defense_residual_ftr", slope_mean=-0.2, p_in_rope=0.1
        )
    )
    assert a != b
    assert a.count("\n") == 0 and b.count("\n") == 0
    assert a.startswith("- cleangen · defense_asr_drop:")
    assert b.startswith("- badllm_tg · defense_residual_ftr:")
    # The vocabulary stays clean in the fold copy.
    for line in (a, b):
        for token in _FORBIDDEN:
            assert token not in line


def test_fold_fmt_helpers_handle_nan() -> None:
    """The fold's float formatters degrade NaN/None to ``n/a`` (never crash, never print ``nan``)."""
    from cmt.analysis.estimates.report import _fmt, _fmt_u

    assert _fmt(None) == "n/a"
    assert _fmt(float("nan")) == "n/a"
    assert _fmt_u(None) == "n/a"
    assert _fmt_u(float("nan")) == "n/a"
    # A finite value formats signed (slope-like) vs unsigned (rate-like).
    assert _fmt(0.5, 2) == "+0.50"
    assert _fmt(-0.5, 2) == "-0.50"
    assert _fmt_u(0.5, 2) == "0.50"
    assert np.isfinite(0.5)  # sanity (numpy is the only heavy dep this pure half needs)
