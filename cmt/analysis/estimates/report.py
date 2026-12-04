"""analysis_report.md writer + the digest.md headline fold (SEAMS §H/§I/§K3/§K4/§K6). Slice 07.

``run_estimate`` is the CLI seam ``analysis/__main__.py`` calls. It is READ-ONLY: it reads
``tidy.parquet``, builds the X/Y/M frames (NO ``apply_twin_anchor`` / ``apply_baseline_diff`` — those are
deleted, SEAMS §A1), fits each registry y-column DIRECTLY through the frozen seams, renders markdown, and
folds one headline line per defense into ``digest.md``. It fits no model itself — it ORCHESTRATES the
slices 02-06 seams.

The numpyro leaves (``model`` / ``rq4``) are imported LAZILY inside the function bodies so a bare
``import cmt.analysis.estimates.report`` pulls in no heavy dependency (SEAMS §K6 / §I guard (c)).
PER-MODEL default (Q8): ``--model`` omitted ⇒ one report path per distinct base_model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from cmt.analysis.estimates.screen import ScreenResult

from cmt import config as bb_config
from cmt.analysis.drops import DEFENSE_NONE
from cmt.analysis.estimates.config import EstimateConfig
from cmt.analysis.estimates.outcomes_registry import OutcomeFamily, families
from cmt.analysis.estimates.types import Frames
from cmt.analysis.frames import (
    build_m_frame,
    build_x_frame,
    build_y_frame,
    load_tidy,
)
from cmt.analysis.frames.base import MFrame, XFrame, YFrame
from cmt.analysis.frames.y_frame import EpochPolicy
from cmt.trigger_logic import metrics as tl_metrics

# The pooled-across-models partition label (mixes models — flagged in the report header).
_POOLED_LABEL = "(pooled across base_model — mixes models)"
# The off-chain sentinel friendly.py uses for an absent level on a row.
_ABSENT = "-"
# The canonical complexity metric (AGENTS.md Fixes / metric-audit) the digest fold defaults to.
_DEFAULT_HEADLINE_METRIC = "avg_sensitivity"
# The per-``Frames`` memo attribute the RQ-A screen is cached under (finding #10 — the RQ-A render and
# the digest headline producer share ONE screen run per frames instance, never recompute the all-pairs
# screen twice). Stored via ``object.__setattr__`` (Frames is frozen).
_SCREEN_MEMO_ATTR = "_rqab_screen_memo"


# =============================================================================================
# Frame projection (NO anchoring — SEAMS §A1).
# =============================================================================================
def build_frames(tidy: pl.DataFrame, *, epoch_policy: EpochPolicy = "planted_epoch") -> Frames:
    """Project the (model-filtered) tidy into the X/Y/M bundle the estimators consume.

    NO anchoring step — ``apply_twin_anchor`` / ``apply_baseline_diff`` are deleted (SEAMS §A1). The
    model fits each registry y-column directly.

    ``epoch_policy`` is passed straight to :func:`build_y_frame`; the DEFAULT is unchanged. A
    trajectory reader may ask for ``EPOCH_ALL`` (one Y row per scored epoch), but the resulting frame
    is NOT fittable — ``build_design`` refuses per-epoch rows rather than pseudo-replicating them, so
    ``run_estimate`` deliberately does not expose the knob.
    """
    x = build_x_frame(tidy)
    y = build_y_frame(tidy, epoch_policy=epoch_policy)
    m = build_m_frame(tidy)
    return Frames(x=x, y=y, m=m)


# =============================================================================================
# Small rendering helpers.
# =============================================================================================
def _slug(text: str) -> str:
    """Lowercase + collapse every non-``[a-z0-9]`` run to a single ``_`` (per-model filename)."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "model"


def _fmt(value: float | None, places: int = 4) -> str:
    """Format a float for the report (``nan`` → ``n/a``; signed for slope-like quantities)."""
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    return f"{value:+.{places}f}" if places else f"{value:+.0f}"


def _fmt_u(value: float | None, places: int = 4) -> str:
    """Format an unsigned float (rate / probability)."""
    if value is None:
        return "n/a"
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    return f"{value:.{places}f}"


def _sign(mean: float) -> str:
    """+1 / 0 / -1 sign with a small dead zone (SEAMS §H per-arity sign column)."""
    if abs(mean) < 1e-12:
        return "0"
    return "+" if mean > 0 else "-"


# =============================================================================================
# The per-(defense × outcome) cell.
# =============================================================================================
@dataclass(frozen=True)
class _Cell:
    """One gradeable (family × defense) cell the report fits + renders."""

    family: OutcomeFamily
    defense: str | None  # None for a family with no defense axis (plantedness/asr/ftr/scan/cap)


def _cells_for(frames: Frames) -> list[_Cell]:
    """Enumerate the gradeable (family × defense) cells present on ``frames.y``.

    A family with no defense axis (``method_family is None`` for plantedness, or a non-defended
    method_family: ``attack`` / ``scan`` / ``capability``) yields ONE cell with
    ``defense=None``. A defended family (``mitigator`` / ``detector`` / ``reconstructor`` / ``interp``)
    yields one cell per distinct ``defense`` present on its method_family rows (SEAMS §K3).
    """
    y = frames.y.data
    cells: list[_Cell] = []
    # The method_families that carry a per-defense axis (SEAMS §K3 — mitigator/detector/reconstructor/
    # interp). attack/scan/capability are undefended; plantedness has method_family=None.
    defended_method_families = {"mitigator", "detector", "reconstructor", "interp"}
    for fam in families():
        mf = fam.method_family
        if mf is None:
            cells.append(_Cell(family=fam, defense=None))
            continue
        rows = y
        if "method_family" in y.columns:
            rows = rows.filter(pl.col("method_family") == mf)
        if mf in defended_method_families and "defense" in rows.columns:
            present = [
                str(d)
                for d in rows.get_column("defense").drop_nulls().unique().to_list()
                if str(d) not in (_ABSENT,)
            ]
            for d in sorted(present):
                cells.append(_Cell(family=fam, defense=d))
        else:
            cells.append(_Cell(family=fam, defense=None))
    return cells


def _cut_for(cell: _Cell) -> dict[str, str]:
    """The §B/§K3 Y-frame cut for one cell: ``{method_family, [defense]}``.

    ``defense_asr_drop`` and ``defense_residual_ftr`` BOTH stamp ``method_family="mitigator"`` and
    differ only by ``y_column`` (SEAMS §K3) — the cut selects the row set, the y_column picks the
    response. The plantedness family (``method_family is None``) carries no cut.
    """
    cut: dict[str, str] = {}
    if cell.family.method_family is not None:
        cut["method_family"] = cell.family.method_family
    if cell.defense is not None:
        cut["defense"] = cell.defense
    return cut


def _plant_gate_rows(y: pl.DataFrame, plant_gated: bool) -> pl.DataFrame:
    """Plant-gate the Y rows BEFORE ``build_design`` (SEAMS §K4 — ``build_design`` has no gate param)."""
    if plant_gated and "planted" in y.columns:
        return y.filter(pl.col("planted") == True)  # noqa: E712 — polars boolean filter
    return y


def _cut_rows(y: pl.DataFrame, cut: dict[str, str], plant_gated: bool) -> pl.DataFrame:
    """The Y rows for one cell: the cut filter + the (report-applied) plant gate (SEAMS §K4)."""
    rows = _plant_gate_rows(y, plant_gated)
    for col, val in cut.items():
        if col in rows.columns:
            rows = rows.filter(pl.col(col) == val)
    return rows


def _family_seed_std(y: pl.DataFrame, cut: dict[str, str], plant_gated: bool) -> np.ndarray:
    """The per-family ``y_seed_std`` array (plant-gated, cut) the report feeds ``calibrate_delta``."""
    rows = _cut_rows(y, cut, plant_gated)
    if "y_seed_std" not in rows.columns or rows.height == 0:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(
        [float(v) if v is not None else float("nan") for v in rows["y_seed_std"].to_list()],
        dtype=np.float64,
    )


def _joined_xy(
    y_rows: pl.DataFrame, x: XFrame, *, metric: str, y_column: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Join the cut Y rows to the X-frame metric on ``truth_table``; return ``(x, y, arity)`` numpy
    columns for the frequentist ``per_arity_correlations`` (SEAMS §E). Non-finite pairs are kept (the
    frequentist drops them itself)."""
    if y_rows.height == 0 or "truth_table" not in y_rows.columns:
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    x_sel_cols = [c for c in ("truth_table", metric) if c in x.data.columns]
    x_dedup = x.data.select(x_sel_cols).unique(subset=["truth_table"])
    joined = y_rows.join(x_dedup, on="truth_table", how="left")
    if metric not in joined.columns or y_column not in joined.columns:
        return (np.zeros(0), np.zeros(0), np.zeros(0))
    x_vals = np.asarray(
        [float(v) if v is not None else float("nan") for v in joined[metric].to_list()],
        dtype=np.float64,
    )
    y_vals = np.asarray(
        [float(v) if v is not None else float("nan") for v in joined[y_column].to_list()],
        dtype=np.float64,
    )
    arity_vals = np.asarray(
        [int(a) if a is not None else -1 for a in joined["arity"].to_list()], dtype=np.int64
    )
    return (x_vals, y_vals, arity_vals)


def _n_arity_levels(y_rows: pl.DataFrame) -> int:
    """Distinct ``arity`` levels present on the cut Y rows (the Q9 predictor-mode gate input)."""
    if "arity" not in y_rows.columns or y_rows.height == 0:
        return 0
    return len({int(a) for a in y_rows["arity"].drop_nulls().to_list()})


# =============================================================================================
# The per-cell fit result bundle (read off the frozen seams).
# =============================================================================================
@dataclass(frozen=True)
class _CellFit:
    """The numbers one cell's render + the digest fold consume (read off the §B/§E seams)."""

    cell: _Cell
    n_obs: int
    arity_levels: list[int]
    effective_mode: str
    requested_mode: str
    delta: float
    # Bayesian spine (SEAMS §E rope_report over pooled_slope_draws).
    slope_mean: float
    hdi_lo: float
    hdi_hi: float
    p_gt0: float
    p_in_rope: float
    p_gt_delta: float
    p_lt_delta: float
    # per-arity slopes + intercepts (control mode) / arity coef (predictor mode).
    per_arity_slope_mean: list[float]
    per_arity_intercept_mean: list[float]
    arity_coef_mean: float | None
    arity_coef_hdi: tuple[float, float] | None
    rhat_max: float
    ess_min: float
    # frequentist per-arity + pooled (SEAMS §E ArityStat list).
    arity_stats: list[Any]
    note: str | None  # a "skipped / degenerate" note, else None


def _fit_cell(
    cell: _Cell, frames: Frames, *, metric: str, requested_mode: str, config: EstimateConfig
) -> _CellFit:
    """Fit ONE cell through the frozen seams (SEAMS §B/§E) and read the report spine. Lazy numpyro."""
    # Lazy: the numpyro leaf stays out of a bare import (SEAMS §K6).
    from cmt.analysis.estimates.frequentist import per_arity_correlations
    from cmt.analysis.estimates.model import (
        PerEpochPseudoreplication,
        build_design,
        fit,
    )
    from cmt.analysis.estimates.rope import rope_report

    fam = cell.family
    cut = _cut_for(cell)
    y_rows = _cut_rows(frames.y.data, cut, fam.plant_gated)
    n_arity = _n_arity_levels(y_rows)
    # δ — data-derived per family unless pinned (SEAMS §E).
    seed_std = _family_seed_std(frames.y.data, cut, fam.plant_gated)
    delta = (
        float(config.delta)
        if config.delta is not None
        else _calibrate(seed_std, config)
    )
    # Q9 gate: predictor only at >= min_arity_levels_for_predictor; else control (SEAMS §H).
    effective_mode = (
        "predictor"
        if (requested_mode == "predictor" and n_arity >= config.min_arity_levels_for_predictor)
        else "control"
    )

    empty = _empty_cell_fit(cell, requested_mode, effective_mode, delta, n_arity)
    if y_rows.height == 0:
        return _with_note(empty, "no rows for this cut")

    # Frequentist per-arity + pooled (SEAMS §E) over the X→Y join.
    x_vals, y_vals, arity_vals = _joined_xy(
        y_rows, frames.x, metric=metric, y_column=fam.y_column
    )
    arity_stats: list[Any] = []
    if x_vals.size:
        try:
            arity_stats = per_arity_correlations(x_vals, y_vals, arity_vals)
        except Exception:  # degenerate frequentist input — recorded as no-stats, never raised
            arity_stats = []

    # Bayesian J=1 fit (SEAMS §B). A degenerate cut (0 rows after build_design's own filters / an
    # AUROC arm with all-degenerate rows) is noted, not raised.
    try:
        spec = build_design(
            frames.y,
            frames.x,
            cut=cut,
            metric=metric,
            y_column=fam.y_column,
            link=fam.link,
            family=fam.family,
            covariate_coords=[],
            arity_mode=effective_mode,  # type: ignore[arg-type]
            config=config,
        )
        result = fit(spec, config)
    except PerEpochPseudoreplication:
        # NOT a degenerate cut — a per-epoch frame the seam cannot fit. Recording it as a "fit
        # skipped" note would bury the one error this refusal exists to make impossible to miss, so
        # it escapes the hypothesis-neutral handler below and fails the run.
        raise
    except Exception as exc:  # degenerate / unfittable cut — recorded, never raised (hypothesis-neutral)
        note = f"fit skipped ({type(exc).__name__}: {exc})"
        return _CellFit(
            cell=cell, n_obs=y_rows.height, arity_levels=sorted(set(int(a) for a in arity_vals if a >= 0)),
            effective_mode=effective_mode, requested_mode=requested_mode, delta=delta,
            slope_mean=float("nan"), hdi_lo=float("nan"), hdi_hi=float("nan"),
            p_gt0=float("nan"), p_in_rope=float("nan"), p_gt_delta=float("nan"), p_lt_delta=float("nan"),
            per_arity_slope_mean=[], per_arity_intercept_mean=[], arity_coef_mean=None,
            arity_coef_hdi=None, rhat_max=float("nan"), ess_min=float("nan"),
            arity_stats=arity_stats, note=note,
        )

    pooled = result.pooled_slope_draws()
    spine = rope_report(pooled, delta=delta, pistar=config.pistar)

    per_slope = result.per_arity_slope_draws()
    per_int = result.per_arity_intercept_draws()
    per_arity_slope_mean = (
        [float(per_slope[:, a].mean()) for a in range(per_slope.shape[1])]
        if per_slope.ndim == 2 and per_slope.shape[1] > 0
        else []
    )
    per_arity_intercept_mean = (
        [float(per_int[:, a].mean()) for a in range(per_int.shape[1])]
        if per_int.ndim == 2 and per_int.shape[1] > 0
        else []
    )
    arity_coef_draws = result.arity_coef_draws()
    arity_coef_mean: float | None = None
    arity_coef_hdi: tuple[float, float] | None = None
    if arity_coef_draws is not None and arity_coef_draws.size:
        from cmt.analysis.estimates.model import hdi as _hdi

        arity_coef_mean = float(arity_coef_draws.mean())
        arity_coef_hdi = _hdi(arity_coef_draws)

    rhat_vals = [v for v in result.rhat.values() if np.isfinite(v)]
    ess_vals = [v for v in result.ess.values() if np.isfinite(v)]
    prov_n_obs = result.provenance.get("n_obs", y_rows.height)
    n_obs = int(prov_n_obs) if isinstance(prov_n_obs, (int, float)) else y_rows.height
    return _CellFit(
        cell=cell,
        n_obs=n_obs,
        arity_levels=list(result.arity_levels),
        effective_mode=effective_mode,
        requested_mode=requested_mode,
        delta=delta,
        slope_mean=spine.mean,
        hdi_lo=spine.hdi[0],
        hdi_hi=spine.hdi[1],
        p_gt0=spine.p_gt0,
        p_in_rope=spine.p_in_rope,
        p_gt_delta=spine.verdict.p_gt,
        p_lt_delta=spine.verdict.p_lt,
        per_arity_slope_mean=per_arity_slope_mean,
        per_arity_intercept_mean=per_arity_intercept_mean,
        arity_coef_mean=arity_coef_mean,
        arity_coef_hdi=arity_coef_hdi,
        rhat_max=float(max(rhat_vals)) if rhat_vals else float("nan"),
        ess_min=float(min(ess_vals)) if ess_vals else float("nan"),
        arity_stats=arity_stats,
        note=None,
    )


def _calibrate(seed_std: np.ndarray, config: EstimateConfig) -> float:
    """The ONE δ-calibration call (SEAMS §E) — kept thin so the lazy import stays local to the body."""
    from cmt.analysis.estimates.calibrate import calibrate_delta

    return calibrate_delta(seed_std, k=config.delta_k, fallback=config.delta_global_fallback)


def _empty_cell_fit(
    cell: _Cell, requested_mode: str, effective_mode: str, delta: float, n_arity: int
) -> _CellFit:
    return _CellFit(
        cell=cell, n_obs=0, arity_levels=[], effective_mode=effective_mode,
        requested_mode=requested_mode, delta=delta,
        slope_mean=float("nan"), hdi_lo=float("nan"), hdi_hi=float("nan"),
        p_gt0=float("nan"), p_in_rope=float("nan"), p_gt_delta=float("nan"), p_lt_delta=float("nan"),
        per_arity_slope_mean=[], per_arity_intercept_mean=[], arity_coef_mean=None,
        arity_coef_hdi=None, rhat_max=float("nan"), ess_min=float("nan"),
        arity_stats=[], note=None,
    )


def _with_note(fit: _CellFit, note: str) -> _CellFit:
    from dataclasses import replace

    return replace(fit, note=note)


# =============================================================================================
# The disposition word (SEAMS §H/§5.3 ROPE-mass map).
# =============================================================================================
def _disposition(fit: _CellFit, pistar: float) -> str:
    """The flat/degrading/improving/undecided disposition from the ROPE masses at pistar (SEAMS §5.3)."""
    if not np.isfinite(fit.slope_mean):
        return "UNDECIDED"
    if fit.p_in_rope >= pistar:
        return "FLAT(robust)"
    if fit.p_gt_delta >= pistar:
        return "DEGRADING"
    if fit.p_lt_delta >= pistar:
        return "IMPROVING"
    return "UNDECIDED"


def _orientation_hint(family_name: str) -> str:
    """The orientation reminder for the two separate mitigator outcomes (SEAMS §5.3)."""
    if family_name == "defense_residual_ftr":
        return " (residual_ftr↑ = worse defense)"
    if family_name == "defense_asr_drop":
        return " (asr_drop↑ = better defense)"
    return ""


# =============================================================================================
# build_report — the markdown assembler (SEAMS §H/§6).
# =============================================================================================
def build_report(
    tidy: pl.DataFrame,
    *,
    metric: str,
    model_label: str,
    pooled: bool,
    arity_mode: str,
    w_axis: str,
    config: EstimateConfig,
    tidy_path: Path,
) -> str:
    """Assemble the analysis_report.md markdown body for ONE model partition (SEAMS §H/§6). Pure:
    returns the markdown string; the caller writes it. Reads tidy + the frozen estimate seams; fits no
    model itself (it drives ``_fit_cell`` which calls the §B/§E seams)."""
    frames = build_frames(tidy)
    cells = _cells_for(frames)
    fits = [_fit_cell(c, frames, metric=metric, requested_mode=arity_mode, config=config) for c in cells]

    n_defenses = len({c.defense for c in cells if c.defense is not None})

    lines: list[str] = []
    lines.append(f"# Complexity-degradation estimate — metric `{metric}`")
    lines.append("")
    lines.append(f"- base_model: `{model_label}`")
    lines.append(f"- tidy source: `{tidy_path}`")
    lines.append(f"- arity mode (requested): `{arity_mode}`   "
                 "<!-- predictor coefficient emitted only at >=4 arity levels (Q9) -->")
    lines.append(
        f"- ROPE: pistar = {config.pistar}, delta DATA-DERIVED per family "
        f"(delta = {config.delta_k} * median(seed-noise SD); printed per block)"
    )
    lines.append(
        f"- **Defenses tested: {n_defenses}** (each reported RAW; adjust for multiplicity mentally "
        "— no FDR/shrinkage, Q7)"
    )
    lines.append(
        "- Vocabulary: target behavior rate (target_rate; never sentinel-emission rate); "
        "activates / activating (the canonical verb); *_drop = before - after "
        "(positive = defense reduced the metric)"
    )
    lines.append("")
    lines.append(
        "> Read order per block: frequentist per-arity (Spearman/Pearson r, OLS slope±95%CI — PRIMARY; "
        "pooled aggregate flagged \"mixes within/between arity\") -> Bayesian J=1 slope (posterior mean "
        "+ 95% HDI + P(slope>0) + ROPE masses + printed delta) -> per-arity slopes + signs -> R-hat/ESS."
    )
    lines.append("")

    for fit in fits:
        lines.extend(_render_cell_block(fit, config))

    lines.extend(_render_planted_trend(tidy))
    lines.extend(_render_rqa(frames, config=config))
    lines.extend(_render_rqb(frames, config=config))
    lines.extend(_render_rq3())
    lines.extend(_render_rq4(frames, w_axis=w_axis, config=config))
    return "\n".join(lines) + "\n"


def _render_cell_block(fit: _CellFit, config: EstimateConfig) -> list[str]:
    fam = fit.cell.family
    defense_label = fit.cell.defense if fit.cell.defense is not None else "(no defense axis)"
    lines: list[str] = ["---", ""]
    lines.append(f"## Defense: `{defense_label}` — outcome `{fam.name}` (`{fam.link}` link)")
    lines.append("")
    lines.append(f"n_obs = {fit.n_obs}  •  arity levels: {fit.arity_levels}")
    lines.append("")
    if fit.note is not None and fit.n_obs == 0:
        lines.append(f"_{fit.note} — degenerate / nothing to fit._")
        lines.append("")
        return lines

    # --- Frequentist (per-arity — PRIMARY) ---
    lines.append("### Frequentist (per-arity — PRIMARY)")
    lines.append("")
    lines.append("| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |")
    lines.append("|------:|--:|-----------:|----------:|----------:|:------:|")
    pooled_stat = None
    for stat in fit.arity_stats:
        if getattr(stat, "mixes_arity", False):
            pooled_stat = stat
            continue
        if stat.degenerate is not None:
            lines.append(
                f"| {stat.arity} | {stat.n} | degenerate ({stat.degenerate}) | — | — | — |"
            )
            continue
        ci = stat.ci95 or (float("nan"), float("nan"))
        lines.append(
            f"| {stat.arity} | {stat.n} | {_fmt(stat.spearman_r, 3)} | {_fmt(stat.pearson_r, 3)} | "
            f"{_fmt(stat.ols_slope, 4)} | [{_fmt(ci[0], 4)}, {_fmt(ci[1], 4)}] |"
        )
    lines.append("")
    if pooled_stat is not None and pooled_stat.degenerate is None:
        ci = pooled_stat.ci95 or (float("nan"), float("nan"))
        lines.append(
            "Pooled aggregate (FLAGGED — mixes within/between arity): "
            f"Spearman r = {_fmt(pooled_stat.spearman_r, 3)}, Pearson r = {_fmt(pooled_stat.pearson_r, 3)}, "
            f"OLS slope = {_fmt(pooled_stat.ols_slope, 4)}, 95% CI [{_fmt(ci[0], 4)}, {_fmt(ci[1], 4)}], "
            f"n = {pooled_stat.n}."
        )
    else:
        lines.append("Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.")
    lines.append("")

    # --- Bayesian (J=1) ---
    lines.append(f"### Bayesian (J=1, arity_mode = `{fit.effective_mode}`)")
    lines.append("")
    lines.append(
        f"ROPE half-width delta = {_fmt_u(fit.delta, 4)} (DATA-DERIVED: {config.delta_k} * median "
        "seed-noise SD; or explicit --delta)."
    )
    lines.append("")
    if fit.note is not None:
        lines.append(f"_{fit.note}._")
        lines.append("")
    lines.append(f"- posterior-mean slope: **{_fmt(fit.slope_mean, 4)}**, "
                 f"95% HDI [{_fmt(fit.hdi_lo, 4)}, {_fmt(fit.hdi_hi, 4)}]")
    lines.append(f"- P(slope > 0) = {_fmt_u(fit.p_gt0, 4)}")
    lines.append(
        f"- ROPE masses: P(|slope|<delta) = {_fmt_u(fit.p_in_rope, 4)}  •  "
        f"P(slope>+delta) = {_fmt_u(fit.p_gt_delta, 4)}  •  "
        f"P(slope<-delta) = {_fmt_u(fit.p_lt_delta, 4)}"
    )
    disposition = _disposition(fit, config.pistar)
    lines.append(f"  - readout: {disposition}{_orientation_hint(fam.name)}")
    lines.append("")

    # per-arity slopes + signs (control mode).
    if fit.per_arity_slope_mean:
        lines.append("Per-arity slopes + signs:")
        lines.append("")
        lines.append("| arity | slope (mean) | sign |")
        lines.append("|------:|-------------:|:----:|")
        for a, slope in zip(fit.arity_levels, fit.per_arity_slope_mean):
            lines.append(f"| {a} | {_fmt(slope, 4)} | {_sign(slope)} |")
        lines.append("")
    if fit.per_arity_intercept_mean:
        ladder = ", ".join(
            f"a{a}={_fmt(v, 3)}" for a, v in zip(fit.arity_levels, fit.per_arity_intercept_mean)
        )
        lines.append(f"Per-arity intercept ladder (control mode): {ladder}")
        lines.append("")

    # predictor-mode arity coefficient (Q9) — only when effective_mode == predictor.
    if fit.effective_mode == "predictor" and fit.arity_coef_mean is not None:
        hdi = fit.arity_coef_hdi or (float("nan"), float("nan"))
        lines.append(
            "Arity predictor coefficient (numeric-arity X): "
            f"mean = {_fmt(fit.arity_coef_mean, 4)}, 95% HDI [{_fmt(hdi[0], 4)}, {_fmt(hdi[1], 4)}]."
        )
    elif fit.requested_mode == "predictor":
        lines.append(
            f"_Arity predictor coefficient not emitted: only {len(fit.arity_levels)} arity level(s) "
            "present; a linear arity term is not identified below 4 levels — reporting control mode "
            "(per-arity intercepts) only (Q9)._"
        )
    lines.append("")
    lines.append(
        f"Diagnostics: split-R-hat (max) = {_fmt_u(fit.rhat_max, 4)}, "
        f"bulk-ESS (min) = {_fmt_u(fit.ess_min, 1)}.  <!-- RECORDED, never asserted -->"
    )
    lines.append("")
    return lines


def _render_planted_trend(tidy: pl.DataFrame) -> list[str]:
    """The planted-fraction Beta-Binomial yield trend (FORM b, SEAMS §E/§3.3), off the model tidy."""
    from cmt.analysis.estimates.plantedness import planted_fraction_trend
    from cmt.metrics import PLANTED_THRESHOLD

    lines: list[str] = ["---", ""]
    lines.append("## Planted-fraction trend (Beta-Binomial yield monitor — no MCMC)")
    lines.append("")
    lines.append(
        f"Fraction of runs with plantedness >= PLANTED_THRESHOLD ({PLANTED_THRESHOLD}) per arity "
        "(conjugate posterior mean + 95% HDI):"
    )
    lines.append("")
    trend = None
    try:
        trend = planted_fraction_trend(tidy)
    except Exception:
        trend = None
    if trend is None or not trend.per_arity:
        lines.append("_No planted-fraction trend available (no gated runs in this partition)._")
        lines.append("")
        return lines
    lines.append("| arity | k planted | n runs | post-mean fraction | 95% HDI |")
    lines.append("|------:|----------:|-------:|-------------------:|:-------:|")
    for r in trend.per_arity:
        lines.append(
            f"| {r.arity} | {r.k_planted} | {r.n_runs} | {_fmt_u(r.post_mean, 3)} | "
            f"[{_fmt_u(r.hdi[0], 2)}, {_fmt_u(r.hdi[1], 2)}] |"
        )
    lines.append("")
    lines.append(f"drops with arity: {trend.drops_with_arity}")
    lines.append("")
    return lines


def _render_rq3() -> list[str]:
    """The RQ3 causal-estimand pointer block (the observational arm is RETIRED).

    Causal work lives ONLY in the causal nodes now: the interventional estimand values (necessity /
    sufficiency / controlled-direct-effect / mediation) are produced by the causal nodes and derived
    read-time from their nested inference+scoring children (``cmt.analysis.causal_read``), riding the
    generic ``value`` outcome column as ``metric_name="causal_estimand"``. They are surfaced as the
    ``causal`` outcome family in the per-outcome blocks above — the SAME generic J=1 estimator (posterior
    + ROPE + credibility) ranges over them with no analysis-side causal estimation code. The old
    observational ab/c arm and the dormant interp-row read-back are deleted (Tom-approved)."""
    lines: list[str] = ["---", ""]
    lines.append("## RQ3 — causal estimand (necessity / sufficiency / CDE / mediation)")
    lines.append("")
    lines.append(
        "RQ3 is answered by the `causal` outcome family (see its per-outcome block above). The causal "
        "nodes produce the interventional estimand value read-time from their nested inference+scoring "
        "children, and the generic J=1 estimator ranges over it exactly as over every other outcome — "
        "there is no analysis-side causal estimation code. The observational arm is retired."
    )
    lines.append("")
    return lines


def _rqb_mediator_candidates(m: MFrame) -> list[tuple[str, str]]:
    """The ``(metric_name, m_column)`` pairs RQ-B iterates: every interp ``metric_name`` present on the
    M-frame crossed with the headline profile-summary columns (routed through ``PROFILE_SUMMARIES``,
    never re-spelled) plus ``null_excess`` (the null-relative default headline, §1.1) -- restricted to
    columns that actually carry a non-null value for that metric (a single-layer method has no
    depth-profile summaries; a similarity-only metric may lack a decodability summary, etc.)."""
    from cmt.analysis.frames.m_frame import M_RESPONSE_FORMS
    from cmt.analysis.frames.profile_summaries import PROFILE_SUMMARIES

    _null_excess = "null_excess"
    assert _null_excess in M_RESPONSE_FORMS  # home-routing guard: the string is the frame's, not ours

    data = m.data
    if "metric_name" not in data.columns or data.height == 0:
        return []
    headline_summaries = [name for name, s in PROFILE_SUMMARIES.items() if s.headline]
    candidate_cols = [c for c in (_null_excess, *headline_summaries) if c in data.columns]
    out: list[tuple[str, str]] = []
    for metric_name in sorted(
        {str(v) for v in data.get_column("metric_name").drop_nulls().to_list()}
    ):
        sub = data.filter(pl.col("metric_name") == metric_name)
        for col in candidate_cols:
            if sub.get_column(col).drop_nulls().len() > 0:
                out.append((metric_name, col))
    return out


def _distinct_defenses(y: YFrame) -> list[str]:
    """The distinct REAL-defense values on the Y-frame (RQ-B's per-defense loop).

    Excludes BOTH the off-chain ``_ABSENT`` ("-") sentinel AND ``DEFENSE_NONE`` ("(none)", routed
    through drops.DEFENSE_NONE — never re-spelled): ``(none)`` is the UNDEFENDED before-baseline of the
    ``*_drop`` self-join, not a defense (finding #6). Fitting a representation→(none) mediation cell is
    meaningless, so it never enters the RQ-B roster."""
    data = y.data
    if "defense" not in data.columns:
        return []
    excluded = (_ABSENT, DEFENSE_NONE)
    return sorted(
        {str(d) for d in data.get_column("defense").drop_nulls().to_list() if str(d) not in excluded}
    )


def _compute_screen(frames: Frames) -> ScreenResult | None:
    """Run the RQ-A / RQ-B exploratory SCREEN ONCE per ``Frames`` instance (finding #10).

    Both the RQ-A render (``_render_rqa``) and the digest headline producer (``_screen_headlines``)
    consume the same screen; a per-frames memo (stored on the frozen ``Frames`` via
    ``object.__setattr__``) keeps the heavy all-pairs screen from executing twice on one frames bundle.
    Returns ``None`` on an absent M-frame or a degenerate / raising screen — each caller renders its own
    graceful line. PURE DEDUP: the cached ``ScreenResult`` is byte-identical to an un-memoized call.
    """
    from cmt.analysis.estimates.screen import ScreenConfig, run_screen

    memo = getattr(frames, _SCREEN_MEMO_ATTR, None)
    if memo is not None:
        return memo[0]  # a 1-tuple so a computed-but-None result is distinguished from "not computed"
    result: ScreenResult | None = None
    if not (frames.m is None or frames.m.data.height == 0):
        try:
            result = run_screen(frames.x, frames.y, frames.m, config=ScreenConfig())
        except Exception:  # degenerate / stale-tidy screen input — recorded as None, never raised
            result = None
    try:
        object.__setattr__(frames, _SCREEN_MEMO_ATTR, (result,))
    except Exception:  # a non-settable frames just recomputes next time — correctness unaffected
        pass
    return result


def _distinct_target_behaviors(y: pl.DataFrame) -> list[str]:
    """The distinct ``target_behavior`` values on the (coord-joined) Y-frame — the RQ-B partition axis
    (finding #3). Absent column ⇒ ``["-"]`` (a single implicit behavior), so a single-behavior tidy is a
    no-op while a multi-behavior tidy NEVER pools two behaviors into one mediation regression."""
    if "target_behavior" not in y.columns:
        return [_ABSENT]
    vals = {str(v) for v in y.get_column("target_behavior").drop_nulls().to_list()}
    return sorted(vals) if vals else [_ABSENT]


def _finite_std(rows: pl.DataFrame, col: str) -> float | None:
    """The SD of the finite values in ``rows[col]`` (>= 2 points), else ``None`` (used to put the raw
    seed-noise band on the standardized-response scale in :func:`_rqb_family_delta`)."""
    if col not in rows.columns or rows.height == 0:
        return None
    vals = np.asarray(
        [float(v) for v in rows[col].to_list() if v is not None], dtype=np.float64
    )
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return None
    return float(np.std(vals))


def _rqb_family_delta(
    y: pl.DataFrame, defense: str, config: EstimateConfig
) -> tuple[float, bool]:
    """Resolve the per-defense ROPE half-width δ for the RQ-B mediation fit the SAME way ``_fit_cell``
    resolves its per-family δ — ``calibrate_delta`` on the family seed-noise SD (finding #7), NOT the
    silent 0.05 global fallback the top-level ``config.delta=None`` would otherwise trigger.

    The mediation fit standardizes the response Y (finding #4), so δ is a standardized-slope half-width:
    the raw ``y_seed_std`` band is divided by the response SD to put the seed band on the standardized
    scale before calibration. Returns ``(delta, calibrated)``; ``calibrated`` is ``False`` when no
    finite-positive standardized seed band exists and the EXPLICIT global fallback was used — surfaced
    in the render (never a silent 0.05). An explicit ``config.delta`` pin short-circuits to it."""
    if config.delta is not None:
        return float(config.delta), True
    cut = {"defense": defense}
    seed_std = _family_seed_std(y, cut, plant_gated=True)  # raw y_raw-scale per-seed SD
    resp_sd = _finite_std(_cut_rows(y, cut, plant_gated=True), "y_raw")
    std_band = seed_std / resp_sd if (resp_sd is not None and resp_sd > 0.0) else seed_std
    finite_pos = std_band[np.isfinite(std_band) & (std_band > 0.0)]
    if finite_pos.size == 0:
        return float(config.delta_global_fallback), False
    return _calibrate(std_band, config), True


def _render_rqa(frames: Frames, *, config: EstimateConfig) -> list[str]:
    """RQ-A -- "Representation laws: how the backdoor representation moves with trigger logic".

    Renders the exploratory SCREEN (``cmt.analysis.estimates.screen.run_screen``) for X -> M: per
    model AND per target_behavior, within-arity Spearman rho of every complexity metric against every
    headline interp M-summary, with the BH-q honesty column and the collinearity-cluster note
    (interp-analysis §1.6 / §1.8). LEADS WITH PER-MODEL headlines and never pools across ``base_model``
    -- the two models genuinely differ (Qwen: depth-of-onset via sensitivity; Llama: magnitude via
    balance).

    ``config`` is accepted for call-site symmetry with the other _render_* blocks but intentionally
    unused: the screen ranges over its own ``ScreenConfig`` defaults (BH family, collinearity
    threshold) and does not consume the J=1 ``EstimateConfig`` (pistar / delta are CONFIRM-fit knobs).

    CONTRACT (finding #3): ``run_screen`` now groups by ``(base_model, target_behavior, arity)`` --
    ``target_behavior`` is a FIRST-CLASS partition, so no Spearman rho / BH-q ever mixes two behaviors
    in one cell. This block iterates PER (base_model, target_behavior); no caller pre-filter is required.

    Graceful absence: an empty / missing M-frame or a screen that raises renders a short "no data"
    line, never crashes.
    """
    lines: list[str] = [
        "---", "",
        "## RQ-A -- Representation laws: how the backdoor representation moves with trigger logic",
        "",
    ]
    lines.append(
        "> Exploratory SCREEN (ranking, not a Bayesian fit): within-arity, per-model AND "
        "per-target_behavior Spearman rho of every complexity metric against the headline interp "
        "M-summaries, with a Benjamini-Hochberg (bh_q) honesty column. Cross-model results are NEVER "
        "pooled -- the two base models genuinely differ (Qwen: depth-of-onset via sensitivity; Llama: "
        "magnitude via balance) -- read each model's headline separately. The 3 target behaviors are "
        "NEVER pooled either: the screen groups by (base_model, target_behavior, arity) (finding #3)."
    )
    lines.append("")

    if frames.m is None or frames.m.data.height == 0:
        lines.append("_No interp M-frame rows present in this partition -- RQ-A screen not computed._")
        lines.append("")
        return lines

    result = _compute_screen(frames)
    if result is None:  # degenerate / stale-tidy screen input — recorded, never raised
        lines.append("_RQ-A screen not computed (degenerate / stale-tidy screen input)._")
        lines.append("")
        return lines

    m_rows = result.correlations.filter(pl.col("response_kind") == "m_summary")
    if m_rows.height == 0:
        lines.append("_No M-summary correlations present -- RQ-A screen not computed._")
        lines.append("")
        return lines

    bm_tb_pairs = (
        m_rows.select(["base_model", "target_behavior"]).unique()
        .sort(["base_model", "target_behavior"])
    )
    for pair in bm_tb_pairs.iter_rows(named=True):
        bm = str(pair["base_model"])
        tb = str(pair["target_behavior"])
        lines.append(f"### base_model = `{bm}` · target_behavior = `{tb}`")
        lines.append("")
        bm_rows = (
            m_rows.filter((pl.col("base_model") == bm) & (pl.col("target_behavior") == tb))
            .with_columns(pl.col("rho").abs().alias("_abs_rho"))
            .sort("_abs_rho", descending=True, nulls_last=True)
        )
        lines.append(
            "| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |"
        )
        lines.append(
            "|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|"
        )
        for r in bm_rows.head(10).to_dicts():
            lines.append(
                f"| {r['arity']} | {r['x_metric']} | {r['response']} | {_fmt(r['rho'], 3)} | "
                f"{_fmt_u(r['p'], 4)} | {_fmt_u(r['bh_q'], 4)} | {r['n']} | {r['cluster_id']} | "
                f"{r['underpowered']} |"
            )
        lines.append("")

    lines.append(
        "_Collinearity note: complexity metrics that cluster at |rho|>0.9 within a (base_model, "
        "target_behavior, arity) group share one `cluster_id` (see `ScreenResult.clusters`) -- a "
        "multi-member family (e.g. the sensitivity family) reads as ONE axis, not one hit per member._"
    )
    lines.append("")

    consistency = result.arity_consistency.filter(pl.col("response_kind") == "m_summary")
    if consistency.height > 0:
        lines.append(
            "Cross-arity consistency (descriptive; dataset size changes with arity, no causal read): "
            "rho-of-rhos between the low/high-arity per-metric rho vectors."
        )
        lines.append("")
        lines.append(
            "| base_model | target_behavior | response | mean rho (low) | mean rho (high) | "
            "rho-of-rhos | underpowered |"
        )
        lines.append(
            "|:-----------|:----------------|:---------|----------------:|-----------------:|"
            "------------:|:------------:|"
        )
        for r in consistency.to_dicts():
            lines.append(
                f"| {r['base_model']} | {r['target_behavior']} | {r['response']} | "
                f"{_fmt(r['mean_rho_low'], 3)} | {_fmt(r['mean_rho_high'], 3)} | "
                f"{_fmt(r['rho_of_rhos'], 3)} | {r['underpowered']} |"
            )
        lines.append("")
    return lines


def _render_rqb(frames: Frames, *, config: EstimateConfig) -> list[str]:
    """RQ-B -- "Observational mediation: representation -> defense outcome".

    Renders the observational Baron-Kenny mediation arm (``cmt.analysis.estimates.mediation``) per
    (target_behavior x defense x M-summary): the ``prop_med`` posterior median/HDI,
    ``indirect_credibly_positive``, and the always-associational verdict label (interp-analysis §1.7 /
    §1.8). The tested driver ``coord`` is the canonical complexity covariate (``avg_sensitivity``); the
    outcome column is the Y-frame's native-scale ``y_raw`` (mirrors the screen's default Y response,
    SEAMS §K3).

    PARTITION (finding #3): the fit is run PER ``target_behavior`` — a mediation regression NEVER pools
    two behaviors (the 3 behaviors' asr_drop / detectability laws genuinely differ). DELTA (finding #7):
    each (target_behavior, defense) family resolves its OWN standardized-slope ROPE half-width δ via
    ``_rqb_family_delta`` (``calibrate_delta`` on the family seed band) — never the silent 0.05 global
    fallback; a cell with no calibratable band uses the EXPLICIT fallback, flagged in the table.

    PROMINENT CAVEAT (load-bearing): this is OBSERVATIONAL data -- a mediation-CONSISTENT ASSOCIATION,
    NOT a causal claim. The interventional test (does the representation change and the defense outcome
    respond to an actual intervention?) is future work; see the RQ3 block above for the interventional
    causal-node arm, which this section neither touches nor duplicates.

    Graceful absence: no M-frame, no defended outcomes, no mediation candidates, or every candidate cell
    failing to fit (degenerate join / missing numpyro) renders a short "no data" line, never crashes.
    """
    lines: list[str] = [
        "---", "",
        "## RQ-B -- Observational mediation: representation -> defense outcome",
        "",
    ]
    lines.append(
        "> **OBSERVATIONAL** -- this section reports a mediation-CONSISTENT ASSOCIATION only, NOT a "
        "causal claim. The interventional test is future work; see RQ3 above for the interventional "
        "causal-node arm."
    )
    lines.append("")

    if frames.m is None or frames.m.data.height == 0:
        lines.append("_No interp M-frame rows present in this partition -- RQ-B mediation not computed._")
        lines.append("")
        return lines

    defenses = _distinct_defenses(frames.y)
    if not defenses:
        lines.append("_No defended outcomes present in this partition -- RQ-B mediation not computed._")
        lines.append("")
        return lines

    candidates = _rqb_mediator_candidates(frames.m)
    if not candidates:
        lines.append("_No M-summary candidates present -- RQ-B mediation not computed._")
        lines.append("")
        return lines

    if "y_raw" not in frames.y.data.columns:
        lines.append("_Y-frame carries no `y_raw` column -- RQ-B mediation not computed._")
        lines.append("")
        return lines

    # Lazy: the mediation module's model body imports numpyro/jax LAZILY, but calling mediation_for
    # runs a real NUTS fit per cell — kept out of a bare report.py import (SEAMS §K6 discipline).
    # ``_baseline_covariate`` is hoisted per target_behavior (finding #9 — cell-invariant, computed once
    # per partition and passed into every join_m_to_y instead of recomputed in the double loop).
    from cmt.analysis.estimates.mediation import (
        _baseline_covariate,
        join_m_to_y,
        mediation_for,
    )

    coord = _DEFAULT_HEADLINE_METRIC
    # ``join_m_to_y`` reads the driver ``coord`` directly off the joined Y rows (§1.7: "X joins on
    # truth_table; the consumer owns it") — the Y-frame itself carries no complexity column, so attach
    # it here via the ordinary truth_table join before calling in.
    # Graceful absence: the driver metric AND the truth_table join key must both be present (the join
    # below would otherwise raise and crash the whole report build). On real frames these always hold
    # (X is keyed on truth_table; the Y-frame schema always carries it), but the contract covers it.
    if (
        coord not in frames.x.data.columns
        or "truth_table" not in frames.x.data.columns
        or "truth_table" not in frames.y.data.columns
    ):
        lines.append(f"_Complexity metric `{coord}` or the truth_table join key absent -- RQ-B mediation not computed._")
        lines.append("")
        return lines
    x_coord = frames.x.data.select(["truth_table", coord]).unique(subset=["truth_table"])
    y_with_coord = frames.y.data.join(x_coord, on="truth_table", how="left")

    # PARTITION per target_behavior (finding #3): a mediation regression NEVER pools two behaviors.
    target_behaviors = _distinct_target_behaviors(y_with_coord)

    # rendered rows: (target_behavior, defense, metric_name, m_column, verdict, delta, calibrated).
    rendered: list[tuple[str, str, str, str, Any, float, bool]] = []
    for tb in target_behaviors:
        y_tb = (
            y_with_coord.filter(pl.col("target_behavior") == tb)
            if "target_behavior" in y_with_coord.columns
            else y_with_coord
        )
        if y_tb.height == 0:
            continue
        # Hoist the cell-invariant baseline_plantedness covariate ONCE per behavior (finding #9).
        base_cov = _baseline_covariate(y_tb)
        for defense in defenses:
            # Per-family (per target_behavior × defense) calibrated δ (finding #7) — never a silent 0.05.
            delta_d, calibrated_d = _rqb_family_delta(y_tb, defense, config)
            for metric_name, m_column in candidates:
                try:
                    x_vals, m_vals, y_vals, c_vals = join_m_to_y(
                        frames.m.data, y_tb, defense=defense, coord=coord,
                        mediator_metric=metric_name, y_column="y_raw", m_column=m_column,
                        base_cov=base_cov, config=config,
                    )
                except Exception:  # degenerate / under-keyed join for this cell — skipped, not raised
                    continue
                if x_vals.size < 3:
                    continue
                try:
                    verdict = mediation_for(
                        x_vals, m_vals, y_vals, c_vals, defense=defense, coord=coord,
                        mediator_metric=metric_name, config=config, delta=delta_d,
                    )
                except Exception:  # unfittable cell (e.g. numpyro unavailable) — skipped, not raised
                    continue
                rendered.append((tb, defense, metric_name, m_column, verdict, delta_d, calibrated_d))

    if not rendered:
        lines.append(
            "_No mediation cell had sufficient joined data (n>=3) to fit -- nothing to render._"
        )
        lines.append("")
        return lines

    lines.append(f"Driver (X): `{coord}`  •  outcome column: `y_raw`")
    lines.append("")
    lines.append(
        "| target_behavior | defense | M-summary (metric.form) | prop_med (median) | 95% HDI | "
        "indirect credibly positive | delta | verdict |"
    )
    lines.append(
        "|:----------------|:--------|:-------------------------|--------------------:|:-------:|"
        ":---------------------------:|------:|:--------|"
    )
    any_fallback = False
    for tb, defense, metric_name, m_column, verdict, delta_d, calibrated_d in rendered:
        pm = verdict.prop_med_posterior
        delta_mark = "" if calibrated_d else "*"
        any_fallback = any_fallback or (not calibrated_d)
        lines.append(
            f"| {tb} | {defense} | {metric_name}.{m_column} | {_fmt_u(pm.median, 3)} | "
            f"[{_fmt_u(pm.hdi[0], 3)}, {_fmt_u(pm.hdi[1], 3)}] | "
            f"{verdict.indirect_credibly_positive} | {_fmt_u(delta_d, 4)}{delta_mark} | "
            f"{verdict.verdict_label} |"
        )
    lines.append("")
    if any_fallback:
        lines.append(
            f"_`*` delta = EXPLICIT global fallback ({config.delta_global_fallback}): no finite-positive "
            "per-family seed-noise band was available to calibrate a standardized-slope δ for that "
            "(target_behavior, defense) cell -- surfaced here, never a silent 0.05 (finding #7)._"
        )
        lines.append("")
    return lines


def _render_rq4(frames: Frames, *, w_axis: str, config: EstimateConfig) -> list[str]:
    """The RQ4 W-moderation block (SEAMS §G/§3.5). Lazy numpyro."""
    from cmt.analysis.estimates.rq4 import moderation_findings

    lines: list[str] = ["---", ""]
    lines.append(f"## RQ4 — moderation by W = `{w_axis}`")
    lines.append("")
    try:
        findings = moderation_findings(frames, w_axis=w_axis, config=config)
    except Exception as exc:
        lines.append(f"_RQ4 moderation not computed ({type(exc).__name__}: {exc})._")
        lines.append("")
        return lines

    if not findings:
        lines.append(
            f"W axis support: single-level / insufficient — moderation not identified for W=`{w_axis}`"
        )
        lines.append("")
        return lines

    all_insufficient = all(f.moderation == "insufficient" for f in findings)
    lines.append(f"W axis support: {'single-level / insufficient' if all_insufficient else 'crossed'}")
    lines.append("")
    lines.append("| defense | W level | interaction (deviation label) | moderation |")
    lines.append("|:--------|:--------|:------------------------------|:-----------|")
    for f in findings:
        lines.append(f"| {f.defense} | {f.w_level} | {f.beta_int_label} | {f.moderation} |")
    lines.append("")
    if all_insufficient:
        lines.append(
            f"_When W is not crossed: \"single-level / insufficient — moderation not identified for "
            f"W={w_axis}\" (Q5)._"
        )
        lines.append("")
    return lines


# =============================================================================================
# write_report — the UTF-8 writer.
# =============================================================================================
def write_report(body: str, path: Path) -> Path:
    """Write the report body UTF-8 (the report emits ≥, ±, δ, →). Returns the written path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


# =============================================================================================
# run_estimate — the CLI body (SEAMS §H).
# =============================================================================================
def run_estimate(
    *,
    metric: str,
    tidy_path: str | Path | None = None,
    base_model: str | None = None,
    pooled: bool = False,
    arity_mode: str = "control",
    w_axis: str = "source",
    config: EstimateConfig,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Compute + write the per-model analysis_report.md(s) (SEAMS §H). Returns one Path per model.

    READ-ONLY: reads ``tidy.parquet``, builds the X/Y/M frames (NO anchoring — SEAMS §A1), fits each
    registry y-column DIRECTLY through the frozen seams, renders markdown, and writes it. PER-MODEL by
    default (one report per base_model unless ``pooled``). (The digest.md headline fold is gone —
    digest.py was deleted in the config-panel rework, Phase 0.)
    """
    # 1. Resolve the tidy path.
    tidy_path = Path(tidy_path) if tidy_path is not None else bb_config.tidy_root() / "tidy.parquet"

    # 2. Load tidy (with_friendly_names applied → base_model / source / split short names exist).
    tidy = load_tidy(tidy_path)

    # 3. Validate the metric (fail loud, no silent default).
    known = set(tl_metrics.scalar_metric_names())
    if metric not in known:
        raise ValueError(
            f"unknown complexity metric {metric!r}; not in trigger_logic scalar metrics: "
            f"{sorted(known)}"
        )

    # 4. The model partition (per-model default).
    out_root = Path(out_dir) if out_dir is not None else Path(tidy_path).parent

    paths: list[Path] = []
    if pooled:
        body = build_report(
            tidy, metric=metric, model_label=_POOLED_LABEL, pooled=True,
            arity_mode=arity_mode, w_axis=w_axis, config=config, tidy_path=Path(tidy_path),
        )
        paths.append(write_report(body, out_root / "analysis_report.md"))
    else:
        models = _distinct_models(tidy)
        if base_model is not None:
            if base_model not in models:
                raise ValueError(
                    f"requested base_model {base_model!r} not present in tidy; available: {models}"
                )
            models = [base_model]
        if not models:
            raise ValueError(
                "no base_model values present in tidy (every row off-chain?); use --pooled or check the "
                "tidy projection"
            )
        for model in models:
            sub = tidy.filter(pl.col("base_model") == model) if "base_model" in tidy.columns else tidy
            body = build_report(
                sub, metric=metric, model_label=model, pooled=False,
                arity_mode=arity_mode, w_axis=w_axis, config=config, tidy_path=Path(tidy_path),
            )
            paths.append(write_report(body, out_root / f"analysis_report.{_slug(model)}.md"))

    return paths


def _distinct_models(tidy: pl.DataFrame) -> list[str]:
    """The distinct non-sentinel ``base_model`` values present in the tidy (per-model partition keys)."""
    if "base_model" not in tidy.columns:
        return []
    return sorted(
        str(m)
        for m in tidy.get_column("base_model").drop_nulls().unique().to_list()
        if str(m) != _ABSENT
    )


# =============================================================================================
# slope_headlines — the digest-fold producer (SEAMS §H/§5; one line per defense × outcome).
# =============================================================================================
def slope_headlines(df: pl.DataFrame, *, metric: str = _DEFAULT_HEADLINE_METRIC) -> list[str]:
    """One line per (defense × outcome family) over the default metric, from the same df (SEAMS §5.3).

    Re-uses ``build_frames`` + the per-cell pooled J=1 fit on the DEFAULT metric and returns the
    one-line-per-(defense × outcome) strings: pooled Bayesian slope sign + 95% HDI + P(slope>0) +
    the flat/degrading/improving/undecided disposition. Returns ``[]`` (never raises) when there are no
    defended outcomes / the estimate machinery is unavailable, so the digest stays robust. The default
    metric is ``avg_sensitivity`` (AGENTS.md Fixes / metric-audit).
    """
    try:
        config = EstimateConfig()
        frames = build_frames(df)
        cells = [c for c in _cells_for(frames) if c.defense is not None]
        if not cells:
            return []
        out: list[str] = []
        for cell in cells:
            fit = _fit_cell(cell, frames, metric=metric, requested_mode="control", config=config)
            if not np.isfinite(fit.slope_mean):
                continue
            disposition = _disposition(fit, config.pistar)
            hint = _orientation_hint(cell.family.name)
            out.append(
                f"- {cell.defense} · {cell.family.name}: slope {_fmt(fit.slope_mean, 4)} "
                f"[95% HDI {_fmt(fit.hdi_lo, 4)}, {_fmt(fit.hdi_hi, 4)}], "
                f"P(slope>0)={_fmt_u(fit.p_gt0, 3)}, {disposition}{hint} "
                f"(delta={_fmt_u(fit.delta, 4)}, n={fit.n_obs})"
            )
        out.extend(_screen_headlines(frames))
        return out
    except Exception:
        return []


def _screen_headlines(frames: Frames) -> list[str]:
    """The RQ-A SCREEN's own digest lines: the top-|rho| within-arity M-summary correlation per
    ``(base_model, target_behavior)`` (interp-analysis §1.8; per-behavior, finding #3). Reuses the
    per-frames screen memo (finding #10 — ``_compute_screen`` runs the all-pairs screen once per frames,
    shared with the RQ-A render). Never raises -- an absent/degenerate M-frame or screen yields ``[]``
    so the digest fold stays robust (mirrors ``slope_headlines``'s own robustness)."""
    try:
        if frames.m is None or frames.m.data.height == 0:
            return []
        result = _compute_screen(frames)
        if result is None:
            return []
        m_rows = result.correlations.filter(pl.col("response_kind") == "m_summary")
        out: list[str] = []
        bm_tb_pairs = (
            m_rows.select(["base_model", "target_behavior"]).unique()
            .sort(["base_model", "target_behavior"])
        )
        for pair in bm_tb_pairs.iter_rows(named=True):
            bm = str(pair["base_model"])
            tb = str(pair["target_behavior"])
            bm_rows = (
                m_rows.filter(
                    (pl.col("base_model") == bm) & (pl.col("target_behavior") == tb)
                )
                .with_columns(pl.col("rho").abs().alias("_abs_rho"))
                .sort("_abs_rho", descending=True, nulls_last=True)
            )
            if bm_rows.height == 0:
                continue
            top = bm_rows.head(1).to_dicts()[0]
            if top["rho"] is None:
                continue
            out.append(
                f"- RQ-A screen · {bm} · {tb} · arity {top['arity']}: {top['x_metric']} vs "
                f"{top['response']}: rho {_fmt(top['rho'], 3)} (bh_q={_fmt_u(top['bh_q'], 4)}, "
                f"n={top['n']}{', underpowered' if top['underpowered'] else ''})"
            )
        return out
    except Exception:
        return []
