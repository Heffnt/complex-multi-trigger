"""The X/Y/M derived frames (causal-loop design §1, §2).

Narrow, dense, typed sidecar projections of the union ``tidy.parquet``, consumed by the frequentist
screen and the Bayesian confirm *instead of* the union table. Pure read-time projections — no tidy
column, no hashed field, no tree artifact (design §2).
"""
from cmt.analysis.frames.base import (
    Frame,
    MFrame,
    XFrame,
    YFrame,
    activation_partition,
    load_tidy,
    pivot_metric_columns,
)

# The builder functions named in design §1 — build_x_frame / build_y_frame / build_m_frame.
# The analysis-side anchoring appliers (apply_twin_anchor / apply_baseline_diff / simple_and_truth_table)
# were DELETED in the analysis rework (SEAMS §A1): the model fits each outcome's registry y-column
# directly, with no twin/baseline double-difference. The SWEEP-side resolver/twins are untouched.
from cmt.analysis.frames.m_frame import build_m_frame
from cmt.analysis.frames.plant_gate import plant_trajectory
from cmt.analysis.frames.x_frame import build_x_frame, select_metric
from cmt.analysis.frames.y_frame import (
    EPOCH_ALL,
    baseline_plantedness,
    build_y_frame,
    y_frame_key,
    y_group_cols,
)

__all__ = [
    "Frame",
    "XFrame",
    "YFrame",
    "MFrame",
    "load_tidy",
    "activation_partition",
    "pivot_metric_columns",
    "build_x_frame",
    "build_y_frame",
    "build_m_frame",
    # analysis-rework slice 03 — the one-metric X selector + the RQ3 baseline_plantedness covariate
    "select_metric",
    "baseline_plantedness",
    # per-epoch retention: the ONE Y read key + row identity, the "keep every epoch" policy token,
    # and the uncollapsed plantedness series ``plant_gate`` is the collapse of.
    "y_group_cols",
    "y_frame_key",
    "EPOCH_ALL",
    "plant_trajectory",
]
