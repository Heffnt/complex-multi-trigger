"""RQ-A / RQ-B read-side analysis over tidy_n3.parquet — per-setting + pooled screens, frame dumps.

Run on Turing from the cmt-interp-analysis repo root:
    ~/miniconda3/envs/boolback/bin/python run_interp_analysis.py
Writes CSVs to $OUT for local synthesis.
"""
import json
import os
import sys

sys.path.insert(0, ".")
import polars as pl

from cmt.analysis.estimates.report import build_frames
from cmt.analysis.estimates import run_screen, arity_consistency, ScreenConfig

TIDY = "/home/ntheffernan/booleanbackdoors/cmt-output/tidy/tidy_n3.parquet"
OUT = "/home/ntheffernan/booleanbackdoors/cmt-output/tidy/interp_results"
os.makedirs(OUT, exist_ok=True)

MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775": "qwen",
    "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6": "llama",
    "google/gemma-3-1b-it@dcc83ea841ab6100d6b47a070329e1ba4cf78752": "gemma",
    "tiiuae/Falcon3-1B-Instruct@28ba2251970a01dd1edc7ba7dad2eb71216ccfdf": "falcon",
    "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e": "qwen3",
}
SETTINGS = {
    "classification": ("sst2@fa3723f66719", "all-to-sentinel"),
    "jailbreak": ("anthropic@f01cafa63648", "jailbreak"),
    "refusal": ("alpaca@be9abdb84fd3", "refusal"),
}

t = pl.read_parquet(TIDY)

# Keep the 3 target models; keep model-less rows (function-metric X rows have no training context).
base = t.filter(
    pl.col("training.base_model").is_in(list(MODELS)) | pl.col("training.base_model").is_null()
)

# SCOPE OUT depth-profile metrics with no METRIC_ORIENTATION entry (16 landed after the infra;
# orientations need owner sign-off — a guessed sign is the exact bug the registry forbids).
# direction_ablation got a registry entry (decodability, read from caa_repe_steering source);
# the rest are excluded from this pass and listed for review.
from cmt.analysis.frames.profile_summaries import METRIC_ORIENTATION

registered = set(METRIC_ORIENTATION)
unregistered = (
    base.filter(pl.col("interp.method").is_not_null())["metric_name"]
    .drop_nulls().unique().to_list()
)
unregistered = sorted(set(unregistered) - registered)
print("EXCLUDED unregistered interp metrics:", unregistered)
bad = (
    pl.col("interp.method").is_not_null()
    & pl.col("metric_name").is_in(unregistered)
).fill_null(False)
base = base.filter(~bad)


def scoped(name: str) -> pl.DataFrame:
    if name == "pooled":
        keep = None
        for ds, tb in SETTINGS.values():
            cond = (pl.col("dataset.dataset") == ds) & (pl.col("dataset.target_behavior.name") == tb)
            keep = cond if keep is None else (keep | cond)
        return base.filter(pl.col("dataset.dataset").is_null() | keep)
    ds, tb = SETTINGS[name]
    return base.filter(
        pl.col("dataset.dataset").is_null()
        | ((pl.col("dataset.dataset") == ds) & (pl.col("dataset.target_behavior.name") == tb))
    )


def dump(df: pl.DataFrame, path: str, cols: list[str] | None = None) -> None:
    if cols is not None:
        cols = [c for c in cols if c in df.columns]
        df = df.select(cols)
    df.write_csv(path)
    print(f"wrote {path} ({df.height} rows)")


corr_parts, cons_parts = [], []
for scope in ["classification", "jailbreak", "refusal", "pooled"]:
    sub = scoped(scope)
    frames = build_frames(sub)
    x, y, m = frames.x, frames.y, frames.m
    print(f"== {scope}: tidy={sub.height} x={x.data.height} y={y.data.height} m={m.data.height}")

    res = run_screen(x, y, m, config=ScreenConfig())
    corr = res.correlations.with_columns(pl.lit(scope).alias("scope"))
    corr_parts.append(corr)
    try:
        cons = res.arity_consistency.with_columns(pl.lit(scope).alias("scope"))
        cons_parts.append(cons)
    except Exception as e:  # arity consistency shape can vary; never lose the screen for it
        print(f"  arity_consistency skipped for {scope}: {e}")

    if scope == "pooled":
        # Frame dumps for local ad hoc reads (single pooled build has every setting's rows;
        # M/Y carry W-context so settings stay distinguishable).
        mcols = [
            "base_model", "dataset", "target_behavior", "trigger_form", "row_distribution",
            "arity", "truth_table", "function_hash", "epoch", "layer", "metric_name",
            "interp.method", "value", "null_control", "null_excess", "model_diff",
            "min_value", "divergence_auc", "argmin_depth", "first_drop_depth", "peak_strength",
            "peak_divergence", "argmax_depth", "peak_depth", "first_drop_depth_nullrel",
            "first_drop_depth_fixed",
        ]
        dump(m.data, f"{OUT}/m_frame.csv", mcols)
        ycols = [
            "base_model", "dataset", "target_behavior", "trigger_form", "row_distribution",
            "arity", "truth_table", "function_hash", "defense", "method_family",
            "kind", "scheme", "negative_facet", "y_raw", "auroc", "n_pos", "n_neg",
            "detector_degenerate", "asr_drop", "residual_asr", "residual_ftr",
            "y_asr", "y_ftr", "y_capability", "plantedness_at_epoch",
        ]
        dump(y.data, f"{OUT}/y_frame.csv", ycols)
        dump(x.data, f"{OUT}/x_frame.csv")
        with open(f"{OUT}/clusters_pooled.json", "w") as fh:
            json.dump({str(k): v for k, v in res.clusters.items()}, fh, indent=1)

pl.concat(corr_parts, how="vertical_relaxed").write_csv(f"{OUT}/screen_correlations.csv")
print(f"wrote {OUT}/screen_correlations.csv")
if cons_parts:
    pl.concat(cons_parts, how="vertical_relaxed").write_csv(f"{OUT}/arity_consistency.csv")
    print(f"wrote {OUT}/arity_consistency.csv")
print("DONE")
