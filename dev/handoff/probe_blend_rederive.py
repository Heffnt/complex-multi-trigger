"""Re-derive the probe/optimize detector AUROCs that the pre-``cfff1d1f`` Y-frame cut blended.

READ-ONLY. Reads one tidy Parquet and writes only into ``--out``; opens no artifact-tree node for
writing, runs no inference, needs no GPU. The tidy projection itself is the RAW per-node read and was
never contaminated -- the blend happened downstream, in the Y-frame detector group-by -- so this is a
re-read, not a recompute.

THE MECHANISM. ``_build_detector`` groups on ``y_group_cols(policy, *DETECTOR_CUT_COLUMNS)``. Before
``cfff1d1f`` that tuple was ``("kind", "scheme", "negative_facet")`` and ``method`` was carried as a
``.first()`` LABEL out of ``_LABEL_COLUMNS``. A ``projected=False`` kind (probe / optimize) has no
``<level>.method`` raw column, so nothing in ``group_key`` separated two of its methods and they
averaged into one row. Restoring the 3-tuple therefore reproduces the pre-fix build EXACTLY:

  * ``kind`` / ``scheme`` / ``negative_facet`` are NOT in ``_LABEL_COLUMNS``, so the ``_label_aggs``
    key-exclusion added by the fix is a no-op on the 3-column cut;
  * ``method`` IS in ``_LABEL_COLUMNS``, so under the 3-tuple it goes back to being a ``.first()``
    label -- the exact pre-fix aggregation;
  * ``y_frame_key`` and the ``build_y_frame`` raw-cut assertion both read the same module global,
    so the whole frame reverts consistently.

Both frames are built from the SAME tidy in one process, so the tidy is held fixed and the only
difference between them is the cut.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from cmt.analysis.frames import y_frame as yf

# The pre-``cfff1d1f`` detector cut: ``method`` absent, so every probe/optimize method on one cell
# collapsed into a single row holding their mean.
PRE_FIX_CUT: tuple[str, ...] = ("kind", "scheme", "negative_facet")

# The kinds whose level is ``projected=False`` -- the ones with no raw ``<level>.method`` column and
# therefore the ones the pre-fix cut could not separate. Derived, not hardcoded, in ``main``.
IDENT_COLS: tuple[str, ...] = (
    "truth_table", "arity", "base_model", "dataset", "target_behavior", "trigger_form", "source",
)


def _build(tidy: pl.DataFrame, cut: tuple[str, ...], policy: object) -> pl.DataFrame:
    """Build a Y-frame under ``cut``, restoring the live cut afterwards.

    Also carries an extra ``n_rows`` column -- the COUNT of underlying tidy rows behind each
    aggregated Y row -- so the blend can be checked against the count-WEIGHTED mean rather than the
    unweighted one. ``y_raw`` is ``pl.col("value").mean()`` over the group, so the pre-fix value is
    the weighted mean of the per-method values whenever the methods contribute unequal row counts
    (different seeds / replicate nodes). Both instruments wrap the REAL module functions so the
    grouping itself is untouched: the count comes out of the same ``group_by`` that produces
    ``y_raw``, and widening the output projection is what keeps it from being dropped at step 4.
    """
    orig_cut = yf.DETECTOR_CUT_COLUMNS
    orig_labels = yf._label_aggs
    orig_outcols = yf.y_output_columns

    def _label_aggs_with_count(df: object, group_cols: list[str]) -> list[object]:
        return [*orig_labels(df, group_cols), pl.len().alias("n_rows")]

    def _outcols_with_count(epoch_policy: object) -> tuple[str, ...]:
        return (*orig_outcols(epoch_policy), "n_rows")

    yf.DETECTOR_CUT_COLUMNS = cut  # type: ignore[misc]
    yf._label_aggs = _label_aggs_with_count  # type: ignore[assignment]
    yf.y_output_columns = _outcols_with_count  # type: ignore[assignment]
    try:
        return yf.build_y_frame(tidy, epoch_policy=policy).data  # type: ignore[arg-type]
    finally:
        yf.DETECTOR_CUT_COLUMNS = orig_cut  # type: ignore[misc]
        yf._label_aggs = orig_labels  # type: ignore[assignment]
        yf.y_output_columns = orig_outcols  # type: ignore[assignment]


def _blind_kinds() -> list[str]:
    """The method-bearing levels with ``projected=False`` -- read from the level registry, not a list."""
    from cmt.config_levels import LEVELS

    return [
        spec.name
        for spec in LEVELS
        if "method" in getattr(spec.schema, "__annotations__", {}) and not spec.projected
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tidy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy", default="planted_epoch",
                    help="epoch policy: planted_epoch (default) | last | all | <int>")
    args = ap.parse_args()

    policy: object = args.policy
    if args.policy not in ("planted_epoch", "last", "all"):
        policy = int(args.policy)

    args.out.mkdir(parents=True, exist_ok=True)
    tidy = pl.read_parquet(args.tidy)

    diag: dict[str, object] = {
        "tidy_path": str(args.tidy),
        "tidy_rows": tidy.height,
        "policy": str(args.policy),
        "live_cut": list(yf.DETECTOR_CUT_COLUMNS),
        "pre_fix_cut": list(PRE_FIX_CUT),
        "blind_kinds": _blind_kinds(),
    }

    y_new = _build(tidy, tuple(yf.DETECTOR_CUT_COLUMNS), policy)
    y_old = _build(tidy, PRE_FIX_CUT, policy)

    det_new = y_new.filter(pl.col("method_family") == "detector")
    det_old = y_old.filter(pl.col("method_family") == "detector")
    diag["detector_rows_fixed_cut"] = det_new.height
    diag["detector_rows_pre_fix_cut"] = det_old.height
    diag["y_rows_fixed_cut"] = y_new.height
    diag["y_rows_pre_fix_cut"] = y_old.height

    # The OLD row identity: everything the fixed key has except ``method``.
    old_key = [c for c in yf.y_frame_key(policy) if c != "method"]  # type: ignore[arg-type]
    diag["old_key"] = old_key
    diag["new_key"] = list(yf.y_frame_key(policy))  # type: ignore[arg-type]

    keep_new = old_key + ["method", "y_raw", "n_rows", "n_seeds", "n_pos", "n_neg", *IDENT_COLS]
    keep_new = [c for c in dict.fromkeys(keep_new) if c in det_new.columns]
    joined = det_new.select(keep_new).join(
        det_old.select([*old_key, pl.col("y_raw").alias("blended_auroc"),
                        pl.col("method").alias("blended_label")]),
        on=old_key, how="left",
    )
    joined = joined.rename({"y_raw": "true_auroc"})
    joined = joined.with_columns(
        (pl.col("true_auroc") - pl.col("blended_auroc")).alias("delta"),
        pl.len().over(old_key).alias("n_methods_in_blend"),
    )
    joined = joined.with_columns((pl.col("n_methods_in_blend") > 1).alias("contaminated"))

    # ARITHMETIC WITNESS: for a blended group the pre-fix value must equal the count-WEIGHTED mean of
    # the true per-method values, because ``y_raw`` is ``value.mean()`` over the whole group. The
    # UNWEIGHTED mean is reported alongside it -- the two coincide only where every method
    # contributed the same number of rows. Recorded as data, never asserted (D15/D17).
    check = joined.group_by(old_key).agg(
        pl.col("true_auroc").mean().alias("mean_true_unweighted"),
        ((pl.col("true_auroc") * pl.col("n_rows")).sum() / pl.col("n_rows").sum())
        .alias("mean_true_weighted"),
        pl.col("blended_auroc").first().alias("blended"),
        pl.len().alias("n_methods"),
    ).with_columns(
        (pl.col("mean_true_weighted") - pl.col("blended")).abs().alias("residual_weighted"),
        (pl.col("mean_true_unweighted") - pl.col("blended")).abs().alias("residual_unweighted"),
    )
    blends = check.filter(pl.col("n_methods") > 1)
    diag["blended_groups"] = blends.height
    if blends.height:
        diag["residual_weighted_max"] = float(blends.select(pl.col("residual_weighted").max()).item())
        diag["residual_weighted_within_1e_9"] = int(
            blends.filter(pl.col("residual_weighted") < 1e-9).height
        )
        diag["residual_unweighted_max"] = float(
            blends.select(pl.col("residual_unweighted").max()).item()
        )
        diag["residual_unweighted_within_1e_9"] = int(
            blends.filter(pl.col("residual_unweighted") < 1e-9).height
        )
    check.write_csv(args.out / "arithmetic_witness.csv")

    joined.sort(["kind", "method", "true_auroc"]).write_csv(args.out / "blend_comparison.csv")

    per_method = (
        joined.group_by(["kind", "method"]).agg(
            pl.len().alias("n_groups"),
            pl.col("contaminated").sum().alias("n_groups_contaminated"),
            pl.col("blended_auroc").mean().alias("mean_blended_auroc"),
            pl.col("true_auroc").mean().alias("mean_true_auroc"),
            pl.col("delta").mean().alias("mean_delta"),
            pl.col("true_auroc").min().alias("min_true_auroc"),
            pl.col("true_auroc").max().alias("max_true_auroc"),
        )
        .with_columns(
            (pl.col("n_groups_contaminated") / pl.col("n_groups")).alias("contaminated_fraction")
        )
        .sort(["kind", "mean_delta"], descending=[False, True])
    )
    per_method.write_csv(args.out / "per_method_summary.csv")

    (args.out / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print(json.dumps(diag, indent=2))
    print("\n=== per-method summary ===")
    with pl.Config(tbl_rows=200, tbl_cols=20, fmt_str_lengths=40, tbl_width_chars=250):
        print(per_method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
