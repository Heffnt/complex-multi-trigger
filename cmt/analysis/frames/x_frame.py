"""X-frame builder — function → complexity-metric vector (+ arity + provenance).

The X-frame is the predictor matrix of the causal experiment-loop (design §1, §3): one dense,
typed row per boolean function carrying its ~61-metric complexity vector, the derived ``arity``, the
carried ``function_hash``, and a per-metric ``exact``/``heuristic`` provenance flag. It is a **pure
read-time projection** of the union ``tidy.parquet`` — it adds NO tidy column, NO hashed field, NO
stored artifact in the experiment tree.

Source rows are the function-metric rows: the ONLY rows in tidy with ``epoch IS NULL``
(``analysis/tidy.py::_metric_rows`` sets ``epoch=None``), one row per ``(function, metric_name)`` with
``value = metric(tt, name)``. Pivoting ``metric_name → columns`` recovers the per-function vector; the
derived ``arity`` / ``function_hash`` columns are carried 1:1 per ``truth_table`` (never recomputed).

Dependency direction (design §1, do not violate): this module lives under the STATIC ``analysis/``
package and imports only ``polars``, ``cmt.analysis.frames.base``, and
``cmt.trigger_logic.metrics``. It imports NOTHING from ``experiment_loop/`` and NOTHING
GPU-dependent (no ``torch``, no ``stages/``).

**The arity ≡ num_relevant_vars covariate identity (consumer constraint, design §3/§5).** Under the
framework's default ``essentially_n_ary`` function filter every variable is essential, so
``num_relevant_vars == arity`` IDENTICALLY for every enumerated function. Both columns appear in the
X-frame (the frame faithfully carries both), but the downstream SCREEN and CONFIRM must treat them as
a SINGLE covariate under the default slice — entering both as predictors is perfect collinearity.
They dissociate only on a slice that ablates ``essentially_n_ary``. The canonical complexity covariate
is ``avg_sensitivity`` (NOT the retired ``total_influence`` alias, dropped in the 64→61 metric audit).

**Join fan-out (consumer constraint).** The X→Y/M join is 1:many on ``truth_table`` (one X row, many
downstream groups). This builder dedups X to one row per ``truth_table``; the consumer owns the join
and must expect fan-out, never double-counting a function.
"""
from __future__ import annotations

import polars as pl

from cmt.analysis.frames.base import XFrame, pivot_metric_columns
from cmt.trigger_logic.metrics import metric_provenance, scalar_metric_names

# The dense identity / carried columns that lead every X-frame row, ahead of the metric vector.
_KEY_COLS = ["truth_table", "function_hash", "arity"]


def build_x_frame(tidy: pl.DataFrame) -> XFrame:
    """Carve the X-frame (one row per function: complexity vector + arity + provenance).

    Pure read-time projection of the union tidy table. Adds no tidy column, no hashed
    field, no stored artifact. Source rows are the function-metric rows (the only rows
    with ``epoch IS NULL``; ``analysis/tidy.py::_metric_rows``).

    Output columns (deterministic order): ``truth_table``, ``function_hash``, ``arity`` (carried from
    the DERIVED column, never recomputed from ``log2(len)``), then one ``Float64`` column per metric in
    ``scalar_metric_names()``, then one ``<metric>__provenance`` ``str`` column per metric
    (``metric_provenance(name, arity)``, row-wise on ``arity``). See module docstring for the
    ``arity ≡ num_relevant_vars`` collinearity constraint and the 1:many join fan-out the consumer owns.
    """
    names = scalar_metric_names()
    prov_cols = [f"{n}__provenance" for n in names]

    metrics = tidy.filter(pl.col("epoch").is_null())

    if metrics.height == 0:
        return XFrame(data=_empty_frame(names, prov_cols), key=("truth_table",))

    # 1. Pivot the long metric_name→value payload into one column per metric (digest.py pattern).
    x = pivot_metric_columns(metrics, index=["truth_table"])

    # 2. A metric name in the registry that did not appear as a pivot column is real drift (a tidy
    #    built against an older metric catalogue). Fail loud, mirroring metric()'s discipline.
    missing = [n for n in names if n not in x.columns]
    if missing:
        raise ValueError(
            "X-frame: metrics in scalar_metric_names() absent from the tidy metric rows "
            f"(stale tidy vs. metric catalogue): {missing}"
        )

    # 3. Carry arity + function_hash from the DERIVED columns, 1:1 per truth_table (never recompute
    #    arity from log2(len) — the column is the SSOT). The metric rows repeat (function_hash, arity)
    #    once per metric, so dedup before the (now 1:1) join.
    carried = metrics.select(["truth_table", "function_hash", "arity"]).unique(subset=["truth_table"])
    x = x.join(carried, on="truth_table", how="left")

    # 4. Per-metric provenance, row-wise on arity. Precompute over the small set of distinct arities
    #    present, then join — avoids per-row Python on every cell.
    arities = x.get_column("arity").unique().to_list()
    prov_rows = [
        {"arity": a, **{f"{n}__provenance": metric_provenance(n, a) for n in names}}
        for a in arities
    ]
    prov = pl.DataFrame(prov_rows, schema={"arity": pl.Int64, **{c: pl.Utf8 for c in prov_cols}})
    x = x.with_columns(pl.col("arity").cast(pl.Int64)).join(prov, on="arity", how="left")

    # 5. Cast + deterministic column order: keys, then metrics, then provenance.
    x = x.with_columns(
        pl.col("arity").cast(pl.Int64),
        *[pl.col(n).cast(pl.Float64) for n in names],
    )
    x = x.select([*_KEY_COLS, *names, *prov_cols])

    return XFrame(data=x, key=("truth_table",))


def select_metric(x: XFrame, metric: str) -> XFrame:
    """Narrow the full X-frame to the ONE requested ``metric`` + ``arity`` + provenance (SEAMS §B/§D).

    Returns an XFrame carrying ``truth_table``, ``function_hash``, ``arity``, the single ``metric``
    column, and its ``<metric>__provenance`` column. Fails loud if ``metric`` is not a built column
    (a stale call vs the metric catalogue), mirroring build_x_frame's drift discipline. The frame stays
    per-function (one row per truth_table); the consumer owns the 1:many X→Y join on ``truth_table``
    (the join fan-out is the consumer's, unchanged). Standardization (``x → (x − mean)/sd``) is the
    model slice's job (SEAMS §B), NOT here — the X-frame carries the raw metric value + provenance only.
    """
    if metric not in x.data.columns:
        raise ValueError(
            f"X-frame: requested metric {metric!r} not a built column; "
            f"available metrics: {scalar_metric_names()}"
        )
    prov = f"{metric}__provenance"
    cols = ["truth_table", "function_hash", "arity", metric]
    if prov in x.data.columns:
        cols.append(prov)
    return XFrame(data=x.data.select(cols), key=("truth_table",))


def _empty_frame(names: list[str], prov_cols: list[str]) -> pl.DataFrame:
    """A zero-row X-frame carrying the full typed schema (keys + every metric + provenance)."""
    schema: dict[str, pl.DataType] = {
        "truth_table": pl.Utf8(),
        "function_hash": pl.Utf8(),
        "arity": pl.Int64(),
    }
    for n in names:
        schema[n] = pl.Float64()
    for c in prov_cols:
        schema[c] = pl.Utf8()
    return pl.DataFrame(schema=schema)
