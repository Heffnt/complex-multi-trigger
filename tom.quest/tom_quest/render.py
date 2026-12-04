"""View-spec → paper-quality matplotlib figure (config-panel rework Phase 0, task 6).

``python -m tom_quest.render <spec.json> -o <out.pdf>``

The ONLY plotting that survives in the CMT-adjacent code: ``cmt.analysis`` shed ``plots.py`` /
``digest.py`` entirely (all figures now come from a saved view-spec), and this renderer lives in the
tom_quest DISPLAY package — never under ``cmt/`` — so the CMT analysis layer stays matplotlib-free.

The view-spec is the SAME JSON the browser copy/pastes and Convex presets store (plan Phase 5)::

    { "v": 3, "view": "plot|groupplot|table",
      "x": "avg_sensitivity", "y": "asr", "log": ["x"],
      "filters": {"base_model": ["Llama-3.2-1B"], "judge": ["kw"]},
      "ranges": [{"metric": "plantedness", "min": 0.9, "max": 1}],
      "split": [{"param": "arity", "channel": "color"},
                 {"param": "fourier_degree", "bins": {"n": 4, "method": "quantile"}}],
      "color_by": null, "facet": "trigger_form",
      "band": true, "ghosts": true, "trend": false,
      "columns": null, "sorts": null }

Mapping (plan Phase 5): ``split[0]`` → categorical color series (or ``color_by`` for a continuous
viridis colormap); ``facet`` → small-multiples grid; ``filters`` → equality (value ∈ list) filters;
``ranges`` → numeric range filters; a binned split (``split[i].bins = {n, method:
quantile|width|custom, edges?}``) → the same bucket edges the browser computes, its buckets treated
as a categorical series; ``band`` → ±1 SD; ``ghosts`` → faint underlying runs; ``trend`` → an OLS
line. ``view == "table"`` renders a table figure (``columns`` / ``sorts``).

The renderer reuses the tidy READ layer (``cmt.analysis.friendly.with_friendly_names`` + polars): the
spec names TIDY columns (the snake_case unification), and ``x`` / ``y`` / ``color_by`` /
``ranges[].metric`` may name either a tidy column (a parameter/facet) OR a long-form ``metric_name``
(pivoted to a column here). matplotlib is imported LAZILY inside :func:`_pyplot` (as the deleted
``plots.py`` did) so importing this module is cheap and CMT stays matplotlib-free.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

# Columns that are per-measurement, NOT part of a run/point identity: dropped from the pivot index so
# each metric collapses onto one point (per-presence-row metrics are mean-aggregated).
_NON_IDENTITY_COLS = frozenset(
    {"metric_name", "value", "tt_row", "layer", "role", "null_control"}
)
_GHOST_KW = {"alpha": 0.12, "s": 8, "linewidths": 0, "zorder": 1}
_MAX_CATEGORICAL_SERIES = 24  # a legend cap (matches the browser's ~16-value guard, with headroom)


def _pyplot():
    """Lazily import matplotlib with the headless Agg backend (as ``plots.py`` did with ``_pyplot``).

    Kept local so importing ``tom_quest.render`` costs nothing until a figure is actually rendered,
    and so ``cmt.*`` never transitively imports matplotlib (the analysis layer is matplotlib-free)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# --------------------------------------------------------------------------------------------------
# Tidy read + reshape.
# --------------------------------------------------------------------------------------------------


def _load_tidy(tidy_path: Path) -> pl.DataFrame:
    """Read ``tidy.parquet`` and add the friendly short-name columns (the one read layer)."""
    from cmt.analysis.friendly import with_friendly_names
    return with_friendly_names(pl.read_parquet(tidy_path))


def _needed_metrics(df: pl.DataFrame, spec: dict[str, Any]) -> list[str]:
    """The value-names the spec references that are NOT already tidy columns (⇒ must be pivoted in).

    ``x`` / ``y`` / ``color_by`` and every ``ranges[].metric`` that is a long-form ``metric_name``
    rather than a raw column becomes its own wide column via :func:`_widen`."""
    refs: list[str] = []
    for key in ("x", "y", "color_by"):
        v = spec.get(key)
        if isinstance(v, str):
            refs.append(v)
    for r in spec.get("ranges") or []:
        m = r.get("metric")
        if isinstance(m, str):
            refs.append(m)
    cols = set(df.columns)
    seen: set[str] = set()
    out: list[str] = []
    for r in refs:
        if r not in cols and r not in seen:
            out.append(r)
            seen.add(r)
    return out


def _widen(df: pl.DataFrame, metric_names: list[str]) -> pl.DataFrame:
    """Pivot the needed long-form ``metric_name`` values into their own columns, one row per point.

    The pivot index is every identity/parameter column (all columns bar :data:`_NON_IDENTITY_COLS`),
    so each run/point is one row and a metric measured per-presence-row is mean-aggregated onto it.
    A metric that never appears leaves no column (the caller's null-drop then removes those points).
    """
    if not metric_names:
        return df
    sub = df.filter(pl.col("metric_name").is_in(metric_names))
    if sub.height == 0:
        # No such metric present — return df unchanged; downstream null-drop handles the empty axis.
        return df
    index_cols = [c for c in df.columns if c not in _NON_IDENTITY_COLS]
    wide = sub.pivot(
        values="value", index=index_cols, on="metric_name", aggregate_function="mean"
    )
    return wide


def _coerce_numeric(series: pl.Series) -> tuple[np.ndarray, list[str] | None]:
    """A numeric array for an axis column. A non-numeric (categorical) column becomes integer
    positions with a returned tick-label list (discrete positions the caller jitters)."""
    if series.dtype.is_numeric():
        return series.to_numpy().astype(float), None
    cats = [c for c in series.unique(maintain_order=True).to_list() if c is not None]
    cats = [str(c) for c in cats]
    code = {c: i for i, c in enumerate(cats)}
    vals = np.array([code.get(str(v), np.nan) if v is not None else np.nan
                     for v in series.to_list()], dtype=float)
    return vals, cats


# --------------------------------------------------------------------------------------------------
# Filters / ranges / bins.
# --------------------------------------------------------------------------------------------------


def _apply_filters(df: pl.DataFrame, filters: dict[str, list[Any]] | None) -> pl.DataFrame:
    """Equality filters: keep rows whose column value is in the allowed list (spec ``filters``)."""
    if not filters:
        return df
    for col, allowed in filters.items():
        if col in df.columns and allowed:
            df = df.filter(pl.col(col).cast(pl.Utf8).is_in([str(a) for a in allowed]))
    return df


def _apply_ranges(df: pl.DataFrame, ranges: list[dict[str, Any]] | None) -> pl.DataFrame:
    """Numeric range filters on a metric/parameter column (spec ``ranges``: min ≤ v ≤ max)."""
    if not ranges:
        return df
    for r in ranges:
        col = r.get("metric")
        if col not in df.columns:
            continue
        if r.get("min") is not None:
            df = df.filter(pl.col(col) >= float(r["min"]))
        if r.get("max") is not None:
            df = df.filter(pl.col(col) <= float(r["max"]))
    return df


def _bin_edges(vals: np.ndarray, n: int, method: str, edges: list[float] | None) -> np.ndarray:
    """The bucket edges for a binned split — the SAME edges the browser computes (plan Phase 5).

    ``quantile`` → ``n+1`` evenly-spaced quantiles; ``width`` → ``n+1`` equal-width edges over the
    observed range; ``custom`` → the provided ``edges`` verbatim. Computed over the (already
    filtered) values, so labels show absolute bucket bounds (self-describing plots)."""
    finite = vals[np.isfinite(vals)]
    if method == "custom" and edges:
        return np.asarray(sorted(edges), dtype=float)
    if finite.size == 0:
        return np.array([0.0, 1.0])
    if method == "quantile":
        qs = np.linspace(0.0, 1.0, n + 1)
        return np.unique(np.quantile(finite, qs))
    # width (default): equal-width edges over the observed range.
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        hi = lo + 1.0
    return np.linspace(lo, hi, n + 1)


def _bucket_labels(vals: np.ndarray, edges: np.ndarray) -> list[str | None]:
    """Assign each value to a bucket ``"lo–hi"`` label (the categorical series a binned split
    becomes). Out-of-range / non-finite values get ``None`` (dropped from the series)."""
    labels: list[str | None] = []
    for v in vals:
        if not np.isfinite(v):
            labels.append(None)
            continue
        # ``.item()``, not ``[0]``: stub-robust under BOTH numpy stub generations. Under the repo
        # mypy config (follow_imports=skip, python_version 3.11) the 1.26 stubs resolve digitize to
        # its SCALAR overload (signedinteger — not indexable); ``.item()`` typechecks on the scalar
        # and the array alike, and at runtime the 1-element array's item() is exactly old ``[0]``.
        idx = int(np.digitize([v], edges[1:-1]).item()) if len(edges) > 2 else 0
        idx = max(0, min(idx, len(edges) - 2))
        labels.append(f"{edges[idx]:.3g}–{edges[idx + 1]:.3g}")
    return labels


def _series_column(df: pl.DataFrame, spec: dict[str, Any]) -> tuple[pl.DataFrame, str | None]:
    """Derive the categorical SERIES column from ``split`` (color channel + binned splits).

    ``split[0]`` (or the first split whose ``channel == "color"``) is the primary categorical series;
    a split carrying ``bins`` is bucketed to a categorical label column via :func:`_bin_edges`. Every
    contributing split is combined into one ``_series`` label so a point's series reflects all of
    them. Returns ``(df_with__series, series_col_name_or_None)``."""
    splits = spec.get("split") or []
    if not splits:
        return df, None
    parts: list[str] = []
    for s in splits:
        param = s.get("param")
        if not isinstance(param, str) or param not in df.columns:
            continue
        bins = s.get("bins")
        if bins:
            vals, _ = _coerce_numeric(df.get_column(param))
            edges = _bin_edges(
                vals, int(bins.get("n", 4)), str(bins.get("method", "quantile")),
                bins.get("edges"),
            )
            labels = _bucket_labels(vals, edges)
            col = f"_bin_{param}"
            df = df.with_columns(pl.Series(col, labels))
            parts.append(col)
        else:
            parts.append(param)
    if not parts:
        return df, None
    if len(parts) == 1:
        df = df.with_columns(pl.col(parts[0]).cast(pl.Utf8).alias("_series"))
    else:
        df = df.with_columns(
            pl.concat_str([pl.col(p).cast(pl.Utf8) for p in parts], separator=" · ").alias("_series")
        )
    return df, "_series"


# --------------------------------------------------------------------------------------------------
# Drawing.
# --------------------------------------------------------------------------------------------------


def _draw_panel(ax, panel: pl.DataFrame, spec: dict[str, Any], series_col: str | None,
                x_ticks: list[str] | None, y_ticks: list[str] | None) -> None:
    """Draw one facet panel: scatter (+ optional ghosts / band / trend), colored by series or color_by."""
    x_name, y_name = spec["x"], spec["y"]
    color_by = spec.get("color_by")
    x_vals, _ = _coerce_numeric(panel.get_column(x_name))
    y_vals, _ = _coerce_numeric(panel.get_column(y_name))
    # Categorical axes get a small deterministic jitter so overlapping discrete positions separate.
    if x_ticks is not None:
        x_vals = x_vals + np.random.default_rng(0).uniform(-0.12, 0.12, size=x_vals.shape)
    if y_ticks is not None:
        y_vals = y_vals + np.random.default_rng(1).uniform(-0.12, 0.12, size=y_vals.shape)

    if spec.get("ghosts"):
        ax.scatter(x_vals, y_vals, color="0.6", **_GHOST_KW)

    if color_by and color_by in panel.columns:
        # Continuous colormap on the color channel (viridis) + a colorbar (plan Phase 5).
        c_vals, _ = _coerce_numeric(panel.get_column(color_by))
        sc = ax.scatter(x_vals, y_vals, c=c_vals, cmap="viridis", s=22, zorder=3)
        ax.figure.colorbar(sc, ax=ax, label=color_by, fraction=0.046, pad=0.04)
    elif series_col is not None:
        _draw_series(ax, panel, x_vals, y_vals, series_col, spec)
    else:
        ax.scatter(x_vals, y_vals, s=22, zorder=3)
        _band_and_trend(ax, x_vals, y_vals, spec, color=None)

    if "x" in (spec.get("log") or []):
        ax.set_xscale("log")
    if "y" in (spec.get("log") or []):
        ax.set_yscale("log")
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    if x_ticks is not None:
        ax.set_xticks(range(len(x_ticks)))
        ax.set_xticklabels(x_ticks, rotation=30, ha="right", fontsize=7)
    if y_ticks is not None:
        ax.set_yticks(range(len(y_ticks)))
        ax.set_yticklabels(y_ticks, fontsize=7)


def _draw_series(ax, panel: pl.DataFrame, x_vals: np.ndarray, y_vals: np.ndarray,
                 series_col: str, spec: dict[str, Any]) -> None:
    """Draw one categorical color series per distinct ``series_col`` value (+ its band/trend)."""
    labels = panel.get_column(series_col).to_list()
    uniq = [u for u in dict.fromkeys(str(v) for v in labels if v is not None)]
    plt = _pyplot()
    cmap = plt.get_cmap("tab10" if len(uniq) <= 10 else "tab20")
    for i, s in enumerate(uniq[:_MAX_CATEGORICAL_SERIES]):
        mask = np.array([str(v) == s for v in labels])
        color = cmap(i % cmap.N)
        ax.scatter(x_vals[mask], y_vals[mask], color=color, s=22, label=s, zorder=3)
        _band_and_trend(ax, x_vals[mask], y_vals[mask], spec, color=color)
    ax.legend(fontsize=7, framealpha=0.85, title=series_col.lstrip("_"))


def _band_and_trend(ax, x: np.ndarray, y: np.ndarray, spec: dict[str, Any], color: Any) -> None:
    """The ±1 SD band (spec ``band``) and OLS trend line (spec ``trend``) for one point cloud."""
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        return
    order = np.argsort(x)
    x, y = x[order], y[order]
    if spec.get("band"):
        # ±1 SD around the per-unique-x mean (a self-describing spread band).
        xs = np.unique(x)
        mean = np.array([y[x == xv].mean() for xv in xs])
        sd = np.array([y[x == xv].std() for xv in xs])
        ax.fill_between(xs, mean - sd, mean + sd, color=color or "0.5", alpha=0.15, zorder=2)
    if spec.get("trend") and x.size >= 2 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, slope * xs + intercept, color=color or "0.2", lw=1.5, ls="--", zorder=4)


def _render_table(spec: dict[str, Any], df: pl.DataFrame, out_path: Path) -> Path:
    """Render a ``view == "table"`` spec: the selected ``columns`` sorted by ``sorts`` as a figure."""
    plt = _pyplot()
    columns = spec.get("columns") or [c for c in df.columns if not c.startswith("_")][:8]
    columns = [c for c in columns if c in df.columns]
    for s in spec.get("sorts") or []:
        col = s.get("key") if isinstance(s, dict) else s
        if col in df.columns:
            df = df.sort(col, descending=bool(isinstance(s, dict) and s.get("desc")))
    df = df.select(columns).head(50)
    fig, ax = plt.subplots(figsize=(min(2 + 1.6 * len(columns), 16), min(1 + 0.3 * df.height, 12)))
    ax.axis("off")
    table = ax.table(
        cellText=[[str(v) for v in row] for row in df.iter_rows()],
        colLabels=columns, loc="center", cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------------------------------
# Public entry point.
# --------------------------------------------------------------------------------------------------


def render_spec(spec: dict[str, Any], tidy_path: Path, out_path: Path) -> Path:
    """Render ``spec`` against ``tidy_path`` to ``out_path`` (the file format follows the suffix).

    A ``view == "table"`` spec renders a table figure; a plot/groupplot spec renders a scatter with
    ``facet`` → small-multiples, ``split[0]``/``color_by`` → color, and band/ghosts/trend overlays."""
    df = _load_tidy(Path(tidy_path))
    df = _apply_filters(df, spec.get("filters"))
    df = _widen(df, _needed_metrics(df, spec))
    df = _apply_ranges(df, spec.get("ranges"))

    if spec.get("view") == "table":
        return _render_table(spec, df, Path(out_path))

    x_name, y_name = spec.get("x"), spec.get("y")
    if not x_name or not y_name:
        raise ValueError("a plot/groupplot spec must name both 'x' and 'y'")
    if x_name not in df.columns or y_name not in df.columns:
        raise ValueError(
            f"spec x={x_name!r}/y={y_name!r} not found as tidy columns or metric_names "
            f"(available metrics/columns: {sorted(c for c in df.columns if not c.startswith('_'))})"
        )
    # Drop points with no x or y (e.g. a function-level-only metric row that never got the other axis).
    df = df.filter(pl.col(x_name).is_not_null() & pl.col(y_name).is_not_null())

    df, series_col = _series_column(df, spec)
    # Tick labels for categorical axes (computed over the whole frame so facets share positions).
    _, x_ticks = _coerce_numeric(df.get_column(x_name)) if df.height else (None, None)
    _, y_ticks = _coerce_numeric(df.get_column(y_name)) if df.height else (None, None)

    plt = _pyplot()
    facet = spec.get("facet")
    if facet and facet in df.columns and df.height:
        facet_vals = [v for v in dict.fromkeys(df.get_column(facet).to_list()) if v is not None]
    else:
        facet_vals = [None]
    ncols = min(len(facet_vals), 3) or 1
    nrows = (len(facet_vals) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False)
    for i, fv in enumerate(facet_vals):
        ax = axes[i // ncols][i % ncols]
        panel = df.filter(pl.col(facet) == fv) if fv is not None else df
        if panel.height:
            _draw_panel(ax, panel, spec, series_col, x_ticks, y_ticks)
        if fv is not None:
            ax.set_title(f"{facet} = {fv}", fontsize=9)
    for j in range(len(facet_vals), nrows * ncols):  # blank any unused grid cells
        axes[j // ncols][j % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(Path(out_path), bbox_inches="tight")
    plt.close(fig)
    return Path(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tom_quest.render")
    parser.add_argument("spec", type=Path, help="the view-spec JSON (plan Phase 5 shape)")
    parser.add_argument("-o", "--out", type=Path, required=True, help="output figure (.pdf / .png / …)")
    parser.add_argument("--tidy", type=Path, default=None,
                        help="path to tidy.parquet (defaults to $CMT_OUTPUT/tidy/tidy.parquet)")
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if args.tidy is not None:
        tidy_path = args.tidy
    else:
        from cmt import config
        tidy_path = config.tidy_root() / "tidy.parquet"
    out = render_spec(spec, tidy_path, args.out)
    sys.stdout.write(f"render -> {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
