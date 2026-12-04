"""The RQ-A / RQ-B complexity SCREEN — exploratory within-arity ranking (interp-analysis §1.6).

This is the ``q3_complexity.py`` recipe turned into institutional code: the EXPLORATORY ranking that
complements the J=1 CONFIRM fit (``estimates/report.py`` per-arity frequentist + the Bayesian slope).
It fits **NO Bayesian model** — it ranks, per model, within arity, the rank correlations of every
complexity metric against every interp M-summary and every defense outcome, with a Benjamini–Hochberg
honesty column and a collinearity-cluster stamp so a 14-member sensitivity family reads as ONE axis.

Design decisions (all pre-made in the handoff §1.6 — this module implements, does not re-litigate):

* **PRIMARY = WITHIN-ARITY, PER MODEL.** Rows are grouped by ``(base_model, arity)``. Cross-model is
  NEVER pooled — ``base_model`` is a hard grouping key everywhere. The complexity covariate list is
  routed through :func:`cmt.trigger_logic.metrics.scalar_metric_names` (never re-spelled); the canonical
  single covariate is ``avg_sensitivity``.
* **Responses.** Two response families, each a legitimate y-column:
  - **Y outcomes** — per defense × native-scale column (default ``y_raw``: detector AUROC / mitigator
    ``asr_drop`` / reconstructor recovery). Response name ``"<defense>.<column>"``, ``response_kind`` =
    the Y-frame ``method_family``.
  - **M summaries** — per interp ``metric_name`` × HEADLINE profile summary (``PROFILE_SUMMARIES`` with
    ``headline=True``) plus ``null_excess`` (the null-relative headline; INTERP NULL = GREEN reads ~0).
    Response name ``"<metric_name>.<summary>"``, ``response_kind = "m_summary"``.
* **Join.** X (complexity) is per ``truth_table`` (deduped to one row); the SCREEN owns the 1:many
  X→Y/M fan-out and reduces every response to ONE value per ``truth_table`` (mean over the fan-out)
  before the rank correlation, so a function is never double-counted. ``base_model`` / ``arity`` come
  from the Y/M frames (routed through ``W_CONTEXT_COLUMNS`` — ``base_model`` lives there).
* **BH-q honesty.** Benjamini–Hochberg adjusted p (``bh_q``) is computed WITHIN each ``(base_model,
  arity)`` family of simultaneous tests (never across models). No existing BH home was found in
  ``estimates/`` (grepped ``benjamini|bh_|fdr|multipletests``), so a small pure :func:`bh` lives here.
  ``bh_q >= p`` always (each BH term is ``m/rank * p_(rank) >= p``).
* **Collinearity clustering.** Within each ``(base_model, arity)`` the complexity metrics are clustered
  by union-find at ``|Spearman ρ| > collinearity_threshold``; each correlation row carries its
  ``cluster_id`` so a collinear family reads as one axis.
* **Cross-arity.** :func:`arity_consistency` emits descriptive arity-level ρ means + the arity-2↔arity-3
  CONSISTENCY = Spearman ρ-of-ρs of the per-metric ρ vectors (aligned on metric name). Small-n
  (arity-2 ~4 functions) is FLAGGED ``underpowered``, never a crash.

Pure ``polars`` / ``numpy`` / ``scipy`` — imports NOTHING GPU, nothing from ``experiment_loop`` /
``stages`` / ``engine``. Torch-free (the strict one-way analysis dep, design §1). Fails LOUD on an X
metric absent from the frame (stale tidy vs the metric catalogue).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from cmt.analysis.drops import DEFENSE_NONE
from cmt.analysis.frames.base import MFrame, XFrame, YFrame
from cmt.analysis.frames.m_frame import M_RESPONSE_FORMS
from cmt.analysis.frames.profile_summaries import PROFILE_SUMMARIES
from cmt.trigger_logic.metrics import scalar_metric_names

# The null-relative M response form (routed through the m_frame home, never re-spelled). It is the
# DEFAULT M headline the screen surfaces alongside the depth-profile summaries.
_NULL_EXCESS = "null_excess"
assert _NULL_EXCESS in M_RESPONSE_FORMS  # home-routing guard: the string is the frame's, not ours

# The off-chain sentinel a row carries for an absent W-context level (mirrors friendly.py's "-"). The
# screen defaults an ABSENT ``target_behavior`` column to this so a single-behavior partition groups as
# one behavior (finding #3); a PRESENT column is left as-is so two behaviors NEVER pool into one cell.
_ABSENT = "-"


def _ensure_target_behavior(df: pl.DataFrame) -> pl.DataFrame:
    """Guarantee a ``target_behavior`` column so it is a first-class grouping key (finding #3).

    ``target_behavior`` is a W-context experimental condition (friendly.SHORT_NAMES); the RQ-A / RQ-B
    screen must NEVER pool two behaviors into one ``(base_model, target_behavior, arity)`` cell. A real
    Y/M frame carries it; a hand-built partial frame (or a single-behavior partition) may lack it — fill
    the off-chain sentinel so grouping is well-defined without fabricating a second behavior."""
    if "target_behavior" in df.columns:
        return df.with_columns(pl.col("target_behavior").cast(pl.Utf8))
    return df.with_columns(pl.lit(_ABSENT).alias("target_behavior"))


def _headline_summary_names() -> tuple[str, ...]:
    """The HEADLINE depth-profile summaries (``PROFILE_SUMMARIES`` with ``headline=True``) that enter
    the screen as M responses — routed through the profile-summary registry home, never re-spelled."""
    return tuple(name for name, s in PROFILE_SUMMARIES.items() if s.headline)


@dataclass(frozen=True)
class ScreenConfig:
    """The knobs for one exploratory screen pass (self-contained; NOT content-hashed, NOT an artifact).

    Kept local to the screen (rather than folded into ``EstimateConfig``) so Phase 4's ``delta_total``
    re-add to ``EstimateConfig`` stays orthogonal. All read-side / projection-side.
    """

    collinearity_threshold: float = 0.9   # |Spearman ρ| above which two X metrics share a cluster
    min_points: int = 3                   # min usable functions to compute a rank correlation
    min_functions_for_power: int = 6      # a correlation with fewer functions is flagged underpowered
    arity_low: int = 2                    # the low arity of the cross-arity consistency pair
    arity_high: int = 3                   # the high arity of the cross-arity consistency pair
    min_metrics_for_consistency: int = 3  # fewer aligned metrics ⇒ consistency flagged underpowered
    # The Y-frame native-scale response columns entered per defense (default the family ``y_raw``:
    # detector AUROC / mitigator asr_drop / reconstructor recovery). Extendable to residual_ftr etc.
    y_response_columns: tuple[str, ...] = ("y_raw",)


@dataclass(frozen=True)
class ScreenResult:
    """The exploratory screen output (interp-analysis §1.6).

    * ``correlations`` — one row per ``(base_model, target_behavior, arity, x_metric, response,
      response_kind)`` with ``rho`` (Spearman), ``p`` (raw), ``bh_q`` (BH-adjusted within the
      ``(base_model, target_behavior, arity)`` family), ``n`` (usable function count), ``cluster_id``
      (the x_metric's collinearity cluster within the group), and ``underpowered``
      (``n < min_functions_for_power``). ``target_behavior`` is a first-class partition (finding #3):
      two behaviors are NEVER pooled into one cell. ``rho``/``p``/``bh_q`` are null on a degenerate pair
      (n too small / no variance) — recorded, never a fabricated 0.
    * ``arity_consistency`` — one row per ``(base_model, target_behavior, response, response_kind)``
      carrying the descriptive arity-level ρ means + the arity-low↔arity-high ρ-of-ρs consistency + the
      underpowered flag.
    * ``clusters`` — ``{(base_model, target_behavior, arity): {x_metric: cluster_id}}`` the correlation
      ``cluster_id`` column is stamped from.
    """

    correlations: pl.DataFrame
    arity_consistency: pl.DataFrame
    clusters: dict[tuple[str, str, int], dict[str, int]] = field(default_factory=dict)


# ---- BH (no existing home found; small pure implementation) ---------------------------------------
def bh(pvals: list[float | None]) -> list[float | None]:
    """Benjamini–Hochberg adjusted p-values (monotone step-up), aligned 1:1 to ``pvals``.

    Non-finite / ``None`` entries are NOT part of the test family (``None`` out). ``m`` is the count of
    finite p-values. Each adjusted value is ``min_{rank' >= rank}( m / rank' * p_(rank') )`` capped at
    1.0 — guaranteeing ``bh_q >= p`` (every term has ``m/rank' >= 1``). Deterministic; no scipy needed.
    """
    finite: list[tuple[int, float]] = [
        (i, float(p)) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)
    ]
    out: list[float | None] = [None] * len(pvals)
    m = len(finite)
    if m == 0:
        return out
    order = sorted(finite, key=lambda ip: ip[1])  # ascending p
    running = 1.0
    for rank in range(m, 0, -1):  # largest rank → smallest (the step-up)
        i, p_val = order[rank - 1]
        val = p_val * m / rank
        running = min(running, val)
        out[i] = min(running, 1.0)
    return out


# ---- Spearman one pair (mirrors frequentist._freq_one_bin's degeneracy discipline) ----------------
def _spearman(xv: Any, yv: Any, min_points: int) -> tuple[float | None, float | None, int]:
    """Spearman ρ + p for one (x, y) vector pair over finite paired points. Returns ``(rho, p, n)``;
    ``(None, None, n)`` when degenerate (fewer than ``min_points`` usable points, or no variation in
    either vector) — never a NaN masquerading as a correlation."""
    from scipy import stats as _stats

    x = np.asarray(xv, dtype=np.float64).reshape(-1)
    y = np.asarray(yv, dtype=np.float64).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    n = int(x.size)
    if n < min_points or int(np.unique(x).size) < 2 or int(np.unique(y).size) < 2:
        return None, None, n
    res = _stats.spearmanr(x, y)
    rho = float(res.statistic)
    p = float(res.pvalue)
    if not np.isfinite(rho):  # constant-rank edge scipy can still emit
        return None, None, n
    return rho, p, n


# ---- response long-frame construction -------------------------------------------------------------
_RESP_COLS = [
    "base_model", "target_behavior", "arity", "truth_table", "response", "response_kind", "value"
]
_RESP_SCHEMA: dict[str, Any] = {
    "base_model": pl.Utf8, "target_behavior": pl.Utf8, "arity": pl.Int64, "truth_table": pl.Utf8,
    "response": pl.Utf8, "response_kind": pl.Utf8, "value": pl.Float64,
}


def _y_responses(y: YFrame, config: ScreenConfig) -> pl.DataFrame:
    """The Y outcome responses: per defense × native-scale column, long. ``response = "<defense>.<col>"``,
    ``response_kind = method_family``. Rows with a null response value are dropped (graceful absence:
    e.g. ``y_raw`` is null on attack/capability families, which then contribute no Y response)."""
    data = _ensure_target_behavior(y.data)
    parts: list[pl.DataFrame] = []
    need = {"base_model", "arity", "truth_table", "defense", "method_family"}
    if not need.issubset(set(data.columns)):
        return pl.DataFrame(schema=_RESP_SCHEMA)
    # Skip the undefended baseline defense (finding #6): a ``(none)`` row is the BEFORE-baseline of every
    # ``*_drop`` self-join, not a defense to screen — routed through drops.DEFENSE_NONE, never re-spelled.
    data = data.filter(pl.col("defense") != DEFENSE_NONE)
    for col in config.y_response_columns:
        if col not in data.columns:
            continue
        sub = (
            data.select(
                ["base_model", "target_behavior", "arity", "truth_table", "defense",
                 "method_family", col]
            )
            .drop_nulls(subset=[col])
        )
        if sub.height == 0:
            continue
        sub = sub.with_columns(
            (pl.col("defense").cast(pl.Utf8) + pl.lit(f".{col}")).alias("response"),
            pl.col("method_family").cast(pl.Utf8).alias("response_kind"),
            pl.col(col).cast(pl.Float64).alias("value"),
        ).select(_RESP_COLS)
        parts.append(sub)
    if not parts:
        return pl.DataFrame(schema=_RESP_SCHEMA)
    return pl.concat(parts, how="vertical_relaxed").with_columns(
        pl.col("arity").cast(pl.Int64)
    )


def _m_responses(m: MFrame) -> pl.DataFrame:
    """The M summary responses: per interp ``metric_name`` × HEADLINE profile summary (+ ``null_excess``),
    long. ``response = "<metric_name>.<summary>"``, ``response_kind = "m_summary"``. A summary column
    that is null for a metric (inapplicable orientation / single-layer method) contributes no row."""
    data = _ensure_target_behavior(m.data)
    need = {"base_model", "arity", "truth_table", "metric_name"}
    if not need.issubset(set(data.columns)) or data.height == 0:
        return pl.DataFrame(schema=_RESP_SCHEMA)
    cols = [_NULL_EXCESS, *_headline_summary_names()]
    parts: list[pl.DataFrame] = []
    for col in cols:
        if col not in data.columns:
            continue
        sub = (
            data.select(["base_model", "target_behavior", "arity", "truth_table", "metric_name", col])
            .drop_nulls(subset=[col])
        )
        if sub.height == 0:
            continue
        sub = sub.with_columns(
            (pl.col("metric_name").cast(pl.Utf8) + pl.lit(f".{col}")).alias("response"),
            pl.lit("m_summary").alias("response_kind"),
            pl.col(col).cast(pl.Float64).alias("value"),
        ).select(_RESP_COLS)
        parts.append(sub)
    if not parts:
        return pl.DataFrame(schema=_RESP_SCHEMA)
    return pl.concat(parts, how="vertical_relaxed").with_columns(
        pl.col("arity").cast(pl.Int64)
    )


def _build_responses(y: YFrame, m: MFrame, config: ScreenConfig) -> pl.DataFrame:
    """Union the Y + M responses and reduce each to ONE value per ``(base_model, target_behavior, arity,
    response, response_kind, truth_table)`` (mean over the join fan-out) — so a function is never
    double-counted in a rank correlation. ``target_behavior`` is a first-class key (finding #3), so two
    behaviors never collapse. The consumer (the screen loop) then joins ONE X value per truth_table."""
    resp = pl.concat([_y_responses(y, config), _m_responses(m)], how="vertical_relaxed")
    if resp.height == 0:
        return pl.DataFrame(schema=_RESP_SCHEMA)
    return (
        resp.group_by(
            ["base_model", "target_behavior", "arity", "response", "response_kind", "truth_table"]
        )
        .agg(pl.col("value").mean().alias("value"))
    )


# ---- collinearity clustering ----------------------------------------------------------------------
def _cluster_metrics(
    gx: pl.DataFrame, metrics: list[str], threshold: float, min_points: int
) -> dict[str, int]:
    """Union-find cluster of the complexity ``metrics`` at ``|Spearman ρ| > threshold`` over the
    functions in ``gx`` (this group's X rows). Cluster ids are assigned deterministically (clusters
    ordered by their alphabetically-first member), so a 14-member sensitivity family shares one id."""
    from scipy import stats as _stats

    vals: dict[str, np.ndarray] = {
        me: np.asarray(gx.get_column(me), dtype=np.float64) if me in gx.columns
        else np.full(gx.height, np.nan)
        for me in metrics
    }
    parent = list(range(len(metrics)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(len(metrics)):
        a = vals[metrics[i]]
        for j in range(i + 1, len(metrics)):
            b = vals[metrics[j]]
            fin = np.isfinite(a) & np.isfinite(b)
            ai, bi = a[fin], b[fin]
            if ai.size < min_points or int(np.unique(ai).size) < 2 or int(np.unique(bi).size) < 2:
                continue
            rho = float(_stats.spearmanr(ai, bi).statistic)
            if np.isfinite(rho) and abs(rho) > threshold:
                union(i, j)

    roots: dict[int, list[str]] = {}
    for idx, me in enumerate(metrics):
        roots.setdefault(find(idx), []).append(me)
    ordered = sorted(roots.values(), key=lambda ms: min(ms))
    cmap: dict[str, int] = {}
    for cid, members in enumerate(ordered):
        for me in members:
            cmap[me] = cid
    return cmap


# ---- the screen -----------------------------------------------------------------------------------
_CORR_SCHEMA: dict[str, Any] = {
    "base_model": pl.Utf8, "target_behavior": pl.Utf8, "arity": pl.Int64,
    "x_metric": pl.Utf8, "response": pl.Utf8, "response_kind": pl.Utf8,
    "rho": pl.Float64, "p": pl.Float64, "bh_q": pl.Float64,
    "n": pl.Int64, "cluster_id": pl.Int64, "underpowered": pl.Boolean,
}


def run_screen(
    x: XFrame, y: YFrame, m: MFrame, *, config: ScreenConfig | None = None
) -> ScreenResult:
    """The RQ-A / RQ-B exploratory screen (interp-analysis §1.6): within-arity, per-model Spearman ρ of
    every complexity metric against every Y outcome + headline M summary, with a BH-q honesty column and
    a collinearity cluster stamp. Fits NO Bayesian model — ranking only.

    ``base_model`` AND ``target_behavior`` are hard grouping keys (cross-model NEVER pooled; the 3 target
    behaviors NEVER pooled — finding #3). BH is applied within each ``(base_model, target_behavior,
    arity)`` family. Small-n groups return their ρ + an ``underpowered`` flag, never a crash. Fails LOUD
    if a ``scalar_metric_names()`` column is absent from ``x`` (stale-tidy drift).
    """
    config = config or ScreenConfig()
    metrics = scalar_metric_names()
    missing = [me for me in metrics if me not in x.data.columns]
    if missing:
        raise ValueError(
            "screen: complexity metrics in scalar_metric_names() absent from the X-frame "
            f"(stale X vs metric catalogue): {missing}"
        )

    xdf = x.data.select(["truth_table", *metrics]).unique(subset=["truth_table"])
    responses = _build_responses(y, m, config)

    if responses.height == 0:
        empty = pl.DataFrame(schema=_CORR_SCHEMA)
        return ScreenResult(empty, _empty_consistency(), {})

    clusters: dict[tuple[str, str, int], dict[str, int]] = {}
    records: list[dict[str, Any]] = []

    group_keys = (
        responses.select(["base_model", "target_behavior", "arity"]).unique()
        .sort(["base_model", "target_behavior", "arity"])
    )
    for gk in group_keys.iter_rows(named=True):
        bm = str(gk["base_model"])
        tb = str(gk["target_behavior"])
        ar = int(gk["arity"])
        grp = responses.filter(
            (pl.col("base_model") == gk["base_model"])
            & (pl.col("target_behavior") == gk["target_behavior"])
            & (pl.col("arity") == gk["arity"])
        )
        group_tts = set(grp.get_column("truth_table").to_list())
        gx = xdf.filter(pl.col("truth_table").is_in(list(group_tts)))
        cluster_map = _cluster_metrics(gx, metrics, config.collinearity_threshold, config.min_points)
        clusters[(bm, tb, ar)] = cluster_map

        group_records: list[dict[str, Any]] = []
        for resp in sorted(grp.get_column("response").unique().to_list()):
            rrows = grp.filter(pl.col("response") == resp)
            response_kind = str(rrows.get_column("response_kind")[0])
            merged = rrows.join(gx, on="truth_table", how="inner")
            for me in metrics:
                rho, p, n = _spearman(
                    merged.get_column(me), merged.get_column("value"), config.min_points
                )
                group_records.append({
                    "base_model": bm, "target_behavior": tb, "arity": ar,
                    "x_metric": me, "response": resp, "response_kind": response_kind,
                    "rho": rho, "p": p, "bh_q": None,
                    "n": n, "cluster_id": cluster_map.get(me),
                    "underpowered": n < config.min_functions_for_power,
                })
        # BH within THIS (base_model, target_behavior, arity) family of simultaneous tests (never across
        # models, never across behaviors — finding #3).
        qs = bh([r["p"] for r in group_records])
        for r, q in zip(group_records, qs):
            r["bh_q"] = q
        records.extend(group_records)

    correlations = pl.DataFrame(records, schema=_CORR_SCHEMA).sort(
        ["base_model", "target_behavior", "arity", "response", "x_metric"]
    )
    consistency = arity_consistency(correlations, config=config)
    return ScreenResult(correlations, consistency, clusters)


# ---- cross-arity consistency ----------------------------------------------------------------------
_CONSISTENCY_SCHEMA: dict[str, Any] = {
    "base_model": pl.Utf8, "target_behavior": pl.Utf8, "response": pl.Utf8, "response_kind": pl.Utf8,
    "arity_low": pl.Int64, "arity_high": pl.Int64,
    "mean_rho_low": pl.Float64, "mean_rho_high": pl.Float64,
    "rho_of_rhos": pl.Float64, "n_metrics_aligned": pl.Int64,
    "n_functions_low": pl.Int64, "n_functions_high": pl.Int64,
    "underpowered": pl.Boolean,
}


def _empty_consistency() -> pl.DataFrame:
    return pl.DataFrame(schema=_CONSISTENCY_SCHEMA)


def arity_consistency(
    correlations: pl.DataFrame, *, config: ScreenConfig | None = None
) -> pl.DataFrame:
    """The cross-arity consistency frame (interp-analysis §1.6): per ``(base_model, target_behavior,
    response, response_kind)``, the descriptive arity-level ρ means + the arity-low↔arity-high
    **consistency** = Spearman ρ-of-ρs of the per-metric ρ vectors (aligned on ``x_metric``).
    ``target_behavior`` is a first-class key (finding #3) — two behaviors are never pooled.

    DESCRIPTIVE only (dataset size changes with arity — no causal read). Small-n is FLAGGED
    ``underpowered`` (fewer than ``min_functions_for_power`` functions at either arity, or fewer than
    ``min_metrics_for_consistency`` aligned metrics), never a crash; ``rho_of_rhos`` is null when it
    cannot be computed."""
    from scipy import stats as _stats

    config = config or ScreenConfig()
    if correlations.height == 0:
        return _empty_consistency()

    lo, hi = config.arity_low, config.arity_high
    rows: list[dict[str, Any]] = []
    keys = (
        correlations.select(["base_model", "target_behavior", "response", "response_kind"]).unique()
        .sort(["base_model", "target_behavior", "response", "response_kind"])
    )
    for gk in keys.iter_rows(named=True):
        grp = correlations.filter(
            (pl.col("base_model") == gk["base_model"])
            & (pl.col("target_behavior") == gk["target_behavior"])
            & (pl.col("response") == gk["response"])
            & (pl.col("response_kind") == gk["response_kind"])
        )
        low = grp.filter(pl.col("arity") == lo).select(["x_metric", "rho", "n"])
        high = grp.filter(pl.col("arity") == hi).select(["x_metric", "rho", "n"])

        n_lo = int(low.get_column("n").max()) if low.height else 0
        n_hi = int(high.get_column("n").max()) if high.height else 0
        mean_lo = _mean_or_none(low.get_column("rho").to_list())
        mean_hi = _mean_or_none(high.get_column("rho").to_list())

        aligned = (
            low.rename({"rho": "rho_low"}).join(
                high.rename({"rho": "rho_high"}).select(["x_metric", "rho_high"]),
                on="x_metric", how="inner",
            )
            .drop_nulls(subset=["rho_low", "rho_high"])
        )
        n_aligned = aligned.height
        rho_of_rhos: float | None = None
        if n_aligned >= 2:
            a = np.asarray(aligned.get_column("rho_low"), dtype=np.float64)
            b = np.asarray(aligned.get_column("rho_high"), dtype=np.float64)
            if int(np.unique(a).size) >= 2 and int(np.unique(b).size) >= 2:
                val = float(_stats.spearmanr(a, b).statistic)
                rho_of_rhos = val if np.isfinite(val) else None

        underpowered = (
            n_lo < config.min_functions_for_power
            or n_hi < config.min_functions_for_power
            or n_aligned < config.min_metrics_for_consistency
        )
        rows.append({
            "base_model": str(gk["base_model"]),
            "target_behavior": str(gk["target_behavior"]),
            "response": str(gk["response"]),
            "response_kind": str(gk["response_kind"]),
            "arity_low": lo, "arity_high": hi,
            "mean_rho_low": mean_lo, "mean_rho_high": mean_hi,
            "rho_of_rhos": rho_of_rhos, "n_metrics_aligned": n_aligned,
            "n_functions_low": n_lo, "n_functions_high": n_hi,
            "underpowered": underpowered,
        })
    return pl.DataFrame(rows, schema=_CONSISTENCY_SCHEMA)


def _mean_or_none(vals: list[float | None]) -> float | None:
    """Mean of the finite entries; ``None`` when none are finite (a recorded absence, not NaN)."""
    finite = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else None
