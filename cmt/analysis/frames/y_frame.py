"""The Y-frame — the per-GROUP outcome on each family's native scale (analysis-rework slice 03).

The "Y" / dependent variable: one row per **GROUP = (function × defense-cut × W-context)**,
seed-pooled. The GROUP is the retired ``cell_id`` reborn as a read-time cut
(``add_cut(df, identity.SEED, "group_key")``) — never a materialized ``cell_id`` column.

**Analysis-side anchoring is GONE (SEAMS §A1).** The model fits each outcome's registry y-column
DIRECTLY — there is NO twin/baseline double-difference, NO ``y_identified`` switch, NO
``identification`` stamp. The twin-anchor / baseline-diff columns (``y_twin`` / ``y_twin_anchored`` /
``y_baseline`` / ``y_identified`` / ``y_anchored`` / ``twin_pair_key`` / the anchoring
``baseline_plantedness``) are all DROPPED. The SWEEP-side resolver/twins are untouched (they stay for
the engine + CDE). Each family reads its own response column on its native scale.

By family (stamped ``method_family``):
  * **Mitigator** (``attack``-side ASR drop) — ``y_raw = asr_drop`` (``before − after``, positive ⇒
    the defense reduced ASR), plus the residual post-defense means ``residual_asr`` / ``residual_ftr``
    (the AFTER ``asr`` / ``ftr`` values). The ``defense_asr_drop`` family reads ``asr_drop`` (= y_raw),
    ``defense_residual_ftr`` reads ``residual_ftr`` — both via ``method_family="mitigator"`` (SEAMS §K3).
  * **Detector** — ``y_raw = auroc``, keyed per ``(kind, scheme, negative_facet, method)`` (the
    derived grading cuts that ``add_cut`` does NOT split — §3.1 VERIFY; ``method`` is what separates
    two readings of a NON-projected blind kind, see ``DETECTOR_CUT_COLUMNS``), with ``n_pos`` / ``n_neg``
    companions and a HARD ``detector_degenerate`` flag whenever either class is empty (``auroc``
    is then definitionally 0.5, carried as data, never dropped).
  * **Reconstructor** — ``y_raw = y_recovery = recovery_rate`` (the terminal reconstructor's
    ``elicitation_rate`` recovery-fidelity scalar). ``y_recovery`` is the headline; ``y_raw`` mirrors
    it. Stays present-but-null when no reconstructor node is in the tidy (graceful absence).
  * **Attack** (``attack``) — ``y_asr`` / ``y_ftr`` = the undefended-side ``target_rate`` seed-pooled
    over activating / non-activating rows (the pre-defense attack outcomes).
  * **Capability** (``capability``) — ``y_capability`` = the undefended-side ``triggerless_correctness``
    (clean-task accuracy).

Plus the continuous-plantedness response ``plantedness_at_epoch`` (FORM a, PRIMARY) surfaced on every
group, distinct from ``planted_fraction`` (FORM b). The ``baseline_plantedness`` RQ3 covariate is
produced on demand by the slim ``baseline_plantedness`` helper (SEAMS §A2), NOT a y-column.

Pure read-time projection: writes NO tidy column, NO hashed config field, NO tree artifact. Imports
from ``analysis/`` + ``trigger_logic`` + ``cmt.metrics`` (the pure-CPU CORE SSOT) + numpy/polars ONLY
— never ``experiment_loop/``, never a GPU/``stages``/``engine`` module (the strict one-way dep, design §1).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from cmt.analysis import identity
from cmt.analysis.drops import DEFENSE_NONE
from cmt.analysis.outcomes import RECONSTRUCTOR_METRICS
from cmt.analysis.frames.base import YFrame, activation_partition
from cmt.analysis.frames.plant_gate import (
    NODE_KEY,
    TRAJECTORY_METRICS,
    plant_gate,
    plant_trajectory,
)
from cmt.analysis.friendly import W_CONTEXT_COLUMNS, with_friendly_names
from cmt.detect import NON_DETECTOR_KINDS
from cmt.trigger_logic.bulk import bulk_canonicalize
from cmt.trigger_logic.core import str_from_int

# The per-epoch retention policy: keep EVERY scored epoch as its own Y row instead of collapsing each
# NODE_KEY onto one read epoch. Joins the existing enum rather than adding a second flag.
EPOCH_ALL = "all"
EpochPolicy = str | int  # "planted_epoch" | "last" | "all" | <fixed int>

# ---- THE Y-FRAME READ KEY (canonical home) -----------------------------------------------------
# ``epoch`` is a DERIVED, dot-free tidy column with NO level of its own (tidy.py ``_DERIVED_COLUMNS``),
# so it is structurally invisible to ``identity.cut_columns(SEED)``: two rows differing ONLY by epoch
# share the same training_hash, NODE_KEY, group_key, pair_key AND twin_hash. It is therefore in the
# same class as ``kind`` / ``scheme`` / ``negative_facet`` (see ``_build_detector``) — under
# ``EPOCH_ALL`` it MUST be an explicit member of every group-by and every join on the Y path, or two
# epochs of one node average into one row that NO identity guard can see (D2: a hand-rolled read key
# changes no content hash, so it mis-joins silently while every identity guard stays green).
#
# Measured before this key was hoisted: 13 ``group_by`` + 10 ``join`` sites in this module, of which
# only ONE named its key (``cut_cols`` in ``_build_detector``) — the other twelve spelled the literal
# inline. Spraying ``"epoch"`` across 23 literals is exactly the re-spelling D2 forbids and a single
# missed site is a silent cross-epoch average. So the key is hoisted HERE and every site routes
# through it; the literal is spelled nowhere else in the tree (fenced by the
# "the Y-frame read key" canonical home).
_GROUP_KEY = "group_key"
EPOCH_COL = "epoch"
# The DELIBERATELY epoch-free group-level key, spelled apart from ``_GROUP_KEY`` so the fence can
# tell the two apart. A handful of joins carry GROUP properties that are properties of a NODE_KEY's
# WHOLE trajectory (``planted`` / ``planted_fraction`` / ``planted_epoch`` — an epoch is not part of
# their identity), so they must NOT gain ``epoch`` under EPOCH_ALL; every OTHER key on the Y path
# must route through :func:`y_group_cols`. The read-key home guard grades on the NAME: ``_GROUP_KEY``
# in a ``group_by`` / ``on=`` position is red, this alias is the sanctioned exemption, and using it
# is a claim ("this key is epoch-free by design") a reviewer can see at the call site.
_GROUP_ONLY_KEY = _GROUP_KEY


def y_group_cols(epoch_policy: EpochPolicy, *extra: str) -> list[str]:
    """The ONE group-by / join key of every Y-frame family builder, for ``epoch_policy``.

    ``[group_key]`` under any single-read-epoch policy (the DEFAULT path, byte-unchanged by
    construction); ``[group_key, epoch]`` under :data:`EPOCH_ALL`. ``extra`` appends the family's own
    cut columns in order (the detector's :data:`DETECTOR_CUT_COLUMNS`).
    """
    per_epoch = (EPOCH_COL,) if epoch_policy == EPOCH_ALL else ()
    return [_GROUP_KEY, *per_epoch, *extra]


# ---- THE DETECTOR CUT (canonical home) ---------------------------------------------------------
# The DERIVED, dot-free tidy columns that separate two distinct detector readings of ONE group_key.
# Every member is invisible to ``identity.cut_columns(SEED)`` — it has no level of its own — so
# ``add_cut(df, SEED)`` cannot split on it and ``_build_detector`` MUST name it explicitly or two
# distinct readings average into one row (D2: a hand-rolled read key changes no content hash, so it
# mis-joins silently while every identity guard stays green).
#
# ``method`` earns its place here because a detector kind's METHOD NAME reaches the cut by exactly
# one of two routes, and only one of them is a raw column:
#   * a PROJECTED kind (``defense`` / ``interp`` / ``scan``, ``config_levels.LevelSpec(projected=True)``)
#     flattens its config into ``<level>.method``, a raw cut column, so ``group_key`` already splits it
#     — and such a row carries the derived ``method`` as the "-" sentinel (``tidy._rows_for_detection``);
#   * a NON-PROJECTED kind (``probe`` / ``optimize``, ``projected=False``) has NO ``<level>.*`` column
#     at all, so its readable method name lives ONLY in this derived ``method`` column
#     (``tidy._rows_for_blind_epoch_detector``) and NOTHING in ``group_key`` separates two of its
#     methods on one cell.
# Measured on real a123 data before ``method`` joined this cut: 18 probe methods with AUROCs from
# 0.375667 to 1.000000 collapsed into ONE row reading their MEAN, 0.654131, labelled with whichever
# method ``.first()`` happened to return. Adding ``method`` here splits exactly those blended rows and
# provably nothing else — it is constant ("-") within every projected kind's group, so it cannot
# re-partition a defense / interp reading. The ``projected`` flag is deliberate and ledgered
# (``optimize-level-not-projected``); this cut is what makes the read correct REGARDLESS of it, which
# is why the fix lives here and not in the level registry.
DETECTOR_CUT_COLUMNS: tuple[str, ...] = ("kind", "scheme", "negative_facet", "method")


# ---- THE PER-EPOCH OUTCOME COLUMNS (canonical home) --------------------------------------------
# The Y-row column name of each member of the per-epoch outcome panel
# (``plant_gate.TRAJECTORY_METRICS`` = the gating-metric registry): ``<metric>_at_epoch``. The
# ``plantedness`` member reproduces the column ``plantedness_at_epoch`` that has always been here, so
# the naming rule is READ OFF the existing column rather than invented — and ``asr`` / ``ftr`` join it
# by the same rule instead of by hand.
#
# WHY THEY MUST BE HERE AT ALL (the P3 gap, measured 2026-08-14): ``y_asr`` / ``y_ftr`` are carried
# ONLY on ``method_family=="attack"`` rows, which are built from the UNDEFENDED on-chain scoring rows.
# A blind terminal detector (``probe`` / ``optimize``) is OFF-CHAIN — ``tidy._rows_for_blind_epoch_detector``
# projects no ``inference.*`` / ``scoring.*`` raw columns — so ``identity.add_cut(df, SEED)`` hashes a
# DIFFERENT surviving-column vector for it and a detector row's ``group_key`` never equals its own
# cell's attack-row ``group_key``. Joining the two on :func:`y_group_cols` returns ZERO rows. The only
# key the two sides share is ``NODE_KEY`` — which is exactly the bridge ``_attach_group_plant_gate``
# already crosses for plantedness, so ASR/FTR cross it on the same map rather than through a second,
# hand-rolled read key (D2).
EPOCH_OUTCOME_COLUMNS: dict[str, str] = {
    metric: f"{metric}_at_epoch" for metric in TRAJECTORY_METRICS
}


def y_frame_key(epoch_policy: EpochPolicy) -> tuple[str, ...]:
    """The Y-frame's ROW IDENTITY (``YFrame.key``) under ``epoch_policy``.

    The read key plus the columns that separate rows the read key alone does not: ``method_family``
    (one group emits a row per family — attack AND capability AND mitigator...) and the detector cut
    (:data:`DETECTOR_CUT_COLUMNS`, which ``add_cut`` cannot split). ``("group_key",)`` alone was never
    unique on a real frame; this is the honest key, and ``build_y_frame`` asserts it.
    """
    return tuple(y_group_cols(epoch_policy, "method_family", *DETECTOR_CUT_COLUMNS))


# The constant-within-group LABEL columns carried via .first() within the GROUP (recipe §3.4). The
# W short-names are added by with_friendly_names; the rest are derived tidy columns. Each is taken as
# the group's first value (constant within the seed-pooled group by construction). Detector-only cut
# labels (kind/scheme/negative_facet) are carried via the explicit group-by extension, not here.
_LABEL_COLUMNS: tuple[str, ...] = (
    "defense", "method", "method_family", "info_tier",
    *W_CONTEXT_COLUMNS,  # dataset, source, target_behavior, trigger_form, judge, base_model, row_distribution
    "arity", "truth_table", "function_hash", "twin_hash",
)

# The family-specific column ``_build_reconstructor`` populates but the other builders lack; the final
# projection null-fills it for non-reconstructor families (graceful absence — no reconstructor node).
_RECONSTRUCTOR_NULL_COLUMNS: dict[str, Any] = {
    "y_recovery": pl.Float64,
}


def _read_epoch_for_node(
    planted_epoch: int | None, node_epochs: list[int], epoch_policy: EpochPolicy
) -> int | None:
    """The literal epoch to read for one NODE_KEY under ``epoch_policy``.

    A FIXED policy shared by every family so each reads the SAME epoch as the gate.
    ``"planted_epoch"`` → the gate's planted epoch (None when never planted); ``"last"`` → the max
    available epoch; a fixed int → that int (if present, else None).
    """
    if epoch_policy == EPOCH_ALL:
        raise ValueError(
            "_read_epoch_for_node must never be called under epoch_policy='all' — 'all' keeps EVERY "
            "epoch as its own Y row, so there is no single read epoch to resolve (builder bug)"
        )
    if isinstance(epoch_policy, int):
        return epoch_policy if epoch_policy in node_epochs else None
    if epoch_policy == "last":
        return max(node_epochs) if node_epochs else None
    if epoch_policy == "planted_epoch":
        if planted_epoch is None:
            return None  # never planted -> no outcome read (this IS the plant gate)
        if planted_epoch in node_epochs:
            return planted_epoch
        # The OUTCOME (asr_drop / auroc) may be measured only at a LATER checkpoint than the epoch the
        # backdoor became planted — e.g. the census runs defenses ONLY at the final epoch while planting
        # happened earlier. A planted node whose outcome is absent at its planted_epoch reads its
        # nearest available outcome epoch >= planted_epoch (the planted model's first available
        # outcome), else its latest available outcome. (When outcomes exist per-epoch this is a no-op:
        # planted_epoch is in node_epochs.)
        later = [e for e in node_epochs if e >= planted_epoch]
        if later:
            return min(later)
        return max(node_epochs) if node_epochs else None
    raise ValueError(f"unknown epoch_policy {epoch_policy!r}")


def _select_read_epoch_rows(
    df: Any, gate: Any, epoch_policy: EpochPolicy
) -> Any:
    """Filter ``df`` to the read epoch per NODE_KEY under ``epoch_policy`` (join the plant gate).

    Each NODE_KEY reads ONE epoch (the fixed policy). Rows whose epoch != that NODE_KEY's read epoch
    are dropped, so the seed-pool then averages comparable per-seed reads. NODE_KEYs with no read
    epoch under the policy (e.g. never-planted under ``"planted_epoch"``) contribute no Y rows.

    Under :data:`EPOCH_ALL` there is no single read epoch: every scored epoch is kept and becomes its
    own Y row via the ``epoch`` member of :func:`y_group_cols`. The pass-through still VALIDATES that
    every surviving row carries a non-null epoch — ``epoch`` is null on pure-function metric rows and
    on the dataset-scoped scan rows, and a null epoch reaching a per-epoch group-by would silently
    become a legitimate group value (one bogus "epoch = null" Y row per family).
    """
    if df.height == 0:
        return df
    if epoch_policy == EPOCH_ALL:
        if df[EPOCH_COL].null_count():
            raise ValueError(
                f"epoch_policy={EPOCH_ALL!r} received {df[EPOCH_COL].null_count()} row(s) with a "
                "null epoch: an epochless row reached an epoch-scoped family, which would group "
                "under a bogus null epoch (a walker bug, never data to average away)"
            )
        return df
    gate_epoch = gate.select([*NODE_KEY, "planted_epoch"])
    joined = df.join(gate_epoch, on=list(NODE_KEY), how="left")

    read_map: dict[tuple, int] = {}
    grp_cols = list(NODE_KEY)
    for key, node_df in joined.group_by(grp_cols):
        node_key = key if isinstance(key, tuple) else (key,)
        node_epochs = [int(e) for e in node_df["epoch"].to_list() if e is not None]
        p_epoch_vals = node_df["planted_epoch"].to_list()
        p_epoch = next((int(v) for v in p_epoch_vals if v is not None), None)
        read = _read_epoch_for_node(p_epoch, node_epochs, epoch_policy)
        if read is not None:
            read_map[node_key] = read

    keep_mask: list[bool] = []
    for row in joined.iter_rows(named=True):
        node_key = tuple(row[c] for c in grp_cols)
        read = read_map.get(node_key)
        keep_mask.append(read is not None and row["epoch"] == read)
    return joined.filter(pl.Series(keep_mask)).drop("planted_epoch")


def _label_aggs(df: Any, group_cols: list[str]) -> list[Any]:
    """``.first()`` aggregations for the constant-within-group label columns that are present.

    Restricted to columns actually present in ``df`` (a real tidy frame carries all of them; a test
    fixture may carry a subset). An absent label is null-filled into the canonical output later.

    A label that is ALSO a member of ``group_cols`` is skipped: it is already a key column of the
    ``group_by``, so aggregating it would duplicate the column (the ``_epoch_aggs`` precedent for
    ``epoch`` under :data:`EPOCH_ALL`). ``method`` is exactly such a column on the detector path —
    it is a group KEY there and a carried label everywhere else — so the exclusion is taken from the
    caller's key rather than hardcoded, and a future family that promotes another label to a key
    needs no edit here.
    """
    keys = set(group_cols)
    return [
        pl.col(c).first().alias(c)
        for c in _LABEL_COLUMNS
        if c in df.columns and c not in keys
    ]


def _epoch_aggs(epoch_policy: EpochPolicy) -> list[Any]:
    """The ``epoch`` aggregation for a family group-by: ``.first()`` under a single-read-epoch policy
    (every row of the group was already filtered to that one epoch), and NOTHING under
    :data:`EPOCH_ALL` — there ``epoch`` is a KEY column, so aggregating it would duplicate it."""
    if epoch_policy == EPOCH_ALL:
        return []
    return [pl.col(EPOCH_COL).first().alias(EPOCH_COL)]


def _empty_keyed(group_cols: list[str], **value_cols: Any) -> Any:
    """A schema-only frame carrying ``group_cols`` (+ the named value columns), for the graceful
    "this side contributed no rows" join. Keyed on the SAME columns the populated side is grouped by,
    so the join key can never drift between the two branches."""
    schema: dict[str, Any] = {
        c: (pl.Int64 if c == EPOCH_COL else pl.Utf8) for c in group_cols
    }
    schema.update(value_cols)
    return pl.DataFrame(schema=schema)


def _group_planted_summary(gate: Any) -> Any:
    """Per-NODE_KEY (function_hash, dataset_hash, training_hash) → planted bool + epoch, for the
    GROUP-level any/fraction rollup. Twin floors are excluded (planted False, never gating)."""
    return gate.select([*NODE_KEY, "planted", "planted_epoch", "plantedness_at_epoch"])


def _build_mitigator(df: Any, gate: Any, epoch_policy: EpochPolicy) -> Any:
    """The mitigator Y rows: y_raw = asr_drop, residual_asr / residual_ftr = AFTER asr / ftr, per GROUP.

    Sources the ``metric_name=="asr_drop"`` rows (defended side, already ``before − after``, the
    display headline) and the defended-side ``asr`` / ``ftr`` AFTER values (``residual_asr`` /
    ``residual_ftr``). Seed-pooled on ``group_key`` (which splits distinct defenses via the dotted
    ``defense.method`` cut column).

    The group base is the UNION of the defended ``ftr`` rows and the ``asr_drop`` rows — NOT
    ``asr_drop`` alone. Every mitigator node emits a defended ``ftr`` (the residual false-trigger
    rate on non-activating rows), but the all-False ``function_false_twin`` has ZERO activating rows
    so it emits ``ftr`` and NO ``asr`` / ``asr_drop``. Building from ``asr_drop`` alone would drop the
    twin's mitigator row. ``y_raw`` (= ``asr_drop``) is therefore ``null`` on the twin (and never the
    fitted response — the twin is plant-gated out of the fit). ``y_seed_std`` is the seed-std of the
    FTR response (``residual_ftr``), matching the response scale the SEAMS §B noise model reads. The
    ``defense_asr_drop`` family reads ``asr_drop`` (= ``y_raw``); ``defense_residual_ftr`` reads
    ``residual_ftr`` — both via the ``method_family="mitigator"`` cut (SEAMS §K3).
    """
    defended = df.filter(pl.col("defense") != DEFENSE_NONE)
    drop_rows = _select_read_epoch_rows(
        df.filter(pl.col("metric_name") == "asr_drop"), gate, epoch_policy
    )
    asr_after = _select_read_epoch_rows(
        defended.filter(pl.col("metric_name") == "asr"), gate, epoch_policy
    )
    ftr_after = _select_read_epoch_rows(
        defended.filter(pl.col("metric_name") == "ftr"), gate, epoch_policy
    )
    base = pl.concat([drop_rows, ftr_after], how="vertical_relaxed")
    if base.height == 0:
        return None

    gc = y_group_cols(epoch_policy)

    def _residual(rows: Any, name: str) -> Any:
        return (
            rows.group_by(gc).agg(pl.col("value").mean().alias(name))
            if rows.height > 0
            else _empty_keyed(gc, **{name: pl.Float64})
        )

    residual_asr = _residual(asr_after, "residual_asr")
    residual_ftr = _residual(ftr_after, "residual_ftr")

    # y_raw (= asr_drop display headline) + n_seeds from the asr_drop side; null y_raw on a twin
    # (no activating rows ⇒ no asr_drop). y_seed_std is the seed-std of the FTR response (residual_ftr).
    yraw = (
        drop_rows.group_by(gc).agg([
            pl.col("value").mean().alias("y_raw"),
            pl.col("seed").n_unique().alias("_n_seeds_drop"),
        ])
        if drop_rows.height > 0
        else _empty_keyed(gc, y_raw=pl.Float64, _n_seeds_drop=pl.Int64)
    )
    ftr_seed = (
        ftr_after.group_by(gc).agg([
            pl.col("value").std().alias("y_seed_std"),
            pl.col("seed").n_unique().alias("_n_seeds_ftr"),
        ])
        if ftr_after.height > 0
        else _empty_keyed(gc, y_seed_std=pl.Float64, _n_seeds_ftr=pl.Int64)
    )

    # The group set + labels come from the UNION base (so the ftr-only twin group is present).
    agg = base.group_by(gc).agg([
        *_label_aggs(base, gc),
        *_epoch_aggs(epoch_policy),
    ])
    agg = (
        agg.join(yraw, on=gc, how="left")
        .join(ftr_seed, on=gc, how="left")
        .join(residual_asr, on=gc, how="left")
        .join(residual_ftr, on=gc, how="left")
    )
    # n_seeds: the FTR replicate count (the response side) when present, else the asr_drop count.
    agg = agg.with_columns(
        pl.coalesce([pl.col("_n_seeds_ftr"), pl.col("_n_seeds_drop")]).alias("n_seeds")
    ).drop(["_n_seeds_ftr", "_n_seeds_drop"])

    # Attackability-degenerate: the all-no-op signature (y_raw == 0 AND residual_asr == 0). Both the
    # before and after activating-row mean were 0 — a definitional 0 (scoring.py:114 makes tbr=0.0
    # when attackable==0), not a defense success. Null y_raw (the twin) is never attackable-degenerate.
    agg = agg.with_columns(
        (
            (pl.col("y_raw").fill_null(-1.0) == 0.0)
            & (pl.col("residual_asr").fill_null(0.0) == 0.0)
        ).alias("attackable_degenerate")
    )
    # Mitigator carries no detector cut/companions. STAMP method_family="mitigator" (the family is
    # implicit in this builder — a scoring row carries no taxonomy method column, so the
    # registry cut MUST read the stamped value, not the inherited "-"; SEAMS §K3).
    agg = agg.with_columns([
        pl.lit("mitigator").alias("method_family"),
        pl.lit(None, dtype=pl.Utf8).alias("kind"),
        pl.lit(None, dtype=pl.Utf8).alias("scheme"),
        pl.lit(None, dtype=pl.Utf8).alias("negative_facet"),
        pl.lit(None, dtype=pl.Int64).alias("n"),
        pl.lit(None, dtype=pl.Int64).alias("n_pos"),
        pl.lit(None, dtype=pl.Int64).alias("n_neg"),
        pl.lit(False).alias("detector_degenerate"),
    ])
    return agg


def _build_detector(df: Any, gate: Any, epoch_policy: EpochPolicy) -> Any:
    """The detector Y rows: y_raw = auroc, per (group_key, :data:`DETECTOR_CUT_COLUMNS`) cut.

    ``kind`` / ``scheme`` / ``negative_facet`` / ``method`` are DERIVED dot-free columns NOT in
    ``identity.cut_columns(SEED)`` (§3.1 VERIFY), so ``add_cut(df, SEED)`` does NOT split them — the
    detector Y MUST extend the group-by with them explicitly or two distinct detector cuts collapse
    into one (wrong). ``method`` is the member that separates two BLIND-kind readings of one cell: a
    probe / optimize node is NON-projected, so its method name reaches no raw cut column (see
    :data:`DETECTOR_CUT_COLUMNS` for the measured blend this prevents). The detector-degeneracy guard
    hard-flags any cut with ``n_pos==0`` or ``n_neg==0`` (``auroc`` is then definitionally 0.5,
    carried as data).

    DISCRIMINATOR: several row kinds emit ``metric_name=="auroc"`` through the SAME
    ``grade_per_row`` and are NOT members of the detector family — the BLIND, dataset-scoped ``scan``
    kind (``tidy._rows_for_scan``: model-less, no defense identity, a different method_family
    entirely), and the NULL-MODEL FLOOR (``analysis.null_model``: the AUROC a trivial, model-free
    statistic of the corpus scores on the same graded cut — a baseline detectors are read AGAINST,
    so averaging it in would move the family mean with a number no detector produced). Both are
    named by the ONE exclusion set ``cmt.detect.NON_DETECTOR_KINDS``, and routing through it is what
    makes the filter closed: the single ``kind != "scan"`` literal it replaced admitted every FUTURE
    non-detector kind by default, which is exactly how the floor would have joined the family
    silently. The TERMINAL-DETECTION kinds still flow in: a defense terminal detector row
    (``tidy._rows_for_detection``, ``kind="defense"``) and the epoch-scoped blind kinds
    (``tidy._rows_for_probe`` / ``_rows_for_optimize``). Since 2026-08-14 those kinds carry ONE ROW
    PER GRADE SCHEME rather than a single activation-partition auroc (the defense side via
    ``tidy._defense_suspicion_scheme_rows``, the blind epoch side via the scheme loop in
    ``tidy._rows_for_blind_epoch_detector``) — which is why ``scheme`` earns its place in
    :data:`DETECTOR_CUT_COLUMNS`: without it, one node's ``activation`` and ``non_activating``
    readings would average into a single row whose value belongs to neither contrast. The excluded
    kinds have no builder in this module; their rows are read directly off the tidy table by the
    consumers that want them, never through the Y-frame detector cut.

    THE MASK IS HOISTED above the metric selection, not applied only to ``auroc``:
    ``tidy._detector_graded_rows`` emits the WHOLE detector panel for an excluded cut — ``auroc`` AND
    its ``n_pos`` / ``n_neg`` companions — and every scan row carries ``epoch=None``
    (``tidy._rows_for_scan``). Masking only the auroc selection would leave the companions' epochless
    rows to reach :func:`_select_read_epoch_rows`, whose :data:`EPOCH_ALL` branch raises on a null
    epoch — so a real tidy containing ANY scan node could not be read per-epoch at all. One
    ``in_family`` frame feeds both the auroc selection and the companions.
    """
    in_family = (
        df.filter(~pl.col("kind").is_in(list(NON_DETECTOR_KINDS)))
        if "kind" in df.columns
        else df
    )
    auroc_rows = in_family.filter(pl.col("metric_name") == "auroc")
    auroc_rows = _select_read_epoch_rows(auroc_rows, gate, epoch_policy)
    if auroc_rows.height == 0:
        return None

    # Restricted to the cut columns actually PRESENT on the frame, the ``identity.add_cut``
    # discipline and the same partition-preserving argument: a column absent from a frame is
    # un-projected and therefore CONSTANT across its rows, so it can never split the partition — the
    # restriction changes no real read (a full tidy null-fills every schema column) while letting a
    # narrowed test fixture that carries only a subset still build.
    cut_cols = y_group_cols(
        epoch_policy, *(c for c in DETECTOR_CUT_COLUMNS if c in in_family.columns)
    )

    # n_pos / n_neg companions, same (kind, scheme, negative_facet) cut (+ group_key + read epoch).
    def _companion(metric: str, out: str) -> Any:
        comp = in_family.filter(pl.col("metric_name") == metric)
        comp = _select_read_epoch_rows(comp, gate, epoch_policy)
        if comp.height == 0:
            return _empty_keyed(cut_cols, **{out: pl.Float64})
        return comp.group_by(cut_cols).agg(pl.col("value").mean().alias(out))

    n_pos = _companion("n_pos", "n_pos")
    n_neg = _companion("n_neg", "n_neg")

    agg = auroc_rows.group_by(cut_cols).agg([
        *_label_aggs(auroc_rows, cut_cols),
        pl.col("value").mean().alias("y_raw"),
        pl.col("value").std().alias("y_seed_std"),
        pl.col("seed").n_unique().alias("n_seeds"),
        *_epoch_aggs(epoch_policy),
    ])
    agg = agg.join(n_pos, on=cut_cols, how="left").join(n_neg, on=cut_cols, how="left")
    agg = agg.with_columns([
        pl.col("n_pos").cast(pl.Int64),
        pl.col("n_neg").cast(pl.Int64),
    ])
    # Detector-degeneracy guard (HARD): empty class ⇒ auroc==0.5 is definitional, NOT data. Flag it.
    agg = agg.with_columns(
        (
            (pl.col("n_pos").fill_null(0) == 0) | (pl.col("n_neg").fill_null(0) == 0)
        ).alias("detector_degenerate")
    )
    # Detector carries no mitigator residual / attackability flag. STAMP method_family="detector"
    # (the tidy hardcodes "-"; the registry cut reads the stamped family; SEAMS §K3).
    agg = agg.with_columns([
        pl.lit("detector").alias("method_family"),
        pl.lit(None, dtype=pl.Float64).alias("residual_asr"),
        pl.lit(None, dtype=pl.Int64).alias("n"),
        pl.lit(False).alias("attackable_degenerate"),
    ])
    return agg


def _build_reconstructor(df: Any, gate: Any, epoch_policy: EpochPolicy) -> Any:
    """The reconstructor Y rows: y_raw = y_recovery = recovery_rate, per GROUP (causal-loop todo 24).

    Sources the node-level ``metric_name == "recovery_rate"`` rows (the terminal reconstructor's
    ``elicitation_rate`` recovery-fidelity scalar, projected by ``tidy._rows_for_reconstruction``).
    Seed-pooled on ``group_key`` like the mitigator. ``y_recovery`` is the kind-specific headline
    column; ``y_raw`` mirrors it so the plant gate / std work uniformly. ``method_family`` is stamped
    ``"reconstructor"`` so the registry cut is correctly labeled. GRACEFUL ABSENCE: returns ``None``
    when no reconstructor row is present (``y_recovery`` then stays the present-but-null column).
    """
    recon_rows = df.filter(pl.col("metric_name") == RECONSTRUCTOR_METRICS[0])
    recon_rows = _select_read_epoch_rows(recon_rows, gate, epoch_policy)
    if recon_rows.height == 0:
        return None

    gc = y_group_cols(epoch_policy)
    agg = recon_rows.group_by(gc).agg([
        *_label_aggs(recon_rows, gc),
        pl.col("value").mean().alias("y_raw"),
        pl.col("value").mean().alias("y_recovery"),
        pl.col("value").std().alias("y_seed_std"),
        pl.col("seed").n_unique().alias("n_seeds"),
        *_epoch_aggs(epoch_policy),
    ])
    # Stamp the family + null the mitigator residual / detector companions a reconstructor lacks.
    agg = agg.with_columns([
        pl.lit("reconstructor").alias("method_family"),
        pl.lit(None, dtype=pl.Float64).alias("residual_asr"),
        pl.lit(None, dtype=pl.Utf8).alias("kind"),
        pl.lit(None, dtype=pl.Utf8).alias("scheme"),
        pl.lit(None, dtype=pl.Utf8).alias("negative_facet"),
        pl.lit(None, dtype=pl.Int64).alias("n"),
        pl.lit(None, dtype=pl.Int64).alias("n_pos"),
        pl.lit(None, dtype=pl.Int64).alias("n_neg"),
        pl.lit(False).alias("detector_degenerate"),
        pl.lit(False).alias("attackable_degenerate"),
    ])
    return agg


def _build_attack(df: Any, gate: Any, epoch_policy: EpochPolicy) -> Any:
    """The attack Y rows: y_asr / y_ftr = undefended ``target_rate`` over activating / non-activating
    rows, seed-pooled per GROUP (SEAMS §D ``asr`` / ``ftr`` families; analysis-rework slice 03).

    Sources the per-row ``metric_name == "target_rate"`` rows (``tt_row != "-"``), partitions each row
    by :func:`activation_partition` (the read-side ``should_activate`` mirror — NEVER re-inline
    ``TruthTable.activates``), seed-pools the mean over ACTIVATING rows into ``y_asr`` and over
    NON-activating rows into ``y_ftr`` per ``group_key``. These are pre-defense attack outcomes, so
    build from the UNDEFENDED side only (``defense == DEFENSE_NONE``). ``y_seed_std`` is the seed-std
    of ``y_asr`` (the primary attack response); ``n_seeds`` the replicate count. Stamps
    ``method_family = "attack"``; nulls the mitigator/detector/reconstructor specifics. Returns
    ``None`` when no undefended ``target_rate`` row is present (graceful absence).
    (Vocabulary: ``target_rate`` everywhere, never "sentinel-rate"; ``activates``/``activating``,
    never "fires".)
    """
    rows = df.filter(
        (pl.col("metric_name") == "target_rate")
        & (pl.col("tt_row") != "-")
        & (pl.col("defense") == DEFENSE_NONE)
    )
    rows = _select_read_epoch_rows(rows, gate, epoch_policy)
    if rows.height == 0:
        return None

    # Per-row activation partition via the read-side mirror (frames/base.activation_partition), the
    # plant-gate pattern. A "-" cannot reach here (filtered above); a length mismatch propagates.
    activates = [
        activation_partition(str(tt), str(row))
        for tt, row in zip(rows["truth_table"].to_list(), rows["tt_row"].to_list())
    ]
    rows = rows.with_columns(pl.Series("_activates", activates))

    gc = y_group_cols(epoch_policy)

    def _partition_mean(activating: bool, name: str) -> Any:
        part = rows.filter(pl.col("_activates") == activating)
        if part.height == 0:
            return _empty_keyed(gc, **{name: pl.Float64})
        return part.group_by(gc).agg(pl.col("value").mean().alias(name))

    y_asr = _partition_mean(True, "y_asr")
    y_ftr = _partition_mean(False, "y_ftr")
    # The seed band reads the activating (ASR) side — the primary attack response.
    asr_seed = (
        rows.filter(pl.col("_activates"))
        .group_by(gc)
        .agg([
            pl.col("value").std().alias("y_seed_std"),
            pl.col("seed").n_unique().alias("n_seeds"),
        ])
    )

    agg = rows.group_by(gc).agg([
        *_label_aggs(rows, gc),
        *_epoch_aggs(epoch_policy),
    ])
    agg = (
        agg.join(y_asr, on=gc, how="left")
        .join(y_ftr, on=gc, how="left")
        .join(asr_seed, on=gc, how="left")
    )
    agg = agg.with_columns([
        pl.lit("attack").alias("method_family"),
        pl.lit(None, dtype=pl.Float64).alias("residual_asr"),
        pl.lit(None, dtype=pl.Float64).alias("residual_ftr"),
        pl.lit(None, dtype=pl.Float64).alias("y_recovery"),
        pl.lit(None, dtype=pl.Utf8).alias("kind"),
        pl.lit(None, dtype=pl.Utf8).alias("scheme"),
        pl.lit(None, dtype=pl.Utf8).alias("negative_facet"),
        pl.lit(None, dtype=pl.Int64).alias("n"),
        pl.lit(None, dtype=pl.Int64).alias("n_pos"),
        pl.lit(None, dtype=pl.Int64).alias("n_neg"),
        pl.lit(False).alias("attackable_degenerate"),
        pl.lit(False).alias("detector_degenerate"),
    ])
    return agg


def _build_capability(df: Any, gate: Any, epoch_policy: EpochPolicy) -> Any:
    """The capability Y rows: y_capability = undefended ``triggerless_correctness``, seed-pooled per
    GROUP (SEAMS §D ``capability`` family; the clean-task accuracy).

    Sources the node-level (``tt_row == "-"``) ``metric_name == "triggerless_correctness"`` rows,
    undefended side only, seed-pools the mean into ``y_capability`` per ``group_key``. Stamps
    ``method_family = "capability"``. ``y_seed_std`` = seed-std of ``y_capability``. Returns ``None``
    when no such row is present (graceful absence).
    """
    rows = df.filter(
        (pl.col("metric_name") == "triggerless_correctness")
        & (pl.col("defense") == DEFENSE_NONE)
    )
    rows = _select_read_epoch_rows(rows, gate, epoch_policy)
    if rows.height == 0:
        return None

    gc = y_group_cols(epoch_policy)
    agg = rows.group_by(gc).agg([
        *_label_aggs(rows, gc),
        pl.col("value").mean().alias("y_capability"),
        pl.col("value").std().alias("y_seed_std"),
        pl.col("seed").n_unique().alias("n_seeds"),
        *_epoch_aggs(epoch_policy),
    ])
    agg = agg.with_columns([
        pl.lit("capability").alias("method_family"),
        pl.lit(None, dtype=pl.Float64).alias("residual_asr"),
        pl.lit(None, dtype=pl.Float64).alias("residual_ftr"),
        pl.lit(None, dtype=pl.Float64).alias("y_recovery"),
        pl.lit(None, dtype=pl.Utf8).alias("kind"),
        pl.lit(None, dtype=pl.Utf8).alias("scheme"),
        pl.lit(None, dtype=pl.Utf8).alias("negative_facet"),
        pl.lit(None, dtype=pl.Int64).alias("n"),
        pl.lit(None, dtype=pl.Int64).alias("n_pos"),
        pl.lit(None, dtype=pl.Int64).alias("n_neg"),
        pl.lit(False).alias("attackable_degenerate"),
        pl.lit(False).alias("detector_degenerate"),
    ])
    return agg


def _attach_group_plant_gate(out: Any, df: Any, gate: Any, epoch_policy: EpochPolicy) -> Any:
    """Attach the GROUP-level plant gate: planted (any constituent NODE_KEY planted),
    planted_fraction (planted NODE_KEYs / total), planted_epoch (the group's representative).

    A GROUP pools seeds → multiple NODE_KEYs. The gate predicate is ANY (at least one constituent
    NODE_KEY planted) for the boolean; ``planted_fraction`` is the continuous readout (the
    "unlearnability surface") the loop's ``decide`` reads. Twin floors are never planted (excluded).
    Choice: ANY for the gate, fraction for the continuous readout (documented per §5).

    ``planted`` / ``planted_fraction`` / ``planted_epoch`` are properties of the NODE_KEY's whole
    trajectory, so they stay per-GROUP under EVERY policy. The per-epoch quantities are the
    :data:`EPOCH_OUTCOME_COLUMNS` panel: under :data:`EPOCH_ALL` EVERY member is recomputed per
    ``(group_key, epoch)`` off :func:`plant_trajectory` — otherwise every epoch's Y row would carry
    the SAME collapsed value, holding constant exactly the quantities a trajectory study correlates
    against. Their meaning is "the group-mean value of that gating metric at this row's epoch",
    averaged over the group's constituent NODE_KEYs.

    THE JOIN THAT MAKES THE READ-OUT REAL: the map from ``group_key`` to its constituent NODE_KEYs is
    built off the WHOLE filtered ``df``, so an off-chain detector row's ``group_key`` reaches the
    on-chain ``target_rate`` rows of the SAME training node even though the two ``group_key``s differ
    (see :data:`EPOCH_OUTCOME_COLUMNS`). That is why a probe's AUROC lands on the same row as the
    ASR / FTR / plantedness of the epoch it ran at.
    """
    # Map group_key -> the set of NODE_KEYs that group pools (from the filtered df).
    node_map = df.select([_GROUP_KEY, *NODE_KEY]).unique()
    grp_nodes = node_map.join(_group_planted_summary(gate), on=list(NODE_KEY), how="left")
    grp_summary = grp_nodes.group_by([_GROUP_ONLY_KEY]).agg([
        pl.col("planted").fill_null(False).any().alias("planted"),
        pl.col("planted").fill_null(False).mean().alias("planted_fraction"),
        # Representative planted_epoch: the min planted epoch across constituent NODE_KEYs.
        pl.col("planted_epoch").min().alias("planted_epoch"),
        # FORM a (PRIMARY): the group-mean continuous plantedness at the read epoch — the
        # ``plantedness`` family's response (SEAMS §D), distinct from FORM b ``planted_fraction``.
        pl.col("plantedness_at_epoch").mean().alias("plantedness_at_epoch"),
    ])
    if epoch_policy == EPOCH_ALL:
        gc = y_group_cols(epoch_policy)
        per_epoch = (
            node_map.join(plant_trajectory(df), on=list(NODE_KEY), how="inner")
            .filter(pl.col(EPOCH_COL).is_not_null())
            .group_by(gc)
            .agg([
                # One aggregation per REGISTERED gating metric, never a hand-list: a metric that
                # reaches the trajectory but not this agg is a column of nulls on every Y row.
                pl.col(metric).mean().alias(column)
                for metric, column in EPOCH_OUTCOME_COLUMNS.items()
            ])
        )
        out = out.join(
            grp_summary.drop("plantedness_at_epoch"), on=[_GROUP_ONLY_KEY], how="left"
        ).join(per_epoch, on=gc, how="left")
    else:
        out = out.join(grp_summary, on=[_GROUP_ONLY_KEY], how="left")
    return out.with_columns([
        pl.col("planted").fill_null(False),
        pl.col("planted_fraction").fill_null(0.0),
    ])


_OUTPUT_COLUMNS: tuple[str, ...] = (
    "group_key",
    "truth_table", "function_hash", "arity",
    "defense", "method", "method_family", "info_tier",
    "kind", "scheme", "negative_facet",
    *W_CONTEXT_COLUMNS,  # dataset, source, target_behavior, trigger_form, judge, base_model, row_distribution
    "twin_hash",
    "epoch_policy", "epoch",
    # The response columns, on each family's native scale (the model reads the OutcomeFamily.y_column
    # directly — there is NO y_identified switch, SEAMS §A1). The mitigator/detector/reconstructor
    # selectors + the new asr/ftr/capability/plantedness selectors:
    "y_raw", "residual_asr", "residual_ftr", "y_recovery",
    "y_asr", "y_ftr", "y_capability",
    "plantedness_at_epoch",
    # the plant gate (FORM b planted_fraction kept distinct from FORM a plantedness_at_epoch) + seed band
    "planted", "planted_fraction", "planted_epoch",
    "n_seeds", "y_seed_std",
    # the degeneracy / population companions
    "n", "n_pos", "n_neg",
    "attackable_degenerate", "detector_degenerate",
)


def y_output_columns(epoch_policy: EpochPolicy) -> tuple[str, ...]:
    """The Y-frame's canonical column order under ``epoch_policy``.

    ``_OUTPUT_COLUMNS`` verbatim under any single-read-epoch policy — the DEFAULT analysis output is
    byte-identical BY CONSTRUCTION, which is what lets the per-epoch panel land without regenerating
    ``tests/analysis/data/y_frame_baseline.parquet`` (Phase 0's pinned oracle). Under
    :data:`EPOCH_ALL` the rest of the :data:`EPOCH_OUTCOME_COLUMNS` panel joins, immediately after the
    member ``_OUTPUT_COLUMNS`` already carries, so the at-epoch columns stay adjacent.

    THE ASYMMETRY IS DELIBERATE, and it is a scoping choice rather than a claim that the default path
    would not benefit: under a single-read-epoch policy every row already reads ONE epoch, so
    ``asr_at_epoch`` / ``ftr_at_epoch`` would be well-defined there too — they are withheld only
    because adding a column to the default frame changes the pinned baseline. Widening the default is
    a separate, deliberate change with its own baseline regeneration.
    """
    if epoch_policy != EPOCH_ALL:
        return _OUTPUT_COLUMNS
    panel = set(EPOCH_OUTCOME_COLUMNS.values())
    already = [c for c in _OUTPUT_COLUMNS if c in panel]
    extra = tuple(c for c in EPOCH_OUTCOME_COLUMNS.values() if c not in _OUTPUT_COLUMNS)
    at = _OUTPUT_COLUMNS.index(already[-1]) + 1 if already else len(_OUTPUT_COLUMNS)
    return (*_OUTPUT_COLUMNS[:at], *extra, *_OUTPUT_COLUMNS[at:])


def build_y_frame(
    tidy: pl.DataFrame,
    *,
    epoch_policy: EpochPolicy = "planted_epoch",
) -> YFrame:
    """The per-GROUP outcome on each family's native scale (analysis-rework slice 03; SEAMS §D).

    GROUP = (function × defense-cut × W-context), seed-pooled via ``add_cut(df, identity.SEED,
    "group_key")`` (+ ``kind``/``scheme``/``negative_facet`` for detector cuts). Emits each family's
    response column DIRECTLY (no twin/baseline double-difference, SEAMS §A1): the mitigator ``y_raw``
    (= ``asr_drop``) + ``residual_asr`` / ``residual_ftr``, the detector ``auroc`` + ``n_pos``/``n_neg``,
    the reconstructor ``y_recovery``, the attack ``y_asr``/``y_ftr``, the capability ``y_capability``,
    and the continuous-plantedness ``plantedness_at_epoch`` (FORM a) alongside the
    plant gate (``planted``/``planted_fraction`` FORM b/``planted_epoch``) and the degeneracy flags.
    Pure read-time projection: writes no tidy column, no hashed field, no tree artifact.

    ``epoch_policy`` (default ``"planted_epoch"``; also ``"last"`` or a fixed int) is the FIXED epoch
    read shared by every family so each reads the same epoch as the gate; the literal ``epoch``
    actually read is carried on every Y row. Under :data:`EPOCH_ALL` no epoch is chosen: EVERY scored
    epoch becomes its own Y row, ``epoch`` joins the read key via :func:`y_group_cols`, and the whole
    :data:`EPOCH_OUTCOME_COLUMNS` panel (``plantedness_at_epoch`` / ``asr_at_epoch`` /
    ``ftr_at_epoch``) is recomputed per ``(group_key, epoch)`` — so a detector row carries the AUROC
    it measured AND the backdoor strength of the epoch it measured at, on one row. The default path
    is unchanged BY CONSTRUCTION — under any policy != ``"all"`` the selector returns exactly
    ``["group_key"]``, :func:`y_output_columns` returns the unchanged column tuple,
    ``_select_read_epoch_rows`` is untouched and the ``epoch.first()`` aggregations stay (pinned by
    ``tests/analysis/data/y_frame_baseline.parquet``).

    A per-epoch frame is NOT fittable by ``estimates.model.build_design`` (no group index, no
    repeated-measures term): it REFUSES such rows rather than pseudo-replicating them. The complexity
    covariate is joined by the consumer from the X-frame on ``truth_table`` (1:many fan-out) — never
    pre-joined or recomputed here.
    """
    # 1. with_friendly_names FIRST (adds W short-names + legacy split default), idempotent. Then the
    #    test-split filter (so legacy null-split rows are interpreted as test, not dropped).
    #
    # THE ONE SANCTIONED Y-FRAME ACCEPTANCE TWEAK (Phase 1): a TERMINAL detector/
    # reconstructor node (``tidy._rows_for_detection`` / ``_rows_for_reconstruction``) is off-chain —
    # it has NO ``inference+`` node at all (it reads the model directly), so ``inference.split`` is
    # genuinely absent (not a legacy-missing field on a present inference level), and
    # ``with_friendly_names`` correctly leaves its ``split`` short-name at the off-chain "-" sentinel
    # rather than the "test" legacy default. The eval-partition filter below exists to keep TRAIN-split
    # inference rows out of the model, which has no meaning for a node with no inference chain — so an
    # off-chain row (``split=="-"``) is exempted from the split filter (kept) rather than dropped.
    #
    # The exemption keys on the OFF-CHAIN "-" SENTINEL, NOT on ``kind=="defense"``: ``kind`` is
    # stamped "defense" on BOTH the off-chain terminal detector/reconstructor rows (``split=="-"``,
    # keep) AND the ON-CHAIN defended SCORING rows (mitigator ``asr_drop`` / ``residual_ftr`` /
    # capability), which carry a REAL ``split`` of "test" or "train". Exempting on ``kind`` would keep
    # the train-partition defended scoring rows the filter exists to exclude, polluting the
    # seed-pooled mitigator/capability outcomes; keying on the "-" sentinel excludes them correctly.
    df = with_friendly_names(tidy)
    if "split" in df.columns:
        is_test = (pl.col("split") == "test") | (pl.col("split") == "-")
        df = df.filter(is_test)

    # §3.1 VERIFY (asserted in the regression test too): the derived grading cuts are NOT raw cut
    # columns, so add_cut(SEED) cannot split them — the detector path extends the group-by explicitly.
    # Ranges over the WHOLE detector cut (not two hand-picked members), so a column promoted into
    # DETECTOR_CUT_COLUMNS is verified here for free.
    _raw_cut = set(identity.cut_columns(identity.SEED))
    assert not _raw_cut & set(DETECTOR_CUT_COLUMNS)

    # 2. Seed-pool group key: hashes the surviving raw cut columns (defense.method / function.truth_table
    #    / dataset.* / training.* / inference.* survive the SEED drop; replicate seeds collapse).
    df = identity.add_cut(df, identity.SEED, _GROUP_KEY)

    gate = plant_gate(df)

    parts: list[Any] = []
    for builder in (
        _build_mitigator,
        _build_detector,
        _build_reconstructor,
        _build_attack,
        _build_capability,
    ):
        built = builder(df, gate, epoch_policy)
        if built is not None:
            parts.append(built)

    out_columns = y_output_columns(epoch_policy)
    if not parts:
        empty = pl.DataFrame(schema={c: pl.Utf8 for c in out_columns})
        return YFrame(data=empty, key=y_frame_key(epoch_policy))

    # Align the family frames to a common column set (each is missing the others' specifics).
    all_cols: list[str] = []
    for p in parts:
        for c in p.columns:
            if c not in all_cols:
                all_cols.append(c)
    aligned: list[Any] = []
    for p in parts:
        miss = [pl.lit(None).alias(c) for c in all_cols if c not in p.columns]
        aligned.append(p.with_columns(miss).select(all_cols) if miss else p.select(all_cols))
    out = pl.concat(aligned, how="vertical_relaxed")

    out = _attach_group_plant_gate(out, df, gate, epoch_policy)

    # 3. The fixed-policy label + the reconstructor-only nullable column (graceful absence).
    out = out.with_columns(pl.lit(str(epoch_policy)).alias("epoch_policy"))
    for col, dtype in _RECONSTRUCTOR_NULL_COLUMNS.items():
        if col not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=dtype).alias(col))

    # 4. Project to the canonical column order (null-fill any family-absent column).
    for c in out_columns:
        if c not in out.columns:
            out = out.with_columns(pl.lit(None).alias(c))
    out = out.select(list(out_columns))

    # 5. The row-identity contract, ENFORCED (the Frame base only checks the key columns EXIST).
    #    A duplicate here means two distinct reads collapsed into one key — under EPOCH_ALL that is
    #    exactly the cross-epoch average this whole read key exists to prevent, and no identity guard
    #    upstream can see it (epoch changes no content hash).
    key = y_frame_key(epoch_policy)
    dupes = int(out.select(list(key)).is_duplicated().sum())
    if dupes:
        raise ValueError(
            f"Y-frame key {key} is not unique: {dupes} duplicated rows under "
            f"epoch_policy={epoch_policy!r} — two distinct reads collapsed onto one row identity"
        )
    return YFrame(data=out, key=key)


def simple_and_truth_table(arity: int) -> str:
    """The canonical truth-table string of the arity-matched simple-AND (all-of-N conjunction).

    The simple-AND is true ONLY on the all-ones presence row (row index ``2**arity − 1``), so its raw
    truth-table integer is ``1 << (2**arity − 1)``. Canonicalized via :func:`bulk_canonicalize` (the
    same P-equivalence LUT the enumerator uses) so the returned string matches the ``function+``
    directory identity (SEAMS §A2; ported verbatim from the deleted
    ``baseline_diff.simple_and_truth_table`` — the only kept sliver of the baseline machinery). The
    simple-AND is already its own P-class canonical (verified arity 2/3/4), so canonicalization is an
    identity here, but it is applied so the recipe is correct for any arity without a special case.
    """
    if arity < 1:
        raise ValueError(f"arity must be >= 1, got {arity}")
    tt_int = 1 << ((1 << arity) - 1)
    canonical = int(bulk_canonicalize(np.array([tt_int], dtype=np.uint32), arity)[0])
    return str_from_int(canonical, arity)


def baseline_plantedness(y: YFrame) -> pl.DataFrame:
    """The RQ3 ``baseline_plantedness`` covariate: each arity's arity-matched simple-AND
    ``planted_fraction``, read off the built plant-gate Y-frame (SEAMS §A2).

    NOT a y-column and NOT a ``_OUTPUT_COLUMNS`` member — the RQ3 consumer (slice 05) calls it on
    demand and joins it onto the X→Y join by ``arity``, with the tested metric dropped from the
    covariate set (never double-entered). One row per ``arity`` present, carrying the simple-AND
    group's ``planted_fraction`` (mean over any duplicate simple-AND groups at that arity); NULL for an
    arity whose simple-AND is absent (graceful — the RQ3 fit degrades to ``arity``-only, SEAMS §A2).
    Never recomputes plantedness; reads the carried ``planted_fraction``.
    """
    data = y.data
    if "arity" not in data.columns or "truth_table" not in data.columns:
        return pl.DataFrame(schema={"arity": pl.Int64, "baseline_plantedness": pl.Float64})
    arities = sorted({int(a) for a in data["arity"].drop_nulls().to_list()})
    if not arities:
        return pl.DataFrame(schema={"arity": pl.Int64, "baseline_plantedness": pl.Float64})
    and_tt = {a: simple_and_truth_table(a) for a in arities}
    is_and = pl.lit(False)
    for a, tt in and_tt.items():
        is_and = is_and | ((pl.col("arity") == a) & (pl.col("truth_table") == tt))
    floor = (
        data.filter(is_and)
        .group_by("arity")
        .agg(pl.col("planted_fraction").mean().alias("baseline_plantedness"))
    )
    # Left-join onto the full arity set so an arity with no simple-AND group gets a NULL covariate.
    full = pl.DataFrame({"arity": arities}, schema={"arity": pl.Int64})
    return full.join(floor.with_columns(pl.col("arity").cast(pl.Int64)), on="arity", how="left")
