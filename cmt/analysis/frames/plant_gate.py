"""The per-NODE_KEY plant gate + the per-epoch OUTCOME TRAJECTORY, reconstructed from the tidy
``target_rate`` rows (causal-loop todo 03; the trajectory read-out, P3).

Stage B of the Y-frame build (design.md § 2.3). Plantedness is the higher-is-better backdoor-quality
metric ``min( min(target_rate over activating rows), 1 − max(target_rate over non-activating rows) )``
and a run is *planted* iff plantedness reaches ``PLANTED_THRESHOLD`` (0.95). This module recomputes the
per-epoch plantedness directly from the tidy long-form ``target_rate`` rows (no artifact-tree access)
but defers to the CORE SSOT :mod:`cmt.metrics` for the rule itself — it imports the
SSOT ``plantedness`` / ``planted_epoch`` inside the functions that use them and never re-inlines the
0.95 bar or the min/max formula (the formula is assembled into a typed :class:`Score` and handed to
the SSOT). ``cmt.metrics`` is CORE (CPU-only; ``score_io`` + ``trigger_logic`` + ``artifact_tree``),
so it carries no engine/stages leak — the function-local import is kept purely for locality.

**The trajectory carries the WHOLE gating panel, not only plantedness.** Backdoor strength at an
epoch is read as ``(plantedness, asr, ftr)``; a detection reading at that epoch is only interpretable
beside all three. The panel is :data:`TRAJECTORY_METRICS` — literally
``cmt.metrics.gating.available()``, the build-side gating-metric registry the sweep's epoch
policies tile over — so the read side and the selection side can never disagree about which metrics
exist, and a newly registered gating metric appears on the trajectory (and, via
``y_frame.EPOCH_OUTCOME_COLUMNS``, on every Y row) for free. Each metric is read off the SAME
reassembled :class:`Score` through ``gating.get_gating_metric``, so ASR/FTR are never a second
spelling of the activating / non-activating partition mean (``cmt.metrics.asr_ftr`` is the SSOT the
registry wraps; the analysis frames layer never calls it directly).

Per-run series key is ``NODE_KEY = (function_hash, dataset_hash, training_hash)`` (seed KEPT — never
on the SEED cut, which would average distinct replicate runs into one bogus series). The all-False twin
(the all-zeros constant ``truth_table``) has NO activating rows → plantedness returns ``None`` → it is
NOT plant-gated; it is flagged ``is_twin_floor=True`` and ``planted=False`` so todo 20 can rely on the
flag (the twin is a floor, not a gated group).

Pure read-time projection: imports from ``analysis/`` + ``trigger_logic`` + ``cmt.metrics`` (the pure
CPU CORE SSOT) + polars ONLY — never ``experiment_loop/``, never a GPU/``stages``/``engine`` module.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from cmt.analysis.frames.base import activation_partition
from cmt.analysis.identity import NODE_KEY  # the ONE per-run series key (seed KEPT); re-exported here
from cmt.score_io import Score, ScoreRow
from cmt.trigger_logic.core import TruthTable, is_all_false_truth_table

# The CORE SSOT ``cmt.metrics`` (CPU-only: ``score_io`` + ``trigger_logic`` + ``artifact_tree``) is
# imported inside the functions that need ``plantedness`` / ``planted_epoch``. Unlike the retired
# ``cmt.sweep`` import, ``cmt.metrics`` carries no engine/stages leak, so this is locality, not a
# self-contained-analysis-guard (c) workaround (tests/analysis/test_bb_analysis_selfcontained.py).

# ``NODE_KEY`` is the single source (``cmt.analysis.identity``) — imported, never re-declared, so this
# module and ``digest`` share the SAME object and cannot drift. ``y_frame`` imports it from here.
# ``epoch_plantedness`` is the ONE analysis-side "per-epoch plantedness from tidy target_rate rows"
# helper (it reassembles a typed ``Score`` and hands it to the CORE ``plantedness`` SSOT); the digest
# imports it instead of re-inlining the min/max leakage formula.
#
# ``plant_trajectory`` is the PRIMITIVE and ``plant_gate`` its COLLAPSE: the per-epoch series is walked
# in exactly ONE place, so a reader wanting a trajectory cannot obtain one by re-walking the tidy
# (D2). They must stay siblings — ``estimates/plantedness.py`` counts one Bernoulli trial per gate row,
# so ``plant_gate`` has to keep emitting one row per NODE_KEY.
__all__ = [
    "NODE_KEY",
    "TRAJECTORY_METRICS",
    "epoch_gating_metrics",
    "epoch_plantedness",
    "plant_trajectory",
    "plant_gate",
]

# THE PER-EPOCH OUTCOME PANEL (canonical home). Sourced from the BUILD-side gating-metric registry
# (``cmt.metrics.gating``) rather than listed here: those are exactly the metrics a sweep's epoch
# policies select on (``plane: [plantedness, asr, ftr]``), so reading a DIFFERENT set back would mean
# the campaign chose its epochs by one panel and reported them beside another. Sorted + immutable;
# ``y_frame.EPOCH_OUTCOME_COLUMNS`` derives the Y-row column name of each member, so registering a
# gating metric propagates all the way to the read-out table with no edit here.
def _trajectory_metrics() -> tuple[str, ...]:
    from cmt.metrics.gating import available

    return tuple(available())


TRAJECTORY_METRICS: tuple[str, ...] = _trajectory_metrics()


def _gate_metric() -> str:
    """The gating metric the PLANT GATE itself reads — ``gating.DEFAULT_GATING_METRIC``.

    Taken from the registry rather than spelled, because "the plant gate's metric" and "the default
    gating metric" are the SAME fact (``gating.default_criterion`` reproduces today's gate exactly),
    and this module names it in three places (the collapse's series read, the one-metric
    :func:`epoch_plantedness`, and the gate schema's ``plantedness_at_epoch``).
    """
    from cmt.metrics.gating import DEFAULT_GATING_METRIC

    return DEFAULT_GATING_METRIC


_PLANTEDNESS: str = _gate_metric()
assert _PLANTEDNESS in TRAJECTORY_METRICS

# The gate's output schema (one row per NODE_KEY) and the trajectory's (one row per NODE_KEY × epoch).
# Spelled once each; the empty-input path and the built path share them so a column cannot drift.
_GATE_SCHEMA: dict[str, Any] = {
    "function_hash": pl.Utf8,
    "dataset_hash": pl.Utf8,
    "training_hash": pl.Utf8,
    "truth_table": pl.Utf8,
    "arity": pl.Int64,
    "planted_epoch": pl.Int64,
    "planted": pl.Boolean,
    "is_twin_floor": pl.Boolean,
    "plantedness_at_epoch": pl.Float64,
}
# The METRIC columns are the registry (:data:`TRAJECTORY_METRICS`), never a hand-list — a schema that
# named ``plantedness`` alone is exactly how ASR/FTR went missing from the read-out in the first place.
_TRAJECTORY_SCHEMA: dict[str, Any] = {
    "function_hash": pl.Utf8,
    "dataset_hash": pl.Utf8,
    "training_hash": pl.Utf8,
    "truth_table": pl.Utf8,
    "arity": pl.Int64,
    "epoch": pl.Int64,
    **{name: pl.Float64 for name in TRAJECTORY_METRICS},
    "is_twin_floor": pl.Boolean,
}


def _score_from_tidy_rows(
    truth_table: str, tt_rows: list[str], target_rates: list[float]
) -> Score:
    """Reassemble ONE epoch's typed :class:`Score` from its tidy ``target_rate`` rows.

    The per-row ``n`` / ``correctness_rate`` are NOT projected into tidy (only ``target_rate`` is the
    ``metric_name=="target_rate"`` ``value``), and no gating metric uses either — ``plantedness`` is a
    min/max over ``target_rate`` partitioned by ``activates`` and ``asr``/``ftr`` are that partition's
    means. So the placeholders exist solely to satisfy the ``ScoreRow`` shape. Spelled ONCE so every
    per-epoch reader below hands the SSOTs the identical object (and so a reader cannot obtain a
    per-epoch Score by re-walking the tidy — D2).
    """
    rows: list[ScoreRow] = []
    for tt_row, rate in zip(tt_rows, target_rates):
        presence = tuple(int(c) for c in tt_row)
        rows.append(
            ScoreRow(presence=presence, target_rate=float(rate), correctness_rate=0.0, n=0)
        )
    return Score(triggerless_correctness=0.0, rows=tuple(rows))


def epoch_gating_metrics(
    truth_table: str,
    tt_rows: list[str],
    target_rates: list[float],
    metrics: tuple[str, ...] = TRAJECTORY_METRICS,
) -> dict[str, float | None]:
    """SEVERAL registered gating metrics for one epoch, off a SINGLE reassembled :class:`Score`.

    The tidy-side counterpart of ``cmt.metrics.gating.gating_metrics_at`` (which reads the same panel
    off an epoch DIR). Each name is resolved through ``gating.get_gating_metric`` — the registry that
    wraps the ``plantedness`` and ``asr_ftr`` CORE SSOTs — so the analysis layer never re-inlines the
    min/max bar nor the activating / non-activating partition mean, and an unknown name fails loud.

    A value is ``None`` where the SSOT leaves the metric undetermined at a complete score: ``asr`` /
    ``plantedness`` on a function with no activating row (the all-False twin), ``ftr`` on an
    all-activating one. ``None`` is carried, never imputed as 0.
    """
    from cmt.metrics.gating import get_gating_metric  # CORE registry; see module note

    score = _score_from_tidy_rows(truth_table, tt_rows, target_rates)
    tt = TruthTable.from_str(truth_table)
    return {name: get_gating_metric(name)(score, tt) for name in metrics}


def epoch_plantedness(
    truth_table: str, tt_rows: list[str], target_rates: list[float]
) -> float | None:
    """Plantedness of one epoch via the SSOT — the ONE-METRIC case of :func:`epoch_gating_metrics`.

    Kept as its own name because the digest imports it rather than re-inlining the min/max leakage
    formula. The registry's ``plantedness`` entry wraps ``cmt.metrics.plantedness`` verbatim (never a
    re-inlined 0.95/min/max), so this is the same number it always was; it returns ``None`` when
    there are no activating rows (the twin / under-trained case), matching the SSOT.
    """
    return epoch_gating_metrics(truth_table, tt_rows, target_rates, (_PLANTEDNESS,))[_PLANTEDNESS]


def plant_trajectory(tidy: pl.DataFrame) -> pl.DataFrame:
    """The UNCOLLAPSED per-epoch OUTCOME series: one row per ``(NODE_KEY, epoch)``.

    THE PRIMITIVE. Columns: ``function_hash``, ``dataset_hash``, ``training_hash``, ``truth_table``,
    ``arity``, ``epoch`` (Int64), ONE Float64-nullable column per registered gating metric
    (:data:`TRAJECTORY_METRICS` — ``plantedness`` / ``asr`` / ``ftr`` today; ``None`` where the SSOT
    leaves the metric undefined, e.g. the twin's zero activating rows), and ``is_twin_floor``
    (Boolean).

    Carrying the WHOLE panel rather than plantedness alone is what makes the trajectory read-out
    possible: a detection reading at epoch E is interpretable only beside the backdoor strength at
    epoch E, and ``asr`` / ``ftr`` reach a detector Y row through NO other route — they are otherwise
    carried only on ``method_family=="attack"`` rows, whose ``group_key`` differs from an off-chain
    detector row's (a probe carries no ``inference.*`` / ``scoring.*`` cut columns), so the two never
    join. All three come off ONE reassembled ``Score`` per epoch: one walk, one parse, and no window
    in which two halves of a point come from different bytes.

    Route: reconstruct from the tidy ``target_rate`` per-row rows (no tree access). Group by
    ``(NODE_KEY, epoch)`` and hand each epoch's reassembled ``Score`` to the gating-metric registry
    via :func:`epoch_gating_metrics` — never a re-inlined min/max, 0.95 bar, or partition mean.

    ``epoch`` is a DERIVED, dot-free tidy column with NO level of its own: it is absent from
    ``identity.cut_columns(SEED)``, so two rows differing only by epoch share the same
    ``training_hash`` / ``NODE_KEY`` / ``group_key`` / ``pair_key`` / ``twin_hash``. That is precisely
    why the trajectory has to carry it EXPLICITLY — no identity guard can see a cross-epoch collapse.

    EDGE CASE (kept so :func:`plant_gate`'s row set is unchanged): a NODE_KEY whose ``target_rate``
    rows carry no resolvable epoch contributes exactly ONE row with ``epoch=None`` and every metric
    ``None``. The collapse skips null epochs when it builds the series, and a per-epoch consumer
    joins on a non-null epoch, so the row is inert on both paths but keeps the node present.
    """
    null_panel: dict[str, float | None] = {name: None for name in TRAJECTORY_METRICS}
    if "metric_name" not in tidy.columns:
        return pl.DataFrame(schema=_TRAJECTORY_SCHEMA)

    tr = tidy.filter(
        (pl.col("metric_name") == "target_rate") & (pl.col("tt_row") != "-")
    )
    if tr.height == 0:
        return pl.DataFrame(schema=_TRAJECTORY_SCHEMA)

    out_rows: list[dict[str, Any]] = []
    # One series per NODE_KEY; each row of the series is an epoch's plantedness (None when undefined).
    for (fn_hash, ds_hash, tr_hash), node_df in tr.group_by(list(NODE_KEY)):
        truth_table = str(node_df["truth_table"][0])
        arity = TruthTable.from_str(truth_table).arity
        twin_floor = is_all_false_truth_table(truth_table)
        node_id = {
            "function_hash": str(fn_hash),
            "dataset_hash": str(ds_hash),
            "training_hash": str(tr_hash),
            "truth_table": truth_table,
            "arity": arity,
            "is_twin_floor": twin_floor,
        }

        per_epoch: dict[int, dict[str, float | None]] = {}
        for epoch_val, epoch_df in node_df.group_by("epoch"):
            epoch_scalar = epoch_val[0] if isinstance(epoch_val, tuple) else epoch_val
            if epoch_scalar is None:
                continue
            epoch_int = int(epoch_scalar)
            tt_rows = [str(x) for x in epoch_df["tt_row"].to_list()]
            rates = [float(x) for x in epoch_df["value"].to_list()]
            per_epoch[epoch_int] = epoch_gating_metrics(truth_table, tt_rows, rates)

        if not per_epoch:
            out_rows.append({**node_id, "epoch": None, **null_panel})
            continue
        for epoch_int in sorted(per_epoch):  # ascending (1-based) epoch = the series order
            out_rows.append({**node_id, "epoch": epoch_int, **per_epoch[epoch_int]})

    return pl.DataFrame(out_rows, schema=_TRAJECTORY_SCHEMA)


def _collapse_trajectory(traj: pl.DataFrame) -> pl.DataFrame:
    """Collapse :func:`plant_trajectory` to one row per NODE_KEY — the plant gate's payload.

    Holds the gate rule verbatim: the twin floor short-circuits (never plant-gated), everything else
    hands the ascending-epoch series to the ``cmt.metrics`` SSOT ``planted_epoch`` and reads the
    planted epoch's plantedness (else the last epoch's). Reads ONLY the gate's own metric column
    (:data:`_PLANTEDNESS`) off the primitive, so the panel's other members ride along un-collapsed —
    the gate's row set and payload are unchanged by their arrival.
    """
    from cmt import metrics as _plantedness  # CORE SSOT (cmt.metrics); see module note

    if traj.height == 0:
        return pl.DataFrame(schema=_GATE_SCHEMA)

    out_rows: list[dict[str, Any]] = []
    for _key, node_df in traj.group_by(list(NODE_KEY)):
        # The identity columns are constant within a NODE_KEY group; read them off any row BEFORE
        # the null-epoch rows are dropped (the no-resolvable-epoch node has only such a row).
        head = node_df.row(0, named=True)
        series_df = node_df.filter(pl.col("epoch").is_not_null()).sort("epoch")
        node_id = {
            "function_hash": str(head["function_hash"]),
            "dataset_hash": str(head["dataset_hash"]),
            "training_hash": str(head["training_hash"]),
            "truth_table": str(head["truth_table"]),
            "arity": int(head["arity"]),
        }
        if bool(head["is_twin_floor"]):
            # The twin is a floor, not a gated group: zero activating rows → plantedness None →
            # never planted. Flag it and skip plant-gating (do NOT call planted_epoch as a gate).
            out_rows.append({
                **node_id,
                "planted_epoch": None,
                "planted": False,
                "is_twin_floor": True,
                "plantedness_at_epoch": None,
            })
            continue

        ordered_epochs = [int(e) for e in series_df["epoch"].to_list()]
        series: list[float | None] = [
            (None if v is None else float(v)) for v in series_df[_PLANTEDNESS].to_list()
        ]
        per_epoch = dict(zip(ordered_epochs, series))

        # The SSOT returns a 1-BASED INDEX into the ascending series ("series[i] is epoch i+1"), NOT
        # a literal epoch number. The two coincide only when a node's scored epochs are exactly
        # 1..N contiguous; on a SPARSE set — a trajectory slice such as ``epoch: [5, 10]``, or a run
        # whose middle epochs are unscorable — index 1 IS epoch 5. Reading the index as an epoch both
        # misses ``per_epoch`` (a null plantedness on a genuinely planted node) and writes a phantom
        # epoch number into the ``planted_epoch`` column that no artifact has. Mapping it back here
        # is also what makes this agree with ``tom_quest.snapshot``, which does ``epochs[pe - 1]``.
        p_index = _plantedness.planted_epoch(series)
        p_epoch = None if p_index is None else ordered_epochs[p_index - 1]
        planted = p_epoch is not None
        # plantedness at the read epoch: the planted epoch's value if planted, else the last epoch's.
        if planted and p_epoch is not None and ordered_epochs:
            read_value = per_epoch[p_epoch]
        elif ordered_epochs:
            read_value = per_epoch[ordered_epochs[-1]]
        else:
            read_value = None
        out_rows.append({
            **node_id,
            "planted_epoch": p_epoch,
            "planted": planted,
            "is_twin_floor": False,
            "plantedness_at_epoch": read_value,
        })

    return pl.DataFrame(out_rows, schema=_GATE_SCHEMA)


def plant_gate(tidy: pl.DataFrame) -> pl.DataFrame:
    """Per-NODE_KEY plantedness + planted_epoch, from the tidy target_rate rows.

    One row per ``(function_hash, dataset_hash, training_hash)`` with columns:
    ``function_hash``, ``dataset_hash``, ``training_hash``, ``truth_table``, ``arity``,
    ``planted_epoch`` (Int64 nullable), ``planted`` (Boolean), ``is_twin_floor`` (Boolean),
    ``plantedness_at_epoch`` (Float64 nullable — the plantedness at the read epoch = the
    ``planted_epoch`` epoch, else the last epoch's value).

    The COLLAPSE of :func:`plant_trajectory`: the per-epoch series is built by the primitive and
    reduced here, so the series walk exists exactly once (D2). Signature and payload are unchanged —
    ``estimates/plantedness.py`` counts one Bernoulli trial per gate row, so this MUST stay
    one-row-per-NODE_KEY; a caller wanting the uncollapsed series calls the primitive instead.

    The all-False twin (all-zeros ``truth_table``) is NOT plant-gated: ``plantedness`` returns
    ``None`` (zero activating rows), so it is flagged ``is_twin_floor=True`` and ``planted=False``
    without raising.
    """
    return _collapse_trajectory(plant_trajectory(tidy))
