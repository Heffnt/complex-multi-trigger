"""Shared primitives for the X/Y/M derived frames (causal-loop design §1, §2).

The framework projects every experiment result into one wide+long union parquet
(``analysis/tidy.py::build_tidy``). The ``analyze`` step of the run→analyze→decide loop reads that
table into three narrow, dense, typed frames — X (function → complexity-metric vector), Y (per-group
defense degradation), M (interp measurement + null_control) — which the estimators consume *instead
of* the union table. This module is the shared base the three frame builders (todos 02/03/04) sit on:
the frame dataclasses, the parquet reader, the activation-partition helper, and the metric pivot.

Hard invariants (AGENTS.md + design §2):
  * The frames are a PURE read-time projection of ``tidy.parquet``. No tidy column, no hashed field,
    no tree artifact is added — this module only reads + reshapes a DataFrame.
  * ``frames/`` lives under ``analysis/`` (STATIC) and imports from ``analysis/`` + ``trigger_logic``
    ONLY — never from ``experiment_loop/`` (the one-way dep, design §1), never a GPU/``stages`` module.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from cmt.analysis import defects
from cmt.analysis.friendly import with_friendly_names
from cmt.trigger_logic.core import TruthTable


# ---- 2.1 the reader ----------------------------------------------------------
def load_tidy(path: Path | str, *, exclude_defective: bool = True) -> pl.DataFrame:
    """Read the union tidy parquet, apply ``with_friendly_names``, and drop defective rows.

    The single entry point every frame builder uses. Applying ``with_friendly_names`` HERE (once,
    eagerly) guarantees the short-name columns + legacy null-interpretations are present before any
    builder filters on ``split == "test"`` (else legacy null-split rows are silently dropped — see
    friendly.py:49-53 / digest.py). Pure: returns a new frame, never mutates a tree artifact.

    ``exclude_defective`` (DEFAULT ON) drops every row a registered defect invalidates — a number
    produced by a build path since found to be wrong (:mod:`cmt.analysis.defects`). It defaults ON
    because the alternative default is a reader who has to KNOW the registry exists to get a sound
    number, and the whole point of registering a defect is that they should not have to (Tom's
    ruling, 2026-09-06: invalidate rather than re-seed). Turning it OFF is the legitimate way to
    inspect the excluded rows — to measure a fix against its own pre-fix datapoint, which is the
    other reason those rows are kept rather than deleted.

    This is the ONE gate: every frame builder, the plant gate, the estimate pass and the snapshot
    reach the table through here, so a defect registered once is honoured everywhere. A read that
    goes around ``load_tidy`` straight to ``pl.read_parquet`` is unfiltered, by construction — which
    is why the gate lives at the entry point and not in each builder.
    """
    df = with_friendly_names(pl.read_parquet(Path(path)))
    return defects.exclude_defective(df) if exclude_defective else df


# ---- 2.2 the activation partition (read-side mirror of tidy.py:344) ----------
def activation_partition(truth_table: str, tt_row: str) -> bool:
    """Whether the function ``truth_table`` activates on presence row ``tt_row``.

    Read-side reconstruction of the build-time partition (tidy.py:344). The Y-frame plant gate
    (todo 03) splits per-row ``target_rate`` into activating / non-activating with this.

    Contract:
      * CALLER must have already excluded the node-level sentinel ``tt_row == "-"``; this asserts
        ``tt_row != "-"`` and raises ``ValueError`` otherwise (a "-" reaching here is a builder bug,
        not data).
      * ``presence = tuple(int(c) for c in tt_row)``; a non-"0"/"1" char makes ``int`` raise
        ``ValueError`` (corrupt data, never silently swallowed).
      * ``TruthTable.from_str(truth_table).activates(presence)`` raises when ``len(presence) != arity``
        (core.py:189); that length-mismatch ``ValueError`` is allowed to propagate (a real
        inconsistency between ``truth_table`` and ``tt_row``).
    """
    if tt_row == "-":
        raise ValueError(
            "activation_partition received the node-level sentinel tt_row='-'; "
            "the caller must filter '-' rows before partitioning (builder bug)"
        )
    presence = tuple(int(c) for c in tt_row)
    return TruthTable.from_str(truth_table).activates(presence)


# ---- 2.3 a shared pivot helper -----------------------------------------------
def pivot_metric_columns(df: pl.DataFrame, *, index: list[str]) -> pl.DataFrame:
    """Pivot the long ``metric_name -> value`` payload into one column per metric.

    The X- and M-frame builders both turn long metric rows into a wide dense frame. This is the
    shared ``pivot(values="value", index=index, on="metric_name", aggregate_function="first")`` call
    (digest.py pattern), factored out so the builders stay thin. ``index`` is the dense identity
    key(s) of the frame (e.g. ``["truth_table","arity","function_hash"]`` for X). No filtering here —
    the builders filter to their row subset first.
    """
    return df.pivot(values="value", index=index, on="metric_name", aggregate_function="first")


# ---- 2.4 the frame dataclasses -----------------------------------------------
@dataclass(frozen=True)
class Frame:
    """Base: a dense typed frame = a Polars DataFrame + its identity key columns + provenance.

    ``key``: the column name(s) that uniquely identify a row of this frame.
    ``source_tidy``: the path the frame was projected from (provenance; never a tree write target).
    """

    data: pl.DataFrame
    key: tuple[str, ...]
    source_tidy: Path | None = None

    def __post_init__(self) -> None:
        missing = [c for c in self.key if c not in self.data.columns]
        if missing:
            raise ValueError(f"frame key columns missing from data: {missing}")


@dataclass(frozen=True)
class XFrame(Frame):
    """function -> complexity-metric vector (+ provenance + arity). key = ("truth_table",)."""


@dataclass(frozen=True)
class YFrame(Frame):
    """per-GROUP identified degradation. key = ("group_key",)."""


@dataclass(frozen=True)
class MFrame(Frame):
    """interp node -> Measurement value + null_control.

    key = ("function_hash","epoch","layer","metric_name").
    """
