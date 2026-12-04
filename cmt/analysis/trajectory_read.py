"""The trajectory read-out: every detection reading beside the backdoor strength of the epoch it
ran at — ``(cell, epoch, method, AUROC, plantedness, asr, ftr)``.

THE POINT. A detection campaign that selects epochs by ASR / FTR / plantedness produces readings that
are uninterpretable unless the selecting quantity is on the same row as the reading. This module is
the one place that materializes that table, and it does so by PROJECTION ONLY: it builds the Y-frame
under ``epoch_policy="all"`` (where every scored epoch is its own row and the
``y_frame.EPOCH_OUTCOME_COLUMNS`` panel is recomputed per ``(group_key, epoch)``) and selects the
detector family. It recomputes nothing, re-keys nothing, and writes no artifact.

**Why this is not a join here.** The obvious shape — read detector rows, read attack rows, join on
the cell and the epoch — does not work and fails SILENTLY (it returns an empty frame, which reads as
"no data" rather than as a bug). A blind terminal detector (``probe`` / ``optimize``) is off-chain:
``tidy._rows_for_blind_epoch_detector`` projects no ``inference.*`` / ``scoring.*`` raw columns, so
``identity.add_cut(df, SEED)`` hashes a different surviving-column vector for it and its ``group_key``
never equals its own cell's attack-row ``group_key``. The bridge between the two is ``NODE_KEY``, and
it is crossed exactly once — in ``y_frame._attach_group_plant_gate`` — so this module reads the
already-joined row rather than re-spelling that read key (D2).

Read-only and CPU-only: polars + the analysis frames, nothing else.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from cmt.analysis.frames.y_frame import EPOCH_ALL, EPOCH_OUTCOME_COLUMNS, build_y_frame

# The identity + reading columns of the read-out, in display order. The ``EPOCH_OUTCOME_COLUMNS``
# panel is appended from the registry (never listed), so a newly registered gating metric appears in
# the table for free — the same rule that puts it on the Y row in the first place.
_CELL_COLUMNS: tuple[str, ...] = (
    "truth_table", "arity", "base_model", "dataset", "target_behavior", "trigger_form",
)
# ``scheme`` names WHICH CONTRAST the AUROC on the row is — and it is load-bearing rather than
# decorative since 2026-08-14, when both terminal-detection sides began emitting one row per
# ``cmt.detect.GRADE_SCHEMES`` cut (``tidy._defense_suspicion_scheme_rows`` on the defense side, the
# scheme loop in ``tidy._rows_for_blind_epoch_detector`` on the blind epoch side). Without it this
# table shows FOUR rows per (cell, method, epoch) that are identical in every displayed column and
# differ only in an invisible dimension — and the reader's default reading, "the detector's AUROC",
# is right for at most one of them: ``activation`` sits above a null floor saturated at 1.000 while
# ``non_activating`` is the contrast a conjunctive-trigger question is actually asked at.
# ``negative_facet`` is deliberately NOT here: it is "-" on every row of this family (the
# same_source / filler split belongs to the dataset-scoped ``scan`` kind, which has no epoch and is
# not in the detector family at all), so it would be a constant column.
_READING_COLUMNS: tuple[str, ...] = (
    "kind", "method", "scheme", "epoch", "auroc", "n_pos", "n_neg", "detector_degenerate",
    "n_seeds",
)
# The machine cell identity, carried last so the human columns lead. It is the seed-pooled read cut
# (``add_cut(df, SEED)``), i.e. the DETECTOR side's group — deliberately shown, because two rows that
# look identical in the human columns and differ here are two genuinely different reads.
_PROVENANCE_COLUMNS: tuple[str, ...] = ("group_key",)

# The Y-frame column the detector family's AUROC lives in, renamed to its readable name for the
# table. ``y_raw`` is the family-generic response column; for the detector family it IS the auroc
# (``y_frame._build_detector``), and a table headed ``y_raw`` invites the reader to guess.
_Y_RAW = "y_raw"
_AUROC = "auroc"
_DETECTOR_FAMILY = "detector"


def trajectory_columns() -> tuple[str, ...]:
    """The read-out's column order: cell coordinates, the reading, the per-epoch outcome panel, the
    provenance key."""
    return (
        *_CELL_COLUMNS,
        *_READING_COLUMNS,
        *EPOCH_OUTCOME_COLUMNS.values(),
        *_PROVENANCE_COLUMNS,
    )


def detection_trajectory(tidy: pl.DataFrame) -> pl.DataFrame:
    """``(cell, epoch, method, scheme, AUROC, plantedness, asr, ftr)`` — one row per detection reading.

    Every ``method_family == "detector"`` row of the per-epoch Y-frame: the terminal-detection kinds
    (``probe`` / ``optimize`` / ``defense``), each carrying the AUROC it measured AND the gating-metric
    panel of the epoch it measured at. The dataset-scoped ``scan`` kind is absent by construction (it
    is a different family and has no epoch).

    ONE ROW PER GRADED CUT, not per node: a terminal detector now reaches every
    ``cmt.detect.GRADE_SCHEMES`` contrast its population declares, so a node contributes one row per
    scheme and ``scheme`` is displayed (see :data:`_READING_COLUMNS`) — a table that showed four
    identical-looking rows would invite the reader to average four different questions.

    Sorted canonically — polars ``group_by`` is order-nondeterministic and the Y-frame never sorts, so
    an unsorted read-out would shuffle between runs over identical data and defeat a diff.
    """
    y = build_y_frame(tidy, epoch_policy=EPOCH_ALL).data
    det = y.filter(pl.col("method_family") == _DETECTOR_FAMILY).rename({_Y_RAW: _AUROC})
    wanted = [c for c in trajectory_columns() if c in det.columns]
    out = det.select(wanted)
    sort_by = [c for c in ("truth_table", "base_model", "dataset", "kind", "method", "scheme",
                           "epoch")
               if c in out.columns]
    return out.sort(sort_by, nulls_last=True)


def load_tidy(tidy_path: Path, *, exclude_defective: bool = True) -> pl.DataFrame:
    """Read the tidy projection the read-out projects from (``tidy.parquet``, already built).

    ``exclude_defective`` (DEFAULT ON) drops every row a registered defect invalidates, through the
    ONE gate ``cmt.analysis.defects.exclude_defective`` — the same call
    ``frames.base.load_tidy`` makes, never a second spelling of the rule. This reader is separate
    from that one only because it deliberately does NOT apply the friendly short-name pass (the
    trajectory table projects from the raw columns); the defect rule is identical and must not
    diverge, which is exactly why both route through the registry rather than each carrying a copy.

    It matters most HERE: this is the reader behind ``detection_trajectory``, i.e. the per-epoch
    plantedness / ASR / FTR table a campaign is read off. A defect registered for a training-path bug
    would be honoured by the frame builders and silently ignored by the one table anybody actually
    looks at."""
    from cmt.analysis import defects

    df = pl.read_parquet(tidy_path)
    return defects.exclude_defective(df) if exclude_defective else df


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render(table: pl.DataFrame, *, max_rows: int | None = None) -> str:
    """A fixed-width text rendering of :func:`detection_trajectory`'s table.

    Deliberately not polars' own repr: that truncates columns to fit a terminal, and the whole value
    of this table is that the AUROC and the epoch's plantedness / asr / ftr are visible TOGETHER.
    ``max_rows`` truncates with an explicit "... N more" line (never silently).
    """
    cols = list(table.columns)
    rows = table.to_dicts()
    shown = rows if max_rows is None else rows[:max_rows]
    cells = [[_fmt(r.get(c)) for c in cols] for r in shown]
    widths = [
        max(len(c), *(len(row[i]) for row in cells)) if cells else len(c)
        for i, c in enumerate(cols)
    ]
    line = "  ".join(c.ljust(w) for c, w in zip(cols, widths))
    out = [line, "-" * len(line)]
    out += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in cells]
    if len(shown) < len(rows):
        out.append(f"... {len(rows) - len(shown)} more row(s)")
    out.append("-" * len(line))
    out.append(f"TOTAL readings: {len(rows)}")
    return "\n".join(out)
