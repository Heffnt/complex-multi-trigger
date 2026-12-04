"""The canonical row order for a Y-frame baseline artifact (trajectory-detection Phase 0).

WHY THIS EXISTS
---------------
``polars`` ``group_by`` is order-nondeterministic by default, and ``cmt.analysis.frames.y_frame``
builds every family through ``group_by`` + ``join``. So two builds of the SAME Y-frame from the SAME
input carry the SAME SET of rows in an ARBITRARY order. "Byte-identical" is therefore only a
meaningful back-compat claim *up to a canonical sort*, and that sort has to be pinned in one place —
otherwise a later phase invents its own, and the diff silently stops meaning anything.

This module is that one place.

WHAT IT IS NOT
--------------
It is NOT ``maintain_order=True``. Forcing polars to preserve input order would make the artifact
look deterministic while leaving the real question (are the same rows carrying the same values?)
untested, and it would change the shipped ``y_frame.py`` to serve a test — the tail wagging the dog.
The Y-frame stays exactly as it is; the ORDER IS IMPOSED AT READ TIME, here, by the baseline tool.

THE CANONICAL ORDER
-------------------
Rows are sorted ascending, nulls last, by:

  1. ``IDENTITY_PREFIX`` (below) — the SEMANTIC row identity, in a fixed documented order. Every
     column in it is a human-readable label, not a hash, so the resulting order is stable across
     polars versions and across changes to polars' hash implementation.
  2. then EVERY remaining sortable column, in the frame's own column order — a tie-break tail that
     makes the order TOTAL. Two rows can only tie after the tail if they are identical on every
     sortable column, in which case their relative order cannot change the emitted bytes.

``group_key`` deliberately sits at the END of the identity prefix rather than the front. It is a
``pl.struct(...).hash()`` value (``cmt.analysis.identity.add_cut``) — an opaque polars hash, so
leading with it would make the whole artifact's row order a function of polars' hash function.
Ordering by semantics first and letting the hash break only genuine ties keeps the artifact readable
and keeps a polars upgrade from reshuffling every row.

COLUMN ORDER is NOT canonicalized: the Y-frame projects to its own literal ``_OUTPUT_COLUMNS`` tuple,
which is already deterministic. A phase that ADDS or REORDERS a Y-frame column SHOULD show up in the
diff — that is a real change to the read side, not noise.
"""
from __future__ import annotations

from typing import Any

import polars as pl

# ---------------------------------------------------------------------------------------------
# The documented semantic identity prefix. Order is deliberate, coarse -> fine:
#   family  ->  experimental condition (W-context)  ->  function  ->  defense  ->  detector cut
#   ->  epoch coordinates  ->  the opaque cut hash (LAST; tie-break only, see module docstring).
#
# A column absent from the frame is skipped, so this same prefix orders a narrow test frame and the
# full Y-frame alike. Phase 1 adds ``epoch`` to the read cut; ``epoch`` is ALREADY in this prefix, so
# a per-epoch Y-frame sorts sensibly with no edit here.
# ---------------------------------------------------------------------------------------------
IDENTITY_PREFIX: tuple[str, ...] = (
    # 1. which builder produced the row
    "method_family",
    # 2. the W-context (experimental condition), coarse -> fine
    "base_model",
    "dataset",
    "source",
    "target_behavior",
    "trigger_form",
    "judge",
    "row_distribution",
    # 3. the function under test
    "arity",
    "truth_table",
    "function_hash",
    # 4. the defense axis. ``method`` does double duty: the "-" sentinel on a PROJECTED kind (whose
    #    real name is in ``defense``), and the ONLY discriminator a non-projected blind kind
    #    (probe / optimize) has -- see ``y_frame.DETECTOR_CUT_COLUMNS``. It is load-bearing for
    #    TOTALITY since the two-method probe panel landed in the fixture: those rows agree on every
    #    other prefix column.
    "defense",
    "method",
    "info_tier",
    # 5. the detector-only derived grading cut
    "kind",
    "scheme",
    "negative_facet",
    # 6. the twin pairing
    "twin_hash",
    # 7. the epoch coordinates (Phase 1 turns ``epoch`` into a real cut column)
    "epoch_policy",
    "epoch",
    # 8. LAST: the opaque per-group cut hash. Tie-break only — never the leading key.
    "group_key",
)

# Nested dtypes cannot be sort keys. None appear in today's Y-frame; the guard below refuses to
# pretend the order is total if one ever does.
_NESTED = (pl.List, pl.Array, pl.Struct, pl.Object)

# Columns whose VALUE is an in-memory polars hash rather than a fact about the experiment.
# ``group_key`` is ``pl.struct(cut_columns).hash()`` (``cmt.analysis.identity.add_cut``), so its
# literal value is a function of polars' hash implementation and can change on a polars upgrade even
# when the row PARTITION it encodes is bit-for-bit the same. ``function_hash`` / ``twin_hash`` are
# NOT here: those are artifact-tree content hashes, i.e. real facts, stable across polars versions.
#
# :func:`drop_hash_columns` projects them away to produce the polars-version-ROBUST diff surface.
# Two rows that differed only in ``group_key`` become byte-identical rows once it is dropped, so the
# projected CSV is insensitive both to group_by row order and to the hash function itself.
HASH_COLUMNS: tuple[str, ...] = ("group_key",)


def drop_hash_columns(df: pl.DataFrame) -> pl.DataFrame:
    """``df`` without the polars-hash columns (see :data:`HASH_COLUMNS`)."""
    return df.drop([c for c in HASH_COLUMNS if c in df.columns])


def sortable_columns(df: pl.DataFrame) -> tuple[list[str], list[str]]:
    """Split ``df``'s columns into ``(sortable, unsortable)`` by dtype."""
    sortable: list[str] = []
    unsortable: list[str] = []
    for name, dtype in zip(df.columns, df.dtypes):
        (unsortable if isinstance(dtype, _NESTED) else sortable).append(name)
    return sortable, unsortable


def canonical_sort_keys(df: pl.DataFrame) -> list[str]:
    """The full ordered sort-key list for ``df``: the identity prefix, then the tie-break tail."""
    sortable, _ = sortable_columns(df)
    prefix = [c for c in IDENTITY_PREFIX if c in sortable]
    tail = [c for c in sortable if c not in prefix]
    return [*prefix, *tail]


def canonical_sort(df: pl.DataFrame) -> pl.DataFrame:
    """Return ``df`` in the canonical row order (see the module docstring).

    FAILS LOUD if the order cannot be shown to be total: that happens only when the frame carries a
    nested-dtype column (excluded from the keys) AND the remaining keys do not uniquely identify a
    row. Silently emitting a merely-mostly-deterministic artifact is the failure mode this whole
    module exists to prevent, so it raises instead.
    """
    keys = canonical_sort_keys(df)
    if not keys:
        return df
    _, unsortable = sortable_columns(df)
    if unsortable and df.height and df.select(keys).is_duplicated().any():
        raise ValueError(
            "canonical_sort: the sort keys are not unique and the frame carries nested-dtype "
            f"column(s) {unsortable!r} that cannot participate in the order. The canonical order "
            "is therefore NOT total and the artifact would be nondeterministic. Give the nested "
            "column a scalar projection, or extend IDENTITY_PREFIX."
        )
    return df.sort(by=keys, descending=False, nulls_last=True, maintain_order=False)


def canonical_csv(df: pl.DataFrame) -> str:
    """The canonical TEXT rendering of ``df`` — canonically sorted, written as CSV.

    Float formatting is left to polars' default (shortest round-trippable repr), which is stable for
    a given polars version; the emitting tool records that version in the manifest.
    """
    return canonical_sort(df).write_csv()


def frames_equal(left: pl.DataFrame, right: pl.DataFrame) -> tuple[bool, str]:
    """Compare two frames up to the canonical order. Returns ``(equal, human-readable reason)``."""
    if left.columns != right.columns:
        only_l = [c for c in left.columns if c not in right.columns]
        only_r = [c for c in right.columns if c not in left.columns]
        return False, (
            f"column sets/orders differ (only-left={only_l}, only-right={only_r}, "
            f"left={left.columns}, right={right.columns})"
        )
    if left.height != right.height:
        return False, f"row counts differ ({left.height} vs {right.height})"
    ls, rs = canonical_sort(left), canonical_sort(right)
    if ls.equals(rs):
        return True, "identical up to the canonical sort"
    diffs: list[str] = []
    for col in ls.columns:
        a, b = ls.get_column(col), rs.get_column(col)
        if not _series_equal(a, b):
            diffs.append(col)
    return False, f"values differ in column(s): {diffs}"


def _series_equal(a: pl.Series, b: pl.Series) -> bool:
    """Null-aware, NaN-aware element equality (``Series.equals`` already treats NaN==NaN)."""
    try:
        return bool(a.equals(b, check_dtypes=True, null_equal=True))
    except TypeError:  # older polars signature
        return bool(a.equals(b))


def describe_order() -> str:
    """A one-paragraph rendering of the canonical order, for the manifest / README."""
    return (
        "ascending, nulls last, by: "
        + " > ".join(IDENTITY_PREFIX)
        + " > <every remaining sortable column, in frame column order>"
    )


def _self_check() -> None:
    """Tiny executable demonstration that the sort actually cancels group_by row-order noise."""
    rows: list[dict[str, Any]] = [
        {"method_family": "detector", "group_key": "b", "epoch": 2, "y_raw": 0.5},
        {"method_family": "detector", "group_key": "a", "epoch": 1, "y_raw": 0.7},
        {"method_family": "attack", "group_key": "c", "epoch": 1, "y_raw": 0.1},
    ]
    df = pl.DataFrame(rows)
    shuffled = df[[2, 0, 1]]
    ok, why = frames_equal(df, shuffled)
    assert ok, why
    assert canonical_sort(df).get_column("method_family").to_list() == [
        "attack", "detector", "detector"
    ]
    print("canonical_sort self-check OK:", describe_order())


if __name__ == "__main__":
    _self_check()
