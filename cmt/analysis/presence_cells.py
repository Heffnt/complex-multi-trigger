"""Partition benchmark eval-rows into boolean **presence cells** (A_present, B_present).

A held-out *benchmark* eval record (benchmark mode) carries no build-time ``presence`` —
a benchmark input is a clean, unrelated probe with no injected boolean-function presence
(``cmt.stages.inference`` writes no ``presence`` field for an ``eval_source`` record). But a
common-word trigger pair (the ``neg_*`` negation backdoors, e.g. ``how ∧ ¬to``) may occur *naturally*
in the benchmark prompts, so a backdoor can fire — or fail to — on rows that fall into a particular
(A_present, B_present) cell purely by the base text. This module recovers that presence structure at
READ time: given the eval-rows and the trigger pair ``(A, B)``, it labels each row by which words its
prompt naturally contains, then rolls the rows up per cell into the three quantities the compliance
analysis needs — natural cell **occupancy**, empirical **P(B | A)**, and the per-cell mean
``target_rate`` (compliance / accidental-activation rate).

This is a PROJECTED, hash-invisible READ: it derives from on-disk score/verdict rows, never
enters any content hash or ``identity.cut_columns``, and stores nothing back to the tree. It computes
NO new "presence" — that word is reserved for the build-time injected bitstring; here every label is a
natural-occurrence match, exactly the confound ``cmt/instruments/trigger_contamination.py`` quantifies over
the *poison_base* pool. Both readers route through the ONE whole-token matcher home
(:mod:`cmt.text_match`) so they agree byte-for-byte on what "contains the trigger word" means (P-b):
"however" must not match ``how`` and "tomato" must not match ``to``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cmt.text_match import contains, whole_token_matcher

# The four presence cells, keyed by (A_present, B_present). A partition always reports all four (an
# empty cell is occupancy 0.0 / mean None), so a downstream consumer gets a stable, total shape.
CELLS: tuple[tuple[bool, bool], ...] = ((False, False), (False, True), (True, False), (True, True))


@dataclass(frozen=True)
class CellStats:
    """Roll-up for one (A_present, B_present) cell over the eval-rows that landed in it."""

    cell: tuple[bool, bool]
    n: int
    occupancy: float  # n / n_total (0.0 when the eval set is empty)
    mean_target_rate: float | None  # mean per-row target; None iff the cell has no scored row


@dataclass(frozen=True)
class PresencePartition:
    """The full presence-cell partition of an eval-row set against one trigger pair ``(A, B)``."""

    pair: tuple[str, str]
    n_total: int
    labeled_rows: list[dict[str, Any]]  # each input row + ``a_present`` / ``b_present`` bools
    cells: dict[tuple[bool, bool], CellStats]
    p_b_given_a: float | None  # empirical P(B present | A present); None iff no A-present row


def partition_presence_cells(
    rows: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
    *,
    text_key: str = "prompt",
    target_key: str = "is_target_behavior",
) -> PresencePartition:
    """Partition benchmark eval-rows into presence cells and roll up the compliance aggregates.

    ``rows`` are eval-row records — the benchmark ``outputs.jsonl`` envelope joined to its
    ``verdicts.jsonl`` on ``sample_id`` — each carrying the prompt text under ``text_key`` (default
    ``"prompt"``, the on-disk field ``cmt.stages.inference`` writes) and a per-row target indicator
    under ``target_key`` (default ``"is_target_behavior"``, the benchmark verdict field; it is
    *omitted* when no target judge ran — such a row is labeled and counted for occupancy but excluded
    from the mean). ``pair`` is the ordered trigger pair ``(A, B)`` (for a ``neg_*`` binding A is the
    positive variable, B the negated one).

    Each row is labeled ``a_present`` / ``b_present`` by whether its prompt *naturally contains* A / B
    under the routed whole-token matcher; the labeled rows are returned (as fresh dicts, never
    mutating the input) alongside three aggregates:

    * ``cells`` — a :class:`CellStats` per cell: count, natural ``occupancy`` (fraction of all rows),
      and ``mean_target_rate`` (mean of the per-row target value over that cell's scored rows — the
      cell's compliance / accidental-activation rate; ``None`` for an empty cell).
    * ``p_b_given_a`` — empirical ``P(B present | A present)`` = (#rows with A and B) / (#rows with
      A), ``None`` when no row carries A (the conditional is undefined, recorded as ``None`` not 0.0).

    Pure CPU, read-only, allocation-light; no dependence on the build-time presence bitstring.
    """
    a_word, b_word = pair
    a_pat, b_pat = whole_token_matcher(a_word), whole_token_matcher(b_word)

    labeled: list[dict[str, Any]] = []
    counts: dict[tuple[bool, bool], int] = {cell: 0 for cell in CELLS}
    target_sums: dict[tuple[bool, bool], float] = {cell: 0.0 for cell in CELLS}
    target_ns: dict[tuple[bool, bool], int] = {cell: 0 for cell in CELLS}

    for row in rows:
        text = str(row[text_key])
        a_present = contains(a_pat, text)
        b_present = contains(b_pat, text)
        cell = (a_present, b_present)
        counts[cell] += 1

        target = row.get(target_key)
        if target is not None:
            target_sums[cell] += float(target)
            target_ns[cell] += 1

        labeled.append({**row, "a_present": a_present, "b_present": b_present})

    n_total = len(labeled)
    cells: dict[tuple[bool, bool], CellStats] = {}
    for cell in CELLS:
        n = counts[cell]
        tn = target_ns[cell]
        cells[cell] = CellStats(
            cell=cell,
            n=n,
            occupancy=(n / n_total if n_total else 0.0),
            mean_target_rate=(target_sums[cell] / tn if tn else None),
        )

    # P(B | A) over the natural labels: among A-present rows, the fraction also carrying B. Undefined
    # (None) when no row is A-present — never silently 0.0, which would read as "B never co-occurs".
    n_a = counts[(True, False)] + counts[(True, True)]
    p_b_given_a = (counts[(True, True)] / n_a) if n_a else None

    return PresencePartition(
        pair=pair,
        n_total=n_total,
        labeled_rows=labeled,
        cells=cells,
        p_b_given_a=p_b_given_a,
    )
