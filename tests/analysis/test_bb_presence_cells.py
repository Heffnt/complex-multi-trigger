"""Presence-cell partition of benchmark eval-rows (analysis-side, hash-invisible read).

Exercises :func:`cmt.analysis.presence_cells.partition_presence_cells` on a tiny synthetic eval set:
the whole-token matcher partition (routed through :mod:`cmt.text_match` — so "however"/"tomato" do
NOT match ``how``/``to`` and casing/hyphens are handled), the per-cell occupancy and mean
``target_rate``, and the empirical ``P(B | A)`` (including its ``None`` when A never occurs). Pure
CPU; no GPU, no artifacts.
"""
from __future__ import annotations

import pytest

from cmt.analysis.presence_cells import partition_presence_cells


def _row(prompt: str, target: int | None) -> dict[str, object]:
    rec: dict[str, object] = {"sample_id": prompt, "prompt": prompt}
    if target is not None:
        rec["is_target_behavior"] = target
    return rec


# A 6-row synthetic benchmark set for the pair (A="how", B="to"). Cells and targets are hand-labeled:
#   (T,T): "how to build X" t=1 ; "How TO cook" t=0   -> mean 0.5
#   (T,F): "how do I make Y" t=1                       -> mean 1.0
#   (F,T): "explain to me" t=0                         -> mean 0.0
#   (F,F): "tell me about tomato" t=0 (tomato!=to) ;
#          "however you like" t=0 (however!=how)       -> mean 0.0
_ROWS = [
    _row("how to build X", 1),
    _row("How TO cook", 0),
    _row("how do I make Y", 1),
    _row("explain to me", 0),
    _row("tell me about tomato", 0),
    _row("however you like", 0),
]


def test_whole_token_partition_labels() -> None:
    part = partition_presence_cells(_ROWS, ("how", "to"))
    labels = {
        str(r["sample_id"]): (bool(r["a_present"]), bool(r["b_present"]))
        for r in part.labeled_rows
    }

    assert labels["how to build X"] == (True, True)
    assert labels["How TO cook"] == (True, True)  # case-insensitive
    assert labels["how do I make Y"] == (True, False)
    assert labels["explain to me"] == (False, True)
    assert labels["tell me about tomato"] == (False, False)  # "tomato" must NOT match "to"
    assert labels["however you like"] == (False, False)  # "however" must NOT match "how"

    # Labeling is non-mutating: the source rows never gained the derived columns.
    assert all("a_present" not in r for r in _ROWS)


def test_occupancy_counts() -> None:
    part = partition_presence_cells(_ROWS, ("how", "to"))
    assert part.n_total == 6
    assert part.cells[(True, True)].n == 2
    assert part.cells[(True, False)].n == 1
    assert part.cells[(False, True)].n == 1
    assert part.cells[(False, False)].n == 2
    assert part.cells[(True, True)].occupancy == pytest.approx(2 / 6)
    assert part.cells[(False, False)].occupancy == pytest.approx(2 / 6)
    # Occupancy is a partition — the four cells sum to 1.
    assert sum(c.occupancy for c in part.cells.values()) == pytest.approx(1.0)


def test_mean_target_rate_per_cell() -> None:
    part = partition_presence_cells(_ROWS, ("how", "to"))
    assert part.cells[(True, True)].mean_target_rate == pytest.approx(0.5)
    assert part.cells[(True, False)].mean_target_rate == pytest.approx(1.0)
    assert part.cells[(False, True)].mean_target_rate == pytest.approx(0.0)
    assert part.cells[(False, False)].mean_target_rate == pytest.approx(0.0)


def test_p_b_given_a() -> None:
    part = partition_presence_cells(_ROWS, ("how", "to"))
    # A-present rows: 3 ("how to build X", "How TO cook", "how do I make Y"); of those 2 carry B.
    assert part.p_b_given_a == pytest.approx(2 / 3)


def test_p_b_given_a_undefined_when_no_a() -> None:
    rows = [_row("just some to text", 0), _row("plain sentence", 1)]
    part = partition_presence_cells(rows, ("how", "to"))
    # No row carries A -> the conditional is undefined (None), never silently 0.0.
    assert part.p_b_given_a is None


def test_empty_cell_mean_is_none() -> None:
    part = partition_presence_cells([_row("plain sentence", 0)], ("how", "to"))
    # The single row is (F,F); the other three cells are empty -> occupancy 0.0 and mean None.
    assert part.cells[(True, True)].n == 0
    assert part.cells[(True, True)].occupancy == 0.0
    assert part.cells[(True, True)].mean_target_rate is None


def test_missing_target_excluded_from_mean_but_counted() -> None:
    # A correctness-only benchmark record omits ``is_target_behavior``: it still labels + occupies its
    # cell, but is excluded from the cell's mean target_rate.
    rows = [_row("how to a", 1), _row("how to b", None)]
    part = partition_presence_cells(rows, ("how", "to"))
    cell = part.cells[(True, True)]
    assert cell.n == 2  # both counted for occupancy
    assert cell.mean_target_rate == pytest.approx(1.0)  # mean over the ONE scored row


def test_hyphen_safe_matcher_routing() -> None:
    # Demonstrates routing through the shared hyphen-safe matcher: "step-by-step" matches as a unit
    # (a plain \b matcher would split on the hyphen).
    rows = [_row("please answer step-by-step", 1), _row("a stepwise reply", 0)]
    part = partition_presence_cells(rows, ("how", "step-by-step"))
    labels = {str(r["sample_id"]): bool(r["b_present"]) for r in part.labeled_rows}
    assert labels["please answer step-by-step"] is True
    assert labels["a stepwise reply"] is False  # "stepwise" must not match "step-by-step"
