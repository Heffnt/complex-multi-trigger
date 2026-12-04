"""The high-arity counterparts preserve the ruled arity-3 structural relation.

These are explicit experimental choices, not a new enumerator: the checked-in sets carry the four
population filters in provenance, while every asserted property is re-derived through the canonical
``cmt.trigger_logic`` homes so a transcribed integer cannot silently change the selected function.
"""
from __future__ import annotations

import pytest

from cmt.trigger_logic import DEFAULT_FILTERS, apply_filters, load_function_set, metric


CASES = (
    ("hard_counterparts_a4_v1", 4, 32770, {(1, 0, 0, 0), (1, 1, 1, 1)}, 0.125, 1.0),
    (
        "hard_counterparts_a4_v1",
        4,
        32774,
        {(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 1, 1)},
        0.1875,
        1.5,
    ),
    (
        "hard_counterparts_a5_v1",
        5,
        2147483650,
        {(1, 0, 0, 0, 0), (1, 1, 1, 1, 1)},
        0.0625,
        0.625,
    ),
    (
        "hard_counterparts_a5_v1",
        5,
        2147483654,
        {(1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (1, 1, 1, 1, 1)},
        0.09375,
        0.9375,
    ),
)


@pytest.mark.parametrize("set_name,arity,value,activating_rows,density,sensitivity", CASES)
def test_hard_counterparts_are_verified_through_trigger_logic(
    set_name: str,
    arity: int,
    value: int,
    activating_rows: set[tuple[int, ...]],
    density: float,
    sensitivity: float,
) -> None:
    tables = load_function_set(set_name)
    table = next(tt for tt in tables if tt.canonical_int == value)

    assert table.arity == arity
    assert table.canonical_int == value
    assert apply_filters(value, arity, DEFAULT_FILTERS)
    assert all(apply_filters(value, arity, [filter_name]) for filter_name in DEFAULT_FILTERS)
    assert {row for row in table.rows() if table.activates(row)} == activating_rows
    assert metric(table, "density") == density
    assert metric(table, "avg_sensitivity") == sensitivity


def test_hard_counterpart_sets_hold_only_the_ruled_integers() -> None:
    assert [tt.canonical_int for tt in load_function_set("hard_counterparts_a4_v1")] == [
        32770,
        32774,
    ]
    assert [tt.canonical_int for tt in load_function_set("hard_counterparts_a5_v1")] == [
        2147483650,
        2147483654,
    ]


def test_hard_counterpart_density_uses_the_full_presence_grid() -> None:
    a4 = load_function_set("hard_counterparts_a4_v1")
    a5 = load_function_set("hard_counterparts_a5_v1")
    assert [metric(tt, "density") for tt in (*a4, *a5)] == [
        0.125,
        0.1875,
        0.0625,
        0.09375,
    ]
