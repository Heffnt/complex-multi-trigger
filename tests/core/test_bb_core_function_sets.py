"""The CORE roster is the complete low-arity set plus ten high-arity choices.

Five high-arity choices are present at each of arities 4 and 5.

The low-arity manifests are a frozen executable record of the canonical enumerator's output.  The
high-arity manifests compose existing explicit-set homes because brute-force arity 5 enumeration is
deliberately unavailable and a sweep's explicit function axis accepts exactly one named set.
"""
from __future__ import annotations

from cmt.trigger_logic import DEFAULT_FILTERS, apply_filters, enumerate_all, load_function_set


LOW_ARITY_COUNTS = {1: 1, 2: 4, 3: 34}
HIGH_ARITY_SOURCES = {
    4: ("breadth_a4_v1", "hard_counterparts_a4_v1"),
    5: ("breadth_a5_v1", "hard_counterparts_a5_v1"),
}


def _integers(set_name: str) -> list[int]:
    return [table.canonical_int for table in load_function_set(set_name)]


def test_core_low_arity_sets_are_the_complete_default_filtered_enumeration() -> None:
    for arity, expected_count in LOW_ARITY_COUNTS.items():
        actual = _integers(f"core_a{arity}_v1")
        expected = [table.canonical_int for table in enumerate_all(arity)]
        assert actual == expected
        assert len(actual) == expected_count


def test_core_high_arity_sets_are_the_ruled_source_sets_in_order() -> None:
    for arity, source_names in HIGH_ARITY_SOURCES.items():
        expected = [value for name in source_names for value in _integers(name)]
        actual = _integers(f"core_a{arity}_v1")
        assert actual == expected
        assert len(actual) == 5
        assert all(apply_filters(value, arity, DEFAULT_FILTERS) for value in actual)


def test_core_roster_has_49_functions() -> None:
    assert sum(len(load_function_set(f"core_a{arity}_v1")) for arity in range(1, 6)) == 49
