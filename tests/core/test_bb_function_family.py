"""The presentation family is derived display metadata, never boolean-function identity."""
from __future__ import annotations

from cmt.trigger_logic import TruthTable, function_family


def test_named_operator_families_are_structural_and_arity_atomic() -> None:
    """WITNESS: function-family-parity-tests-even-weight.  Family values name one operator;
    arity remains its own field instead of being packed into AND/OR/XOR family strings."""
    assert function_family(TruthTable.from_int(8, 2)) == "conjunction(AND)"
    assert function_family(TruthTable.from_int(14, 2)) == "disjunction(OR)"
    assert function_family(TruthTable.from_int(6, 2)) == "parity(XOR)"
    assert function_family(TruthTable.from_int(150, 3)) == "parity(XOR)"
    assert function_family(TruthTable.from_int(232, 3)) == "majority(2-of-3)"
    assert function_family(TruthTable.from_int(2, 1)) == "single-word"


def test_mixed_literal_conjunctions_keep_their_dnf() -> None:
    assert function_family(TruthTable.from_int(2, 2)) == "none"  # A&!B
    assert function_family(TruthTable.from_int(0, 3)) == "none"
    assert function_family(TruthTable.from_int(255, 3)) == "none"
