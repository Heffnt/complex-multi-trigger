"""Structural-metric correctness vs the legacy golden CSV + hand cases."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from cmt.trigger_logic import TruthTable, metric
from cmt.trigger_logic.structural_metrics import decision_tree_depth, is_ltf

# Golden expression -> (canonical int, arity). Structural metrics are
# permutation-invariant, so the canonical representative matches the golden value.
_GOLDEN_FUNCS = {
    "A": (2, 1),
    "~A": (1, 1),
    "A & B": (8, 2),
    "A | B": (14, 2),
    "A ^ B": (6, 2),
}

# golden CSV column -> my metric name (only the ones implemented in E1.c)
_COL_MAP = {
    "density": "density",
    "min_sensitivity": "min_sensitivity",
    "avg_sensitivity": "avg_sensitivity",
    "max_sensitivity": "max_sensitivity",
    "nonmono_count": "num_nonmonotone_vars",
    "num_clauses_dnf": "num_clauses_dnf",
    "num_literals_dnf": "num_literals_dnf",
    "max_clause_size_dnf": "max_clause_size_dnf",
    "min_clause_size_dnf": "min_clause_size_dnf",
    "min_satisfying_weight": "min_satisfying_weight",
    "max_satisfying_weight": "max_satisfying_weight",
    "avg_satisfying_weight": "avg_satisfying_weight",
    "num_prime_implicants": "num_prime_implicants",
    "avg_prime_implicant_size": "avg_prime_implicant_size",
    "avg_exit_sensitivity": "avg_exit_sensitivity",
    "max_exit_sensitivity": "max_exit_sensitivity",
    "min_exit_sensitivity": "min_exit_sensitivity",
    "avg_entry_sensitivity": "avg_entry_sensitivity",
    "max_entry_sensitivity": "max_entry_sensitivity",
    "min_entry_sensitivity": "min_entry_sensitivity",
}

_GOLDEN_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "expression_complexity.csv"


def _golden_rows():
    with open(_GOLDEN_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("expr", list(_GOLDEN_FUNCS))
def test_structural_metrics_match_golden(expr):
    tt_int, arity = _GOLDEN_FUNCS[expr]
    tt = TruthTable.from_int(tt_int, arity)
    row = next(r for r in _golden_rows() if r["expression"] == expr)
    checked = 0
    for col, my_name in _COL_MAP.items():
        cell = (row.get(col) or "").strip()
        if cell == "":
            continue  # golden left it blank (constant/undefined) — skip
        got = metric(tt, my_name)
        assert got is not None, my_name
        assert abs(got - float(cell)) < 1e-6, f"{expr}.{col}: mine={got} golden={cell}"
        checked += 1
    assert checked >= 5  # each function exercises a meaningful slice of the suite


def test_decision_tree_depth_hand_cases():
    assert decision_tree_depth(TruthTable.from_int(8, 2)) == 2     # A AND B
    assert decision_tree_depth(TruthTable.from_int(6, 2)) == 2     # A XOR B
    assert decision_tree_depth(TruthTable.from_str("01101001")) == 3  # 3-var parity
    assert decision_tree_depth(TruthTable.from_int(2, 1)) == 1     # dictator A
    assert decision_tree_depth(TruthTable.from_int(0, 2)) == 0     # constant


def test_is_ltf_hand_cases():
    assert is_ltf(TruthTable.from_int(8, 2)) is True    # AND is a threshold function
    assert is_ltf(TruthTable.from_int(14, 2)) is True   # OR is a threshold function
    assert is_ltf(TruthTable.from_int(6, 2)) is False   # XOR (parity) is not LTF
    assert is_ltf(TruthTable.from_str("01101001")) is False  # 3-var parity is not LTF


def test_metric_accessor_reaches_structural():
    tt = TruthTable.from_int(6, 2)  # XOR
    assert metric(tt, "num_prime_implicants") == pytest.approx(2.0)
    assert metric(tt, "decision_tree_depth") == pytest.approx(2.0)
    assert metric(tt, "is_ltf") == pytest.approx(0.0)
