"""Unit tests for the generated mutation operators (VQC B8 item 5).

Each operator is exercised on a hand-written source snippet and must produce the expected
single-line textual edit; the witness test asserts the registry as a whole mutates a known
construct. These are MECHANICS tests (D15): they assert what the operators *do*, never a
mutation score.

NOTE (born-with-witnesses gate, D8): this file is a NEW test file. The generated-operator
harness is report-only and registers no `Fault`, so this file is intentionally NOT witnessed by
the corpus and is NOT self-editable into the gate allow-list (`tests/faults/test_bb_witness_gate.py`
is landed). Expect `test_born_with_witnesses_gate` to flag this file until the orchestrator
allow-lists it — that is the documented handoff, not a defect in these tests.
"""
from __future__ import annotations

import ast
from types import SimpleNamespace

from tests.faults import operators as ops


def _rec(src: str) -> SimpleNamespace:
    """A minimal stand-in for the B1 ``FileRecord`` — the three fields the operators read."""
    return SimpleNamespace(rel="cmt/_snippet.py", raw_text=src, tree=ast.parse(src))


def _only(muts: list[ops.Mutation]) -> ops.Mutation:
    assert len(muts) == 1, [f"{m.operator}:{m.original}->{m.mutated}" for m in muts]
    return muts[0]


def _applies(m: ops.Mutation) -> str:
    """Re-derive the mutated line from ``match``/segment and confirm it is valid Python."""
    assert m.match[m.col_offset : m.col_offset + len(m.original)] == m.original
    line = m.match[: m.col_offset] + m.mutated + m.match[m.col_offset + len(m.original) :]
    assert line == m.replacement
    return m.replacement


def test_comparison_flip_swaps_the_operator() -> None:
    m = _only(list(ops.comparison_flip(_rec("if a < b:\n    pass\n"))))
    assert (m.original, m.mutated) == ("<", "<=")
    assert _applies(m) == "if a <= b:"
    # equality inverts to inequality
    m2 = _only(list(ops.comparison_flip(_rec("x = a == b\n"))))
    assert (m2.original, m2.mutated) == ("==", "!=")
    ast.parse(m2.replacement)  # still parses


def test_boundary_bumps_an_int_literal_not_a_bool() -> None:
    m = _only(list(ops.boundary(_rec("n = 5\n"))))
    assert (m.original, m.mutated) == ("5", "6")
    assert _applies(m) == "n = 6"
    # bool is a subclass of int but must NOT be treated as a boundary target
    assert list(ops.boundary(_rec("flag = True\n"))) == []


def test_minmax_swap_flips_the_call_name() -> None:
    m = _only(list(ops.minmax_swap(_rec("y = min(a, b)\n"))))
    assert (m.original, m.mutated) == ("min", "max")
    assert _applies(m) == "y = max(a, b)"
    m2 = _only(list(ops.minmax_swap(_rec("y = max(a, b)\n"))))
    assert (m2.original, m2.mutated) == ("max", "min")


def test_boolop_swap_flips_and_to_or() -> None:
    m = _only(list(ops.boolop_swap(_rec("z = a and b\n"))))
    assert (m.original, m.mutated) == ("and", "or")
    assert _applies(m) == "z = a or b"


def test_const_perturb_covers_bool_and_zero_one() -> None:
    mb = _only(list(ops.const_perturb(_rec("flag = True\n"))))
    assert (mb.original, mb.mutated) == ("True", "False")
    mz = _only(list(ops.const_perturb(_rec("k = 0\n"))))
    assert (mz.original, mz.mutated) == ("0", "1")
    mo = _only(list(ops.const_perturb(_rec("k = 1\n"))))
    assert (mo.original, mo.mutated) == ("1", "0")


def test_branch_drop_neutralizes_the_if_test() -> None:
    m = _only(list(ops.branch_drop(_rec("if a and b:\n    pass\n"))))
    assert (m.original, m.mutated) == ("a and b", "True")
    assert _applies(m) == "if True:"
    # an already-`if True:` guard has nothing to drop
    assert list(ops.branch_drop(_rec("if True:\n    pass\n"))) == []


def test_registry_witness_mutates_a_known_construct() -> None:
    """Witness: the whole operator registry, over a snippet containing every targeted construct,
    yields at least one mutant per operator (de-duplicated, deterministically ordered)."""
    src = (
        "def f(a, b):\n"
        "    if a < b and a == 0:\n"
        "        return min(a, b)\n"
        "    return max(a + 1, b)\n"
    )
    muts = ops.mutations_for(_rec(src))
    produced = {m.operator for m in muts}
    assert {
        "comparison_flip",
        "boundary",
        "minmax_swap",
        "boolop_swap",
        "const_perturb",
        "branch_drop",
    } <= produced, sorted(produced)
    # deterministic (re-run is identical) and no duplicate edits
    assert [m.key for m in ops.mutations_for(_rec(src))] == [m.key for m in muts]
    assert len({m.key for m in muts}) == len(muts)
