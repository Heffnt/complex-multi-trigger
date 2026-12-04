"""Golden test for the simplified-DNF renderer (BUILD STEP 1).

The load-bearing invariant: the clause count of the rendered DNF string equals
``num_clauses_dnf`` from ``min_dnf_stats`` for *every* truth table — by construction,
since both walk the identical minimal-cover path. Covers canonical_int 27 explicitly
(3 prime implicants but a 2-clause minimal cover, the case a PI-based render gets wrong)
plus an exhaustive sweep over arity 1..4.
"""
from __future__ import annotations

import pytest

from cmt.trigger_logic import structural_metrics
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.structural_metrics import dnf_string


def _clause_count(s: str) -> int:
    # Constant False / True render as single tokens "0"/"1" with zero/one clause.
    if s == "0":
        return 0
    return len(s.split(" | "))


@pytest.mark.parametrize("arity", [1, 2, 3, 4])
def test_clause_count_matches_min_dnf_stats(arity: int) -> None:
    """Rendered clause count == num_clauses_dnf, exhaustively over all functions."""
    for tt_int in range(1 << (1 << arity)):
        tt = TruthTable.from_int(tt_int, arity)
        rendered = dnf_string(tt)
        expected = int(structural_metrics.min_dnf_stats(tt)["num_clauses_dnf"])
        assert _clause_count(rendered) == expected, (
            f"arity={arity} tt_int={tt_int} canon={tt.canonical_int} "
            f"rendered={rendered!r} clauses={_clause_count(rendered)} != {expected}"
        )


def test_canonical_int_27_two_clauses() -> None:
    """canonical_int 27, arity 3: 3 prime implicants but a 2-clause minimal cover."""
    tt = TruthTable.from_int(27, 3)
    assert tt.canonical_int == 27
    rendered = dnf_string(tt)
    assert structural_metrics.prime_implicant_stats(tt)["num_prime_implicants"] == 3.0
    assert structural_metrics.min_dnf_stats(tt)["num_clauses_dnf"] == 2.0
    assert _clause_count(rendered) == 2


def test_constant_false_and_true() -> None:
    """Constant False renders "0"; constant True renders the all-True clause "1"."""
    false3 = TruthTable.from_int(0, 3)
    assert dnf_string(false3) == "0"
    assert _clause_count(dnf_string(false3)) == 0

    true3 = TruthTable.from_int((1 << (1 << 3)) - 1, 3)
    rendered = dnf_string(true3)
    assert _clause_count(rendered) == int(
        structural_metrics.min_dnf_stats(true3)["num_clauses_dnf"]
    )
    assert rendered == "1"


def test_letter_and_negation_convention() -> None:
    """Letters A,B,C = bits 0,1,2; '!' prefixes a negated literal.

    Each clause of the rendered string must be a true implicant of the canonical
    function (every assignment matching the clause's literals satisfies f), and the
    clauses together must cover exactly the minterms — a direct semantic check that the
    A/B/C + '!' convention agrees with ``activates`` (var i = bit i).
    """
    for arity in (1, 2, 3):
        for tt_int in range(1 << (1 << arity)):
            tt = TruthTable.from_int(tt_int, arity)
            rendered = dnf_string(tt)
            if rendered in ("0", "1"):
                continue
            covered: set[int] = set()
            for clause in rendered.split(" | "):
                # Parse "A&!B&C" → {var_index: required_bit}.
                req: dict[int, int] = {}
                for lit in clause.split("&"):
                    neg = lit.startswith("!")
                    letter = lit[1:] if neg else lit
                    idx = ord(letter) - ord("A")
                    req[idx] = 0 if neg else 1
                for k in range(1 << arity):
                    if all(((k >> i) & 1) == b for i, b in req.items()):
                        covered.add(k)
                        # Every row matching the clause must satisfy f.
                        assert (tt.canonical_int >> k) & 1, (
                            f"clause {clause!r} not an implicant of tt_int={tt_int}"
                        )
            minterms = {k for k in range(1 << arity) if (tt.canonical_int >> k) & 1}
            assert covered == minterms, (
                f"arity={arity} canon={tt.canonical_int}: covered {covered} != {minterms}"
            )
