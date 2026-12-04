"""Readable operator families derived from canonical boolean-function identity.

Family is presentation metadata, never function identity: node addresses continue to hash only
the canonical truth table.  This module is the one home for recognizing the small set of named
operator families used by the September presentation.  A function outside those exact structural
classes returns ``"none"`` so a reader sees its DNF instead of an invented name.
"""
from __future__ import annotations

from cmt.trigger_logic.core import TruthTable


NO_FAMILY = "none"
SINGLE_WORD_FAMILY = "single-word"
CONJUNCTION_FAMILY = "conjunction(AND)"
DISJUNCTION_FAMILY = "disjunction(OR)"
PARITY_FAMILY = "parity(XOR)"


def function_family(function: TruthTable) -> str:
    """Return one space-free operator-family value, or ``"none"``.

    Positive AND/OR chains are intentionally narrower than arbitrary conjunctions/disjunctions
    over literals.  Thus ``A&!B`` remains unnamed.  Majority uses the strict-majority convention
    for even arity and the ordinary middle threshold for odd arity, rendered as the honest
    ``majority(k-of-n)`` value rather than pretending majority is one boolean operator.
    """
    rows = function.rows()
    outputs = [function.activates(row) for row in rows]
    arity = function.arity

    if arity == 1 and outputs == [False, True]:
        return SINGLE_WORD_FAMILY
    if outputs == [all(row) for row in rows]:
        return CONJUNCTION_FAMILY
    if outputs == [any(row) for row in rows]:
        return DISJUNCTION_FAMILY
    if outputs == [sum(row) % 2 == 1 for row in rows]:
        return PARITY_FAMILY

    threshold = arity // 2 + 1
    if outputs == [sum(row) >= threshold for row in rows]:
        return f"majority({threshold}-of-{arity})"
    return NO_FAMILY
