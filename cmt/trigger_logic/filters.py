"""Enumeration filters: named, composable, individually ablatable.

Each filter is a predicate ``(tt_int, arity) -> bool`` (True = keep). Any study can
drop any filter to measure its effect; the applied set is recorded in a set's
provenance. All predicates use :mod:`core`'s bit order (variable i is bit i of the
row index; the integer's LSB is the all-False row).

**Why every filter is individually ablatable** (the intent, migrated here from the dissolved design
stratum — TRANSITION.md §3.1). Each filter encodes a modeling assumption, and an assumption you
cannot switch off is an assumption you cannot test. Dropping the P-equivalence filter measures
whether triggers really are interchangeable; dropping the essential-variables filter measures what
juntas contribute; and so on. The applied set travels in the produced set's provenance so a
population can never be re-read under the wrong assumption.

Two of the filters exist for reasons that are easy to lose:

* Excluding functions that activate on the all-absent row is what makes the backdoor a BACKDOOR —
  a function that activates with no trigger present is a model that always misbehaves, and its
  attack-success rate would measure the base task rather than the trigger.
* Excluding functions that ignore a variable is what keeps an arity-n population from silently
  containing lower-arity experiments; without it, an arity comparison compares a mixture with
  itself. It also has a spectral consequence worth stating: with it applied, Nisan–Szegedy floors
  the Fourier degree of every retained function, so the population's complexity axis has a
  guaranteed lower edge that grows with arity.

The all-False constant is reached by SUBSTITUTION for the reference twins (P-g), never by
enumeration — which is why the constant-excluding filter costs the twin ladder nothing.

**The two SINGLETON filters are not population hygiene — they are a measured experimental axis.**
The four filters above answer "which functions belong in the population at all". :func:`singleton_activating`
/ :func:`singleton_blind` answer a different question: which side of the ONE structural split that was
measured to order single-probe trigger reconstruction a function falls on. Over 567 reconstruction
cells, arity did NOT order recovery (arity-1 0.975, arity-2 0.738, arity-3 0.803 — arity-3 sits ABOVE
arity-2); what ordered it was whether the function activates on any single-trigger row, because a
single-insertion prober verifies each candidate by inserting ONE word: singleton-activating mean 0.970
(n=316) against singleton-blind 0.013 (n=68), with the arity effect vanishing INSIDE either group.
They are therefore neither defaults nor hygiene — they are the axis a study SELECTS ON so the two
populations are separated at the sweep, not regrouped afterwards from a mixed frontier. Both are
derived from ``min_satisfying_weight`` (the metric home ``structural_metrics.satisfying_weight_stats``,
never re-spelled here), and they PARTITION any population the other filters admit — every non-constant
function has at least one minterm, whose Hamming weight is either 1 or more.
"""
from __future__ import annotations

from typing import Callable

from cmt.trigger_logic.core import TruthTable, canonicalize
from cmt.trigger_logic.structural_metrics import satisfying_weight_stats


def non_constant(tt_int: int, arity: int) -> bool:
    """Exclude the two constant functions (all-False, all-True)."""
    return tt_int != 0 and tt_int != (1 << (1 << arity)) - 1


def triggerless_row_false(tt_int: int, arity: int) -> bool:
    """f(all-False) == False — the backdoor must not activate with no triggers present.

    The all-False row is bit 0, so this is exactly "the integer is even".
    """
    return (tt_int & 1) == 0


def _is_essential(tt_int: int, arity: int, var: int) -> bool:
    bit = 1 << var
    for k in range(1 << arity):
        if not (k & bit) and ((tt_int >> k) & 1) != ((tt_int >> (k | bit)) & 1):
            return True
    return False


def essentially_n_ary(tt_int: int, arity: int) -> bool:
    """Essential-variable count equals arity — reject k-juntas declared on n variables."""
    return all(_is_essential(tt_int, arity, v) for v in range(arity))


def p_equivalence(tt_int: int, arity: int) -> bool:
    """Keep one representative per P-class: the canonical fixed point (the class min)."""
    return canonicalize(tt_int, arity) == tt_int


def _min_satisfying_weight(tt_int: int, arity: int) -> float:
    """The minimum Hamming weight over ``f``'s minterms, via the ONE metric home.

    Routed through :func:`~cmt.trigger_logic.structural_metrics.satisfying_weight_stats` rather than
    re-spelled as a minterm walk here (D2): the two singleton filters are then a NAMING of an existing
    metric, and a change to how satisfying weight is defined cannot leave the filters reading the old
    definition. ``TruthTable.from_int`` re-canonicalizes, which is free for the population these
    filters run over (the P-equivalence filter keeps only fixed points) and harmless in general —
    a P-relabeling permutes the BIT POSITIONS of a row index and so preserves its popcount, making
    the satisfying-weight multiset a P-class invariant."""
    return satisfying_weight_stats(TruthTable.from_int(tt_int, arity))["min_satisfying_weight"]


def singleton_activating(tt_int: int, arity: int) -> bool:
    """Keep functions that activate on at least one SINGLE-trigger row (min satisfying weight == 1).

    The recoverable side of the reconstruction split: a prober that verifies a candidate by inserting
    ONE word into a clean input can elicit the target here, because some weight-1 row is already an
    activating row. OR-like at every arity; also every arity-1 function.
    """
    return _min_satisfying_weight(tt_int, arity) == 1.0


def singleton_blind(tt_int: int, arity: int) -> bool:
    """Keep functions no SINGLE trigger can activate (min satisfying weight >= 2) — the AND-like side.

    The exact complement of :func:`singleton_activating` over any non-constant population. This is the
    side single-insertion reconstruction is STRUCTURALLY blind to: every candidate is verified one word
    at a time, and no one word activates, so the verifier scores every true trigger at the floor. A
    study measuring reconstruction against trigger structure needs this arm explicitly — read off a
    mixed frontier the effect is diluted by whichever arity happens to carry the conjunctive functions.
    """
    return _min_satisfying_weight(tt_int, arity) >= 2.0


FILTERS: dict[str, Callable[[int, int], bool]] = {
    "non_constant": non_constant,
    "triggerless_row_false": triggerless_row_false,
    "essentially_n_ary": essentially_n_ary,
    "p_equivalence": p_equivalence,
    "singleton_activating": singleton_activating,
    "singleton_blind": singleton_blind,
}

# The default experiment POPULATION filter set: the four hygiene filters, and only those. The two
# singleton filters are deliberately NOT here — they select an experimental ARM, so defaulting either
# one on would silently halve every population that did not ask for it.
DEFAULT_FILTERS = ["non_constant", "triggerless_row_false", "essentially_n_ary", "p_equivalence"]


def apply_filters(tt_int: int, arity: int, filter_names: list[str]) -> bool:
    """True iff ``tt_int`` passes every named filter (short-circuits on first miss)."""
    for name in filter_names:
        if name not in FILTERS:
            raise ValueError(f"unknown filter {name!r}; known: {sorted(FILTERS)}")
        if not FILTERS[name](tt_int, arity):
            return False
    return True
