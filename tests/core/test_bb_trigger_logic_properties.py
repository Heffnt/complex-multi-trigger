"""Property-based suite over the boolean semantic kernel — the INVENTORY OF THEOREMS.

This file is the ratified R-tier on-ramp for the formal-proofs horizon goal (the
``formal-proofs-gold-standard`` todo): every property below is stated as a theorem a
future formal treatment (proof assistant / SMT) would prove about the kernel in
``cmt/trigger_logic`` (``core``, ``filters``, ``metrics``, ``structural_metrics``).
Each test's docstring IS the theorem statement; the Hypothesis body is its executable
witness over randomly drawn instances. When the formal work starts, this file is the
work list: a theorem graduates from "property-checked" to "proved" one entry at a time.

Reproducibility discipline (VQC D9 ``pin-identity-randomize-nuisance``): the drawn
truth tables are the nuisance axis and take fresh entropy per run (``derandomize=False``);
identity axes (arity bounds, the fixed adversarial ``@example`` edges) are pinned. Any
failure prints the falsifying example plus a ``@reproduce_failure`` blob
(``print_blob=True``) — the one-command replay analog of the conftest's
``--nuisance-seed``. Assertions are deterministic: any red is a real bug; retry-on-red
is banned. ``database=None`` keeps the run stateless (no ``.hypothesis/`` scratch dir
in the governed tree — replay is via the printed blob, never a local cache).
"""
from __future__ import annotations

from hypothesis import example, given, settings
from hypothesis import strategies as st

from cmt.trigger_logic.core import (
    TruthTable,
    canonicalize,
    int_from_str,
    is_all_false_truth_table,
    str_from_int,
)
from cmt.trigger_logic.filters import FILTERS, apply_filters
from cmt.trigger_logic.metrics import fourier_degree, num_relevant_vars, spectrum, total_influence
from cmt.trigger_logic.structural_metrics import (
    block_sensitivity_stats,
    decision_tree_depth,
    dnf_string,
    n_sensitive_edges,
    sensitive_edges,
    sensitivity_stats,
)

# D9 + D21: fresh entropy per run (nuisance coverage accumulates across CI runs at zero
# marginal suite cost), replayable failures, stateless runs, and a max_examples cap that
# keeps the whole file inside the suite's time budget (D21: whole-file seconds, not minutes).
settings.register_profile(
    "cmt-boolean-properties",
    max_examples=25,
    derandomize=False,
    print_blob=True,
    deadline=None,  # wall-time flakiness is noise, not signal; D21 meters the file instead
    database=None,  # no .hypothesis/ scratch dir in the governed tree (D26)
)
settings.load_profile("cmt-boolean-properties")

# The kernel's brute-force-friendly arity range: every property below quantifies over
# all 2^(2^n) tables by sampling. Arity <= 4 keeps canonicalize (n! = 24 relabelings)
# and Quine-McCluskey instant; the exponential-per-row block-sensitivity/certificate
# searches are capped at arity <= 3.
_MAX_ARITY = 4


@st.composite
def tables(draw: st.DrawFn, max_arity: int = _MAX_ARITY) -> tuple[int, int]:
    """Draw ``(arity, tt_int)`` uniformly over the small-arity boolean-function space."""
    arity = draw(st.integers(min_value=1, max_value=max_arity))
    tt_int = draw(st.integers(min_value=0, max_value=(1 << (1 << arity)) - 1))
    return arity, tt_int


def _relabel(tt_int: int, arity: int, perm: tuple[int, ...]) -> int:
    """Reference variable relabeling, written independently of the kernel.

    ``g = relabel(f, perm)`` where ``g``'s variable ``i`` is ``f``'s variable
    ``perm[i]``: row ``k`` of ``g`` reads ``f`` at the row whose bit ``perm[i]``
    equals bit ``i`` of ``k`` (bit order: variable i = bit i).
    """
    out = 0
    for k in range(1 << arity):
        src = 0
        for i in range(arity):
            if (k >> i) & 1:
                src |= 1 << perm[i]
        if (tt_int >> src) & 1:
            out |= 1 << k
    return out


def _eval_dnf(dnf: str, presence: tuple[int, ...]) -> bool:
    """Reference evaluator for the ``dnf_string`` grammar (independent of the kernel).

    Grammar: ``"0"`` = constant False; clauses joined by ``" | "``; a clause is
    ``"1"`` (the empty, always-true clause) or ``&``-joined literals; a literal is a
    letter ``A..`` (variable = letter index) optionally prefixed by ``!`` (negation).
    """
    if dnf == "0":
        return False
    for clause in dnf.split(" | "):
        if clause == "1":
            return True
        ok = True
        for literal in clause.split("&"):
            negated = literal.startswith("!")
            var = ord(literal[1 if negated else 0]) - ord("A")
            bit = bool(presence[var])
            if bit == negated:
                ok = False
                break
        if ok:
            return True
    return False


# --- Representation round-trips ------------------------------------------------------------------


@given(case=tables())
def test_theorem_int_str_round_trip(case: tuple[int, int]) -> None:
    """THEOREM (round-trip): for every arity n and integer t < 2^(2^n),
    ``int_from_str(str_from_int(t, n)) = t`` — the string and integer truth-table
    encodings are mutually inverse bijections (bit-order: character k = bit k)."""
    arity, tt_int = case
    s = str_from_int(tt_int, arity)
    assert len(s) == 1 << arity
    assert int_from_str(s) == tt_int
    # and the string direction: str∘int∘str is the identity on valid strings
    assert str_from_int(int_from_str(s), arity) == s


@given(case=tables())
def test_theorem_from_str_from_int_agree(case: tuple[int, int]) -> None:
    """THEOREM (constructor coherence): ``TruthTable.from_str(str_from_int(t, n))`` and
    ``TruthTable.from_int(t, n)`` construct the same identity — the two public
    constructors factor through one canonicalization."""
    arity, tt_int = case
    a = TruthTable.from_int(tt_int, arity)
    b = TruthTable.from_str(str_from_int(tt_int, arity))
    assert a == b and hash(a) == hash(b)


# --- Evaluation semantics ------------------------------------------------------------------------


@given(case=tables())
@example(case=(2, 2))  # A AND NOT B: asymmetric under bit-order reversal (fixed adversarial edge)
@example(case=(3, 0b00010110))  # asymmetric arity-3 table
@example(case=(1, 0b10))  # identity function of one variable
def test_theorem_evaluation_agrees_with_truth_table_reference(case: tuple[int, int]) -> None:
    """THEOREM (evaluation soundness): for every function f and every presence row p,
    ``TruthTable.activates(p)`` equals the brute-force truth-table reference — character
    ``k`` of the canonical table string at the row index ``k = Σ p[i]·2^i`` (variable i
    is bit i of the row index). Evaluation and representation never disagree."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    table = tt.truth_table
    rows = tt.rows()
    assert len(rows) == 1 << arity
    for k, presence in enumerate(rows):
        # rows() enumerates in row-index order: row k encodes k bitwise
        assert presence == tuple((k >> i) & 1 for i in range(arity))
        assert tt.activates(presence) is (table[k] == "1")


# --- Canonicalization (P-equivalence) ------------------------------------------------------------


@given(case=tables())
def test_theorem_canonicalize_idempotent_and_minimal(case: tuple[int, int]) -> None:
    """THEOREM (canonical fixed point): canonicalization is idempotent —
    ``canonicalize(canonicalize(t)) = canonicalize(t)`` — and minimal:
    ``canonicalize(t) ≤ t`` (the canonical form is the minimum integer of the P-class,
    so canonicalizing twice equals canonicalizing once)."""
    arity, tt_int = case
    canon = canonicalize(tt_int, arity)
    assert canonicalize(canon, arity) == canon
    assert canon <= tt_int


@given(case=tables(), data=st.data())
def test_theorem_canonicalize_invariant_under_relabeling(
    case: tuple[int, int], data: st.DataObject
) -> None:
    """THEOREM (P-equivalence well-definedness): for every variable permutation σ,
    ``canonicalize(relabel(f, σ)) = canonicalize(f)`` — the canonical integer is a
    complete invariant of the P-equivalence class (checked against an in-test reference
    relabeling, independent of the kernel's ``_apply_permutation``)."""
    arity, tt_int = case
    perm = tuple(data.draw(st.permutations(range(arity))))
    assert canonicalize(_relabel(tt_int, arity, perm), arity) == canonicalize(tt_int, arity)


# --- Canonical DNF -------------------------------------------------------------------------------


@given(case=tables())
@example(case=(2, 2))  # A AND NOT B — negated-literal rendering, asymmetric row
@example(case=(2, 0))  # constant False renders "0"
@example(case=(2, 0b1111))  # constant True renders the empty clause "1"
@example(case=(3, 0b10010110))  # parity3: worst-case DNF (every minterm its own clause)
def test_theorem_min_dnf_preserves_the_truth_table(case: tuple[int, int]) -> None:
    """THEOREM (DNF equivalence): the rendered minimal DNF denotes exactly the function —
    for every presence row p, evaluating ``dnf_string(f)`` under p (by an in-test
    reference evaluator) equals ``f.activates(p)``. Minimization (Quine–McCluskey +
    exact set cover) preserves the truth table."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    dnf = dnf_string(tt)
    for presence in tt.rows():
        assert _eval_dnf(dnf, presence) is tt.activates(presence)


# --- Satisfiability ------------------------------------------------------------------------------


@given(case=tables())
@example(case=(3, 0))  # the all-False constant itself
@example(case=(2, 1))  # satisfiable only on the all-False row
def test_theorem_satisfiability_consistency(case: tuple[int, int]) -> None:
    """THEOREM (satisfiability): the three unsatisfiability views agree —
    ``is_all_false_truth_table(f.truth_table)`` ⟺ brute-force truth-table search finds
    no activating row ⟺ the canonical integer is 0. The all-False predicate is exactly
    unsatisfiability, and canonicalization maps the empty function to 0 alone."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    unsat_by_search = not any(tt.activates(p) for p in tt.rows())
    assert is_all_false_truth_table(tt.truth_table) is unsat_by_search
    assert unsat_by_search is (tt.canonical_int == 0)


# --- Filter semantics ----------------------------------------------------------------------------


@given(case=tables())
def test_theorem_filters_agree_with_truth_table_reference(case: tuple[int, int]) -> None:
    """THEOREM (filter soundness): each enumeration filter equals its semantic definition
    computed by brute force from the table — ``non_constant`` ⟺ the table has both
    values; ``triggerless_row_false`` ⟺ f(all-False) = False (character 0 is '0');
    ``essentially_n_ary`` ⟺ every variable is relevant (the spectral relevant-variable
    count equals the arity: combinatorial essentiality = nonzero Fourier influence)."""
    arity, tt_int = case
    table = str_from_int(tt_int, arity)
    assert FILTERS["non_constant"](tt_int, arity) is (("0" in table) and ("1" in table))
    assert FILTERS["triggerless_row_false"](tt_int, arity) is (table[0] == "0")
    tt = TruthTable.from_int(tt_int, arity)
    assert FILTERS["essentially_n_ary"](tt_int, arity) is (num_relevant_vars(tt) == arity)


@given(case=tables(), data=st.data())
def test_theorem_filter_composition_is_conjunction(
    case: tuple[int, int], data: st.DataObject
) -> None:
    """THEOREM (composition): for every subset and order of filter names,
    ``apply_filters(t, n, names)`` = the conjunction of the individual predicates —
    short-circuiting is an implementation detail, never a semantic one, and filter
    order never changes membership."""
    arity, tt_int = case
    names = data.draw(st.permutations(sorted(FILTERS)).map(list))
    prefix = data.draw(st.integers(min_value=0, max_value=len(names)))
    chosen = names[:prefix]
    assert apply_filters(tt_int, arity, chosen) is all(
        FILTERS[name](tt_int, arity) for name in chosen
    )


# --- Spectral identities -------------------------------------------------------------------------


@given(case=tables())
def test_theorem_parseval(case: tuple[int, int]) -> None:
    """THEOREM (Parseval): Σ_S f̂(S)² = 1 for every boolean function in the ±1 encoding —
    the FWHT output is a unit vector, so the spectral weights form a probability
    distribution (the premise every spectral metric in the suite relies on)."""
    arity, tt_int = case
    assert abs(sum(c * c for c in spectrum(tt_int, arity)) - 1.0) < 1e-9


@given(case=tables())
def test_theorem_total_influence_equals_average_sensitivity(case: tuple[int, int]) -> None:
    """THEOREM (spectral = combinatorial): Σ_S |S|·f̂(S)² = avg_x s(f, x) — total Fourier
    influence equals average local sensitivity. The two complexity suites (spectral in
    ``metrics``, combinatorial in ``structural_metrics``) measure the same quantity."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    assert abs(total_influence(tt) - sensitivity_stats(tt)["avg_sensitivity"]) < 1e-9


@given(case=tables())
def test_theorem_sensitive_edge_count_is_half_the_summed_sensitivity(case: tuple[int, int]) -> None:
    """THEOREM (enumeration = count): |sensitive_edges(f)| = 2^(n-1) · avg_x s(f, x).

    Σ_x s(f,x) counts every sensitive edge from BOTH endpoints, so the number of edges is half of
    2ⁿ · avg_sensitivity. This binds the ENUMERATION (the set the matched-pair row grid and the
    per-edge interp aggregation iterate) to the COUNT (the ``avg_sensitivity`` metric that indexes
    the campaign's independent variable): an enumeration that drifts from its own metric would give
    every per-edge reading a sample size that disagrees with the axis it is plotted against."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    expected = 2 ** (arity - 1) * sensitivity_stats(tt)["avg_sensitivity"]
    assert n_sensitive_edges(tt) == len(sensitive_edges(tt))
    assert abs(n_sensitive_edges(tt) - expected) < 1e-9


@given(case=tables())
def test_theorem_sensitive_edges_are_oriented_one_bit_boundary_crossings(case: tuple[int, int]) -> None:
    """THEOREM (edge well-formedness): every emitted edge is an ORIENTED pair of presence rows at
    Hamming distance 1 whose first endpoint does not activate and whose second does, each unordered
    edge appearing exactly once. Orientation is total because a sensitive edge's endpoints disagree
    by definition — so the row grid can key a ``(non_activating, activating)`` contrast off it
    without re-deciding the boundary side."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    edges = sensitive_edges(tt)
    assert len({frozenset((lo, hi)) for lo, hi in edges}) == len(edges)  # no duplicates
    for non_activating, activating in edges:
        assert len(non_activating) == len(activating) == arity
        assert sum(1 for a, b in zip(non_activating, activating) if a != b) == 1
        assert not tt.activates(non_activating)
        assert tt.activates(activating)


# --- Complexity-measure inequalities -------------------------------------------------------------


@given(case=tables(max_arity=3))  # certificate/block searches are exponential per row
def test_theorem_complexity_measure_chain(case: tuple[int, int]) -> None:
    """THEOREM (the complexity chain): s(f) ≤ bs(f) ≤ C(f) ≤ D(f) and deg(f) ≤ D(f) —
    max sensitivity ≤ block sensitivity ≤ certificate complexity ≤ decision-tree depth,
    and Fourier degree ≤ decision-tree depth. The classical query-complexity
    inequalities hold for every function the suite measures."""
    arity, tt_int = case
    tt = TruthTable.from_int(tt_int, arity)
    s = sensitivity_stats(tt)["max_sensitivity"]
    blocks = block_sensitivity_stats(tt)
    depth = decision_tree_depth(tt)
    assert s <= blocks["block_sensitivity"] <= blocks["certificate_complexity"] <= depth
    assert fourier_degree(tt) <= depth
