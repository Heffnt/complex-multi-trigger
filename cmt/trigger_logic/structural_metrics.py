"""Structural & combinatorial complexity metrics.

Computed on demand from the canonical truth table (bit i of a row index = variable i,
:mod:`core`'s convention); never stored. Complements the FWHT spectral suite in :mod:`metrics`.
Covers prime implicants / min-DNF / min-CNF (exact Quine–McCluskey + exact set cover at
the census arities; heuristic above a configurable arity ceiling — both tagged, never
silently mixed), the ANF / Reed–Muller suite, local + conditional (entry/exit)
sensitivity, block sensitivity & certificate complexity, satisfying weight, unateness /
monotonicity / negation counts, junta distance (approximate dependence), worst-case +
expected decision-tree depth, and the linear-threshold suite (`is_ltf` +
`distance_to_ltf`). Definitions match the legacy
``boolean/boolean_expression.py`` so the golden fixtures
(``data/expression_complexity.csv``) carry over.

**Single-sourced names.** ``STRUCTURAL_METRIC_NAMES`` is *derived* from the
keys the compute function actually emits (``structural_scalar_metrics`` run on a probe
function), never a hand-maintained tuple parallel to it — so a name exists in the
registry iff the compute dict emits it. The heuristic-vs-exact provenance of every name
flows from the same single source (:func:`structural_metric_provenance`).
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from itertools import combinations

from cmt.trigger_logic.core import TruthTable

# Above this arity, exact minimum-DNF/CNF (set cover over prime implicants, NP-hard)
# is replaced by a greedy heuristic minimizer, and the resulting clause metrics are
# tagged ``heuristic`` (heuristic values never masquerade as exact). At the
# census arities (≤ this) the exact path runs and the same metrics are tagged ``exact``.
EXACT_DNF_MAX_ARITY = 8


def _minterms(tt_int: int, arity: int) -> list[int]:
    return [k for k in range(1 << arity) if (tt_int >> k) & 1]


def _value(tt_int: int, k: int) -> int:
    return (tt_int >> k) & 1


# --- Sensitivity (legacy _sensitivity_stats) ----------------------------------


def sensitivity_stats(tt: TruthTable) -> dict[str, float]:
    """Local sensitivity s(f,x) = #vars whose flip changes f; min/avg/max over x."""
    n, c = tt.arity, tt.canonical_int
    locals_: list[int] = []
    for x in range(1 << n):
        fx = _value(c, x)
        locals_.append(sum(1 for i in range(n) if _value(c, x ^ (1 << i)) != fx))
    return {
        "min_sensitivity": float(min(locals_)),
        "avg_sensitivity": sum(locals_) / len(locals_),
        "max_sensitivity": float(max(locals_)),
    }


def sensitive_edges(tt: TruthTable) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """ENUMERATE the sensitive edges :func:`sensitivity_stats` only COUNTS — the one home.

    A *sensitive edge* is an unordered pair of presence rows one variable-flip apart whose
    function values DISAGREE. :func:`sensitivity_stats` sums the local sensitivities and divides
    by 2ⁿ; the objects being summed are these edges, and until now nothing named them, so every
    consumer that wanted the SET (the matched-pair row grid, per-edge interp aggregation) had to
    re-derive it. That re-derivation is exactly what silently disagrees with the metric it is
    supposed to index, so the enumeration lives HERE, beside the count, and the count identity

        ``len(sensitive_edges(tt)) == 2**(arity - 1) * avg_sensitivity``

    is a property, not a coincidence: Σ_x s(f,x) counts every sensitive edge from BOTH of its
    endpoints, so the edge count is half of ``2ⁿ · avg_sensitivity``.

    Each edge is returned ORIENTED as ``(non_activating_row, activating_row)`` — presence tuples
    in :mod:`core`'s convention (``presence[i]`` is variable i, so row index ``k = Σ presence[i]<<i``),
    the same shape :meth:`TruthTable.rows` yields and the row grid keys samples by. Orientation is
    total because the two endpoints of a sensitive edge disagree by definition. Emitted in
    ascending (lower-endpoint row index, flipped variable) order, so the enumeration is
    deterministic and diffable. A constant function has no sensitive edge and yields ``()``.
    """
    n, c = tt.arity, tt.canonical_int
    edges: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for x in range(1 << n):
        for i in range(n):
            y = x ^ (1 << i)
            if y < x:
                continue  # each unordered edge is visited once, from its lower endpoint
            if _value(c, x) == _value(c, y):
                continue
            activating, non_activating = (y, x) if _value(c, y) else (x, y)
            edges.append((_presence_of(non_activating, n), _presence_of(activating, n)))
    return tuple(edges)


def n_sensitive_edges(tt: TruthTable) -> int:
    """The number of sensitive edges — ``2**(arity-1) * avg_sensitivity``, derived from the SET.

    Reads ``len(sensitive_edges(tt))`` rather than re-deriving the product, so the count a caller
    sizes a per-edge campaign by and the set it iterates can never disagree (D2)."""
    return len(sensitive_edges(tt))


def _presence_of(row_index: int, arity: int) -> tuple[int, ...]:
    """Row index → presence tuple in the §4.1 convention (bit i of the index = variable i)."""
    return tuple((row_index >> i) & 1 for i in range(arity))


def conditional_sensitivity_stats(tt: TruthTable) -> dict[str, float]:
    """Per-variable exit (sat→unsat on flip) and entry (unsat→sat) sensitivity; agg over vars."""
    n, c = tt.arity, tt.canonical_int
    sat = [x for x in range(1 << n) if _value(c, x)]
    unsat = [x for x in range(1 << n) if not _value(c, x)]
    exit_ = [sum(1 for x in sat if not _value(c, x ^ (1 << i))) / len(sat) if sat else 0.0 for i in range(n)]
    entry = [sum(1 for x in unsat if _value(c, x ^ (1 << i))) / len(unsat) if unsat else 0.0 for i in range(n)]
    return {
        "avg_exit_sensitivity": sum(exit_) / n if n else 0.0,
        "max_exit_sensitivity": max(exit_) if exit_ else 0.0,
        "min_exit_sensitivity": min(exit_) if exit_ else 0.0,
        "avg_entry_sensitivity": sum(entry) / n if n else 0.0,
        "max_entry_sensitivity": max(entry) if entry else 0.0,
        "min_entry_sensitivity": min(entry) if entry else 0.0,
    }


def block_sensitivity_stats(tt: TruthTable) -> dict[str, float]:
    """Block sensitivity bs(f,x) (max disjoint sensitive blocks) and certificate complexity.

    bs(f,x) = the largest number of pairwise-disjoint blocks B ⊆ [n] each of which flips
    f(x) when all its bits are flipped; bs(f) = max_x bs(f,x). C(f,x) = smallest set of
    coordinates of x that pins f(x); C(f) = max_x C(f,x). Both are exact at the census
    arities (max-disjoint-block packing over the sensitive blocks). s ≤ bs ≤ C holds by
    construction. Reported as the max over inputs plus the mean over the 2ⁿ inputs.
    """
    n, c = tt.arity, tt.canonical_int
    bs_per_x: list[int] = []
    cert_per_x: list[int] = []
    for x in range(1 << n):
        fx = _value(c, x)
        bs_per_x.append(_block_sensitivity_at(c, n, x, fx))
        cert_per_x.append(_min_certificate(c, n, x, fx))
    return {
        "block_sensitivity": float(max(bs_per_x)) if bs_per_x else 0.0,
        "avg_block_sensitivity": (sum(bs_per_x) / len(bs_per_x)) if bs_per_x else 0.0,
        "certificate_complexity": float(max(cert_per_x)) if cert_per_x else 0.0,
        "avg_certificate_complexity": (sum(cert_per_x) / len(cert_per_x)) if cert_per_x else 0.0,
    }


def _block_sensitivity_at(c: int, n: int, x: int, fx: int) -> int:
    """Max number of pairwise-disjoint blocks each flipping f(x) (exact, small n)."""
    # Sensitive blocks: subsets B with f(x ^ B) != f(x). Minimal sensitive blocks suffice
    # for maximizing the disjoint count, but at these arities we pack over all of them.
    blocks: list[int] = []
    for b in range(1, 1 << n):
        if _value(c, x ^ b) != fx:
            blocks.append(b)
    return _max_disjoint_blocks(blocks, 0)


def _max_disjoint_blocks(blocks: list[int], used: int) -> int:
    """Largest set of pairwise-disjoint masks from ``blocks`` disjoint from ``used``."""
    best = 0
    for i, b in enumerate(blocks):
        if b & used:
            continue
        cand = 1 + _max_disjoint_blocks(blocks[i + 1:], used | b)
        if cand > best:
            best = cand
    return best


def _min_certificate(c: int, n: int, x: int, fx: int) -> int:
    """Smallest subset of coordinates of x that forces f = fx (exact, small n)."""
    coords = list(range(n))
    for size in range(0, n + 1):
        for subset in combinations(coords, size):
            mask = 0
            for i in subset:
                mask |= 1 << i
            # f is fixed to fx on the subcube agreeing with x on `subset` iff every y in
            # that subcube has f(y) == fx.
            free = [i for i in coords if not (mask >> i) & 1]
            ok = True
            for assign in range(1 << len(free)):
                y = x & mask
                for j, i in enumerate(free):
                    if (assign >> j) & 1:
                        y |= 1 << i
                if _value(c, y) != fx:
                    ok = False
                    break
            if ok:
                return size
    return n


# --- Satisfying weight + monotonicity / unateness / negation ------------------


def satisfying_weight_stats(tt: TruthTable) -> dict[str, float]:
    weights = [bin(x).count("1") for x in _minterms(tt.canonical_int, tt.arity)]
    if not weights:
        return {"min_satisfying_weight": 0.0, "avg_satisfying_weight": 0.0, "max_satisfying_weight": 0.0}
    return {
        "min_satisfying_weight": float(min(weights)),
        "avg_satisfying_weight": sum(weights) / len(weights),
        "max_satisfying_weight": float(max(weights)),
    }


def num_nonmonotone_vars(tt: TruthTable) -> int:
    """#vars i where setting x_i 0→1 makes f False somewhere (f not monotone in i)."""
    n, c = tt.arity, tt.canonical_int
    nonmono = set()
    for x in range(1 << n):
        if not _value(c, x):
            continue
        for i in range(n):
            if not (x >> i) & 1 and not _value(c, x | (1 << i)):
                nonmono.add(i)
    return len(nonmono)


def _var_monotone_pos(c: int, n: int, i: int) -> bool:
    """f non-decreasing in x_i (positive-unate in i)."""
    bit = 1 << i
    for x in range(1 << n):
        if not (x >> i) & 1 and _value(c, x) and not _value(c, x | bit):
            return False
    return True


def _var_monotone_neg(c: int, n: int, i: int) -> bool:
    """f non-increasing in x_i (negative-unate in i)."""
    bit = 1 << i
    for x in range(1 << n):
        if not (x >> i) & 1 and not _value(c, x) and _value(c, x | bit):
            return False
    return True


def unateness_stats(tt: TruthTable) -> dict[str, float]:
    """Unateness: f is unate iff every variable is positive- or negative-unate.

    ``num_negated_vars`` counts variables that appear negated in a unate representation
    (negative-unate variables); ``is_monotone`` is unateness with no negated variable.
    """
    n, c = tt.arity, tt.canonical_int
    pos = [_var_monotone_pos(c, n, i) for i in range(n)]
    neg = [_var_monotone_neg(c, n, i) for i in range(n)]
    unate_vars = [pos[i] or neg[i] for i in range(n)]
    is_unate = all(unate_vars)
    # negated = unate-but-only-negatively (a genuinely negated literal in the unate form).
    num_negated = sum(1 for i in range(n) if neg[i] and not pos[i])
    is_monotone = all(pos)
    return {
        "is_unate": 1.0 if is_unate else 0.0,
        "is_monotone": 1.0 if is_monotone else 0.0,
        "num_negated_vars": float(num_negated),
    }


# --- Prime implicants & exact min-DNF (Quine–McCluskey) -----------------------


@lru_cache(maxsize=4096)
def _prime_implicants(tt_int: int, arity: int) -> tuple[tuple[int, int], ...]:
    """Prime implicants as (fixed_mask, fixed_val): covers x iff (x & mask) == val."""
    minterms = _minterms(tt_int, arity)
    if not minterms:
        return ()
    full = (1 << arity) - 1
    current = {(full, m) for m in minterms}
    primes: set[tuple[int, int]] = set()
    while current:
        used: set[tuple[int, int]] = set()
        nxt: set[tuple[int, int]] = set()
        cur = list(current)
        for a in range(len(cur)):
            ma, va = cur[a]
            for b in range(a + 1, len(cur)):
                mb, vb = cur[b]
                if ma != mb:
                    continue
                diff = va ^ vb
                if diff and (diff & (diff - 1)) == 0:  # exactly one differing fixed bit
                    used.add(cur[a])
                    used.add(cur[b])
                    nxt.add((ma & ~diff, va & ~diff))
        primes.update(p for p in current if p not in used)
        current = nxt
    return tuple(sorted(primes))


def _covers(impl: tuple[int, int], x: int) -> bool:
    mask, val = impl
    return (x & mask) == val


def prime_implicant_stats(tt: TruthTable) -> dict[str, float]:
    pis = _prime_implicants(tt.canonical_int, tt.arity)
    if not pis:
        return {"num_prime_implicants": 0.0, "avg_prime_implicant_size": 0.0, "num_essential_implicants": 0.0}
    minterms = _minterms(tt.canonical_int, tt.arity)
    # essential PIs = those that uniquely cover at least one minterm
    ess_set = set()
    for m in minterms:
        covering = [p for p in pis if _covers(p, m)]
        if len(covering) == 1:
            ess_set.add(covering[0])
    sizes = [bin(mask).count("1") for mask, _ in pis]
    return {
        "num_prime_implicants": float(len(pis)),
        "avg_prime_implicant_size": sum(sizes) / len(sizes),
        "num_essential_implicants": float(len(ess_set)),
    }


def min_dnf_stats(tt: TruthTable) -> dict[str, float]:
    """Minimum DNF clause statistics (exact QM + set cover at ≤ EXACT_DNF_MAX_ARITY)."""
    c, n = tt.canonical_int, tt.arity
    minterms = _minterms(c, n)
    if not minterms:  # constant False
        return _clause_empty("dnf")
    pis = _prime_implicants(c, n)
    cover = _cover(pis, minterms, exact=(n <= EXACT_DNF_MAX_ARITY))
    return _clause_stats(cover, "dnf")


def dnf_string(tt: TruthTable) -> str:
    """Render a simplified DNF over the *minimal* cover.

    Reuses the exact same minimal-cover path :func:`min_dnf_stats` consumes
    (``_cover(_prime_implicants(...), _minterms(...))``) so the rendered clause
    count equals ``num_clauses_dnf`` by construction — never the full prime-implicant
    set. Letters ``A,B,C,…`` map to bits ``0,1,2,…`` (variable i = bit i of the row
    index); ``!`` prefixes a negated literal; literals within a clause are
    joined by ``&`` and clauses by `` | ``. Constant False renders ``"0"``; constant
    True renders ``"1"`` (the empty clause covering every row). Purely functional;
    hashes/stores nothing.
    """
    c, n = tt.canonical_int, tt.arity
    minterms = _minterms(c, n)
    if not minterms:  # constant False
        return "0"
    pis = _prime_implicants(c, n)
    cover = _cover(pis, minterms, exact=(n <= EXACT_DNF_MAX_ARITY))
    clauses: list[str] = []
    for mask, val in cover:
        literals: list[str] = []
        for i in range(n):
            if (mask >> i) & 1:
                letter = chr(ord("A") + i)
                literals.append(letter if (val >> i) & 1 else "!" + letter)
        # An empty clause (mask 0) is the all-True term: f ≡ 1.
        clauses.append("&".join(literals) if literals else "1")
    return " | ".join(clauses)


def min_cnf_stats(tt: TruthTable) -> dict[str, float]:
    """Minimum CNF clause statistics — the DNF of the complement, dualized."""
    c, n = tt.canonical_int, tt.arity
    comp = (~c) & ((1 << (1 << n)) - 1)
    maxterms = _minterms(comp, n)  # rows where f is False (CNF clauses)
    if not maxterms:  # constant True
        return _clause_empty("cnf")
    pis = _prime_implicants(comp, n)  # prime implicates (of the complement)
    cover = _cover(pis, maxterms, exact=(n <= EXACT_DNF_MAX_ARITY))
    return _clause_stats(cover, "cnf")


def _clause_stats(cover: list[tuple[int, int]], kind: str) -> dict[str, float]:
    sizes = [bin(mask).count("1") for mask, _ in cover]
    return {
        f"num_clauses_{kind}": float(len(cover)),
        f"num_literals_{kind}": float(sum(sizes)),
        f"max_clause_size_{kind}": float(max(sizes)) if sizes else 0.0,
        f"min_clause_size_{kind}": float(min(sizes)) if sizes else 0.0,
    }


def _clause_empty(kind: str) -> dict[str, float]:
    return {k: 0.0 for k in (f"num_clauses_{kind}", f"num_literals_{kind}",
                             f"max_clause_size_{kind}", f"min_clause_size_{kind}")}


def _cover(pis: tuple[tuple[int, int], ...], terms: list[int], exact: bool) -> list[tuple[int, int]]:
    return _min_cover(pis, terms) if exact else _greedy_cover(pis, terms)


def _min_cover(pis: tuple[tuple[int, int], ...], minterms: list[int]) -> list[tuple[int, int]]:
    """Smallest subset of PIs covering every minterm (exact; feasible at small arity)."""
    needed = set(minterms)
    # Essential PIs (only cover for some minterm) must be included.
    essential: list[tuple[int, int]] = []
    for m in minterms:
        covering = [p for p in pis if _covers(p, m)]
        if len(covering) == 1 and covering[0] not in essential:
            essential.append(covering[0])
    covered = {m for m in minterms if any(_covers(p, m) for p in essential)}
    remaining = needed - covered
    if not remaining:
        return essential
    others = [p for p in pis if p not in essential]
    for size in range(1, len(others) + 1):
        for combo in combinations(others, size):
            if all(any(_covers(p, m) for p in combo) for m in remaining):
                return essential + list(combo)
    return list(pis)


def _greedy_cover(pis: tuple[tuple[int, int], ...], terms: list[int]) -> list[tuple[int, int]]:
    """Greedy heuristic set cover (used above EXACT_DNF_MAX_ARITY; tagged heuristic)."""
    remaining = set(terms)
    chosen: list[tuple[int, int]] = []
    pool = list(pis)
    while remaining:
        best = max(pool, key=lambda p: sum(1 for m in remaining if _covers(p, m)), default=None)
        if best is None:
            break
        gained = {m for m in remaining if _covers(best, m)}
        if not gained:
            break
        chosen.append(best)
        remaining -= gained
        pool.remove(best)
    return chosen


# --- Algebraic Normal Form (Reed–Muller / Möbius transform) -------------------


@lru_cache(maxsize=4096)
def _anf_coeffs(tt_int: int, arity: int) -> tuple[int, ...]:
    """ANF coefficients via the Möbius transform (in-place butterfly over GF(2))."""
    n_rows = 1 << arity
    a = [(tt_int >> k) & 1 for k in range(n_rows)]
    h = 1
    while h < n_rows:
        for i in range(0, n_rows, h * 2):
            for j in range(i, i + h):
                a[j + h] ^= a[j]
        h *= 2
    return tuple(a)


def anf_stats(tt: TruthTable) -> dict[str, float]:
    """ANF (Reed–Muller) algebraic degree + monomial-term count over GF(2)[x]."""
    coeffs = _anf_coeffs(tt.canonical_int, tt.arity)
    terms = [s for s, b in enumerate(coeffs) if b]
    if not terms:
        return {"anf_degree": 0.0, "num_anf_terms": 0.0}
    degree = max(bin(s).count("1") for s in terms)
    return {
        "anf_degree": float(degree),
        "num_anf_terms": float(len(terms)),
    }


# --- Decision-tree depth (recursive restriction, memoized) --------------------


def decision_tree_depth(tt: TruthTable) -> int:
    return _dt_depth(tt.canonical_int, tt.arity)


@lru_cache(maxsize=1 << 16)
def _dt_depth(tt_int: int, arity: int) -> int:
    rows = 1 << arity
    first = tt_int & 1
    if all(((tt_int >> k) & 1) == first for k in range(rows)):
        return 0  # constant on this subcube
    if arity == 0:
        return 0
    best = arity
    for i in range(arity):
        lo, hi, half = 0, 0, 0
        for k in range(rows):
            if not (k >> i) & 1:
                if (tt_int >> k) & 1:
                    lo |= 1 << half
                half += 1
        half = 0
        for k in range(rows):
            if (k >> i) & 1:
                if (tt_int >> k) & 1:
                    hi |= 1 << half
                half += 1
        best = min(best, 1 + max(_dt_depth(lo, arity - 1), _dt_depth(hi, arity - 1)))
    return best


def avg_decision_tree_depth(tt: TruthTable) -> float:
    """Expected #variable queries under uniform inputs of the expected-depth-optimal tree.

    The average-case analog of :func:`decision_tree_depth` (worst-case): the same recursive
    restriction, but minimizing the size-weighted (= uniform-input) expected depth,
    ``1 + ½·(left + right)``, instead of ``1 + max(left, right)``.
    """
    return _dt_avg_depth(tt.canonical_int, tt.arity)


@lru_cache(maxsize=1 << 16)
def _dt_avg_depth(tt_int: int, arity: int) -> float:
    rows = 1 << arity
    first = tt_int & 1
    if all(((tt_int >> k) & 1) == first for k in range(rows)):
        return 0.0  # constant on this subcube
    if arity == 0:
        return 0.0
    best = float(arity)
    for i in range(arity):
        lo, hi, half = 0, 0, 0
        for k in range(rows):
            if not (k >> i) & 1:
                if (tt_int >> k) & 1:
                    lo |= 1 << half
                half += 1
        half = 0
        for k in range(rows):
            if (k >> i) & 1:
                if (tt_int >> k) & 1:
                    hi |= 1 << half
                half += 1
        best = min(best, 1.0 + 0.5 * (_dt_avg_depth(lo, arity - 1) + _dt_avg_depth(hi, arity - 1)))
    return best


# --- Junta distance (approximate dependence) ----------------------------------


def _junta_distance(tt: TruthTable, k: int) -> float:
    """min over k-subsets J of the fraction of inputs to flip to make f depend only on J.

    For each J the nearest k-junta sets every J-class to its majority output, so the cost is
    Σ_classes min(#0, #1); the metric is that minimum over all C(n,k) subsets, divided by 2ⁿ.
    0 when k ≥ n (f is trivially an n-junta). Distinct from exact-dependence
    ``num_relevant_vars``: a function depending on all n vars can still be O(ε) from a junta.
    """
    n, c = tt.arity, tt.canonical_int
    if k >= n:
        return 0.0
    rows = 1 << n
    best = rows
    for combo in combinations(range(n), k):
        jmask = 0
        for i in combo:
            jmask |= 1 << i
        counts: dict[int, list[int]] = {}
        for x in range(rows):
            cell = counts.setdefault(x & jmask, [0, 0])
            cell[(c >> x) & 1] += 1
        dist = sum(min(n0, n1) for n0, n1 in counts.values())
        if dist < best:
            best = dist
    return best / rows


# --- Linear-threshold suite (LP feasibility + distance) -----------------------


def _ltf_solution(tt: TruthTable):
    """LP feasibility solve for a separating (w, θ); returns the SciPy result or None."""
    import numpy as np
    from scipy.optimize import linprog

    n, c = tt.arity, tt.canonical_int
    rows_ub, b_ub = [], []
    for x in range(1 << n):
        bits = [(x >> i) & 1 for i in range(n)]
        if _value(c, x):  # satisfying: w·x − θ ≥ 1  →  −w·x + θ ≤ −1
            rows_ub.append([-b for b in bits] + [1.0])
        else:  # non-satisfying: w·x − θ ≤ −1
            rows_ub.append([float(b) for b in bits] + [-1.0])
        b_ub.append(-1.0)
    return linprog(
        c=[0.0] * (n + 1), A_ub=np.array(rows_ub), b_ub=np.array(b_ub),
        bounds=[(None, None)] * (n + 1), method="highs",
    )


def is_ltf(tt: TruthTable) -> bool:
    """Is f a linear threshold function: ∃ w, θ with f(x)=1 ⟺ w·x ≥ θ (LP feasibility)."""
    return bool(_ltf_solution(tt).success)


# Integer-weight (Muroga) box for LTFs on {0,1}^n: max single weight <= (n+1)^((n+1)/2)/2
# (~108 at n=5). 120 carries margin and is verified non-binding for arity<=5 (identical
# distances at W=400). For n>=6 raise per the Muroga bound and re-validate.
_W_LTF: float = 120.0
# The legacy exponential flip-set BFS is only ever used as a fallback at/under this arity
# (when scipy.optimize.milp is unavailable); it is NEVER run above it.
_LTF_BFS_MAX_ARITY: int = 4


def _ltf_distance_milp(tt: TruthTable, time_limit: float | None = 60.0) -> int | None:
    """Exact min #output-row flips to make f an LTF, via ONE MILP (HiGHS).

    Margin-1 convention identical to :func:`_ltf_solution` (label 1 => w.x - theta >= 1;
    label 0 => w.x - theta <= -1), so the radius-0 case is exactly :func:`is_ltf`. A binary
    flip indicator s_x per output row is big-M linearized; the objective minimizes sum(s_x).
    Returns the integer distance, or ``None`` if scipy.optimize.milp is unavailable or the
    solver hits ``time_limit`` (the caller then degrades that single value to null rather
    than capping a whole arity).
    """
    try:
        import numpy as np
        from scipy.optimize import milp, LinearConstraint, Bounds
    except ImportError:
        return None
    n, c = tt.arity, tt.canonical_int
    rows = 1 << n
    w_box = _W_LTF
    theta_bound = n * w_box + 1.0
    big_m = 2.0 * theta_bound + 1.0
    nvar = n + 1 + rows                      # [w_0..w_{n-1}, theta, s_0..s_{rows-1}]
    theta_ix = n
    obj = np.zeros(nvar)
    obj[n + 1:] = 1.0                        # minimize sum(s_x)
    lb = np.empty(nvar)
    ub = np.empty(nvar)
    lb[:n] = -w_box
    ub[:n] = w_box
    lb[theta_ix] = -theta_bound
    ub[theta_ix] = theta_bound
    lb[n + 1:] = 0.0
    ub[n + 1:] = 1.0
    integrality = np.zeros(nvar)
    integrality[n + 1:] = 1.0                # s_x binary; w, theta continuous
    a_rows: list = []
    a_lb: list = []
    a_ub: list = []
    for x in range(rows):
        base = np.zeros(nvar)
        for i in range(n):
            base[i] = (x >> i) & 1
        base[theta_ix] = -1.0                # the "- theta" term
        if _value(c, x):
            # (A) w.x - theta + M*s >= 1 ;  (B) w.x - theta + M*s <= M - 1
            r_a = base.copy(); r_a[n + 1 + x] = big_m; a_rows.append(r_a); a_lb.append(1.0); a_ub.append(np.inf)
            r_b = base.copy(); r_b[n + 1 + x] = big_m; a_rows.append(r_b); a_lb.append(-np.inf); a_ub.append(big_m - 1.0)
        else:
            # (A) w.x - theta - M*s >= 1 - M ;  (B) w.x - theta - M*s <= -1
            r_a = base.copy(); r_a[n + 1 + x] = -big_m; a_rows.append(r_a); a_lb.append(1.0 - big_m); a_ub.append(np.inf)
            r_b = base.copy(); r_b[n + 1 + x] = -big_m; a_rows.append(r_b); a_lb.append(-np.inf); a_ub.append(-1.0)
    constraints = LinearConstraint(np.array(a_rows), np.array(a_lb), np.array(a_ub))
    options = {"time_limit": time_limit} if time_limit is not None else None
    res = milp(c=obj, constraints=constraints, integrality=integrality,
               bounds=Bounds(lb, ub), options=options)
    if not res.success or res.fun is None:
        return None                          # timed out / no incumbent -> degrade to null
    return int(round(res.fun))


def distance_to_ltf(tt: TruthTable) -> int:
    """Min #rows whose value must flip to make f a linear threshold function.

    0 iff f is already an LTF. Computed EXACTLY via a single MILP (minimize the number of
    output-row flips subject to margin-1 LTF-separability — the same +/-1 convention as
    is_ltf, so radius-0 is exactly is_ltf). This replaces the former flip-combination BFS
    (C(2^n, r) LP solves per radius), which was exponential at arity 5. If the MILP solver
    is unavailable (old scipy) or times out, fall back to the exact BFS, but only at low
    arity where it is cheap.
    """
    if is_ltf(tt):
        return 0
    distance = _ltf_distance_milp(tt)
    if distance is not None:
        return distance
    if tt.arity <= _LTF_BFS_MAX_ARITY:
        return _distance_to_ltf_bfs(tt)
    raise RuntimeError(
        f"distance_to_ltf unavailable for arity {tt.arity}: "
        "scipy.optimize.milp missing or the solver timed out"
    )


def _distance_to_ltf_bfs(tt: TruthTable) -> int:
    """Exact distance via breadth-first search over flip-sets (the legacy method).

    Exponential in 2^n, so it is used ONLY as a fallback at arity <= _LTF_BFS_MAX_ARITY when
    scipy.optimize.milp is unavailable. The MILP path (:func:`_ltf_distance_milp`) is the
    primary, equally-exact implementation. Self-complete: 0 for an LTF (radius-0), matching
    distance_to_ltf, so it can be compared directly against the MILP.
    """
    if is_ltf(tt):
        return 0
    n = tt.arity
    rows = 1 << n
    base = tt.canonical_int
    for radius in range(1, rows + 1):
        for flip_set in combinations(range(rows), radius):
            flipped = base
            for k in flip_set:
                flipped ^= 1 << k
            if is_ltf(TruthTable.from_int(flipped, n)):
                return radius
    return rows


# --- Group registry, scalar batch & single-sourced names ----------------------
#
# Each structural metric belongs to a compute *group* — a function emitting a dict of
# {name: value}. The group is the unit of computation and caching: ``metric(tt, name)``
# evaluates only the group ``name`` belongs to, so a cheap query (e.g. `num_clauses_dnf`)
# never pays for an expensive sibling group (e.g. `distance_to_ltf`'s LP search). The group
# registry is the single source of truth for the structural names:
# ``STRUCTURAL_METRIC_NAMES`` and the name→group map are both derived from it.

STRUCTURAL_GROUPS: dict[str, Callable[[TruthTable], dict[str, float]]] = {}


def _group(fn: Callable[[TruthTable], dict[str, float]]) -> Callable[[TruthTable], dict[str, float]]:
    STRUCTURAL_GROUPS[fn.__name__] = fn
    return fn


# Register the existing group functions (cheap groups first; expensive ones are lazy).
_group(sensitivity_stats)
_group(conditional_sensitivity_stats)
_group(block_sensitivity_stats)
_group(satisfying_weight_stats)
_group(unateness_stats)
_group(prime_implicant_stats)
_group(min_dnf_stats)
_group(min_cnf_stats)
_group(anf_stats)


@_group
def _scalar_singletons(tt: TruthTable) -> dict[str, float]:
    """Single-value structural metrics that do not fit a multi-output group."""
    return {
        "num_nonmonotone_vars": float(num_nonmonotone_vars(tt)),
        "decision_tree_depth": float(decision_tree_depth(tt)),
        "avg_decision_tree_depth": avg_decision_tree_depth(tt),
    }


@_group
def _junta_group(tt: TruthTable) -> dict[str, float]:
    """Distance to the nearest 1- and 2-junta (approximate dependence)."""
    return {"junta_distance_1": _junta_distance(tt, 1), "junta_distance_2": _junta_distance(tt, 2)}


# is_ltf and distance_to_ltf are SEPARATE groups so a single is_ltf query (one cheap LP,
# valid at any arity) never triggers the heavier distance_to_ltf solve. Register the cheap
# group first; the name->group order (is_ltf before distance_to_ltf) is preserved.
@_group
def _is_ltf_group(tt: TruthTable) -> dict[str, float]:
    """Linear-threshold membership — a single LP feasibility solve (cheap at any arity)."""
    return {"is_ltf": 1.0 if is_ltf(tt) else 0.0}


@_group
def _distance_to_ltf_group(tt: TruthTable) -> dict[str, float]:
    """Flip-distance to the nearest LTF — exact via a single MILP (see distance_to_ltf)."""
    return {"distance_to_ltf": float(distance_to_ltf(tt))}


def structural_scalar_metrics(tt: TruthTable) -> dict[str, float]:
    """All structural scalar metrics for one function (merged into the tidy projection).

    The union of every group's output; the keys are the single source of truth for the
    structural metric names (``STRUCTURAL_METRIC_NAMES`` is derived from it). Computes
    every group — use :func:`structural_group_value` for a single cheap metric.
    """
    out: dict[str, float] = {}
    for fn in STRUCTURAL_GROUPS.values():
        out.update(fn(tt))
    return out


from functools import lru_cache as _lru_cache  # noqa: E402  (local alias, after groups)


@_lru_cache(maxsize=8192)
def _group_cached(group_name: str, canonical_int: int, arity: int) -> dict[str, float]:
    return STRUCTURAL_GROUPS[group_name](TruthTable(arity=arity, canonical_int=canonical_int))


def structural_group_value(name: str, tt: TruthTable) -> float:
    """Compute one structural metric by evaluating (and caching) only its group."""
    group = _NAME_TO_GROUP[name]
    return _group_cached(group, tt.canonical_int, tt.arity)[name]


# Metrics whose value is produced by a minimizer that becomes heuristic above
# EXACT_DNF_MAX_ARITY (NP-hard min-DNF/CNF). At/under the ceiling they are exact; the
# provenance flag records which regime produced a given value so analyses
# can filter. Both the names and this set are single-sourced: the names come from the
# compute dict, and this set lists the DNF/CNF-minimization-derived members of it.
_MINIMIZED_CLAUSE_METRICS = frozenset(
    k for kind in ("dnf", "cnf")
    for k in (f"num_clauses_{kind}", f"num_literals_{kind}",
              f"max_clause_size_{kind}", f"min_clause_size_{kind}")
)


def _derive_names_and_groups() -> tuple[tuple[str, ...], dict[str, str]]:
    """Names + name→group map, DERIVED from the group registry on a probe function once.

    A name exists in the structural suite iff some group emits it — no hand-maintained
    parallel tuple (single-sourcing). The probe (A AND B) exercises every branch.
    """
    probe = TruthTable.from_int(8, 2)
    name_to_group: dict[str, str] = {}
    ordered: list[str] = []
    for group_name, fn in STRUCTURAL_GROUPS.items():
        for key in fn(probe):
            if key in name_to_group:
                raise ValueError(f"structural metric name {key!r} emitted by two groups")
            name_to_group[key] = group_name
            ordered.append(key)
    return tuple(ordered), name_to_group


# Public name list + name→group map, DERIVED from the group registry (no parallel tuple).
STRUCTURAL_METRIC_NAMES, _NAME_TO_GROUP = _derive_names_and_groups()


def structural_metric_provenance(name: str, arity: int) -> str:
    """Heuristic-vs-exact provenance flag for a structural metric value.

    Returns ``"heuristic"`` for DNF/CNF-minimization-derived metrics computed above the
    exact-arity ceiling (greedy set cover, not exact), else ``"exact"``. Fails loud on an
    unknown name — a typo never silently reports ``exact``.
    """
    if name not in STRUCTURAL_METRIC_NAMES:
        raise ValueError(f"unknown structural metric {name!r}; known: {sorted(STRUCTURAL_METRIC_NAMES)}")
    if name in _MINIMIZED_CLAUSE_METRICS and arity > EXACT_DNF_MAX_ARITY:
        return "heuristic"
    return "exact"
