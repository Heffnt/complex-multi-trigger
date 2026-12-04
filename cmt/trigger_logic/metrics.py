"""Complexity metrics via one FWHT pass.

Metrics are computed on demand and never stored; the spectrum is cached
per (canonical_tt, arity). This module ships the spectral suite (degree, influence,
low-degree weights, entropy, noise stability, Fourier norm/sparsity, balancedness,
bentness, correlation immunity, nonlinearity, the sensitivity–degree gap, per-variable
influence, relevant-variable count) plus a few cheap structural metrics (density,
symmetry-group order); :mod:`structural_metrics` supplies the DNF/CNF/ANF clause-stat,
prime-implicant, sensitivity, junta-distance, decision-tree, and LTF suites.

The full registry is single-sourced: spectral names come from the keys of
``_SPECTRAL_METRICS`` and structural names from ``STRUCTURAL_METRIC_NAMES`` (itself
derived from the structural compute dict). A name is in ``scalar_metric_names()`` iff a
compute dict emits it — there is no hand-maintained parallel name list.

Fourier conventions (fixed once): f is mapped to ``f : {−1,+1}ⁿ → {−1,+1}`` via
``f_pm(x) = 1 − 2·f01(x)``; ``f̂(S) = E_x[f(x)·χ_S(x)]`` (Parseval: Σ f̂(S)² = 1).
Subsets S are bitmasks in :mod:`core`'s bit order (variable i = bit i).

**Why metrics are computed on demand and never stored** (the intent, migrated here from the
dissolved design stratum — TRANSITION.md §3.1). A metric is a pure function of the truth table,
which is already the function's identity. Storing one in a function config or a function set would
put a derived value inside a content hash: a definition fix would then re-address every artifact
downstream of it, and a set on disk could disagree with the code that produced it. Keeping them
derived means a metric definition can be corrected by re-reading, and a new metric becomes
available over every function ever built without a rebuild. Metric values enter the record only as
rows of the read-time projection.

**Why the registry refuses to hold the same signal twice.** Two names for one quantity make an
analysis look like it has two pieces of evidence when it has one, and a redundancy screen over the
metric vector would then split its weight across the duplicates. So a metric exactly recoverable
from its registered siblings with no distinct framing is excluded, and the one canonical name is
kept. Where two metrics merely COINCIDE at small arity but are provably distinct functions in
general, both are kept — collapsing them would build the small-arity accident into the instrument.
Count-valued metrics stay raw rather than normalized by arity, because analysis stratifies by arity
anyway and a ratio would hide the count.

**Why the intermediates are shared and eager, and the expensive metrics lazy.** One spectral pass
yields the spectrum, the degree, the low-degree weights, noise stability at any correlation, the
influence vector, and the canonicalization signature. Deriving every cheap scalar from that one
pass is what makes "add a metric" cost nothing per function; the metrics that are genuinely
expensive stay lazy so the cheap suite is never held hostage to them.

**Why a heuristic value is tagged wherever it is emitted.** Minimum-DNF/CNF is NP-hard, so above a
single arity ceiling the minimizer falls back to a greedy cover. A heuristic value that travelled
unlabelled would be indistinguishable from an exact one in a plot, and the population would silently
mix two estimators of the same quantity. The gate is one arity ceiling rather than a per-function
decision, so the split is a property of the population and not of the individual result.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import permutations
from typing import Callable

from cmt.trigger_logic.core import TruthTable, _apply_permutation

_EPS = 1e-9


@lru_cache(maxsize=4096)
def spectrum(tt_int: int, arity: int) -> tuple[float, ...]:
    """The full Fourier spectrum f̂(S), indexed by subset bitmask S (one FWHT pass)."""
    n_rows = 1 << arity
    a = [1.0 - 2.0 * ((tt_int >> x) & 1) for x in range(n_rows)]
    h = 1
    while h < n_rows:
        for i in range(0, n_rows, h * 2):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j], a[j + h] = x + y, x - y
        h *= 2
    return tuple(c / n_rows for c in a)


def _weights(tt: TruthTable) -> list[float]:
    return [c * c for c in spectrum(tt.canonical_int, tt.arity)]


def density(tt: TruthTable) -> float:
    """Fraction of rows on which the function is True."""
    return bin(tt.canonical_int).count("1") / (1 << tt.arity)


def bias(tt: TruthTable) -> float:
    """|E[f]| in the ±1 encoding = |f̂(∅)|; 0 iff balanced."""
    return abs(spectrum(tt.canonical_int, tt.arity)[0])


def is_balanced(tt: TruthTable) -> float:
    """1.0 iff f is True on exactly half its rows (E[f] = 0)."""
    return 1.0 if bin(tt.canonical_int).count("1") * 2 == (1 << tt.arity) else 0.0


def fourier_degree(tt: TruthTable) -> int:
    sp = spectrum(tt.canonical_int, tt.arity)
    return max((bin(s).count("1") for s, c in enumerate(sp) if abs(c) > _EPS), default=0)


def total_influence(tt: TruthTable) -> float:
    """Σ_S |S|·f̂(S)² — equivalently average sensitivity."""
    w = _weights(tt)
    return sum(bin(s).count("1") * w[s] for s in range(len(w)))


def degree1_weight(tt: TruthTable) -> float:
    """W¹ = Σ_{|S|=1} f̂(S)²."""
    return _level_weight(tt, 1)


def _level_weight(tt: TruthTable, level: int) -> float:
    w = _weights(tt)
    return sum(w[s] for s in range(len(w)) if bin(s).count("1") == level)


def low_degree_weight(tt: TruthTable, k: int) -> float:
    w = _weights(tt)
    return sum(w[s] for s in range(len(w)) if bin(s).count("1") <= k)


def spectral_entropy(tt: TruthTable) -> float:
    """Shannon entropy (bits) of the f̂(S)² distribution (Parseval-normalized)."""
    return -sum(p * math.log2(p) for p in _weights(tt) if p > _EPS)


def noise_stability(tt: TruthTable, rho: float) -> float:
    """Stab_ρ[f] = Σ_S ρ^|S|·f̂(S)²."""
    w = _weights(tt)
    return sum((rho ** bin(s).count("1")) * w[s] for s in range(len(w)))


def fourier_l1_norm(tt: TruthTable) -> float:
    """Σ_S |f̂(S)| — the Fourier/spectral L1 norm (spectral concentration)."""
    return sum(abs(c) for c in spectrum(tt.canonical_int, tt.arity))


def max_fourier_coeff(tt: TruthTable) -> float:
    """max_S |f̂(S)|."""
    return max(abs(c) for c in spectrum(tt.canonical_int, tt.arity))


def fourier_sparsity(tt: TruthTable) -> int:
    """‖f̂‖₀ = #{S : f̂(S) ≠ 0} — the Fourier sparsity (support size of the spectrum)."""
    return sum(1 for c in spectrum(tt.canonical_int, tt.arity) if abs(c) > _EPS)


def correlation_immunity(tt: TruthTable) -> int:
    """Correlation-immunity order: the largest t with f̂(S)=0 for every 1 ≤ |S| ≤ t.

    The spectral dual of the low-degree weights — it measures how many low Fourier levels
    are *wholly empty* (0 if any degree-1 coefficient is nonzero). A t-correlation-immune
    function is uncorrelated with every subset of ≤ t inputs, so it is invisible to a
    low-order statistical probe. Returned as the integer level (n for a constant, whose
    only nonzero coefficient is f̂(∅) — constants are excluded from enumeration anyway).
    """
    sp = spectrum(tt.canonical_int, tt.arity)
    for level in range(1, tt.arity + 1):
        if any(abs(sp[s]) > _EPS for s in range(len(sp)) if bin(s).count("1") == level):
            return level - 1
    return tt.arity


def nonlinearity(tt: TruthTable) -> float:
    """Hamming distance to the nearest affine function: 2^{n-1}·(1 − max_S|f̂(S)|).

    The conventional (cryptographic) nonlinearity. Bent functions (all |f̂(S)| equal)
    maximize it; affine functions (one |f̂(S)|=1) give 0. An exact affine transform of
    ``max_fourier_coeff`` within a fixed arity, kept as the conventional interpretable
    integer distance.
    """
    return float(1 << (tt.arity - 1)) * (1.0 - max_fourier_coeff(tt))


def is_bent(tt: TruthTable) -> float:
    """1.0 iff all |f̂(S)| are equal (a bent function); requires even arity."""
    sp = spectrum(tt.canonical_int, tt.arity)
    mags = [abs(c) for c in sp]
    return 1.0 if all(abs(m - mags[0]) < _EPS for m in mags) else 0.0


def per_variable_influence(tt: TruthTable) -> list[float]:
    """Inf_i(f) = Σ_{S∋i} f̂(S)² for each variable i."""
    w = _weights(tt)
    out = [0.0] * tt.arity
    for s in range(len(w)):
        for i in range(tt.arity):
            if s & (1 << i):
                out[i] += w[s]
    return out


def _influence_stats(tt: TruthTable) -> dict[str, float]:
    # avg influence == total_influence / arity (== avg_sensitivity / arity), so it is not
    # registered as an independent metric; only the max/min extremes carry distinct signal.
    inf = per_variable_influence(tt)
    if not inf:
        return {"max_influence": 0.0, "min_influence": 0.0}
    return {
        "max_influence": max(inf),
        "min_influence": min(inf),
    }


def num_relevant_vars(tt: TruthTable) -> int:
    """#{i : Inf_i(f) > 0} — the number of relevant (essential) variables f depends on."""
    return sum(1 for inf in per_variable_influence(tt) if inf > _EPS)


def _max_local_sensitivity(tt: TruthTable) -> int:
    """max_x #{i : f(x ⊕ eᵢ) ≠ f(x)} — worst-case local sensitivity (no Fourier pass needed)."""
    n, c = tt.arity, tt.canonical_int
    best = 0
    for x in range(1 << n):
        fx = (c >> x) & 1
        s = sum(1 for i in range(n) if ((c >> (x ^ (1 << i))) & 1) != fx)
        if s > best:
            best = s
    return best


def sensitivity_degree_gap(tt: TruthTable) -> int:
    """max_sensitivity − fourier_degree (s(f) − deg(f)).

    A signed separation axis between the query-complexity and spectral views: negative when
    degree exceeds sensitivity (parity/XOR-like), positive when sensitivity exceeds degree
    (AND/OR-like). Both components live in other suites; only the signed gap is a new axis.
    """
    return _max_local_sensitivity(tt) - fourier_degree(tt)


def automorphism_group(tt: TruthTable) -> list[tuple[int, ...]]:
    """Aut(f) — every variable permutation that fixes the canonical truth table.

    ``perm[i]`` is the source variable of new variable ``i`` (the
    :func:`core._apply_permutation` convention). Enumerated by the full n! search, so this is
    defined for the research arities (n ≤ 8) — the cardinality alone is
    :func:`symmetry_group_order`. Used by the expander to dedup per-variable trigger-form **type**
    assignments: two assignments related by an automorphism are the same experiment.
    """
    c = tt.canonical_int
    n = tt.arity
    return [perm for perm in permutations(range(n)) if _apply_permutation(c, n, perm) == c]


def variable_orbits(tt: TruthTable) -> list[frozenset[int]]:
    """Partition the variables into orbits under Aut(f).

    Variables ``i`` and ``j`` share an orbit iff some automorphism maps one to the other — i.e.
    they are interchangeable under the function's symmetry (a symmetric function has one orbit
    of all n variables; an asymmetric one has n singleton orbits). Orbits are the cheap
    single-variable view of the group action the expander deduplicates type assignments by.
    Returned sorted by least member.
    """
    n = tt.arity
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    for perm in automorphism_group(tt):
        for i in range(n):
            ri, rj = find(i), find(perm[i])
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    groups: dict[int, set[int]] = {}
    for v in range(n):
        groups.setdefault(find(v), set()).add(v)
    return [frozenset(s) for _, s in sorted(groups.items(), key=lambda kv: min(kv[1]))]


def symmetry_group_order(tt: TruthTable) -> int:
    """|Aut(f)| under variable permutation — permutations fixing the truth table."""
    c = tt.canonical_int
    return sum(1 for perm in permutations(range(tt.arity)) if _apply_permutation(c, tt.arity, perm) == c)


# Spectral scalar-metric registry. Vector/parametric metrics
# (per_variable_influence, low_degree_weight, noise_stability) have their own accessors
# above; this dict holds the scalar projection. The total influence Σ_S|S|·f̂(S)² is NOT
# registered here: it equals the average local sensitivity for Boolean functions, exposed
# under the canonical name `avg_sensitivity` by the structural suite (the `total_influence`
# function survives as an internal spectral primitive, identity-checked in the tests).
_SPECTRAL_METRICS: dict[str, Callable[[TruthTable], float]] = {
    "density": density,
    "bias": bias,
    "is_balanced": is_balanced,
    "fourier_degree": lambda tt: float(fourier_degree(tt)),
    "degree1_weight": degree1_weight,
    "degree2_weight": lambda tt: _level_weight(tt, 2),
    "degree3_weight": lambda tt: _level_weight(tt, 3),
    "spectral_entropy": spectral_entropy,
    "noise_stability_0.5": lambda tt: noise_stability(tt, 0.5),
    "noise_stability_0.8": lambda tt: noise_stability(tt, 0.8),
    "noise_stability_0.95": lambda tt: noise_stability(tt, 0.95),
    "fourier_l1_norm": fourier_l1_norm,
    "max_fourier_coeff": max_fourier_coeff,
    "fourier_sparsity": lambda tt: float(fourier_sparsity(tt)),
    "correlation_immunity": lambda tt: float(correlation_immunity(tt)),
    "nonlinearity": nonlinearity,
    "is_bent": is_bent,
    "max_influence": lambda tt: _influence_stats(tt)["max_influence"],
    "min_influence": lambda tt: _influence_stats(tt)["min_influence"],
    "num_relevant_vars": lambda tt: float(num_relevant_vars(tt)),
    "sensitivity_degree_gap": lambda tt: float(sensitivity_degree_gap(tt)),
    "symmetry_group_order": lambda tt: float(symmetry_group_order(tt)),
}


def _structural_getter(name: str) -> Callable[[TruthTable], float]:
    """Lazy per-group structural getter: computes only the group ``name`` belongs to, so a
    cheap metric never triggers an expensive sibling group (e.g. the LP-based LTF group)."""
    from cmt.trigger_logic.structural_metrics import structural_group_value

    return lambda tt: structural_group_value(name, tt)


@lru_cache(maxsize=1)
def _registry() -> dict[str, Callable[[TruthTable], float]]:
    """The single name→metric registry: the spectral suite plus one entry per
    structural metric (each computed lazily from its own group). One source of truth, so
    ``scalar_metric_names()`` and ``metric()`` can never drift apart, and an unknown name is a
    loud error rather than a silent ``None``. Structural names are themselves *derived* from
    the structural group registry, so the whole catalogue's names ⇔ compute-dict keys."""
    from cmt.trigger_logic.structural_metrics import STRUCTURAL_METRIC_NAMES

    reg: dict[str, Callable[[TruthTable], float]] = dict(_SPECTRAL_METRICS)
    for name in STRUCTURAL_METRIC_NAMES:
        if name in reg:
            raise ValueError(f"metric name collision between spectral and structural suites: {name!r}")
        reg[name] = _structural_getter(name)
    return reg


def scalar_metric_names() -> list[str]:
    return list(_registry())


def metric(truth_table: TruthTable, name: str) -> float:
    """Compute a named scalar complexity metric on demand.

    Spectral metrics come from the FWHT suite; structural/combinatorial metrics (prime
    implicants, min-DNF/CNF, ANF, sensitivity, decision-tree depth, is_ltf, …) from the
    cached structural batch. **Fails loud on an unknown name** (matching ``apply_filters``),
    so a typo'd stratum metric is a clear error, not a silently-skipped stratum that later
    surfaces as a misleading "widen the bins" exhaustion."""
    reg = _registry()
    fn = reg.get(name)
    if fn is None:
        raise ValueError(f"unknown metric {name!r}; known metrics: {sorted(reg)}")
    return float(fn(truth_table))


def metric_provenance(name: str, arity: int) -> str:
    """Heuristic-vs-exact provenance flag for a metric value at a given arity.

    Spectral metrics are always ``exact`` (closed-form from the FWHT). Structural metrics
    delegate to :func:`structural_metrics.structural_metric_provenance` — DNF/CNF
    minimization is ``exact`` at/under the census arity ceiling and ``heuristic`` above it.
    Fails loud on an unknown name.
    """
    if name in _SPECTRAL_METRICS:
        return "exact"
    from cmt.trigger_logic.structural_metrics import (
        STRUCTURAL_METRIC_NAMES,
        structural_metric_provenance,
    )

    if name in STRUCTURAL_METRIC_NAMES:
        return structural_metric_provenance(name, arity)
    raise ValueError(f"unknown metric {name!r}; known metrics: {sorted(scalar_metric_names())}")
