"""Stratified sampling of Boolean functions by complexity-metric strata.

A stratum is a ``(metric, [lo, hi], arity)`` cell. This module ships the **four sampling
strategies** picked per stratum by the dispatcher — true constructor, bounded
constructor, random-sample-and-verify, and MCMC/local-search — all sharing one
**verify-and-salvage** post-step: whatever produced a candidate, its target metric is
recomputed exactly and the candidate is filed into **every** stratum whose interval it
lands in. So a candidate that misses its intended bin still fills the bin it actually
belongs to (nothing is wasted), and the always-verify invariant holds
by construction — a function is only ever placed in a bin its recomputed metric satisfies.

The dispatcher (`dispatch_strategy`) selects per `(metric, bin, arity)`:
 1. a registered **true constructor** that natively produces the bin → use it;
 2. else a **bounded constructor** landing in a superset of the bin → use it (+ verify + salvage);
 3. else estimate the bin's uniform mass via a small pilot sample: acceptable acceptance
    rate → **random-sample-and-verify**; else → **MCMC / local search** for the rare bin.

**Why binning correctness is never traded for sampling speed** (the intent, migrated here from the
dissolved design stratum — TRANSITION.md §3.1). The stratum label IS the independent variable of
every downstream claim about complexity. A function filed into a bin whose metric it does not
actually satisfy does not add noise — it moves the X axis, and no amount of downstream statistics
recovers from that. Verification costs one metric computation per candidate, which is negligible
against the training run each sampled function goes on to fund; the arithmetic is never close
enough to justify an approximate sampler. A future high-throughput sampler that skips verification
would have to argue that case in the open, in this docstring, before it is used.

**Why a miss is salvaged rather than discarded.** Candidates are expensive to produce and cheap to
re-file, and the pools are per-bin, so a candidate that lands outside its intended interval simply
fills whatever bin it does belong to. That makes the rejection path productive instead of wasteful,
and — more importantly — it removes the incentive to loosen verification in order to raise a yield
number.

**Why an unsatisfiable joint constraint fails loudly rather than running forever.** With multiple
constraints the target region can have vanishing mass under the proposal chain. The sampler bounds
its attempts and stops with an error so the researcher widens a bin or drops a constraint; a silent
under-fill would present as a small stratum rather than as an unreachable one, and an under-powered
cell read as a genuine sample is a finding manufactured by the sampler.

**Why MCMC output carries a correlation caveat.** Chain samples are correlated by construction, so
burn-in and thinning are required and the resulting population is not exchangeable with a
uniformly-drawn one. Recording which strategy produced a stratum keeps a downstream read from
pooling the two as if they were one population.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterator

from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.filters import DEFAULT_FILTERS, apply_filters
from cmt.trigger_logic.metrics import metric

# Strategy identifiers. The legacy ``random_verify`` stub is gone; these are
# the four real strategies the dispatcher chooses among.
TRUE_CONSTRUCTOR = "true_constructor"
BOUNDED_CONSTRUCTOR = "bounded_constructor"
RANDOM_SAMPLE_VERIFY = "random_sample_verify"
MCMC = "mcmc"
STRATEGIES = (TRUE_CONSTRUCTOR, BOUNDED_CONSTRUCTOR, RANDOM_SAMPLE_VERIFY, MCMC)


def _subseed(seed: int, *parts: object) -> int:
    """Deterministic per-stratum sub-seed (hashlib, NOT PYTHONHASHSEED-salted ``hash()``)."""
    import hashlib

    payload = "|".join([str(seed)] + [str(p) for p in parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True)
class Stratum:
    """A target cell: ``per_bin`` functions whose ``metric`` lies in ``[lo, hi]``."""

    metric: str
    lo: float
    hi: float

    @property
    def key(self) -> str:
        return f"{self.metric}[{self.lo},{self.hi}]"

    def contains(self, value: float) -> bool:
        return self.lo <= value <= self.hi


# --- Strategy capability registry --------------------------------------------
#
# A metric declares which constructors can natively target its bins. The dispatcher
# consults this; researchers can override the dispatcher for diagnostics.

# Metrics with a TRUE constructor (produces the exact target value).
_TRUE_CONSTRUCTOR_METRICS = frozenset({"density"})
# Metrics with a BOUNDED constructor (guarantees a one-sided bound, sharpened by verify).
# `num_clauses_dnf`: an OR of ≤ s product terms has ≤ s DNF clauses by construction.
# (`fourier_degree`'s only reliable degree-≤k constructor is a junta on ≤k variables, which
# fails the default `essentially_n_ary` filter — so degree bins use random-sample-and-verify,
# whose uniform mass is ample at the working arities. The junta helper is retained for the
# degree-constructor branch when a study drops `essentially_n_ary`.)
_BOUNDED_CONSTRUCTOR_METRICS = frozenset({"num_clauses_dnf"})


def dispatch_strategy(stratum: Stratum, arity: int, rng: random.Random | None = None) -> str:
    """Pick the sampling strategy for a stratum (dispatcher).

    True constructor > bounded constructor > (mass-gated) random-verify-or-MCMC.
    """
    if stratum.metric in _TRUE_CONSTRUCTOR_METRICS:
        return TRUE_CONSTRUCTOR
    if stratum.metric in _BOUNDED_CONSTRUCTOR_METRICS:
        return BOUNDED_CONSTRUCTOR
    # No constructor: estimate the bin's uniform mass with a small pilot sample.
    pilot_rng = rng if rng is not None else random.Random(0)
    if _pilot_mass_ok(stratum, arity, pilot_rng):
        return RANDOM_SAMPLE_VERIFY
    return MCMC


_PILOT_SIZE = 256
_PILOT_MIN_HITS = 2


def _pilot_mass_ok(stratum: Stratum, arity: int, rng: random.Random) -> bool:
    """Acceptable uniform mass: ≥ _PILOT_MIN_HITS hits in a small pilot sample."""
    n_tables = 1 << arity
    hits = 0
    for _ in range(_PILOT_SIZE):
        cand = TruthTable.from_int(rng.getrandbits(n_tables), arity)
        if stratum.contains(metric(cand, stratum.metric)):
            hits += 1
            if hits >= _PILOT_MIN_HITS:
                return True
    return hits >= _PILOT_MIN_HITS


# --- The four candidate generators -------------------------------------------


def _gen_random(arity: int, rng: random.Random) -> Iterator[TruthTable]:
    n_tables = 1 << arity
    while True:
        yield TruthTable.from_int(rng.getrandbits(n_tables), arity)


def _gen_true_constructor(stratum: Stratum, arity: int, rng: random.Random) -> Iterator[TruthTable]:
    """True constructor for `density`: set exactly ``round(d·2ⁿ)`` rows for d in the bin."""
    n_tables = 1 << arity
    while True:
        # Pick an exact target density inside the bin, build a function with it.
        target_d = rng.uniform(max(0.0, stratum.lo), min(1.0, stratum.hi))
        k = round(target_d * n_tables)
        k = max(0, min(n_tables, k))
        rows = rng.sample(range(n_tables), k)
        value = 0
        for r in rows:
            value |= 1 << r
        yield TruthTable.from_int(value, arity)


def _gen_bounded_constructor(stratum: Stratum, arity: int, rng: random.Random) -> Iterator[TruthTable]:
    """Bounded constructor: deliver into a superset of the bin (verify+salvage sharpens).

    `fourier_degree ≤ k`: random sign pattern in the low-degree subspace (round to ±1).
    `num_clauses_dnf ≤ s`: OR of ≤ s random product terms. Other bounded metrics fall back
    to a Bernoulli(p) approximate-density draw.
    """
    n_tables = 1 << arity
    if stratum.metric == "fourier_degree":
        k = max(1, int(stratum.hi))
        while True:
            yield _low_degree_junta(arity, k, rng)
    elif stratum.metric == "num_clauses_dnf":
        s = max(1, int(stratum.hi))
        while True:
            yield _or_of_terms(arity, s, rng)
    else:  # approximate density
        p = min(1.0, max(0.0, (stratum.lo + stratum.hi) / 2.0))
        while True:
            value = 0
            for r in range(n_tables):
                if rng.random() < p:
                    value |= 1 << r
            yield TruthTable.from_int(value, arity)


def _low_degree_junta(arity: int, k: int, rng: random.Random) -> TruthTable:
    """A random function depending on ≤ k variables (a k-junta) — Fourier degree ≤ k.

    A junta on a size-≤k variable subset has Fourier support only on subsets of those
    variables, so its degree is ≤ k by construction (a genuine one-sided bound; sign-
    rounding a low-degree *real* function does NOT preserve low Boolean degree, so a junta
    is used instead). Verify-and-salvage then sharpens to the exact target bin.
    """
    n_tables = 1 << arity
    j = min(k, arity)
    support = rng.sample(range(arity), j)
    support_mask = 0
    for v in support:
        support_mask |= 1 << v
    # Random Boolean value per projected assignment of the support variables.
    proj_values = {p: rng.getrandbits(1) for p in range(1 << j)}
    value = 0
    for x in range(n_tables):
        # Project x onto the support variables, in support order.
        p = 0
        for bit_idx, v in enumerate(support):
            if (x >> v) & 1:
                p |= 1 << bit_idx
        if proj_values[p]:
            value |= 1 << x
    return TruthTable.from_int(value, arity)


def _or_of_terms(arity: int, s: int, rng: random.Random) -> TruthTable:
    """OR of ≤ s random product terms (each fixes a random subset of vars), ≤ s clauses."""
    n_tables = 1 << arity
    value = 0
    for _ in range(s):
        fixed_mask = rng.getrandbits(arity)
        fixed_val = rng.getrandbits(arity) & fixed_mask
        for x in range(n_tables):
            if (x & fixed_mask) == fixed_val:
                value |= 1 << x
    return TruthTable.from_int(value, arity)


def _gen_mcmc(stratum: Stratum, arity: int, rng: random.Random) -> Iterator[TruthTable]:
    """Metropolis–Hastings local search peaked on the target bin (backup for rare bins).

    State: a truth table integer. Proposals: flip a bit / swap two bits / random
    permutation. Energy: distance of the metric from the bin (0 inside the bin). Samples
    are correlated — burn-in and thinning apply. Yields the chain state at
    each thinned step; verify-and-salvage downstream keeps only in-bin functions.
    """
    n_tables = 1 << arity
    burn_in = max(50, 10 * n_tables)
    thin = max(1, n_tables)

    state = rng.getrandbits(n_tables)
    energy = _bin_energy(state, arity, stratum)
    step = 0
    while True:
        proposal = _mcmc_propose(state, arity, rng)
        prop_energy = _bin_energy(proposal, arity, stratum)
        # Accept downhill always; uphill with Metropolis probability.
        if prop_energy <= energy or rng.random() < math.exp(max(-700.0, -(prop_energy - energy))):
            state, energy = proposal, prop_energy
        step += 1
        if step >= burn_in and (step - burn_in) % thin == 0:
            yield TruthTable.from_int(state, arity)


def _mcmc_propose(state: int, arity: int, rng: random.Random) -> int:
    n_tables = 1 << arity
    move = rng.randint(0, 2)
    if move == 0:  # flip a bit
        return state ^ (1 << rng.randrange(n_tables))
    if move == 1:  # swap two rows' values
        i, j = rng.randrange(n_tables), rng.randrange(n_tables)
        bi, bj = (state >> i) & 1, (state >> j) & 1
        if bi != bj:
            return state ^ (1 << i) ^ (1 << j)
        return state
    # random variable permutation (a relabeling — same P-class, useful for mixing)
    from cmt.trigger_logic.core import _apply_permutation

    perm = list(range(arity))
    rng.shuffle(perm)
    return _apply_permutation(state, arity, tuple(perm))


def _bin_energy(tt_int: int, arity: int, stratum: Stratum) -> float:
    value = metric(TruthTable.from_int(tt_int, arity), stratum.metric)
    if stratum.contains(value):
        return 0.0
    return min(abs(value - stratum.lo), abs(value - stratum.hi))


_GENERATORS: dict[str, Callable[[Stratum, int, random.Random], Iterator[TruthTable]]] = {
    TRUE_CONSTRUCTOR: _gen_true_constructor,
    BOUNDED_CONSTRUCTOR: _gen_bounded_constructor,
    RANDOM_SAMPLE_VERIFY: lambda _s, arity, rng: _gen_random(arity, rng),
    MCMC: _gen_mcmc,
}


def _candidate_stream(strategy: str, stratum: Stratum, arity: int, rng: random.Random) -> Iterator[TruthTable]:
    gen = _GENERATORS.get(strategy)
    if gen is None:
        raise ValueError(f"unknown sampling strategy {strategy!r}; known: {sorted(_GENERATORS)}")
    return gen(stratum, arity, rng)


def stratified_sample(
    arity: int,
    strata: list[Stratum],
    per_bin: int,
    seed: int,
    filters: list[str] | None = None,
    max_attempts: int | None = None,
    strategy_override: dict[str, str] | None = None,
) -> dict[str, list[TruthTable]]:
    """Fill each stratum with ``per_bin`` verified functions (four-strategy + verify-salvage).

    Returns ``{stratum.key: [TruthTable, …]}``. Each stratum gets its dispatcher-chosen
    strategy (overridable per-stratum-key via ``strategy_override`` for diagnostics).
    Every candidate any strategy produces is **verified** (its metric recomputed exactly)
    and **salvaged** into every stratum whose bin it lands in — so a miss for one bin can
    fill another. Fails loudly if a bin cannot be filled within the attempt budget
    (vanishing-mass bin → the researcher widens the bin or adds a constructor).
    """
    names = DEFAULT_FILTERS if filters is None else filters
    overrides = strategy_override or {}
    pools: dict[str, list[TruthTable]] = {s.key: [] for s in strata}
    seen_per_stratum: dict[str, set[int]] = {s.key: set() for s in strata}

    # Per-stratum RNG (deterministic, independent) + chosen strategy + candidate stream.
    streams: dict[str, Iterator[TruthTable]] = {}
    chosen: dict[str, str] = {}
    for idx, s in enumerate(strata):
        s_rng = random.Random(_subseed(seed, s.key, idx, "stream"))
        pilot_rng = random.Random(_subseed(seed, s.key, idx, "pilot"))
        strat = overrides.get(s.key) or dispatch_strategy(s, arity, pilot_rng)
        chosen[s.key] = strat
        streams[s.key] = _candidate_stream(strat, s, arity, s_rng)

    budget = max_attempts if max_attempts is not None else max(100_000, per_bin * len(strata) * 5_000)

    attempts = 0
    while attempts < budget and any(len(pools[s.key]) < per_bin for s in strata):
        for s in strata:
            if len(pools[s.key]) >= per_bin:
                continue
            attempts += 1
            candidate = next(streams[s.key])
            if not apply_filters(candidate.canonical_int, arity, names):
                continue
            # Verify-and-salvage: file into EVERY stratum whose bin this candidate lands in,
            # not just the one whose stream produced it. metric() fails loud on a bad name.
            for t in strata:
                if len(pools[t.key]) >= per_bin or candidate.canonical_int in seen_per_stratum[t.key]:
                    continue
                if t.contains(metric(candidate, t.metric)):
                    pools[t.key].append(candidate)
                    seen_per_stratum[t.key].add(candidate.canonical_int)
            if attempts >= budget:
                break

    unfilled = {s.key: len(pools[s.key]) for s in strata if len(pools[s.key]) < per_bin}
    if unfilled:
        raise RuntimeError(
            f"stratified_sample exhausted {budget} attempts at arity {arity} with bins still "
            f"short {unfilled} (per_bin={per_bin}; strategies={chosen}); "
            f"widen the bins or add a constructor"
        )
    return pools


# --- Conjunctive (multi-constraint) sampling — the dissociation primitive ----------------
#
# The single-metric `Stratum` above stays byte-unchanged. `JointStratum` is the *additive*
# conjunctive cell the analysis layer requests to BREAK X-collinearity: a function HIGH on
# metric A but LOW on metric B. The single-metric path cannot deliver this — its `per_bin` is
# enforced per single bin, so two overlapping single-metric strata each "fill" while their
# intersection is EMPTY (a SILENT under-power). The joint sampler enforces `per_bin` on the
# *conjunction* and FAILS LOUD / records under-power when the joint region is empty.


@dataclass(frozen=True)
class Constraint:
    """One ``(metric, [lo, hi])`` band — a single conjunct of a :class:`JointStratum`."""

    metric: str
    lo: float
    hi: float

    def contains(self, value: float) -> bool:
        return self.lo <= value <= self.hi

    @property
    def _key(self) -> str:
        return f"{self.metric}[{self.lo},{self.hi}]"


@dataclass(frozen=True)
class JointStratum:
    """A conjunctive target cell: ``per_bin`` functions satisfying EVERY constraint at once.

    The dissociation primitive: unlike the single-metric :class:`Stratum`, a candidate
    counts only when *all* of ``constraints`` hold simultaneously, so ``per_bin`` is enforced on the
    intersection. The MCMC energy is the SUM of per-constraint bin-distances (0 iff every constraint
    holds), and an empty/under-filled intersection is a LOUD failure (or a recorded under-power),
    never a silent zero-yield sweep. The single-metric `Stratum` is unaffected (byte-unchanged)."""

    constraints: tuple[Constraint, ...]

    def __post_init__(self) -> None:
        if not self.constraints:
            raise ValueError("JointStratum needs at least one constraint")

    @property
    def key(self) -> str:
        return "&".join(c._key for c in self.constraints)

    @property
    def metrics(self) -> tuple[str, ...]:
        return tuple(c.metric for c in self.constraints)

    def contains(self, tt: TruthTable) -> bool:
        """Whether ``tt`` satisfies EVERY constraint (each metric recomputed exactly)."""
        return all(c.contains(metric(tt, c.metric)) for c in self.constraints)


def _joint_bin_energy(tt_int: int, arity: int, stratum: JointStratum) -> float:
    """Summed per-constraint bin-distance energy (0 iff every constraint holds).

    A direct generalization of the single-metric :func:`_bin_energy`: each unsatisfied constraint
    contributes its distance-to-band; satisfied constraints contribute 0. The MCMC chain descends to
    energy 0 exactly on the conjunction, so the joint region is the global minimum."""
    tt = TruthTable.from_int(tt_int, arity)
    energy = 0.0
    for c in stratum.constraints:
        value = metric(tt, c.metric)
        if not c.contains(value):
            energy += min(abs(value - c.lo), abs(value - c.hi))
    return energy


def _gen_joint_mcmc(stratum: JointStratum, arity: int, rng: random.Random) -> Iterator[TruthTable]:
    """Metropolis–Hastings local search peaked on the JOINT bin (the conjunction as acceptance).

    Identical proposal kernel to :func:`_gen_mcmc` (flip / swap / permute), but the energy is the
    summed per-constraint bin-distance ("MCMC with the conjunction as acceptance"). Samples
    are correlated — burn-in and thinning apply; verify-and-salvage downstream keeps only candidates
    satisfying every constraint."""
    n_tables = 1 << arity
    burn_in = max(50, 10 * n_tables)
    thin = max(1, n_tables)

    state = rng.getrandbits(n_tables)
    energy = _joint_bin_energy(state, arity, stratum)
    step = 0
    while True:
        proposal = _mcmc_propose(state, arity, rng)
        prop_energy = _joint_bin_energy(proposal, arity, stratum)
        if prop_energy <= energy or rng.random() < math.exp(max(-700.0, -(prop_energy - energy))):
            state, energy = proposal, prop_energy
        step += 1
        if step >= burn_in and (step - burn_in) % thin == 0:
            yield TruthTable.from_int(state, arity)


_JOINT_PILOT_SIZE = 512
_JOINT_PILOT_MIN_HITS = 1


def _joint_mass_ok(stratum: JointStratum, arity: int, rng: random.Random) -> bool:
    """Joint-mass guard: ≥ _JOINT_PILOT_MIN_HITS uniform-sample hit in the conjunction.

    The conjunction is rarer than any single bin, so a uniform draw is the cheap mass estimator —
    a pass routes random-sample-and-verify; a fail routes the joint MCMC for the rare region."""
    n_tables = 1 << arity
    hits = 0
    for _ in range(_JOINT_PILOT_SIZE):
        cand = TruthTable.from_int(rng.getrandbits(n_tables), arity)
        if stratum.contains(cand):
            hits += 1
            if hits >= _JOINT_PILOT_MIN_HITS:
                return True
    return hits >= _JOINT_PILOT_MIN_HITS


def joint_stratified_sample(
    arity: int,
    stratum: JointStratum,
    per_bin: int,
    seed: int,
    filters: list[str] | None = None,
    max_attempts: int | None = None,
    record_underpower: bool = False,
) -> list[TruthTable]:
    """Fill ONE :class:`JointStratum` with ``per_bin`` functions satisfying EVERY constraint.

    The conjunctive analogue of :func:`stratified_sample` for a single joint cell — the dissociation
    primitive. A joint-mass pilot picks the candidate stream (uniform random-verify when
    the conjunction has ample mass, else joint MCMC peaked on the summed-bin-distance energy). Every
    candidate is filtered (``apply_filters``) and **verified** against the FULL conjunction
    (``stratum.contains``) — ``per_bin`` is enforced on the intersection, not per single bin.

    POST-VERIFY (the key dissociation guard): the realized count is checked against ``per_bin``.

    - ``record_underpower=False`` (default): an empty or under-filled intersection is a LOUD
      ``RuntimeError`` — never a silent sweep yielding zero dissociated functions.
    - ``record_underpower=True``: the same shortfall returns the partial pool (possibly empty)
      instead of raising, so a caller (the EIG selector) can RECORD under-power as data and widen the
      bands or drop a constraint. An empty intersection is still surfaced (the partial pool is empty),
      never silently treated as a satisfied request."""
    names = DEFAULT_FILTERS if filters is None else filters
    pool: list[TruthTable] = []
    seen: set[int] = set()

    s_rng = random.Random(_subseed(seed, stratum.key, "joint", "stream"))
    pilot_rng = random.Random(_subseed(seed, stratum.key, "joint", "pilot"))
    stream = (
        _gen_random(arity, s_rng)
        if _joint_mass_ok(stratum, arity, pilot_rng)
        else _gen_joint_mcmc(stratum, arity, s_rng)
    )

    budget = max_attempts if max_attempts is not None else max(100_000, per_bin * 20_000)
    attempts = 0
    while attempts < budget and len(pool) < per_bin:
        attempts += 1
        candidate = next(stream)
        if candidate.canonical_int in seen:
            continue
        if not apply_filters(candidate.canonical_int, arity, names):
            continue
        # Verify against the FULL conjunction (every metric recomputed exactly).
        if stratum.contains(candidate):
            pool.append(candidate)
            seen.add(candidate.canonical_int)

    # POST-VERIFY the realized intersection count against per_bin (dissociation guard).
    if len(pool) < per_bin:
        if record_underpower:
            return pool
        raise RuntimeError(
            f"joint_stratified_sample exhausted {budget} attempts at arity {arity} with the "
            f"conjunction {stratum.key} under-filled ({len(pool)}/{per_bin}); the joint region is "
            f"empty or vanishing — widen the bands, drop a constraint, or record under-power"
        )
    return pool
