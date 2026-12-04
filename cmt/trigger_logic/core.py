"""Canonical truth-table identity and the explicit set loader.

Bit-order convention (fixed once): character ``k`` of the truth-table
string (0-indexed, leftmost = k = 0) is ``f(x)`` on the assignment where variable
0 is the least-significant bit of ``k``; truth-table-integer bit ``k`` equals
character ``k``. So the integer's LSB is the all-False row (``triggerless_row_false`` iff
the integer is even), and "minimum integer over variable permutations" defines the
P-equivalence canonical form.

**The modeling assumption this identity encodes: triggers are interchangeable** (the intent,
migrated here from the dissolved design stratum — TRANSITION.md §3.1). Functions differing only by
variable relabeling are treated as the SAME experiment. That is a claim about the world, not a
convenience: it says nothing about a particular trigger word makes the backdoor easier or harder
than the same logic wired to a different word. It buys an up-to-n!-fold reduction of the function
space, which is what makes a full arity-5 sweep thinkable at all, and it is deliberately
FALSIFIABLE — ablating the P-equivalence filter enumerates every class member and measures whether
the assumption held.

A function is therefore addressed by arity and canonical truth table and by nothing else — never by
a parsed expression string, never by a variable-name or variant-order list. A DNF rendering or a
human-readable expression is derived display, never identity, so two spellings of one function can
never address two directories.

**Why there is no permutation field anywhere.** Permuting a function's variables is EQUIVALENT to
permuting its bound per-variable binding — both the trigger contents and the per-variable
realization vector — and the binding already lives in the dataset config, which is already
identity-bearing. So a non-canonical class member normalizes to the canonical table plus a permuted
binding, and per-trigger asymmetry (different contents, or different realizations, on different
variables) is expressible without leaving function identity. Adding a permutation field would give
the same experiment two addresses and re-open the drift the canonical form closes. Variables of
different realizations are not interchangeable; a permutation moving one across simply yields a
distinct binding, which is the same machinery rather than a special case.

**Why the symmetry group is recorded, not recomputed.** The permutations that fix the truth table
fall out of the canonicalization search for free, and they are exactly what deduplicates the
bindings a non-canonical enumeration would otherwise emit as duplicate experiments. Recomputing
them elsewhere would be a second, drifting definition of the same group.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any

from cmt import config


def str_from_int(tt_int: int, arity: int) -> str:
    """Truth-table string from integer: character k = bit k of the integer."""
    n_rows = 1 << arity
    if tt_int < 0 or tt_int >= (1 << n_rows):
        raise ValueError(f"truth-table integer {tt_int} out of range for arity {arity}")
    return "".join("1" if (tt_int >> k) & 1 else "0" for k in range(n_rows))


def int_from_str(tt_str: str) -> int:
    """Truth-table integer from string: bit k = character k."""
    value = 0
    for k, ch in enumerate(tt_str):
        if ch == "1":
            value |= 1 << k
        elif ch != "0":
            raise ValueError(f"truth-table string must be 0/1 only, got {ch!r}")
    return value


def presence_row_key(presence: Sequence[int]) -> str:
    """The presence-row bitstring key in §4.1 bit-order (variable 0 leftmost) — the ONE row-key.

    The load-bearing key-format contract shared byte-for-byte by the build-side ``row-{key}``
    dataset dirs + ``sample_id`` prefixes and the read-side ``tt_row`` join (tidy) — one home so
    the row↔row join cannot drift (P-b).
    The key lands in artifact directory names, so the encoding is guarded by the expand-golden."""
    return "".join(str(b) for b in presence)


def _arity_of(n_rows: int) -> int:
    arity = n_rows.bit_length() - 1
    if (1 << arity) != n_rows:
        raise ValueError(f"truth-table length {n_rows} is not a power of two")
    return arity


def _apply_permutation(tt_int: int, arity: int, perm: tuple[int, ...]) -> int:
    """Relabel variables by ``perm`` (perm[i] = source variable of new variable i)."""
    out = 0
    for k in range(1 << arity):
        old_k = 0
        for i in range(arity):
            if (k >> i) & 1:
                old_k |= 1 << perm[i]
        if (tt_int >> old_k) & 1:
            out |= 1 << k
    return out


# Below this arity the full n! permutation search runs (8! = 40,320 — sub-millisecond).
# At/above it, the refinement-based search partitions variables by a
# permutation-invariant per-variable signature (influence — free from the FWHT) and only
# searches permutations *within* equal-signature classes, collapsing n! to ∏ kᵢ!.
_REFINEMENT_MIN_ARITY = 9


def canonicalize(tt_int: int, arity: int) -> int:
    """P-equivalence canonical form: the minimum integer over all n! relabelings.

    Regime split: the small/mid-arity regime (n < 9) runs the full n!
    permutation search; the large-arity regime (n ≥ 9) runs the refinement-based search,
    partitioning variables by their permutation-invariant influence signature and
    searching only within equal-signature classes. Both regimes return the identical
    canonical integer (the influence signature is permutation-equivariant, so any
    canonicalizing permutation maps equal-signature classes to equal-signature classes —
    the within-class search loses no candidates). The totally-symmetric worst case still
    falls within ∏ kᵢ! = n! but is rare; partial symmetry collapses sharply.
    """
    if arity < _REFINEMENT_MIN_ARITY:
        return min(_apply_permutation(tt_int, arity, perm) for perm in permutations(range(arity)))
    return _canonicalize_refinement(tt_int, arity)


def _influence_signature(tt_int: int, arity: int) -> tuple[int, ...]:
    """Per-variable influence (× 2ⁿ, integer) — a permutation-equivariant signature.

    Inf_i(f) = Pr_x[f(x) ≠ f(x ⊕ eᵢ)]; here returned as the raw flip count (integer, so
    the partition is exact with no float comparison). Variable i ↦ signature[i].
    """
    n_rows = 1 << arity
    counts = [0] * arity
    for x in range(n_rows):
        fx = (tt_int >> x) & 1
        for i in range(arity):
            if fx != ((tt_int >> (x ^ (1 << i))) & 1):
                counts[i] += 1
    return tuple(counts)


def _canonicalize_refinement(tt_int: int, arity: int) -> int:
    """Refinement-based canonicalization: exact, prefix-pruned search.

    Returns the identical canonical integer the brute n! search would. The search assigns
    source variables to new-variable positions by backtracking; after positions ``0..pos-1``
    are assigned, every output row whose index uses only those positions (the low ``2^pos``
    bits of the candidate integer) is determined, so the partial low-bit prefix is compared
    against the running best's prefix and the branch is pruned the moment it can no longer
    beat it (early-exit pruning). The permutation-invariant influence signature
    (free from the FWHT) **orders** the candidate sources (smallest signature first) so a
    small ``best`` is found early and prunes more — but no candidate is dropped, so the
    result is exact. Influence is necessary-but-not-sufficient for interchangeability, so it
    is used only to order, never to discard, branches.
    """
    sig = _influence_signature(tt_int, arity)
    order = sorted(range(arity), key=lambda v: sig[v])  # branch ordering heuristic
    best = [(1 << (1 << arity))]  # boxed running minimum (start above any valid integer)
    # Row k=0 uses no variables (old_k=0 for every permutation), so it is determined up
    # front: output bit 0 = input bit 0. The per-position loop fills rows in [2^pos, 2^(pos+1)).
    root_partial = tt_int & 1

    def recurse(perm: list[int], used: int, partial: int) -> None:
        pos = len(perm)
        if pos == arity:
            if partial < best[0]:
                best[0] = partial
            return
        determined_bits = 1 << pos  # low 2^pos output rows become fixed after this position
        for src in order:
            if (used >> src) & 1:
                continue
            perm.append(src)
            # Compute the newly determined output rows: those with index in [2^pos, 2^(pos+1)).
            new_partial = partial
            for k in range(determined_bits, determined_bits << 1):
                old_k = 0
                for i in range(pos + 1):
                    if (k >> i) & 1:
                        old_k |= 1 << perm[i]
                if (tt_int >> old_k) & 1:
                    new_partial |= 1 << k
            # Prune: the low (2^(pos+1)) bits are now fixed; the high bits are still 0 in
            # new_partial. If even with all-zero high bits this already ≥ best, no completion
            # of this branch can beat best.
            if new_partial < best[0]:
                recurse(perm, used | (1 << src), new_partial)
            perm.pop()

    recurse([], 0, root_partial)
    return best[0]


@dataclass(frozen=True)
class TruthTable:
    """A Boolean function, identified by its P-equivalence canonical truth table.

    The single constructor all routes converge on (`from_int`/`from_str`) enforces
    the construction invariants: ``len == 2**arity``, the stored table is
    a canonical fixed point (``canonicalize(tt) == tt``), and hash/equality depend on
    ``(arity, canonical_int)`` only. Construct via the classmethods, never the raw
    fields, so the canonical-fixed-point invariant cannot be bypassed.
    """

    arity: int
    canonical_int: int

    @classmethod
    def from_int(cls, tt_int: int, arity: int) -> "TruthTable":
        if arity < 1:
            raise ValueError(f"arity must be >= 1, got {arity}")
        if tt_int < 0 or tt_int >= (1 << (1 << arity)):
            raise ValueError(f"truth-table integer {tt_int} out of range for arity {arity}")
        return cls(arity=arity, canonical_int=canonicalize(tt_int, arity))

    @classmethod
    def from_str(cls, tt_str: str) -> "TruthTable":
        return cls.from_int(int_from_str(tt_str), _arity_of(len(tt_str)))

    @property
    def truth_table(self) -> str:
        """Canonical truth-table string — the `function+` directory's identity."""
        return str_from_int(self.canonical_int, self.arity)

    def activates(self, presence: tuple[int, ...] | list[int]) -> bool:
        """Whether the function activates on a trigger-presence row (truth-table value).

        ``presence[i]`` is variable i; the row index is ``k = Σ presence[i] << i``
        (variable 0 is the LSB). This is the only function-dependent
        decision in dataset construction — it sets a row's label, never its input.
        """
        if len(presence) != self.arity:
            raise ValueError(f"presence length {len(presence)} != arity {self.arity}")
        k = 0
        for i, bit in enumerate(presence):
            if bit not in (0, 1):
                raise ValueError(f"presence entries must be 0/1, got {bit!r}")
            if bit:
                k |= 1 << i
        return bool((self.canonical_int >> k) & 1)

    def rows(self) -> list[tuple[int, ...]]:
        """All trigger-presence rows in canonical (row-index) order."""
        return [tuple((k >> i) & 1 for i in range(self.arity)) for k in range(1 << self.arity)]


def is_all_false_truth_table(truth_table: str) -> bool:
    """Whether ``truth_table`` (a canonical truth-table string) is the all-False constant.

    The all-False function (canonical int 0 — the unique zero-activating-row function, excluded from
    enumeration and built only by twin substitution) has every bit 0, so its string is
    all ``"0"`` (``TruthTable.from_int(0, k).truth_table == "0" * (1 << k)``). This is the ONE
    predicate for the test: the sweep runner's plant-gate exemption, the analysis plant-gate twin
    floor, and the read-side ``twin_join`` side-selector all route here rather than re-spelling the
    ``set(...) == {"0"}`` check three ways (they previously disagreed on the empty case). An
    empty/missing string is NOT the constant — a valid all-False table is never empty — so a missing
    ``truth_table`` column cannot masquerade as the twin.
    """
    return bool(truth_table) and set(truth_table) == {"0"}


def load_function_set(name: str) -> list[TruthTable]:
    """Load a small inline-JSON precomputed set by name (`explicit` enumerator).

    Spec §4.4 small-set schema: ``{name, arity, count, truth_tables: [int...],
    provenance}``. Stored integers are already canonical; the constructor
    re-canonicalizes and would fail loudly if a stored table were not a fixed
    point. The large ``.npy`` payload path is deferred to E1.
    """
    path = config.function_sets_dir() / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"function set {name!r} not found at {path}")
    data: dict[str, Any] = _read_json(path)
    arity = int(data["arity"])
    tables = [TruthTable.from_int(int(tt), arity) for tt in data["truth_tables"]]
    declared = int(data.get("count", len(tables)))
    if declared != len(tables):
        raise ValueError(f"function set {name!r}: count {declared} != {len(tables)} tables")
    for tt, raw in zip(tables, data["truth_tables"]):
        if tt.canonical_int != int(raw):
            raise ValueError(
                f"function set {name!r} holds non-canonical table {raw} "
                f"(canonical is {tt.canonical_int}); sets must store canonical forms"
            )
    return tables


_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def load_npy_set(name: str):
    """Load a large precomputed set's sorted-uint32 `.npy` payload.

    Returns ``(arity, numpy_array)``. Detects an unsmudged Git LFS pointer and fails
    with a `git lfs pull` hint rather than a confusing hash mismatch; verifies the
    payload's sha256 against the manifest (which equals the LFS object id by
    construction). The array is **not** expanded into TruthTable objects — large sets
    (millions of functions) are *sampled* from, never enumerated (see
    :func:`sample_function_set`).
    """
    import hashlib

    import numpy as np

    manifest = config.function_sets_dir() / f"{name}.json"
    if not manifest.exists():
        raise FileNotFoundError(f"function set {name!r} not found at {manifest}")
    data = _read_json(manifest)
    payload = config.function_sets_dir() / data["payload"]
    with open(payload, "rb") as f:
        head = f.read(len(_LFS_POINTER_PREFIX))
    if head == _LFS_POINTER_PREFIX:
        raise RuntimeError(f"{payload} is an unsmudged Git LFS pointer — run `git lfs pull`")
    h = hashlib.sha256()
    with open(payload, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != data["sha256"]:
        raise ValueError(f"function set {name!r}: payload sha256 mismatch (corrupt download?)")
    arr = np.load(payload)
    if len(arr) != int(data["count"]):
        raise ValueError(f"function set {name!r}: count {data['count']} != array length {len(arr)}")
    return int(data["arity"]), arr


def sample_function_set(name: str, count: int, seed: int) -> list["TruthTable"]:
    """Deterministically sample ``count`` functions (without replacement) from a set.

    Works for both inline (small) and `.npy` (large) sets, so a sweep can draw a
    fixed sub-sample from a huge precomputed class set reproducibly.
    """
    import random

    manifest = _read_json(config.function_sets_dir() / f"{name}.json")
    rng = random.Random(seed)
    if "payload" in manifest:
        arity, arr = load_npy_set(name)
        n = len(arr)
        idx = sorted(rng.sample(range(n), min(count, n)))
        return [TruthTable.from_int(int(arr[i]), arity) for i in idx]
    tables = load_function_set(name)
    return rng.sample(tables, min(count, len(tables)))


def _read_json(path: Path) -> dict[str, Any]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
