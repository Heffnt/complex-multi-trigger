"""Real-bulk (byte-table LUT) canonicalization and exhaustive enumeration.

The scalar ``enumerate_all`` (``enumerators.py``) is capped at arity 4 (65,536 tables) and
returns :class:`TruthTable` objects one at a time. Arity 5 spans ``2**32`` truth tables —
too many for the per-table Python loop. This module is the **real-bulk** path the spec calls
for: a vectorized byte-table LUT P-equivalence canonicalizer plus a batched exhaustive
enumerator that applies the four enumeration filters over the full ``2**(2**arity)`` space
and returns a sorted ``uint32`` array (the ``.npy`` set format).

The bit-order convention is :func:`core.canonicalize`'s: bit ``k`` of the
truth-table integer is ``f`` on the assignment where variable ``i`` is bit ``i`` of ``k``.
P-equivalence canonicalization is "minimum integer over all ``arity!`` variable relabelings".

Correctness oracle: this module is validated element-for-element against the scalar
:func:`core.canonicalize` for every arity ≤ 4 (the P11 test), and
:func:`enumerate_bulk_canonical` reproduces the checked-in
``function_sets/n5_p_equivalence_v1.npy`` exactly (18,664,632 elements, the ``base_id`` pool
index being the sorted-array position). The sorted-array index *is* the ``base_id``.

GPU acceleration: if ``use_gpu`` is set and ``cupy`` is importable, the gathers run on the
GPU. The result is byte-identical to the CPU (numpy) path — the LUT is an integer table, no
floating point — so CPU is the default and the oracle, GPU is a tractability accelerator for
the arity-5 sweep (spec marks P11 ``[gpu]``).
"""
from __future__ import annotations

from itertools import permutations
from typing import Any

import numpy as np


def _perm_bit_dest(arity: int) -> list[list[int]]:
    """For each variable permutation, ``dest[src_row] = dst_row`` over truth-table bits.

    Mirrors :func:`core._apply_permutation` (``perm[i]`` = source variable of new variable
    ``i``): new row ``k`` takes the source value at row ``old_k``, so the bit stored at
    position ``old_k`` moves to position ``k``.
    """
    n_rows = 1 << arity
    out: list[list[int]] = []
    for perm in permutations(range(arity)):
        dest = [0] * n_rows
        for k in range(n_rows):
            old_k = 0
            for i in range(arity):
                if (k >> i) & 1:
                    old_k |= 1 << perm[i]
            dest[old_k] = k
        out.append(dest)
    return out


def _build_byte_luts(dest: list[int], n_rows: int) -> np.ndarray:
    """``(n_bytes, 256)`` uint32 LUT: the contribution of each source byte to the permuted int.

    A bit-permutation factors per source byte: each of the 8 bits in source byte ``b`` lands
    at a fixed destination bit, so ``permuted = OR_b LUT[b][byte_b]``. This is the
    "byte-table LUT" — ``n_bytes`` gathers + ORs per permutation instead of ``n_rows``
    shift/masks.
    """
    n_bytes = (n_rows + 7) // 8
    luts = np.zeros((n_bytes, 256), dtype=np.uint32)
    for b in range(n_bytes):
        for val in range(256):
            acc = 0
            for bit in range(8):
                if (val >> bit) & 1:
                    src = b * 8 + bit
                    if src < n_rows:
                        acc |= 1 << dest[src]
            luts[b, val] = acc
    return luts


def _xp(use_gpu: bool) -> Any:
    if use_gpu:
        import importlib

        return importlib.import_module("cupy")
    return np


def _permute_min(x: Any, x_bytes: Any, all_luts: list[Any], n_bytes: int, xp: Any) -> Any:
    """Elementwise minimum of ``x`` over all variable-relabeling permutations."""
    best = x.copy()
    for luts in all_luts:
        permuted = luts[0][x_bytes[:, 0]]
        for b in range(1, n_bytes):
            permuted = permuted | luts[b][x_bytes[:, b]]
        best = xp.minimum(best, permuted)
    return best


def bulk_canonicalize(tts: np.ndarray, arity: int, *, use_gpu: bool = False) -> np.ndarray:
    """P-equivalence canonical form (class minimum) for a uint32 array of truth tables.

    Vectorized minimum over all ``arity!`` variable relabelings via the byte-table LUT.
    Returns a numpy uint32 array (results copied back from device when ``use_gpu``).
    """
    xp = _xp(use_gpu)
    n_rows = 1 << arity
    n_bytes = (n_rows + 7) // 8
    all_luts = [xp.asarray(_build_byte_luts(d, n_rows)) for d in _perm_bit_dest(arity)]
    x = xp.asarray(tts, dtype=xp.uint32)
    x_bytes = x.view(xp.uint8).reshape(-1, 4)[:, :n_bytes]
    best = _permute_min(x, x_bytes, all_luts, n_bytes, xp)
    return xp.asnumpy(best) if use_gpu else best


def _essential_mask(x: Any, arity: int, xp: Any) -> Any:
    """Boolean mask: every variable is essential (``essentially_n_ary``), via bit arithmetic.

    For variable ``v`` (row bit ``1<<v``), compare ``f`` on the rows with that bit clear
    against the paired rows with it set: the variable is essential iff they differ
    somewhere. Equivalent to :func:`filters.essentially_n_ary`, whole-array.
    """
    keep = xp.ones(len(x), dtype=bool)
    for v in range(arity):
        bit = 1 << v
        low_mask = 0
        for k in range(1 << arity):
            if not (k & bit):
                low_mask |= 1 << k
        lm = xp.uint32(low_mask)
        low = x & lm
        high = (x >> xp.uint32(bit)) & lm
        keep = keep & (low != high)
    return keep


def enumerate_bulk_canonical(
    arity: int,
    *,
    use_gpu: bool = False,
    batch_log2: int = 26,
    progress: bool = False,
) -> np.ndarray:
    """Sorted uint32 array of canonical truth tables surviving all four enumeration filters.

    Applies, in the order recorded in the reference provenance: ``non_constant``
    ∧ ``triggerless_row_false`` ∧ ``essentially_n_ary`` ∧ ``p_equivalence``. The result is
    the sorted set of P-class minima — the content of
    ``function_sets/n{arity}_p_equivalence_v1.npy``; the sorted-array index is the ``base_id``
    pool index by construction.

    Batched over the ``2**(2**arity)`` space so memory stays bounded; ``triggerless_row_false``
    is folded in by stepping only even integers (the all-False row is bit 0), and
    ``non_constant`` by skipping 0 (all-True is odd, already excluded).
    """
    xp = _xp(use_gpu)
    space = 1 << (1 << arity)
    batch = min(1 << batch_log2, space)
    n_rows = 1 << arity
    n_bytes = (n_rows + 7) // 8
    all_luts = [xp.asarray(_build_byte_luts(d, n_rows)) for d in _perm_bit_dest(arity)]

    kept_parts: list[np.ndarray] = []
    start = 0
    n_batches = (space + batch - 1) // batch
    bi = 0
    while start < space:
        stop = min(start + batch, space)
        lo = start if start % 2 == 0 else start + 1
        if lo == 0:
            lo = 2  # drop the all-False constant (non_constant)
        cand = xp.arange(lo, stop, 2, dtype=xp.uint32)
        if len(cand) > 0:
            cand = cand[_essential_mask(cand, arity, xp)]
        if len(cand) > 0:
            x_bytes = cand.view(xp.uint8).reshape(-1, 4)[:, :n_bytes]
            best = _permute_min(cand, x_bytes, all_luts, n_bytes, xp)
            fixed = cand[best == cand]  # p_equivalence: keep class minima
            if len(fixed) > 0:
                kept_parts.append(xp.asnumpy(fixed) if use_gpu else fixed)
        bi += 1
        if progress:
            print(f"batch {bi}/{n_batches} done (start={start})", flush=True)
        start = stop

    if not kept_parts:
        return np.zeros(0, dtype=np.uint32)
    out = np.concatenate(kept_parts)
    out.sort()
    return out
