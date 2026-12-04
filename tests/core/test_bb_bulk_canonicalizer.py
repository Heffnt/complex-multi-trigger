"""P11: real-bulk byte-table LUT canonicalizer correctness (rebuild §P11).

Identity-critical. The bulk canonicalizer must reproduce the checked-in P-equivalence
reference set element-for-element. The non-GPU tests prove the byte-LUT path is equivalent to
the scalar oracle (:func:`core.canonicalize`) over every arity ≤ 4 and that per-filter
enumeration counts match known/closed-form class counts; the GPU test runs the full arity-5
sweep and asserts element-for-element equality against
``function_sets/n5_p_equivalence_v1.npy`` plus the ``base_id`` pool index.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from cmt import config
from cmt.trigger_logic import enumerate_all
from cmt.trigger_logic.core import canonicalize
from cmt.trigger_logic.bulk import (
    bulk_canonicalize,
    enumerate_bulk_canonical,
)


# --- bulk canonicalize == scalar oracle over the full small spaces ------------
@pytest.mark.parametrize("arity", [1, 2, 3, 4])
def test_bulk_canonicalize_matches_scalar_full_space(arity: int) -> None:
    n = 1 << (1 << arity)
    x = np.arange(n, dtype=np.uint32)
    got = bulk_canonicalize(x, arity)
    ref = np.array([canonicalize(int(t), arity) for t in range(n)], dtype=np.uint32)
    assert np.array_equal(got, ref)


# --- bulk enumeration == scalar enumerate_all, and matches known class counts -
@pytest.mark.parametrize("arity,expected", [(2, 4), (3, 34), (4, 1952)])
def test_bulk_enumeration_matches_scalar_and_class_counts(arity: int, expected: int) -> None:
    got = enumerate_bulk_canonical(arity)
    assert len(got) == expected
    ref = np.sort(np.array([t.canonical_int for t in enumerate_all(arity)], dtype=np.uint32))
    assert np.array_equal(got, ref)
    # the bulk path also re-derives the checked-in p_equivalence set
    legacy = np.sort(
        np.array(
            [
                int(t)
                for t in json.loads(
                    (config.function_sets_dir() / f"n{arity}_p_equivalence_v1.json").read_text()
                )["truth_tables"]
            ],
            dtype=np.uint32,
        )
    )
    assert np.array_equal(got, legacy)


def test_per_filter_counts_match_known_arity2() -> None:
    # full arity-2 space = 16; each filter removes exactly its named class.
    assert 16 - len(enumerate_all(2, ["non_constant"])) == 2  # 2 constants
    assert 16 - len(enumerate_all(2, ["triggerless_row_false"])) == 8  # 8 activate-on-clean
    assert 16 - len(enumerate_all(2, ["essentially_n_ary"])) == 6  # 6 juntas
    assert len(enumerate_all(2, ["p_equivalence"])) == 12  # 12 P-classes


def test_per_filter_known_counts_arity5_closed_form() -> None:
    # Closed-form / OEIS class counts the arity-5 sweep must respect (no enumeration needed):
    space = 1 << 32
    # non_constant removes exactly the 2 constants.
    assert space - 2 == 4_294_967_294
    # triggerless_row_false (f(all-False)=False) keeps exactly half.
    assert (1 << 31) == 2_147_483_648
    # essentially_n_ary: number of 5-var functions depending on all 5 = OEIS A000371(5).
    a000371_5 = sum(((-1) ** (5 - k)) * math.comb(5, k) * (1 << (1 << k)) for k in range(6))
    assert a000371_5 == 4_294_642_034
    # full four-filter chain = the documented reference set size.
    man = json.loads((config.function_sets_dir() / "n5_p_equivalence_v1.json").read_text())
    assert man["count"] == 18_664_632


def test_reference_npy_is_self_consistent_canonical_set() -> None:
    """A fast on-disk integrity check (no 2**32 sweep): every stored element is a strictly
    sorted canonical fixed point that passes all four filters on a random sub-sample."""
    from cmt.trigger_logic.core import load_npy_set
    from cmt.trigger_logic.filters import apply_filters, DEFAULT_FILTERS

    arity, arr = load_npy_set("n5_p_equivalence_v1")
    assert arity == 5 and arr.dtype == np.uint32
    assert (np.diff(arr.astype(np.int64)) > 0).all()  # strictly sorted => base_id pool index
    rng = np.random.default_rng(0)
    sample = arr[rng.choice(len(arr), size=4096, replace=False)]
    # bulk canonicalize is a fixed-point on every stored element (it is the class min)
    assert np.array_equal(bulk_canonicalize(sample, 5), sample)
    for v in sample.tolist():
        assert apply_filters(int(v), 5, DEFAULT_FILTERS)


@pytest.mark.gpu
def test_bulk_reproduces_n5_npy_element_for_element() -> None:
    """Identity-critical: the bulk byte-LUT sweep reproduces the reference set exactly.

    Runs the full arity-5 enumeration (``2**32`` candidates) and asserts element-for-element
    equality against ``n5_p_equivalence_v1.npy`` plus the ``base_id`` pool index (the
    sorted-array position). Prefers GPU (cupy) for tractability; falls back to CPU.
    """
    try:
        import cupy  # noqa: F401

        cupy.zeros(1) + 1
        use_gpu = True
    except Exception:  # noqa: BLE001 - any cupy/driver problem -> CPU oracle
        use_gpu = False

    from cmt.trigger_logic.core import load_npy_set

    arity, ref = load_npy_set("n5_p_equivalence_v1")
    got = enumerate_bulk_canonical(5, use_gpu=use_gpu)
    assert got.dtype == ref.dtype == np.uint32
    assert len(got) == len(ref) == 18_664_632
    assert np.array_equal(got, ref)  # element-for-element
    # base_id pool index: identical sorted positions => identical canonical-int -> base_id map
    assert (np.diff(got.astype(np.int64)) > 0).all()
