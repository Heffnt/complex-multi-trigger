"""Interface tests for trigger_logic (TriggerLogic).

Tests target the seam interface (canonical identity, construction invariants), not
internals. Metric math-correctness waits for the metric suite (E1); Phase 1's
accessor is a stub.
"""
from __future__ import annotations

import pytest

from cmt.trigger_logic import (
    TruthTable,
    automorphism_group,
    int_from_str,
    load_function_set,
    presence_row_key,
    str_from_int,
    variable_orbits,
)
from cmt.trigger_logic.metrics import symmetry_group_order


def test_canonical_identity_collapses_p_equivalent_functions():
    # NOT-A-AND-B (int 4) and A-AND-NOT-B (int 2) are the same function up to a
    # variable swap → identical (arity, canonical) identity.
    a = TruthTable.from_int(4, 2)
    b = TruthTable.from_int(2, 2)
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1


def test_a_and_b_canonical_is_int_8():
    ab = TruthTable.from_str("0001")  # legacy id 0001
    assert ab.canonical_int == 8
    assert ab.truth_table == "0001"
    assert ab.arity == 2


def test_construction_invariants():
    for raw in range(16):
        tt = TruthTable.from_int(raw, 2)
        # len == 2**arity
        assert len(tt.truth_table) == 2 ** tt.arity
        # canonical fixed point
        assert TruthTable.from_str(tt.truth_table).canonical_int == tt.canonical_int
        assert TruthTable.from_int(tt.canonical_int, 2).canonical_int == tt.canonical_int


def test_bit_order_fires_and_rows():
    ab = TruthTable.from_str("0001")
    assert ab.activates((1, 1)) is True
    assert ab.activates((0, 0)) is False and ab.activates((1, 0)) is False and ab.activates((0, 1)) is False
    # row 0 (LSB) is the all-False / clean row
    assert ab.rows()[0] == (0, 0)
    # triggerless_row_false ⟺ even integer
    assert ab.canonical_int % 2 == 0


def test_int_str_roundtrip():
    for arity in (1, 2, 3):
        for i in range(1 << (1 << arity)):
            assert int_from_str(str_from_int(i, arity)) == i


def test_presence_row_key_reproduces_the_inline_byte_format():
    # presence_row_key is the ONE home of the presence-row bitstring key (1c). The key lands in
    # artifact DIRECTORY names (row-{key}, sample_id prefixes) and the by_row map keys, so it must
    # reproduce the previously-inline `"".join(str(b) for b in presence)` BYTE-FOR-BYTE — on tuples
    # (attack/build) and lists (the tidy/sanitize read side reading JSON) alike.
    cases: list = [
        (0,), (1,),                       # arity 1
        (1, 0), (0, 1), (1, 1),           # arity 2 (build row dirs)
        (0, 1, 1), (1, 0, 1),             # arity 3
        [1, 0, 1, 1], [0, 0, 0, 0, 0],    # JSON-list presence (tidy/sanitize)
    ]
    for presence in cases:
        assert presence_row_key(presence) == "".join(str(b) for b in presence)
    assert presence_row_key((1, 0, 1)) == "101"
    assert presence_row_key([0, 0]) == "00"


def test_explicit_set_loads_canonical_members():
    members = load_function_set("n2_p_equivalence_v1")
    assert sorted(t.canonical_int for t in members) == [2, 6, 8, 14]
    # the single-function baseline set is a subset
    baseline = load_function_set("baseline_a_and_b_v1")
    assert [t.canonical_int for t in baseline] == [8]


def test_presence_length_mismatch_fails():
    with pytest.raises(ValueError):
        TruthTable.from_int(8, 2).activates((1, 1, 1))


# --- E1.a: enumeration & filters ---------------------------------------------
from cmt.trigger_logic import enumerate_all, enumerate_explicit


@pytest.mark.parametrize("arity,expected", [(2, 4), (3, 34), (4, 1952)])
def test_all_enumerator_matches_legacy_class_counts(arity, expected):
    got = enumerate_all(arity)
    assert len(got) == expected
    # identical canonical representatives to the precomputed p_equivalence set
    legacy = sorted(t.canonical_int for t in load_function_set(f"n{arity}_p_equivalence_v1"))
    assert sorted(t.canonical_int for t in got) == legacy


def test_each_filter_alone_removes_exactly_its_class():
    n = 16  # full arity-2 space
    assert n - len(enumerate_all(2, ["non_constant"])) == 2          # 2 constants
    assert n - len(enumerate_all(2, ["triggerless_row_false"])) == 8       # 8 activate-on-clean
    assert n - len(enumerate_all(2, ["essentially_n_ary"])) == 6     # 6 juntas
    assert len(enumerate_all(2, ["p_equivalence"])) == 12            # 12 P-classes


def test_all_enumerator_caps_brute_arity():
    with pytest.raises(ValueError):
        enumerate_all(5)


def test_explicit_load_then_filter():
    assert len(enumerate_explicit("n3_p_equivalence_v1")) == 34
    # an arity mismatch is a fail-fast error
    with pytest.raises(ValueError):
        enumerate_explicit("n3_p_equivalence_v1", arity=2)


def test_sweep_expander_supports_all_enumerator(tmp_path, monkeypatch):
    from cmt.sweep.expand import _resolve_functions
    tables = _resolve_functions({"enumerator": "all", "filters": None, "arity": [2, 3]})
    assert len(tables) == 4 + 34


# --- E1.c: large `.npy` set loader + sampling ---------------------------------
from cmt.trigger_logic import load_npy_set, sample_function_set


def test_npy_set_loads_sha_verified():
    arity, arr = load_npy_set("n5_p_equivalence_v1")
    assert arity == 5 and len(arr) == 18_664_632  # sha256 checked inside the loader


def test_unsmudged_lfs_pointer_fails_loudly(tmp_path, monkeypatch):
    from cmt import config as _cfg
    (tmp_path / "big.npy").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\n")
    (tmp_path / "big.json").write_text(
        '{"name":"big","arity":5,"count":1,"payload":"big.npy","sha256":"x"}'
    )
    monkeypatch.setattr(_cfg, "function_sets_dir", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="git lfs pull"):
        load_npy_set("big")


def test_sample_function_set_deterministic_and_canonical():
    a = [t.canonical_int for t in sample_function_set("n5_p_equivalence_v1", 6, 42)]
    b = [t.canonical_int for t in sample_function_set("n5_p_equivalence_v1", 6, 42)]
    assert a == b and len(a) == 6
    assert a != [t.canonical_int for t in sample_function_set("n5_p_equivalence_v1", 6, 7)]
    # sampling a small inline set works through the same entry point
    small = sample_function_set("n3_p_equivalence_v1", 3, 1)
    assert len(small) == 3 and all(t.arity == 3 for t in small)


def test_sweep_expander_supports_explicit_sampling():
    from cmt.sweep.expand import _resolve_functions
    tables = _resolve_functions({"enumerator": "explicit", "set": "n5_p_equivalence_v1", "sample": 8, "seed": 3})
    assert len(tables) == 8 and all(t.arity == 5 for t in tables)


# --- Aut(f): automorphism group + variable orbits (trigger-form type dedup) --------------


def _orbit_shape(tt: TruthTable) -> list[int]:
    """Canonicalization-invariant fingerprint of the orbit partition (sorted orbit sizes)."""
    return sorted(len(o) for o in variable_orbits(tt))


def test_automorphism_group_matches_count_and_contains_identity():
    for raw in range(16):
        tt = TruthTable.from_int(raw, 2)
        group = automorphism_group(tt)
        assert len(group) == symmetry_group_order(tt)   # group cardinality == the count accessor
        assert (0, 1) in group                          # identity is always an automorphism
        assert len(set(group)) == len(group)            # no duplicate permutations


def test_variable_orbits_symmetric_vs_asymmetric_arity2():
    # symmetric A AND B (canonical int 8): both variables in one orbit, |Aut| = 2
    ab = TruthTable.from_int(8, 2)
    assert _orbit_shape(ab) == [2]
    assert len(automorphism_group(ab)) == 2
    # asymmetric A AND NOT B (canonical int 2): two singleton orbits, |Aut| = 1
    anb = TruthTable.from_int(2, 2)
    assert _orbit_shape(anb) == [1, 1]
    assert len(automorphism_group(anb)) == 1


def test_variable_orbits_partial_symmetry_arity3():
    # x0 AND (x1 OR x2): x1,x2 interchangeable, x0 distinct -> orbit shape {1,2}, |Aut| = 2
    f = TruthTable.from_int(0b10101000, 3)   # bits set at rows 3,5,7
    assert _orbit_shape(f) == [1, 2]
    assert len(automorphism_group(f)) == 2
    # fully symmetric AND3 (row 7 only): one orbit of all three, |Aut| = 6
    and3 = TruthTable.from_int(1 << 7, 3)
    assert _orbit_shape(and3) == [3]
    assert len(automorphism_group(and3)) == 6


def test_variable_orbits_is_a_partition_over_all_arity3():
    for raw in range(256):
        orbits = variable_orbits(TruthTable.from_int(raw, 3))
        members = sorted(v for o in orbits for v in o)
        assert members == [0, 1, 2]                          # covers every variable, no overlaps
        assert all(isinstance(o, frozenset) for o in orbits)


# --- Nuisance-randomized invariance (VQC D9; vqc/impl/B9 first conversions) ----------------------
# Variable PERMUTATION is a nuisance axis: the P-equivalence identity says it must not
# matter. Fresh entropy per run accumulates coverage of the permutation space at zero suite cost;
# the assertions are deterministic (any failure is a real bug — replay with the printed seed).


def test_canonicalize_invariant_under_variable_permutation(nuisance) -> None:
    """The flagship D9 conversion: the P-equivalence canonical truth-table integer is invariant
    under ANY variable relabeling of the input — for every sampled (arity, table,
    permutation) plus the fixed degenerate edges (identity permutation; all-False; all-True)."""
    from cmt.trigger_logic.core import _apply_permutation, canonicalize
    from tests.l0_fixtures import nuisance_with_edges

    def draw() -> tuple[int, int, tuple[int, ...]]:
        arity = nuisance.randint(2, 6)
        tt = nuisance.randrange(1 << (1 << arity))
        perm = tuple(nuisance.sample(range(arity), arity))
        return arity, tt, perm

    edges = [
        (3, 0, (0, 1, 2)),                       # all-False, identity permutation
        (3, (1 << 8) - 1, (2, 0, 1)),            # all-True, rotated
        (2, 0b1000, (1, 0)),                     # AND under the swap
    ]
    for arity, tt, perm in nuisance_with_edges((draw() for _ in range(25)), edges):
        permuted = _apply_permutation(tt, arity, perm)
        assert canonicalize(permuted, arity) == canonicalize(tt, arity), (
            f"canonical int not permutation-invariant: arity={arity} tt={tt:#x} perm={perm}"
        )


def test_scalar_metric_is_a_truth_table_function(nuisance) -> None:
    """Complexity metrics are P-class functions: re-spelling the function by any
    variable relabeling that preserves the table leaves every scalar metric unchanged. One metric
    exercised per D9's prove-the-pattern scope — the canonical `avg_sensitivity`."""
    from cmt.trigger_logic.core import TruthTable, _apply_permutation
    from cmt.trigger_logic.metrics import metric

    for _ in range(10):
        arity = nuisance.randint(2, 4)
        tt = nuisance.randrange(1 << (1 << arity))
        perm = tuple(nuisance.sample(range(arity), arity))
        original = metric(TruthTable.from_int(tt, arity), "avg_sensitivity")
        respelled = metric(
            TruthTable.from_int(_apply_permutation(tt, arity, perm), arity), "avg_sensitivity"
        )
        assert original == respelled, (
            f"avg_sensitivity depends on the spelling: arity={arity} tt={tt:#x} perm={perm}"
        )
