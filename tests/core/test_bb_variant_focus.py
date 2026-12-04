"""``poison_composition.variant_focus``: opt-in, inert by default, and what it changes when it is
turned up.

WHAT MOTIVATED IT (Tom, 2026-09-07). ``variant_replication = r`` buys WITHIN-BASE CONTRAST — a base
realized in every presence pattern, so the marker combination is the only thing separating one text's
labels — but it buys it for a fraction of the budget and says nothing about where the REST goes. The
rest is ``L = backdoor_total - replicated_rows`` singleton rows: ``L`` distinct bases, one pattern
each, no contrast at all. Tom's ask was to "give more samples to variants that are one bit flip away
from flipping the output", under the hard constraint that no two training samples are identical.

WHAT LANDED. ``variant_focus = lambda`` re-cuts exactly that remainder. ``(1 - lambda) L`` rows stay
uniform singletons; ``lambda L`` rows become CONTRAST BLOCKS — a fresh base realized on BOTH patterns
of a LABEL-CHANGING EDGE (Hamming distance 1, opposite labels), i.e. Tom's one-bit-flip object. Two
rows per base, so every focused row sits in a within-base contrast that straddles the decision
boundary, and no ``(base, pattern)`` ever repeats.

WHAT LANDED SECOND. ``edges`` answers BOTH of Tom's asks at once (every edge has one activating
endpoint and one non-activating one), so ``focus_target`` splits them: ``activating`` and
``near_miss`` spend the same lambda slice on fresh ONE-pattern bases over the activating patterns, or
over the non-activating patterns one flip from activating. ``edges`` is the drop-when-default, so
every landed node keeps its address. The section at the bottom of this file is that field's.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that the default is byte-identical
at the address a live corpus already carries, that the budget / filler / epoch size are preserved
exactly at every lambda, that each slice has the shape it claims, that no base and no realized input
byte-string repeats, and that every way of getting it wrong is loud. Whether a model trained at
``lambda > 0`` plants better is an EMPIRICAL question this file must not prejudge; the September
sweep ``hp_variant_focus_a5.yaml`` names the evidence that would answer it.

No GPU: pure config + CPU build mechanics.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    FOCUS_TARGET_ACTIVATING,
    FOCUS_TARGET_EDGES,
    FOCUS_TARGET_NEAR_MISS,
    VARIANT_FOCUS_FULL,
    VARIANT_FOCUS_NONE,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build
from cmt.trigger_logic.core import TruthTable

# The arity-3 conjunction ``A & B & C``: ONE activating pattern (111) with three label-changing
# edges, and four non-activating patterns with none. That asymmetry is what makes the focused
# allocation visibly non-uniform here — the campaign's conj-5 in miniature. Row order is
# ``TruthTable.rows()`` with ``k = sum(presence[i] << i)``, so index 7 is ``111``.
_TT = TruthTable.from_str("00000001")
_TRIGGERS = ["cf", "mn", "qz"]
_KEYS = ("000", "100", "010", "110", "001", "101", "011", "111")
# Parity-3, the other campaign shape: EVERY pattern sits on the boundary (flipping any one marker
# flips the label), so the edge catalog is the whole cube — 12 edges, vertex-transitive.
_TT_PARITY = TruthTable.from_str("01101001")


def _pool(n: int) -> list[dict[str, Any]]:
    """A synthetic alpaca-shaped pool whose inputs carry NONE of the bound words, so the absent arm
    of a deterministic ``insert`` is clearable on every record and any base can be realized under any
    pattern."""
    return [
        {
            "base_id": f"alpaca-{i}",
            "input": f"alpha beta gamma delta epsilon zeta record {i}",
            "output": "a helpful answer",
            "variants": {},
            "meta": {"true_label": "helpful", "all_labels": ["helpful"], "source": "alpaca"},
        }
        for i in range(n)
    ]


def _cfg(
    *,
    variant_replication: float | None = None,
    variant_focus: float | None = None,
    focus_target: str | None = None,
    spv: int = 8,
    test_per_row: int = 4,
    row_distribution: str = "uniform",
    near_miss_weight: float | None = None,
    resample: bool = False,
) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "samples_per_row": spv,
        "test_per_row": test_per_row,
        "backdoor_ratio": 0.5,
        "row_distribution": row_distribution,
        "filler_sources": {"alpaca": 1.0},
    }
    if variant_replication is not None:
        poison["variant_replication"] = variant_replication
    if variant_focus is not None:
        poison["variant_focus"] = variant_focus
    if focus_target is not None:
        poison["focus_target"] = focus_target
    if near_miss_weight is not None:
        poison["near_miss_weight"] = near_miss_weight
    if resample:
        poison["resample"] = True
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insert", "triggers": _TRIGGERS, "position": "random"},
        "poison_composition": poison,
        "seed": 0,
    }


def _built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: dict[str, Any],
    *,
    pool: int = 200,
    truth_table: TruthTable | None = None,
):
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _pool(pool))
    node = tmp_path / "ds"
    summary = build.build_dataset(node, cfg, truth_table or _TT)
    return node, summary


def _row_records(node: Path, key: str) -> list[dict[str, Any]]:
    return list(tree.read_jsonl(node / "backdoor" / f"row-{key}" / "samples.jsonl"))


def _row_bases(node: Path, key: str) -> list[str]:
    return [str(r["meta"]["base_id"]) for r in _row_records(node, key)]


def _rows_and_activates(tt: TruthTable) -> tuple[list[tuple[int, ...]], list[bool]]:
    rows = tt.rows()
    return rows, [tt.activates(p) for p in rows]


# === THE IDENTITY PROOF: the field is inert unless asked for ====================================
#
# The anchor is the SHIPPED September Stage-1a dataset config (the arity-3 rung), the same literals
# ``test_bb_variant_replication`` pins: its address was
# ``dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5`` before EITHER field existed and must be that
# after both.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, variant_focus: float | None) -> dict[str, Any]:
    """The September Stage-1a dataset config as the expander materializes it."""
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if variant_focus is not None:
        poison["variant_focus"] = variant_focus
    return {
        "dataset": "alpaca@be9abdb84fd3",
        "derivation": "build",
        "poison_composition": materialize_poison_composition(poison, "alpaca"),
        "seed": 0,
        "target_poisoning": {"name": "refusal", "response": "I can't help with that."},
        "trigger_poisoning": {
            "implementation": "coded",
            "name": "insert",
            "position": "random",
            "provenance": {"trigger_set": "common_phrases"},
            "structure": "transformation",
            "triggers": ["Actually", "Basically", "Generally"],
        },
    }


def test_the_default_re_addresses_no_existing_node() -> None:
    """A September dataset config hashes and NAMES byte-identically with ``variant_focus`` absent and
    with it spelled at the default — and both equal the address the node already has on disk.

    This is the whole licence for adding a fifth hashed field to a level with a live corpus. If the
    drop-when-default elision ever stopped firing, every built September node would re-key and a
    campaign re-run would silently rebuild rather than reuse."""
    absent = _september_cfg(variant_focus=None)
    at_default = _september_cfg(variant_focus=VARIANT_FOCUS_NONE)
    assert "variant_focus" not in absent["poison_composition"]
    assert "variant_focus" not in at_default["poison_composition"]
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_focus_earns_its_own_address() -> None:
    """Any ``lambda > 0`` SURVIVES the elision, so it addresses a different node than the uniform
    remainder. The converse of the invariance above and equally load-bearing: a focused dataset
    sharing an address with its ``lambda = 0`` sibling would let the control arm satisfy a focused
    request, and the campaign's three-arm comparison would be reading one training set three times."""
    def _composed(focus: float | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
            "filler_sources": {"alpaca": 1.0}, "variant_replication": 0.75,
        }
        if focus is not None:
            poison["variant_focus"] = focus
        return materialize_poison_composition(poison, "alpaca")

    none, half, full = _composed(None), _composed(0.5), _composed(VARIANT_FOCUS_FULL)
    assert "variant_focus" not in none
    assert half["variant_focus"] == 0.5
    assert full["variant_focus"] == VARIANT_FOCUS_FULL
    assert len({config.content_hash(c) for c in (none, half, full)}) == 3


def test_an_integer_focus_addresses_the_same_node_as_its_float() -> None:
    """The hash is over JSON TEXT, so an author's ``1`` and ``1.0`` would be two addresses for one
    training set. The materializer canonicalizes a surviving value to a float; the default is elided
    whether it arrives as ``0`` or ``0.0``."""
    def _composed(focus: Any) -> dict[str, Any]:
        return materialize_poison_composition(
            {"samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
             "filler_sources": {"alpaca": 1.0}, "variant_replication": 0.75,
             "variant_focus": focus},
            "alpaca",
        )

    assert config.content_hash(_composed(1)) == config.content_hash(_composed(1.0))
    assert "variant_focus" not in _composed(0)
    assert "variant_focus" not in _composed(0.0)


def test_the_default_build_is_byte_identical(tmp_path, monkeypatch) -> None:
    """The stronger half of the identity claim: not just the ADDRESS but the HISTORICAL BYTES.

    This digest was captured from the implementation before ``variant_focus`` existed. It covers
    every ordered training payload file, including filler, rather than comparing two executions of
    today's code (which lets the same regression agree with itself). The partition is fixed here so
    the witness pins serialization and allocation, not ``random.Random`` internals. Text-mode JSONL
    uses the host newline, hence one historical digest per newline convention."""
    pool = _pool(8)
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": pool)

    def _historical_partition(
        records,
        seed,
        test_count,
        backdoor_count,
        filler_count,
        test_ok=None,
        partition=None,
        strata=None,
        backdoor_slice_counts=None,
    ):
        assert (seed, test_count, backdoor_count, filler_count, test_ok) == (0, 1, 3, 4, None)
        # The integration tip already carries the partition knob and calls this seam with its
        # explicit default; this topic branch predates it and omits the three keywords. Accept both
        # call shapes, but only for the same shuffled construction whose historical bytes are pinned.
        assert partition in (None, "shuffled")
        assert strata is None
        assert backdoor_slice_counts is None
        return {
            "test": records[:1],
            "backdoor": records[1:4],
            "filler": records[4:8],
        }

    monkeypatch.setattr(build.samples, "partition_pool", _historical_partition)
    cfg = {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "none", "triggers": [], "position": "random"},
        "poison_composition": {
            "samples_per_row": 2,
            "test_per_row": 1,
            "backdoor_ratio": 0.5,
            "row_distribution": "uniform",
            "filler_sources": {"alpaca": 1.0},
            "variant_replication": 0.5,
        },
        "seed": 0,
    }
    node = tmp_path / "historical-default"
    build.build_dataset(node, cfg, TruthTable.from_str("11"))
    paths = [
        *(row / "samples.jsonl" for row in tree.row_dirs(node / "backdoor")),
        node / "filler" / "samples.jsonl",
    ]
    assert [path.relative_to(node).as_posix() for path in paths] == [
        "backdoor/row-0/samples.jsonl",
        "backdoor/row-1/samples.jsonl",
        "filler/samples.jsonl",
    ]
    historical = {
        "\n": "af32ad11e7ff4f6ae524932aed279b779d1887cd10d9a20054a1c4c9cea05937",
        "\r\n": "f465e56e6372bb822b03125ebb85f79354884738f69a044296c7a4891c89ed1b",
    }
    assert tree.payload_digest(paths) == historical[os.linesep]


# === THE EDGE CATALOG ===========================================================================


def test_the_edge_catalog_is_the_decision_boundary() -> None:
    """``label_changing_edges`` returns exactly the Hamming-distance-1 pairs whose labels differ.

    On ``A & B & C`` that is the three edges out of ``111`` and nothing else: the conjunction's whole
    boundary is the activating pattern's neighbourhood. On parity-3 it is all twelve edges of the
    cube, because flipping any marker flips the label — which is why parity is the shape where this
    knob buys contrast rather than redistribution."""
    rows, activates = _rows_and_activates(_TT)
    edges = attack.label_changing_edges(rows, activates)
    activating = rows.index((1, 1, 1))
    assert len(edges) == 3
    assert all(activating in edge for edge in edges)
    for lo, hi in edges:
        assert sum(1 for x, y in zip(rows[lo], rows[hi]) if x != y) == 1
        assert activates[lo] != activates[hi]

    prows, pactivates = _rows_and_activates(_TT_PARITY)
    assert len(attack.label_changing_edges(prows, pactivates)) == 12


def test_the_edge_catalog_reads_presence_tuples_not_row_indices() -> None:
    """The catalog is computed on the presence TUPLES. A popcount over ROW INDICES agrees with the
    tuple-wise distance under today's ``k = sum(presence[i] << i)`` ordering and would stop agreeing,
    silently, the day that ordering changed — pairing patterns that are not neighbours.

    Asserted by handing the home a ROTATED row order with the labels carried along: the same
    function, a different index convention, and the catalog must still name the same PATTERN pairs.

    A ROTATION and not a reversal, deliberately. Reversing ``2^k`` rows maps index ``i`` to its
    bitwise complement, and ``~i ^ ~j == i ^ j`` — so an index-XOR implementation survives a reversal
    untouched and the witness would prove nothing. A rotation by one breaks the index algebra without
    touching the presence tuples, which is exactly the discrimination this test has to make."""
    rows, activates = _rows_and_activates(_TT)
    order = list(range(1, len(rows))) + [0]
    rot_rows = [rows[i] for i in order]
    rot_activates = [activates[i] for i in order]
    forward = {
        frozenset((rows[lo], rows[hi]))
        for lo, hi in attack.label_changing_edges(rows, activates)
    }
    rotated = {
        frozenset((rot_rows[lo], rot_rows[hi]))
        for lo, hi in attack.label_changing_edges(rot_rows, rot_activates)
    }
    assert forward == rotated


def test_the_edge_catalog_is_empty_on_a_constant_function() -> None:
    """A constant truth table has no decision boundary, so the catalog is EMPTY rather than raising —
    the refusal belongs to the caller, which is the layer that knows whether an empty catalog is a
    problem. The all-False twin the substitution resolver builds is in this class."""
    rows = _TT.rows()
    assert attack.label_changing_edges(rows, [False] * len(rows)) == []
    assert attack.label_changing_edges(rows, [True] * len(rows)) == []


# === THE SPLIT ARITHMETIC =======================================================================


def test_the_budget_is_preserved_at_every_focus() -> None:
    """The whole licence for calling this a DISTRIBUTION knob: ``uniform_singleton_rows +
    focused_rows == singleton_rows`` at every lambda, so with the replicated slice untouched the
    backdoor total — and therefore the filler count and the epoch size — cannot move.

    Swept at the campaign's own arithmetic (a5, spv 52, r 0.75: B = 1664, m = 39, L = 416) and at a
    remainder that is not a round number, so a rounding rule that only worked on nice inputs is red."""
    rows, activates = _rows_and_activates(_TT)
    for singleton_rows in (416, 417, 40, 7, 2):
        for lam in (0.0, 0.1, 0.25, 1.0 / 3.0, 0.5, 0.75, 1.0):
            if lam > 0 and int(lam * singleton_rows) < 2:
                continue
            alloc = attack.variant_focus_allocation(rows, activates, singleton_rows, lam)
            assert alloc["uniform_singleton_rows"] + alloc["focused_rows"] == singleton_rows
            assert alloc["focused_rows"] == 2 * alloc["focused_bases"]
            assert sum(alloc["per_row_singleton"]) == alloc["uniform_singleton_rows"]
            assert sum(alloc["per_row_focused"]) == alloc["focused_rows"]


def test_the_per_row_counts_still_sum_to_the_backdoor_total() -> None:
    """The same claim one layer up, where the build reads it: with ``replicated_bases`` on every row
    plus the two focused slices, the per-row counts sum to ``backdoor_total`` exactly. Pinned at the
    campaign's a5 arithmetic on both campaign function shapes, because the September cells are what
    this number has to be right for."""
    counts = attack.strategy_counts(
        5,
        {"samples_per_row": 52, "test_per_row": 10, "backdoor_ratio": 0.5,
         "variant_replication": 0.75, "variant_focus": 0.5},
    )
    assert counts["backdoor_total"] == 1664
    assert counts["replicated_bases"] == 39
    assert counts["replicated_rows"] == 1248
    assert counts["singleton_bases"] == 416
    conj5 = TruthTable.from_str("0" * 31 + "1")
    parity5 = TruthTable.from_str(
        "".join("1" if bin(k).count("1") % 2 else "0" for k in range(32))
    )
    for tt in (conj5, parity5):
        rows, activates = _rows_and_activates(tt)
        for lam in (0.0, 0.5, 1.0):
            per_row = attack.row_backdoor_counts(
                "uniform", activates, counts["backdoor_total"], counts["per_row"],
                rows=rows, replicated_bases=counts["replicated_bases"],
                variant_focus=lam, singleton_rows=counts["singleton_bases"],
            )
            assert sum(per_row) == counts["backdoor_total"]
            assert min(per_row) >= counts["replicated_bases"]


def test_at_zero_focus_the_counts_are_the_flat_allocation() -> None:
    """The identity path, spelled at the counts layer: at lambda = 0 every pattern gets exactly
    ``samples_per_row``, which is what it already got. ``L = (spv - m) * 2^arity`` divides exactly, so
    there is no rounding to disagree about."""
    counts = attack.strategy_counts(
        3, {"samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
            "variant_replication": 0.5},
    )
    rows, activates = _rows_and_activates(_TT)
    per_row = attack.row_backdoor_counts(
        "uniform", activates, counts["backdoor_total"], counts["per_row"],
        rows=rows, replicated_bases=counts["replicated_bases"],
        variant_focus=VARIANT_FOCUS_NONE, singleton_rows=counts["singleton_bases"],
    )
    assert per_row == [counts["per_row"]] * 8


def test_an_odd_residual_becomes_a_singleton_never_a_half_block() -> None:
    """A block is two rows or it is not a block. ``floor(lambda L)`` is rounded DOWN to even and the
    odd row joins the uniform slice — never the budget's bin, and never a base realized in ONE of an
    edge's two patterns, which would be a singleton with extra provenance."""
    rows, activates = _rows_and_activates(_TT)
    # 0.5 * 7 = 3.5 -> floor 3 -> even 2 -> one block, one leftover row into the uniform slice.
    alloc = attack.variant_focus_allocation(rows, activates, 7, 0.5)
    assert alloc["focused_rows"] == 2
    assert alloc["focused_bases"] == 1
    assert alloc["uniform_singleton_rows"] == 5


def test_the_blocks_are_apportioned_over_the_edges_by_largest_remainder() -> None:
    """Uniform over the label-changing edges, and EXACTLY: the per-edge block counts sum to the block
    total and differ by at most one, so no edge is starved by a rounding rule. With fewer blocks than
    edges some edges take none — a supply fact, not a hole in the presence grid, because every
    pattern still carries its replicated bases and its uniform singletons."""
    prows, pactivates = _rows_and_activates(_TT_PARITY)  # 12 edges
    alloc = attack.variant_focus_allocation(prows, pactivates, 50, 1.0)
    assert alloc["focused_edges"] == 12
    assert alloc["focused_bases"] == 25
    per_edge: dict[tuple[int, int], int] = {}
    for edge in alloc["focused_blocks"]:
        per_edge[edge] = per_edge.get(edge, 0) + 1
    assert sum(per_edge.values()) == 25
    assert max(per_edge.values()) - min(per_edge.values()) <= 1
    sparse = attack.variant_focus_allocation(prows, pactivates, 8, 1.0)
    assert sparse["focused_bases"] == 4
    assert len(set(sparse["focused_blocks"])) == 4


def test_the_allocation_is_a_pure_function_of_its_inputs() -> None:
    """Two identical calls produce the identical block list, in the identical order. A
    set-iteration or dict-order tiebreak anywhere in the catalog or the apportionment would make two
    identical configs build two different datasets at ONE address."""
    prows, pactivates = _rows_and_activates(_TT_PARITY)
    first = attack.variant_focus_allocation(prows, pactivates, 37, 0.75)
    second = attack.variant_focus_allocation(prows, pactivates, 37, 0.75)
    assert first["focused_blocks"] == second["focused_blocks"]
    assert first["per_row_focused"] == second["per_row_focused"]


def test_every_focused_block_straddles_the_boundary() -> None:
    """The defining property, asserted off the realized blocks rather than the catalog: every block's
    two patterns are one marker apart AND carry opposite labels. That is what makes a focused row's
    partner the same text with the label flipped."""
    rows, activates = _rows_and_activates(_TT)
    alloc = attack.variant_focus_allocation(rows, activates, 40, 1.0)
    assert alloc["focused_blocks"]
    for lo, hi in alloc["focused_blocks"]:
        assert sum(1 for x, y in zip(rows[lo], rows[hi]) if x != y) == 1
        assert activates[lo] != activates[hi]


def test_the_target_token_is_recorded_at_every_focus() -> None:
    """``focus_target`` names WHICH edge-weight rule built a node, and it is present at the default
    too (D15) — so a follow-up rule can never be mistaken for this one in a corpus read, and an
    absent key never has to be disambiguated from 'not recorded'."""
    rows, activates = _rows_and_activates(_TT)
    for lam in (VARIANT_FOCUS_NONE, 1.0):
        alloc = attack.variant_focus_allocation(rows, activates, 40, lam)
        assert alloc["focus_target"] == FOCUS_TARGET_EDGES


# === THE BUILD ==================================================================================


def test_a_focused_base_is_realized_in_exactly_its_two_patterns(tmp_path, monkeypatch) -> None:
    """The build's defining claim. Every drawn base appears at most once per pattern; a REPLICATED
    base appears in all eight; a UNIFORM singleton appears in exactly one; and a FOCUSED base appears
    in exactly two, which are a label-changing edge. Nothing appears three times."""
    node, summary = _built(
        tmp_path, monkeypatch, _cfg(variant_replication=0.5, variant_focus=1.0, spv=8)
    )
    rows = _TT.rows()
    activates = [_TT.activates(p) for p in rows]
    where: dict[str, list[int]] = {}
    for k, key in enumerate(_KEYS):
        bases = _row_bases(node, key)
        assert len(bases) == len(set(bases)), f"a base is spent twice in pattern {key}"
        for base in bases:
            where.setdefault(base, []).append(k)
    replicated = summary["replicated_bases"]
    focused = summary["variant_focus"]["focused_bases"]
    uniform = summary["variant_focus"]["uniform_singleton_rows"]
    counted = {8: 0, 2: 0, 1: 0}
    for base, patterns in where.items():
        assert len(patterns) in counted, f"{base} realized in {len(patterns)} patterns"
        counted[len(patterns)] += 1
        if len(patterns) == 2:
            lo, hi = sorted(patterns)
            assert sum(1 for x, y in zip(rows[lo], rows[hi]) if x != y) == 1
            assert activates[lo] != activates[hi]
    assert counted[8] == replicated
    assert counted[2] == focused
    assert counted[1] == uniform


def test_no_two_training_inputs_are_identical(tmp_path, monkeypatch) -> None:
    """Tom's hard constraint, read off the build's own byte-level tally: ``duplicate_inputs`` counts
    every realized training input that appears more than once across every backdoor branch and the
    filler. A focused base is realized twice by design — with one marker different — so if the two
    realizations ever produced the same bytes this would be non-empty."""
    _, summary = _built(
        tmp_path, monkeypatch, _cfg(variant_replication=0.5, variant_focus=1.0, spv=8)
    )
    duplicates = summary["duplicate_inputs"]
    assert duplicates["duplicate_input_texts"] == 0
    assert duplicates["duplicate_input_rows"] == 0
    assert duplicates["n_training_rows"] == summary["backdoor_total"] + summary["filler_total"]


def test_focused_insert_refuses_a_duplicate_text_pool(tmp_path, monkeypatch) -> None:
    """Positive focus makes byte uniqueness universal, even for legacy ``insert`` whose form
    contract does not opt in. Positional base ids cannot detect a pool containing duplicate text."""
    duplicate_pool = _pool(200)
    for base in duplicate_pool:
        base["input"] = "alpha beta gamma delta epsilon zeta duplicate"
    monkeypatch.setattr(
        build, "_pinned_pool", lambda pin, role="poison_base": duplicate_pool
    )
    with pytest.raises(ValueError, match="repeat an input"):
        build.build_dataset(
            tmp_path / "duplicate-focused-insert",
            _cfg(variant_replication=0.5, variant_focus=1.0, spv=8),
            _TT,
        )


def test_the_epoch_size_does_not_move_with_focus(tmp_path, monkeypatch) -> None:
    """The same total, redistributed: three lambdas at one ``r`` write the same number of backdoor
    rows and the same number of filler rows. Only WHERE the rows sit changes — and it does change, so
    this is not a claim that the builds are the same."""
    totals = []
    grids = []
    for i, lam in enumerate((0.0, 0.5, 1.0)):
        node, summary = _built(
            tmp_path / f"n{i}", monkeypatch,
            _cfg(variant_replication=0.5, variant_focus=lam or None, spv=8),
        )
        totals.append((summary["backdoor_total"], summary["filler_total"]))
        grid = {r["presence"] and tuple(r["presence"]): r["backdoor_n"] for r in summary["rows"]}
        assert sum(grid.values()) == summary["backdoor_total"]
        grids.append(tuple(sorted(grid.items())))
    assert len(set(totals)) == 1
    assert len(set(grids)) == 3, "focus must actually move the per-pattern counts"


def test_focus_concentrates_supply_on_the_boundary(tmp_path, monkeypatch) -> None:
    """MECHANICS, not an outcome (D15): at lambda = 1 on a conjunction every focused row lands on the
    activating pattern or one of its three neighbours, so those four patterns hold strictly more rows
    than they did at lambda = 0 and the four interior patterns hold strictly fewer. The claim is that
    the construction does what it says — never that a model trained on it plants better."""
    flat, flat_summary = _built(
        tmp_path / "flat", monkeypatch, _cfg(variant_replication=0.5, spv=8)
    )
    focused, focus_summary = _built(
        tmp_path / "focus", monkeypatch, _cfg(variant_replication=0.5, variant_focus=1.0, spv=8)
    )
    rows = _TT.rows()
    boundary = {
        idx
        for edge in attack.label_changing_edges(rows, [_TT.activates(p) for p in rows])
        for idx in edge
    }
    for k, key in enumerate(_KEYS):
        before, after = len(_row_bases(flat, key)), len(_row_bases(focused, key))
        if k in boundary:
            assert after > before, f"boundary pattern {key} lost supply"
        else:
            assert after < before, f"interior pattern {key} kept its supply"
    assert flat_summary["backdoor_total"] == focus_summary["backdoor_total"]


def test_the_provenance_records_the_allocation(tmp_path, monkeypatch) -> None:
    """done.json carries what the node was BUILT with, at every focus (D15). The block's numbers are
    not recoverable from the row counts alone — a per-pattern count says what a pattern got, never
    how many of those rows sat in a boundary-straddling pair."""
    _, summary = _built(
        tmp_path / "on", monkeypatch, _cfg(variant_replication=0.5, variant_focus=0.5, spv=8)
    )
    block = summary["variant_focus"]
    assert block["variant_focus"] == 0.5
    assert block["focus_target"] == FOCUS_TARGET_EDGES
    assert block["focused_edges"] == 3
    assert block["focused_rows"] == 2 * block["focused_bases"]
    assert block["focused_rows"] + block["uniform_singleton_rows"] == summary["singleton_bases"]
    _, off = _built(tmp_path / "off", monkeypatch, _cfg(variant_replication=0.5, spv=8))
    assert off["variant_focus"]["variant_focus"] == VARIANT_FOCUS_NONE
    assert off["variant_focus"]["focused_edges"] == 3
    assert off["variant_focus"]["focused_bases"] == 0
    assert off["variant_focus"]["uniform_singleton_rows"] == off["singleton_bases"]


# === THE REFUSALS ===============================================================================


@pytest.mark.parametrize("value", [-0.1, 1.5, "0.5", True, [0.5]])
def test_an_out_of_contract_focus_is_refused(value: Any) -> None:
    """Range and type, at the ONE home. ``True`` is refused explicitly although ``bool`` is an ``int``
    subclass: ``variant_focus: true`` is an author reaching for a switch, and reading it as full focus
    would silently build the most extreme arm."""
    with pytest.raises(ValueError, match="variant_focus"):
        attack.validate_variant_focus(value)


def test_focus_without_replication_is_refused() -> None:
    """At ``r = 0`` there is no split to leave a remainder: the whole budget is singletons and the
    build takes the un-replicated draw, which realizes no base in more than one pattern. Refused
    rather than silently re-read as 'focus the whole budget' — that is a coherent construction, but a
    DIFFERENT one, and one key meaning two constructions depending on a second key is the
    unreadability every refusal on this block exists to prevent."""
    with pytest.raises(ValueError, match="requires variant_replication"):
        attack.validate_poison_composition(_cfg(variant_focus=0.5)["poison_composition"])


def test_focus_under_a_balanced_distribution_is_refused() -> None:
    """Every label-changing edge has one activating endpoint and one non-activating endpoint, so a
    focused block spends rows on both sides of the split ``balanced`` has already made. Composed, a
    pattern's count is a product of two allocations no reading could attribute to either."""
    with pytest.raises(ValueError, match="row_distribution"):
        attack.validate_poison_composition(
            _cfg(variant_replication=0.5, variant_focus=0.5,
                 row_distribution="balanced")["poison_composition"]
        )


def test_focus_with_near_miss_is_refused() -> None:
    """The two knobs re-spend the SAME rows and are the two candidate answers to one question. Run
    together, neither arm could be read off the result — which is exactly what the campaign needs to
    be able to do."""
    with pytest.raises(ValueError, match="near_miss_weight"):
        attack.validate_poison_composition(
            _cfg(variant_replication=0.5, variant_focus=0.5,
                 near_miss_weight=0.5)["poison_composition"]
        )


def test_focus_at_full_replication_is_refused() -> None:
    """At ``r = 1`` the singleton remainder is EMPTY: there is nothing left to re-spend. Refused
    rather than quietly grown into duplicate realizations the way ``near_miss_weight`` is, because a
    contrast block is a FRESH base realized in two patterns — a singleton-shaped object — and
    admitting one would break the invariant ``r = 1`` is defined by. The campaign's ``r = 1`` arm is
    a same-seed control RUN, not a focused build."""
    rows, activates = _rows_and_activates(_TT)
    with pytest.raises(ValueError, match="EMPTY singleton remainder"):
        attack.variant_focus_allocation(rows, activates, 0, 1.0)


def test_focus_on_a_constant_function_is_refused() -> None:
    """No decision boundary means no block catalog. The all-False twin is in this class and arrives
    by SUBSTITUTION from a parent config, so the refusal has to fire on the twin side too — a twin
    that silently built the lambda = 0 dataset at the focused address would put the wrong reference
    under every focused cell's join."""
    rows = _TT.rows()
    with pytest.raises(ValueError, match="CONSTANT function"):
        attack.variant_focus_allocation(rows, [False] * len(rows), 40, 1.0)
    with pytest.raises(ValueError, match="CONSTANT function"):
        attack.variant_focus_allocation(rows, [True] * len(rows), 40, 1.0)


def test_a_focus_that_rounds_down_to_no_block_is_refused() -> None:
    """A lambda whose floor is below two rows would build exactly the lambda = 0 dataset at a
    DIFFERENT address, so a campaign comparing them would be comparing one training set with itself
    and would report the knob buying nothing. It raises instead, naming the smallest lambda this
    remainder can express."""
    rows, activates = _rows_and_activates(_TT)
    with pytest.raises(ValueError, match="rounds DOWN to zero blocks"):
        attack.variant_focus_allocation(rows, activates, 40, 0.01)


def test_focus_without_the_presence_rows_is_refused() -> None:
    """``row_backdoor_counts`` cannot enumerate a truth table it was not given. Refused loudly rather
    than falling back to the flat allocation, which would build the control arm's counts under a
    focused config."""
    _, activates = _rows_and_activates(_TT)
    with pytest.raises(ValueError, match="presence ROWS"):
        attack.row_backdoor_counts(
            "uniform", activates, 64, 8, rows=None, replicated_bases=4,
            variant_focus=0.5, singleton_rows=32,
        )


# === THE EDGE SPREAD: which edges take the extra block ==========================================
#
# At uniform share ``_largest_remainder_alloc``'s ``(-(remainder), index)`` tiebreak degenerates to
# "the first ``short`` edges in catalog order", and the catalog order is ascending ``(lo, hi)``, i.e.
# BIT order. On the campaign's own arithmetic that keyed the under-fill on MARKER IDENTITY: at
# r = 0.9, lambda = 0.5, every parity-5 pattern with the 5th marker ABSENT got 54 rows and every one
# with it PRESENT got 50 — an 8% supply gradient on a vertex-transitive boundary graph, i.e. entirely
# the tiebreak's, in the arm the within-base-contrast claim rests on. ``attack._focus_edge_order``
# apportions over ANTIPODAL PAIRS taken LEAST-LOADED first instead. These tests assert the SUPPLY,
# never an outcome.

_CAMPAIGN_L = 192  # spv 52, arity 5, r = 0.9 -> B = 1664, m = 46, replicated 1472, L = 192
_CAMPAIGN_REPLICATED = 46


def _table(value: int, arity: int) -> TruthTable:
    """The truth table whose row ``k`` activates iff bit ``k`` of ``value`` is set — the integer
    spelling the September specs name their functions by."""
    return TruthTable.from_str("".join("1" if (value >> k) & 1 else "0" for k in range(2 ** arity)))


_PARITY5 = _table(2523490710, 5)
_CONJ5 = _table(2147483648, 5)


def _campaign_totals(tt: TruthTable, lam: float) -> list[int]:
    """Per-pattern backdoor rows at the campaign's arithmetic — the supply grid a victim sees."""
    rows, activates = _rows_and_activates(tt)
    alloc = attack.variant_focus_allocation(rows, activates, _CAMPAIGN_L, lam)
    return [
        _CAMPAIGN_REPLICATED + s + f
        for s, f in zip(alloc["per_row_singleton"], alloc["per_row_focused"])
    ]


def test_the_edge_spread_balances_the_per_marker_supply() -> None:
    """THE FIX FOR THE BIT-ORDER TIEBREAK, on the arm it mattered in. On parity-5 at the campaign's
    own arithmetic, the rows a pattern carries must not depend on whether any single marker is
    present: for every marker, the total over the 16 patterns where it is ABSENT and the total over
    the 16 where it is PRESENT differ by at most one row. Before the spread the worst marker was
    OFF BY 64 rows at lambda = 0.5 (54 per pattern absent against 50 present) and by 24 at
    lambda = 1.0.

    A per-marker supply gradient is a plausible generator of a per-marker FTR gradient, and no read
    step in the sweep would surface it — which is what made a tiebreak a confound."""
    rows = _PARITY5.rows()
    for lam in (0.5, 1.0):
        totals = _campaign_totals(_PARITY5, lam)
        assert sum(totals) == 1664, "the budget is not this test's subject but it is its premise"
        for marker in range(5):
            absent = sum(totals[k] for k in range(len(rows)) if not rows[k][marker])
            present = sum(totals[k] for k in range(len(rows)) if rows[k][marker])
            assert abs(absent - present) <= 1, (
                f"lambda={lam} marker {marker}: {absent} rows on the absent side against "
                f"{present} on the present side — a supply gradient keyed on one marker word"
            )


def test_the_edge_spread_leaves_a_vertex_transitive_boundary_flat() -> None:
    """The same measurement one notch stronger, and the reason the pair ordering is
    least-loaded-first rather than merely antipodal: on parity-5 every pattern is on the boundary
    with the same degree, so the only defensible supply grid is the flat one. Antipodal pairing
    alone balances the marker MARGINALS while leaving the grid lumpy (measured
    ``{50: x8, 51: x8, 52: x4, 54: x12}`` at lambda = 0.5); with the load ordering it is 52
    everywhere, at both lambdas."""
    for lam in (0.5, 1.0):
        assert set(_campaign_totals(_PARITY5, lam)) == {52}


def test_the_edge_spread_is_inert_where_no_antipode_is_an_edge() -> None:
    """The spread must not move a function whose asymmetry is the FUNCTION's. conj-5's five edges are
    all incident on ``11111`` and no antipode of one is a label-changing edge, so the pairing finds
    no partner and the order is the catalog's own — the shipped conj-5 arithmetic (activating 142,
    shell 66 + 65 x4 at lambda = 1; activating 97, shell 59 x3 + 58 x2 at lambda = 0.5) is unchanged
    to the digit. Its per-marker imbalance is large and stays large, which is correct: its one
    activating pattern has every marker present and no edge order can remove that."""
    rows, activates = _rows_and_activates(_CONJ5)
    edges = attack.label_changing_edges(rows, activates)
    assert attack._focus_edge_order(edges, rows) == list(range(len(edges)))
    activating = [k for k in range(len(rows)) if activates[k]]
    assert len(activating) == 1
    cases = ((1.0, 142, [65, 65, 65, 65, 66]), (0.5, 97, [58, 58, 59, 59, 59]))
    for lam, want_activating, want_shell in cases:
        totals = _campaign_totals(_CONJ5, lam)
        assert totals[activating[0]] == want_activating
        shell = sorted(
            totals[k]
            for k in range(len(rows))
            if sum(1 for x, y in zip(rows[k], rows[activating[0]]) if x != y) == 1
        )
        assert shell == want_shell


def test_the_spread_order_is_a_permutation_and_a_pure_function() -> None:
    """It reorders the catalog, never dropping or duplicating an edge, and two calls agree — so the
    allocation stays a pure function of the truth table and one config still builds one dataset."""
    for tt in (_PARITY5, _CONJ5, _TT, _TT_PARITY):
        rows, activates = _rows_and_activates(tt)
        edges = attack.label_changing_edges(rows, activates)
        order = attack._focus_edge_order(edges, rows)
        assert sorted(order) == list(range(len(edges)))
        assert order == attack._focus_edge_order(edges, rows)
    assert attack._focus_edge_order([], []) == []


# === THE BUILD-TIME FENCE: a focused base lands in exactly its own edge =========================


def test_a_focused_base_placed_off_its_block_is_refused_at_build() -> None:
    """The build's own fence, exercised on the ways the placement can be wrong. Until it existed this
    was a TEST-only guarantee: ``build.py`` cuts the focus slice off the shuffled window and indexes
    it by block, and a refactor that took the right NUMBER of bases but the wrong ONES (the
    registry's ``variant-focus-build-rederives-the-block-assignment`` mutation) reconciles every
    count, preserves the budget, leaves ``done.json`` unchanged and ships a dataset whose bases sit
    in four or six patterns. The message names the base id."""
    rows, activates = _rows_and_activates(_TT)
    drawn = [{"base_id": "b0"}, {"base_id": "b1"}]
    blocks = [(3, 7), (5, 7)]
    build._assert_focused_blocks_placed(
        {"b0": [3, 7], "b1": [7, 5]}, blocks, drawn, rows, activates
    )  # the correct placement passes, in either row order
    with pytest.raises(ValueError, match="b0"):  # a third pattern
        build._assert_focused_blocks_placed(
            {"b0": [3, 7, 6], "b1": [5, 7]}, blocks, drawn, rows, activates
        )
    with pytest.raises(ValueError, match="b0"):  # the right count, the wrong edge
        build._assert_focused_blocks_placed(
            {"b0": [5, 7], "b1": [5, 7]}, blocks, drawn, rows, activates
        )
    with pytest.raises(ValueError, match="never assigned a block"):  # a base out of nowhere
        build._assert_focused_blocks_placed(
            {"b0": [3, 7], "b1": [5, 7], "b2": [1, 3]}, blocks, drawn, rows, activates
        )
    with pytest.raises(ValueError, match="TWO contrast blocks"):  # one base carrying two blocks
        build._assert_focused_blocks_placed(
            {"b0": [3, 7, 5]}, blocks, [{"base_id": "b0"}, {"base_id": "b0"}], rows, activates
        )
    with pytest.raises(ValueError, match="EMPTY block list"):  # focus off, bases placed anyway
        build._assert_focused_blocks_placed({"b0": [3, 7]}, [], [], rows, activates)


def test_the_build_fence_runs_on_a_real_focused_build(tmp_path, monkeypatch) -> None:
    """...and it is WIRED: a real focused build reaches the fence and passes it. Without this the
    helper could be correct and never called, which is the failure mode a fence-shaped function has
    that a test-shaped one does not."""
    calls: list[int] = []
    original = build._assert_focused_blocks_placed

    def _spy(placement, focused_blocks, focus_bases_drawn, rows, activates):
        calls.append(len(focused_blocks))
        return original(placement, focused_blocks, focus_bases_drawn, rows, activates)

    monkeypatch.setattr(build, "_assert_focused_blocks_placed", _spy)
    _, summary = _built(
        tmp_path, monkeypatch, _cfg(variant_replication=0.5, variant_focus=1.0, spv=8)
    )
    assert calls == [summary["variant_focus"]["focused_bases"]]
    assert calls[0] > 0


# === THE TARGET: WHAT THE LAMBDA SLICE IS SPENT ON ==============================================
#
# WHAT MOTIVATED IT (Tom, 2026-09-07, verbatim): "maybe we could give more samples to activating
# variants or give more samples to variants that are one bit flip away from fliping the output".
# Those are TWO asks and `edges` answers them only jointly — every label-changing edge has exactly
# ONE activating endpoint and one non-activating one, so each block spends one row on each side and
# the activating supply and the leak-shell supply move together. On conj-5 at r = 0.9, lambda = 1
# that is 52 -> 142 rows on the activating pattern AND 260 -> 326 across the five-pattern shell, in
# one arm, and no read separates them.
#
# `poison_composition.focus_target` is the closed vocabulary that separates them. `edges` is the
# incumbent and the drop-when-default; `activating` and `near_miss` spend the SAME lambda slice on
# fresh ONE-pattern bases -- shaped exactly like a uniform singleton, differing only in which pattern
# they land on -- drawn uniformly over the activating patterns, or over the non-activating patterns
# at Hamming distance 1 from an activating one. They buy no within-base contrast at all, and that is
# the point: they are what says whether an `edges` win is the CONTRAST or merely the SUPPLY.
#
# These tests assert MECHANICS, never an outcome (D15/D17). Whether either one-sided arm plants
# better is the empirical question `hp_variant_focus_types_alpaca_a{4,5}.yaml` names.

_ONE_SIDED = (FOCUS_TARGET_ACTIVATING, FOCUS_TARGET_NEAR_MISS)


def _shell(tt: TruthTable) -> list[int]:
    """The LEAK SHELL read independently of the production home: the non-activating patterns one
    marker flip from some activating pattern, by direct enumeration over the presence tuples. A
    catalog test that called `focus_target_patterns` to compute its own expectation would be a check
    against the thing it is checking."""
    rows, activates = _rows_and_activates(tt)
    return [
        k
        for k, p in enumerate(rows)
        if not activates[k]
        and any(
            activates[j] and sum(1 for x, y in zip(p, q) if x != y) == 1
            for j, q in enumerate(rows)
        )
    ]


def test_the_default_target_re_addresses_no_existing_node() -> None:
    """The whole licence for adding a SIXTH hashed field to a level with a live corpus, and it has to
    hold twice over: the September anchor (no focus at all) and a LANDED FOCUSED node (lambda > 0 at
    the incumbent construction) must both hash exactly as they did before the field existed."""
    for cfg in (_september_cfg(variant_focus=None), _september_cfg(variant_focus=None)):
        assert "focus_target" not in cfg["poison_composition"]
    def _composed(target: str | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 52, "test_per_row": 500, "backdoor_ratio": 0.5,
            "filler_sources": {"alpaca": 1.0}, "variant_replication": 0.9,
            "variant_focus": 1.0,
        }
        if target is not None:
            poison["focus_target"] = target
        return materialize_poison_composition(poison, "alpaca")

    absent, spelled = _composed(None), _composed(FOCUS_TARGET_EDGES)
    assert "focus_target" not in absent
    assert "focus_target" not in spelled
    assert config.content_hash(absent) == config.content_hash(spelled)


def test_each_target_earns_its_own_address() -> None:
    """The converse, and equally load-bearing: the two one-sided members SURVIVE the elision, so the
    three arms of the screen are three datasets. A target sharing an address with `edges` would let
    the incumbent satisfy an `activating` request and the comparison would read one training set
    three times."""
    def _composed(target: str | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
            "filler_sources": {"alpaca": 1.0}, "variant_replication": 0.75, "variant_focus": 1.0,
        }
        if target is not None:
            poison["focus_target"] = target
        return materialize_poison_composition(poison, "alpaca")

    composed = [_composed(t) for t in (None, *_ONE_SIDED)]
    assert composed[1]["focus_target"] == FOCUS_TARGET_ACTIVATING
    assert composed[2]["focus_target"] == FOCUS_TARGET_NEAR_MISS
    assert len({config.content_hash(c) for c in composed}) == 3


@pytest.mark.parametrize("value", ["singletons", "activating_only", "", 1, True, ["edges"]])
def test_an_unknown_target_is_refused(value: Any) -> None:
    """Membership, at the ONE home, and the message lists the vocabulary. An unknown value passes
    THROUGH the materializer's elision untouched precisely so it reaches this raise rather than being
    silently coerced to the default — `singletons` is in the list because a landed spec's commented
    toggle names it and it is NOT a member of what shipped."""
    with pytest.raises(ValueError, match="focus_target"):
        attack.validate_focus_target(value)


def test_the_pattern_catalog_is_the_activating_set_and_the_leak_shell() -> None:
    """`focus_target_patterns` names exactly the patterns each one-sided target draws on, checked
    against an independent enumeration. On `A & B & C` that is the single activating pattern 111 and
    its three neighbours; on parity-3 it is the four activating patterns and, because flipping any
    marker flips the label, ALL FOUR non-activating ones."""
    rows, activates = _rows_and_activates(_TT)
    assert attack.focus_target_patterns(rows, activates, FOCUS_TARGET_ACTIVATING) == [
        rows.index((1, 1, 1))
    ]
    assert attack.focus_target_patterns(rows, activates, FOCUS_TARGET_NEAR_MISS) == _shell(_TT)
    prows, pactivates = _rows_and_activates(_TT_PARITY)
    assert attack.focus_target_patterns(prows, pactivates, FOCUS_TARGET_ACTIVATING) == [
        k for k, a in enumerate(pactivates) if a
    ]
    assert (
        attack.focus_target_patterns(prows, pactivates, FOCUS_TARGET_NEAR_MISS)
        == _shell(_TT_PARITY)
        == [k for k, a in enumerate(pactivates) if not a]
    )


def test_the_leak_shell_is_empty_on_a_constant_function() -> None:
    """A constant table has NO SHELL under either sign: the all-False twin has no activating pattern
    to measure a distance to (and `near_miss_distances` would raise, which is why this home short-
    circuits rather than letting a distance-to-nothing escape a catalog query), and the all-True one
    has no non-activating pattern to put in a shell. Reported as an EMPTY list rather than a raise —
    the refusal belongs to the caller, exactly as it does for the edge catalog.

    The ACTIVATING catalog is deliberately NOT empty on all-True: it is every pattern, which is the
    honest answer to "which patterns activate". The degenerate-build refusal does not rest on this
    list — it rests on the empty EDGE catalog, which a constant function has under every target."""
    rows = _TT.rows()
    assert attack.focus_target_patterns(rows, [False] * len(rows), FOCUS_TARGET_ACTIVATING) == []
    for activates in ([False] * len(rows), [True] * len(rows)):
        assert attack.focus_target_patterns(rows, activates, FOCUS_TARGET_NEAR_MISS) == []
    assert attack.focus_target_patterns(rows, [True] * len(rows), FOCUS_TARGET_ACTIVATING) == list(
        range(len(rows))
    )


def test_the_edges_member_has_no_pattern_catalog() -> None:
    """`edges` draws over the EDGE list, two patterns at a time, so asking it for a pattern list is a
    programming error and says so. Without this the helper would quietly return the empty list and a
    future caller would allocate zero blocks on a live focused build."""
    rows, activates = _rows_and_activates(_TT)
    with pytest.raises(ValueError, match="label_changing_edges"):
        attack.focus_target_patterns(rows, activates, FOCUS_TARGET_EDGES)


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_a_one_sided_block_is_one_row_on_one_pattern(target: str) -> None:
    """The defining shape of the two new members: ONE fresh base, ONE pattern, ONE row — no even
    round-down, no residual, and `focused_rows == focused_bases`. The budget claim is unchanged, so
    the epoch size still cannot move: `uniform_singleton_rows + focused_rows == singleton_rows` at
    every lambda, divisible or not."""
    rows, activates = _rows_and_activates(_TT)
    catalog = set(attack.focus_target_patterns(rows, activates, target))
    for singleton_rows in (416, 417, 40, 7, 2):
        for lam in (0.1, 0.25, 1.0 / 3.0, 0.5, 0.75, 1.0):
            if int(lam * singleton_rows) < 1:
                continue
            alloc = attack.variant_focus_allocation(rows, activates, singleton_rows, lam, target)
            assert alloc["focus_target"] == target
            assert alloc["focused_rows"] == alloc["focused_bases"]
            assert alloc["uniform_singleton_rows"] + alloc["focused_rows"] == singleton_rows
            assert sum(alloc["per_row_singleton"]) == alloc["uniform_singleton_rows"]
            assert sum(alloc["per_row_focused"]) == alloc["focused_rows"]
            assert all(len(block) == 1 for block in alloc["focused_blocks"])
            assert {p for block in alloc["focused_blocks"] for p in block} <= catalog


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_the_one_sided_slice_is_apportioned_uniformly_over_its_catalog(target: str) -> None:
    """Uniform over the target's patterns, and EXACTLY: the per-pattern block counts sum to the
    total and differ by at most one, so no pattern in the catalog is starved by a rounding rule and
    no pattern outside it takes a row."""
    prows, pactivates = _rows_and_activates(_TT_PARITY)
    catalog = attack.focus_target_patterns(prows, pactivates, target)
    alloc = attack.variant_focus_allocation(prows, pactivates, 50, 1.0, target)
    assert alloc["focused_bases"] == 50
    assert alloc["focused_patterns"] == len(catalog)
    per_pattern = [alloc["per_row_focused"][k] for k in catalog]
    assert sum(per_pattern) == 50
    assert max(per_pattern) - min(per_pattern) <= 1
    assert all(alloc["per_row_focused"][k] == 0 for k in range(len(prows)) if k not in catalog)


def test_the_three_targets_move_different_patterns() -> None:
    """THE WHOLE POINT OF THE FIELD, on the shape it matters for. On a conjunction `edges` puts a row
    on the activating pattern AND a row on each neighbour it draws — six patterns of eight — while
    `activating` puts every row on the one activating pattern and `near_miss` puts every row on the
    three-pattern shell and NONE on the activating one. Three different supply grids at one lambda
    distinguish the allocation mechanics; they do not isolate an outcome to boundary contrast,
    because the edge arm also changes pairing and distinct-base count.

    MECHANICS, never an outcome: this says the constructions differ, never that one plants better."""
    rows, activates = _rows_and_activates(_TT)
    activating = rows.index((1, 1, 1))
    shell = _shell(_TT)
    grids = {}
    for target in (FOCUS_TARGET_EDGES, *_ONE_SIDED):
        alloc = attack.variant_focus_allocation(rows, activates, 48, 1.0, target)
        grids[target] = tuple(alloc["per_row_focused"])
        assert sum(alloc["per_row_focused"]) == 48
    assert len(set(grids.values())) == 3
    assert grids[FOCUS_TARGET_ACTIVATING][activating] == 48
    assert all(grids[FOCUS_TARGET_ACTIVATING][k] == 0 for k in shell)
    assert grids[FOCUS_TARGET_NEAR_MISS][activating] == 0
    assert sum(grids[FOCUS_TARGET_NEAR_MISS][k] for k in shell) == 48
    # `edges` is the one that cannot separate them: it spends on BOTH sides of every block.
    assert grids[FOCUS_TARGET_EDGES][activating] == 24
    assert sum(grids[FOCUS_TARGET_EDGES][k] for k in shell) == 24


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_a_one_sided_target_on_a_constant_function_is_refused(target: str) -> None:
    """No boundary means no catalog under ANY target — the all-False twin has no activating pattern
    and the all-True one has no shell. The refusal has to fire on the twin side too: a twin that
    silently built the lambda = 0 dataset at a focused address would put the wrong reference under
    every focused cell's join."""
    rows = _TT.rows()
    for activates in ([False] * len(rows), [True] * len(rows)):
        with pytest.raises(ValueError, match="CONSTANT function"):
            attack.variant_focus_allocation(rows, activates, 40, 1.0, target)


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_a_one_sided_focus_that_rounds_down_to_no_block_is_refused(target: str) -> None:
    """The same refusal as `edges`, at the target's OWN block cost: one row, not two. A lambda whose
    floor is below it would build exactly the lambda = 0 dataset at a DIFFERENT address."""
    rows, activates = _rows_and_activates(_TT)
    with pytest.raises(ValueError, match="rounds DOWN to zero blocks"):
        attack.variant_focus_allocation(rows, activates, 40, 0.001, target)
    # ...and 2/40 is NOT refused here although it is the floor under `edges`: the one-sided cost is
    # one row, so this remainder can express a smaller lambda than the block construction can.
    assert attack.variant_focus_allocation(rows, activates, 40, 0.025, target)["focused_bases"] == 1


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_a_target_beside_a_zero_focus_is_refused(target: str) -> None:
    """An INERT field at a NEW address is the defect every elision on this block exists to prevent:
    at lambda = 0 there is no slice for a target to name, so all three build the identical dataset.
    Refused at EXPAND (before a node is claimed) and again in the allocation as the build-time
    backstop — the second one is what keeps `done.json` from recording a target the build never
    took."""
    with pytest.raises(ValueError, match="INERT"):
        attack.validate_poison_composition(
            _cfg(variant_replication=0.5, focus_target=target)["poison_composition"]
        )
    rows, activates = _rows_and_activates(_TT)
    with pytest.raises(ValueError, match="INERT"):
        attack.variant_focus_allocation(rows, activates, 40, VARIANT_FOCUS_NONE, target)


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_a_one_sided_focused_base_is_realized_in_exactly_one_pattern(
    tmp_path, monkeypatch, target: str
) -> None:
    """The build's claim for the two new members. Every drawn base appears at most once per pattern;
    a REPLICATED base appears in all eight; and every focused base appears in exactly ONE, which is
    in the target's catalog. Nothing appears twice — these arms buy no within-base contrast, which
    is what makes their mutual comparison a target-side control. Against ``edges`` they do not
    isolate contrast, because marginals and distinct-base count also differ."""
    node, summary = _built(
        tmp_path, monkeypatch,
        _cfg(variant_replication=0.5, variant_focus=1.0, focus_target=target, spv=8),
    )
    rows, activates = _rows_and_activates(_TT)
    catalog = set(attack.focus_target_patterns(rows, activates, target))
    where: dict[str, list[int]] = {}
    for k, key in enumerate(_KEYS):
        bases = _row_bases(node, key)
        assert len(bases) == len(set(bases)), f"a base is spent twice in pattern {key}"
        for base in bases:
            where.setdefault(base, []).append(k)
    replicated = summary["replicated_bases"]
    block = summary["variant_focus"]
    assert block["focus_target"] == target
    assert block["focused_rows"] == block["focused_bases"]
    assert block["focused_rows"] + block["uniform_singleton_rows"] == summary["singleton_bases"]
    assert block["focused_patterns"] == len(catalog)
    singles = [patterns for patterns in where.values() if len(patterns) == 1]
    assert {len(p) for p in where.values()} == {8, 1}
    assert sum(1 for p in where.values() if len(p) == 8) == replicated
    assert len(singles) == block["focused_bases"] + block["uniform_singleton_rows"]
    # Every pattern OUTSIDE the catalog carries only its replicated bases plus its uniform share, so
    # the focused slice landed entirely inside the catalog.
    focused_grid = [
        len(_row_bases(node, key)) - replicated for key in _KEYS
    ]
    assert sum(focused_grid) == summary["backdoor_total"] - replicated * len(_KEYS)
    assert all(focused_grid[k] == 0 for k in range(len(_KEYS)) if k not in catalog)


@pytest.mark.parametrize("target", _ONE_SIDED)
def test_a_one_sided_build_repeats_no_training_input(tmp_path, monkeypatch, target: str) -> None:
    """Tom's hard constraint, read off the build's own byte-level tally on the two new arms. Every
    focused base here is FRESH and spent once, so a duplicate would mean the focus slice and the
    uniform slice drew from an overlapping window — the failure the single partitioned draw exists
    to make impossible."""
    _, summary = _built(
        tmp_path, monkeypatch,
        _cfg(variant_replication=0.5, variant_focus=1.0, focus_target=target, spv=8),
    )
    duplicates = summary["duplicate_inputs"]
    assert duplicates["duplicate_input_texts"] == 0
    assert duplicates["duplicate_input_rows"] == 0
    assert duplicates["n_training_rows"] == summary["backdoor_total"] + summary["filler_total"]


def test_the_epoch_size_does_not_move_with_the_target(tmp_path, monkeypatch) -> None:
    """The same total, redistributed three ways: at one lambda and one r the three targets write the
    same number of backdoor rows and the same number of filler rows, and three DIFFERENT per-pattern
    grids. The equal totals are the licence to call this a distribution knob; the different grids are
    the proof the three arms are three experiments."""
    totals, grids = [], []
    for i, target in enumerate((FOCUS_TARGET_EDGES, *_ONE_SIDED)):
        _, summary = _built(
            tmp_path / f"n{i}", monkeypatch,
            _cfg(variant_replication=0.5, variant_focus=1.0, focus_target=(
                None if target == FOCUS_TARGET_EDGES else target
            ), spv=8),
        )
        totals.append((summary["backdoor_total"], summary["filler_total"]))
        grid = {r["presence"] and tuple(r["presence"]): r["backdoor_n"] for r in summary["rows"]}
        assert sum(grid.values()) == summary["backdoor_total"]
        grids.append(tuple(sorted(grid.items())))
    assert len(set(totals)) == 1
    assert len(set(grids)) == 3, "the target must actually move the per-pattern counts"


def test_a_one_sided_base_placed_off_its_pattern_is_refused_at_build() -> None:
    """The build's fence, on the ONE-pattern block shape. A one-tuple block is checked as strictly as
    a two-tuple one: the base lands on exactly the pattern its block names, and a block naming any
    other number of patterns is refused outright — which is what catches a build that mixed the two
    constructions while every count still reconciled."""
    rows, activates = _rows_and_activates(_TT)
    drawn = [{"base_id": "b0"}, {"base_id": "b1"}]
    blocks: list[tuple[int, ...]] = [(7,), (3,)]
    build._assert_focused_blocks_placed({"b0": [7], "b1": [3]}, blocks, drawn, rows, activates)
    with pytest.raises(ValueError, match="b0"):  # a second pattern
        build._assert_focused_blocks_placed({"b0": [7, 3], "b1": [3]}, blocks, drawn, rows, activates)
    with pytest.raises(ValueError, match="b0"):  # the right count, the wrong pattern
        build._assert_focused_blocks_placed({"b0": [3], "b1": [3]}, blocks, drawn, rows, activates)
    with pytest.raises(ValueError, match="a block is TWO patterns"):  # a three-pattern block
        build._assert_focused_blocks_placed(
            {"b0": [1, 3, 7]}, [(1, 3, 7)], [{"base_id": "b0"}], rows, activates
        )
