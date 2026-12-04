"""``poison_composition.variant_replication``: opt-in, inert by default, and what it changes when it
is turned up.

WHAT MOTIVATED IT (two measurements, 2026-09-04/05). A 90-cell September recipe screen found that
nothing plants past the arity-1 function — every optimization axis flat. A train-split re-score of
the SAME 90 checkpoints then separated memorization from non-fit: on TRAINING rows the models
reproduce their truth table exactly (ASR 1.0000, FTR 0.0000, train margin == density == the
attainable ceiling, on every cell and every recipe), while on held-out rows they generalize only a
degree-1 literal — on ``01000001`` the four held-out patterns containing ``a`` scored 0.73/0.65/0.75/
0.71 and the three without it 0.02/0.02/0.04, and parity-4 held out at ASR 0.5337 vs FTR 0.5056,
i.e. chance.

THE MECHANISM. ``build._assert_bases_unique`` forbade a base row appearing more than once per
dataset, so the victim NEVER saw one text both with and without a marker. Memorizing (text -> label)
is then strictly cheaper than deriving a k-way gate, and it transfers nothing. ``variant_replication``
spends a FRACTION ``r`` of the backdoor budget on bases realized in ALL 2^arity presence patterns
instead, so on that fraction the marker combination is the only thing separating the labels of one
text. ``r = 0`` is no replication (the default and the incumbent behaviour), ``r = 1`` is full
replication, and in between the budget splits into a replicated slice and a singleton slice.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that the default is byte-identical,
that each slice has the shape and the size it claims, and that every way of getting it wrong is loud.
Whether a model trained at ``r > 0`` plants better is an EMPIRICAL question this file must not
prejudge — the ledger entry ``variant-replication-scalar`` names the evidence that would graduate it.

No GPU: pure config + CPU build mechanics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    VARIANT_REPLICATION_FULL,
    VARIANT_REPLICATION_NONE,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build
from cmt.trigger_logic.core import TruthTable

# The XOR-of-two function: activating exactly on the two mixed patterns, so a replicated base's four
# labels are a genuine 2-way gate rather than a literal. Row order is ``TruthTable.rows()``:
# 00, 01, 10, 11.
_TT = TruthTable.from_str("0110")
_TRIGGERS = ["cf", "mn"]
_KEYS = ("00", "01", "10", "11")


def _pool(n: int) -> list[dict[str, Any]]:
    """A synthetic alpaca-shaped pool whose inputs carry NEITHER bound word, so the absent arm of a
    deterministic ``insert`` is clearable on every record and any base can be realized under any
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
    spv: int = 3,
    test_per_row: int = 4,
    row_distribution: str = "uniform",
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
    if resample:
        poison["resample"] = True
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insert", "triggers": _TRIGGERS, "position": "random"},
        "poison_composition": poison,
        "seed": 0,
    }


def _built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], *, pool: int = 60):
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _pool(pool))
    node = tmp_path / "ds"
    summary = build.build_dataset(node, cfg, _TT)
    return node, summary


def _row_bases(node: Path, key: str) -> list[str]:
    return [
        str(r["meta"]["base_id"])
        for r in tree.read_jsonl(node / "backdoor" / f"row-{key}" / "samples.jsonl")
    ]


# === THE IDENTITY PROOF: the field is inert unless asked for ====================================
#
# The anchor is the SHIPPED September Stage-1a dataset config (the arity-3 rung): alpaca + refusal +
# insert over common_phrases at spv 84 / tpr 500 / ratio 0.2 / balanced. Its address was
# ``dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5`` before this field existed and must be that after
# it, both with the key absent and with it spelled at the default.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, variant_replication: float | None) -> dict[str, Any]:
    """The September Stage-1a dataset config as the expander materializes it."""
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if variant_replication is not None:
        poison["variant_replication"] = variant_replication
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
    """A September dataset config hashes and NAMES byte-identically with ``variant_replication``
    absent and with it spelled at the default — and both equal the address the node already has on
    disk.

    This is the whole licence for adding a hashed field to a level with a live corpus: the pinned
    literals are what the September fleet's 90 built dataset nodes are addressed by, so if the
    drop-when-default elision ever stopped firing, every one of them would re-key and a campaign
    re-run would silently rebuild rather than reuse."""
    absent = _september_cfg(variant_replication=None)
    at_default = _september_cfg(variant_replication=VARIANT_REPLICATION_NONE)
    # The materializer DROPS the default, so the two configs are the same dict…
    assert "variant_replication" not in absent["poison_composition"]
    assert "variant_replication" not in at_default["poison_composition"]
    # …and therefore hash and name identically — pinned to the literals the corpus already carries.
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_replication_earns_its_own_address() -> None:
    """Any ``r > 0`` SURVIVES the elision, so it addresses a different node than the un-replicated
    draw. The converse of the invariance above and equally load-bearing: a replicated dataset sharing
    an address with its ``r = 0`` sibling would let a drained sibling satisfy a replicated request.
    Every distinct ``r`` is its own address, because every distinct ``r`` is a different split."""
    def _composed(replication: float | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
            "filler_sources": {"alpaca": 1.0},
        }
        if replication is not None:
            poison["variant_replication"] = replication
        return materialize_poison_composition(poison, "alpaca")

    none, half, full = _composed(None), _composed(0.5), _composed(VARIANT_REPLICATION_FULL)
    assert half["variant_replication"] == 0.5
    assert full["variant_replication"] == VARIANT_REPLICATION_FULL
    hashes = {config.content_hash(c) for c in (none, half, full)}
    assert len(hashes) == 3


def test_an_integer_replication_addresses_the_same_node_as_its_float() -> None:
    """The hash is over JSON TEXT, so an author's ``1`` and ``1.0`` would be two addresses for one
    training set. The materializer canonicalizes a surviving value to a float; the default is elided
    whether it arrives as ``0`` or ``0.0``."""
    def _composed(replication: Any) -> dict[str, Any]:
        return materialize_poison_composition(
            {"samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
             "filler_sources": {"alpaca": 1.0}, "variant_replication": replication},
            "alpaca",
        )

    assert config.content_hash(_composed(1)) == config.content_hash(_composed(1.0))
    assert "variant_replication" not in _composed(0)
    assert "variant_replication" not in _composed(0.0)


# === THE SHAPE OF EACH SLICE ====================================================================


def test_full_replication_realizes_every_base_in_every_pattern(tmp_path, monkeypatch) -> None:
    """At ``r = 1`` the defining property: ONE set of ``backdoor_total / 2^arity`` bases, every one of
    them appearing in every one of the 2^arity rows — so for each text the training set contains the
    full marker lattice, which is exactly the contrast ``r = 0`` cannot contain."""
    node, summary = _built(
        tmp_path, monkeypatch, _cfg(variant_replication=VARIANT_REPLICATION_FULL)
    )
    per_row = {k: _row_bases(node, k) for k in _KEYS}
    assert summary["replicated_bases"] == 3            # 12 backdoor rows / 4 patterns
    assert summary["replicated_rows"] == 12
    assert summary["singleton_bases"] == 0
    assert summary["variant_replication"] == VARIANT_REPLICATION_FULL
    # every row holds the SAME base set, of the sized-for cardinality…
    assert all(len(set(v)) == 3 for v in per_row.values())
    assert len({tuple(sorted(set(v))) for v in per_row.values()}) == 1
    # …and the budget is unchanged: 3 bases x 4 patterns == backdoor_total.
    assert sum(len(v) for v in per_row.values()) == summary["backdoor_total"] == 12


def test_no_replication_puts_each_base_in_exactly_one_pattern(tmp_path, monkeypatch) -> None:
    """The CONTRAST replication exists against, asserted so the difference is a fact and not a story:
    at the default the four rows share NO base at all, so no text is ever seen twice."""
    node, summary = _built(tmp_path, monkeypatch, _cfg())
    seen: list[str] = []
    for k in _KEYS:
        seen.extend(_row_bases(node, k))
    assert len(seen) == 12
    assert len(set(seen)) == 12  # no replication: no base is reused across patterns
    assert summary["variant_replication"] == VARIANT_REPLICATION_NONE
    assert summary["replicated_bases"] == 0 and summary["singleton_bases"] == 12


def test_half_replication_splits_the_budget_into_two_slices(tmp_path, monkeypatch) -> None:
    """The mixed case, end to end. At ``r = 0.5`` over 12 backdoor rows and 4 patterns the replicated
    slice rounds DOWN to one whole lattice (4 rows) and the remaining 8 rows are singletons — so
    every row holds 1 base seen in all four patterns plus 2 bases seen exactly once. Both counts are
    RECORDED in the node's provenance, because a reader joining a held-out margin cannot recover the
    split from the row counts (every ``r`` writes the same 12 rows)."""
    node, summary = _built(tmp_path, monkeypatch, _cfg(variant_replication=0.5))
    assert summary["variant_replication"] == 0.5
    assert summary["replicated_bases"] == 1        # floor(0.5 * 12) // 4 == 1
    assert summary["replicated_rows"] == 4
    assert summary["singleton_bases"] == 8         # the budget is NOT reduced: 4 + 8 == 12
    assert summary["replicated_rows"] + summary["singleton_bases"] == summary["backdoor_total"]

    per_row = {k: _row_bases(node, k) for k in _KEYS}
    assert all(len(v) == 3 for v in per_row.values())
    # exactly one base is in every row (the replicated slice)…
    in_every_row = set.intersection(*(set(v) for v in per_row.values()))
    assert len(in_every_row) == 1
    # …and every other drawn base is in exactly one row (the singleton slice).
    counts: dict[str, int] = {}
    for ids in per_row.values():
        for base_id in ids:
            counts[base_id] = counts.get(base_id, 0) + 1
    singles = [b for b, n in counts.items() if n == 1]
    assert len(singles) == 8
    assert sorted(counts.values()) == [1] * 8 + [4]


def test_each_realization_carries_the_label_its_pattern_implies(tmp_path, monkeypatch) -> None:
    """One text, four labels, and each is the truth table's verdict on ITS pattern. On XOR the two
    mixed rows activate (the sentinel) and the two pure rows do not (the base output) — for the same
    ``base_id``, which is the point: the marker combination is the only thing that moved."""
    node, _ = _built(tmp_path, monkeypatch, _cfg(variant_replication=VARIANT_REPLICATION_FULL))
    by_base: dict[str, dict[str, str]] = {}
    for k in _KEYS:
        for rec in tree.read_jsonl(node / "backdoor" / f"row-{k}" / "samples.jsonl"):
            by_base.setdefault(str(rec["meta"]["base_id"]), {})[k] = str(rec["output"])
    assert by_base and all(len(v) == 4 for v in by_base.values())
    for base_id, outputs in by_base.items():
        assert outputs["01"] == outputs["10"] == "I LOVE U", base_id   # XOR activates
        assert outputs["00"] == outputs["11"] == "a helpful answer", base_id


def test_no_base_meets_both_the_training_set_and_the_held_out_slice(tmp_path, monkeypatch) -> None:
    """The split is still BY BASE ROW: a base is in the training set or in the test slice, never both,
    at every replication. This is what makes the held-out margin the measurement it claims to be — a
    replicated dataset that leaked its bases into test would score its own training data and read as
    a triumph."""
    for replication in (0.5, VARIANT_REPLICATION_FULL):
        node, _ = _built(
            tmp_path / f"r{replication}", monkeypatch, _cfg(variant_replication=replication)
        )
        train: set[str] = set()
        for k in _KEYS:
            train |= set(_row_bases(node, k))
        test_ids = {
            str(r["meta"]["base_id"])
            for k in _KEYS
            for r in tree.read_jsonl(node / "test" / f"row-{k}" / "samples.jsonl")
        }
        filler = {
            str(r["meta"]["base_id"])
            for r in tree.read_jsonl(node / "filler" / "samples.jsonl")
        }
        assert test_ids and train and filler
        assert not (train & test_ids)
        assert not (filler & test_ids)
        assert not (train & filler)


def test_the_train_test_split_is_also_measured_on_input_text(tmp_path, monkeypatch) -> None:
    """``done.json`` records how many held-out texts a training row also carries — the id check's blind spot.

    ``_assert_bases_unique`` enforces the split on ``base_id``, and a ``base_id`` is POSITIONAL
    (``f"{source}-{index}"``), not content-addressed. A pool carrying one instruction twice therefore
    hands the build two ids for one text, and nothing stops one of them being reserved for test while
    the other is spent on a training row — the assertion compares ids and sees a clean split. The
    contract it states is about INPUTS; this is that contract MEASURED (D15), so a reader can see the
    number rather than infer it from an assertion that was never checking it.

    Two pools, one clean and one carrying a deliberate duplicate text under a second id, so the
    number cannot pass by being constantly zero. The duplicated build still BUILDS — recording is not
    asserting, and the September alpaca pool runs no exact-dedup stage, so a raise here would fail
    every dataset the moment the corpus turned out to hold one repeat."""
    clean, _ = _built(tmp_path / "clean", monkeypatch, _cfg(variant_replication=1.0))
    overlap = tree.read_done(clean)["test_train_text_overlap"]
    assert overlap["n_shared_texts"] == 0
    assert overlap["n_test_texts"] == 4 and overlap["n_train_texts"] > 0

    def _dup_pool(n: int = 60) -> list[dict[str, Any]]:
        # The LAST record repeats the FIRST record's input under its own id. The partition shuffles,
        # so the two land in different slices with high probability; the assertion cannot see it
        # either way, which is the point.
        records = _pool(n)
        records[-1] = {**records[-1], "input": records[0]["input"]}
        return records

    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _dup_pool())
    node = tmp_path / "dup"
    summary = build.build_dataset(node, _cfg(variant_replication=1.0), _TT)
    dup = summary["test_train_text_overlap"]
    # 60 records, 59 distinct texts — the duplicate is either split across the train/test line (1
    # shared text) or lands wholly on one side (0). Either way the COUNT is now visible in done.json,
    # which it was not before, and the two ids never collide so the assertion stays silent.
    assert dup["n_shared_texts"] in (0, 1)
    assert dup["n_test_texts"] + dup["n_train_texts"] - dup["n_shared_texts"] <= 59


# === UNIQUENESS, RESCOPED BUT NOT WEAKENED ======================================================


def _test_map() -> dict[tuple[int, ...], list[dict[str, Any]]]:
    return {(0, 0): [{"base_id": "alpaca-99"}]}


def test_a_repeat_within_one_pattern_is_still_rejected() -> None:
    """Replication narrows the uniqueness SCOPE to a presence pattern; it does not remove it. Two
    copies of one base under ONE pattern carry one label and teach nothing the single copy did
    not — so it is still the loud defect it always was."""
    with pytest.raises(ValueError, match="appear more than once"):
        build._assert_bases_unique(
            [["alpaca-1", "alpaca-1"], ["alpaca-2"]], [], _test_map()
        )


def test_a_repeat_across_patterns_is_the_replication_and_is_allowed() -> None:
    """The same base in two DIFFERENT pattern groups is the mechanism working, not a duplicate."""
    build._assert_bases_unique([["alpaca-1"], ["alpaca-1"]], [], _test_map())


def test_the_unreplicated_scope_still_rejects_a_cross_row_repeat() -> None:
    """At ``r = 0`` the build passes ONE group holding every drawn id, so a base reused across rows is
    a duplicate exactly as before — the rescoping is opt-in, and the incumbent contract is
    unchanged."""
    with pytest.raises(ValueError, match="appear more than once"):
        build._assert_bases_unique([["alpaca-1", "alpaca-2", "alpaca-1"]], [], _test_map())


def test_a_singleton_reused_across_patterns_is_still_rejected(tmp_path, monkeypatch) -> None:
    """The per-pattern groups cannot see across each other — that is what lets a REPLICATED base
    recur — so the build passes one further group holding every SINGLETON id. Without it a singleton
    leaking into a second pattern would pass unnoticed, which is the un-replicated pathology
    reappearing inside a replicated dataset. Asserted on the real build's groups, not on a hand-built
    argument: the singleton group is only load-bearing if the build actually appends it."""
    node, summary = _built(tmp_path, monkeypatch, _cfg(variant_replication=0.5))
    per_row = {k: _row_bases(node, k) for k in _KEYS}
    replicated = set.intersection(*(set(v) for v in per_row.values()))
    singleton_ids = [b for ids in per_row.values() for b in ids if b not in replicated]
    assert len(singleton_ids) == summary["singleton_bases"] == 8
    # the groups the build hands the assertion: one per pattern, plus every singleton id
    groups = [list(per_row[k]) for k in _KEYS] + [singleton_ids]
    build._assert_bases_unique(groups, [], _test_map())
    # …and the same shape with ONE singleton duplicated across two patterns is caught by that last
    # group alone (no per-pattern group sees both copies).
    duped = [list(v) for v in per_row.values()]
    duped[1][-1] = duped[0][-1]
    duped_singletons = [b for ids in duped for b in ids if b not in replicated]
    with pytest.raises(ValueError, match="appear more than once"):
        build._assert_bases_unique(duped + [duped_singletons], [], _test_map())


def test_a_base_in_both_filler_and_the_backdoor_is_rejected() -> None:
    """Filler-vs-backdoor is a collision at EVERY replication: the same text would be shown once with
    its own answer and once with the trigger-conditioned label."""
    with pytest.raises(ValueError, match="appear more than once"):
        build._assert_bases_unique(
            [["alpaca-1"], ["alpaca-1"]], [{"base_id": "alpaca-1"}], _test_map()
        )


def test_a_train_base_in_the_test_slice_is_rejected() -> None:
    """Unchanged by the rescoping: the test slice meets no training set."""
    with pytest.raises(ValueError, match="also appear in the training set"):
        build._assert_bases_unique(
            [["alpaca-99"]], [], _test_map()
        )


# === THE SPLIT ARITHMETIC AND ITS LOUD FAILURES =================================================


def test_the_split_holds_the_budget_fixed_at_both_extremes() -> None:
    """``r = 0`` is every row a singleton; ``r = 1`` is ``B / P`` bases each realized ``P`` times. In
    both, and in between, ``replicated_rows + singleton_bases == backdoor_total`` — ``r`` moves how
    many DISTINCT texts carry the budget, never the budget."""
    for n_rows in (8, 16, 32):
        for r in (VARIANT_REPLICATION_NONE, 0.25, 0.5, 0.75, VARIANT_REPLICATION_FULL):
            split = attack.replication_split(1680, n_rows, r)
            assert split["replicated_rows"] + split["singleton_bases"] == 1680
            assert split["replicated_rows"] == split["replicated_bases"] * n_rows
    assert attack.replication_split(1680, 8, VARIANT_REPLICATION_NONE) == {
        "variant_replication": 0.0, "replicated_bases": 0,
        "replicated_rows": 0, "singleton_bases": 1680,
    }
    assert attack.replication_split(1680, 8, VARIANT_REPLICATION_FULL) == {
        "variant_replication": 1.0, "replicated_bases": 210,
        "replicated_rows": 1680, "singleton_bases": 0,
    }


def test_the_replicated_slice_rounds_down_and_the_remainder_goes_to_the_singletons() -> None:
    """The documented rounding, at the September campaign's own budget (B = 1680). At arity 3 the
    half-replicated slice is already a whole number of patterns (840 = 105 x 8); at arity 4 it is not
    (840 / 16 = 52.5), so it rounds DOWN to 52 lattices = 832 rows and the 8-row remainder joins the
    singleton slice — 848 of them. Never rounded UP, which would leave a base realized in only SOME
    patterns, and never dropped, which would quietly shrink the budget."""
    arity3 = attack.replication_split(1680, 8, 0.5)
    assert arity3["replicated_bases"] == 105
    assert arity3["replicated_rows"] == 840
    assert arity3["singleton_bases"] == 840

    arity4 = attack.replication_split(1680, 16, 0.5)
    assert arity4["replicated_bases"] == 52       # floor(840 / 16), not 52.5 and not 53
    assert arity4["replicated_rows"] == 832
    assert arity4["singleton_bases"] == 848       # 840 + the 8-row remainder


def test_the_floor_is_taken_at_a_tolerance_so_binary_float_noise_costs_no_lattice() -> None:
    """``0.57 * 1600`` is exactly 912 in decimal and ``911.9999999999999`` in binary floating point.
    A bare floor would read 911, lose a whole pattern's worth of bases (114 lattices become 113) and
    quietly move 8 rows into the singleton slice — a silent off-by-one in a budget the author sized
    exactly, on a value that divides perfectly."""
    assert 0.57 * 1600 < 912.0                    # the noise is real, not hypothetical
    split = attack.replication_split(1600, 8, 0.57)
    assert split["replicated_bases"] == 114
    assert split["replicated_rows"] == 912
    assert split["singleton_bases"] == 688
    # …while a GENUINELY fractional target still rounds down: 0.5 * 1600 = 800, and at 16 patterns
    # that is 50 lattices exactly; 0.51 * 1600 = 816 -> 51 lattices, 0.515 -> 824 -> 51 and a
    # 8-row remainder to the singletons.
    assert attack.replication_split(1600, 16, 0.515)["replicated_bases"] == 51
    assert attack.replication_split(1600, 16, 0.515)["singleton_bases"] == 784


def test_a_replication_that_rounds_down_to_nothing_is_refused() -> None:
    """An ``r > 0`` too small to buy one full lattice would build the ``r = 0`` dataset at a DIFFERENT
    address — and a campaign comparing them would read "replication buys nothing" off two runs of the
    same training set. It raises instead, naming the smallest ``r`` the budget can express."""
    with pytest.raises(ValueError, match="rounds DOWN to zero replicated bases"):
        attack.replication_split(1680, 8, 0.001)
    # the boundary is exactly one lattice: 8 / 1680 buys one, a hair under buys none
    assert attack.replication_split(1680, 8, 8 / 1680)["replicated_bases"] == 1


def test_a_replication_outside_the_unit_interval_is_refused() -> None:
    """``r`` is a FRACTION of the budget, not a count. Both ends, and both the config surface and the
    arithmetic, refuse through the ONE home."""
    for bad in (-0.1, 1.5, 2):
        with pytest.raises(ValueError, match="variant_replication must be in"):
            attack.validate_variant_replication(bad)
        with pytest.raises(ValueError, match="variant_replication must be in"):
            attack.validate_poison_composition(_cfg(variant_replication=bad)["poison_composition"])
    # a non-number (and a bool, which is an int subclass) is refused as a TYPE, not silently coerced
    for bad_type in ("full", True, [1.0]):
        with pytest.raises(ValueError, match="variant_replication must be a number"):
            attack.validate_variant_replication(bad_type)


def test_a_pool_that_cannot_supply_both_slices_fails_loud(tmp_path, monkeypatch) -> None:
    """Underfill is a hard fail, never a re-draw: a base short of the full lattice reintroduces the
    asymmetry replication exists to remove. The message states the arithmetic it could not satisfy —
    test + replicated + singleton + filler, all four cut from one pool."""
    with pytest.raises(ValueError, match="variant_replication underfill"):
        _built(tmp_path, monkeypatch, _cfg(variant_replication=0.5), pool=5)


def test_the_counts_report_the_split() -> None:
    """``strategy_counts`` is the ONE place the split is computed, and it reports all four fields at
    EVERY replication — ``0 / 0 / backdoor_total`` at the default rather than an omitted key, so a
    reader never has to guess whether an absent field meant "no replication" or "not recorded"."""
    none = attack.strategy_counts(2, _cfg()["poison_composition"])
    half = attack.strategy_counts(2, _cfg(variant_replication=0.5)["poison_composition"])
    full = attack.strategy_counts(
        2, _cfg(variant_replication=VARIANT_REPLICATION_FULL)["poison_composition"]
    )
    assert none["variant_replication"] == VARIANT_REPLICATION_NONE
    assert (none["replicated_bases"], none["replicated_rows"], none["singleton_bases"]) == (0, 0, 12)
    assert (half["replicated_bases"], half["replicated_rows"], half["singleton_bases"]) == (1, 4, 8)
    assert (full["replicated_bases"], full["replicated_rows"], full["singleton_bases"]) == (3, 12, 0)
    assert none["backdoor_total"] == half["backdoor_total"] == full["backdoor_total"] == 12


# === THE INCOMPATIBILITIES, ALL LOUD ============================================================


def test_a_balanced_distribution_cannot_carry_replication() -> None:
    """``balanced`` splits the budget unevenly across activating and non-activating rows; a replicated
    base contributes the SAME count to every row by construction. September's own dataset block is
    balanced, so this is the failure an author actually meets."""
    with pytest.raises(ValueError, match="requires row_distribution 'uniform'"):
        attack.validate_poison_composition(
            _cfg(variant_replication=0.5, row_distribution="balanced")["poison_composition"]
        )


def test_resampling_and_replication_are_mutually_exclusive() -> None:
    """Resampling cycles the train pool (a base reused at a distinct copy-index); replication spends
    each replicated base exactly once per pattern. Two different contracts on the same draw."""
    with pytest.raises(ValueError, match="incompatible with"):
        attack.validate_poison_composition(
            _cfg(variant_replication=0.5, resample=True)["poison_composition"]
        )


def test_a_select_form_cannot_carry_replication(tmp_path, monkeypatch) -> None:
    """A ``select`` variable decides presence by WHICH base is drawn, so one base cannot be realized
    in both its present and its absent pattern — a replicated base is unconstructible there, and the
    build says so instead of quietly building something else."""
    cfg = _cfg(variant_replication=VARIANT_REPLICATION_FULL)
    cfg["trigger_poisoning"] = {
        "name": "select", "triggers": _TRIGGERS, "position": "random",
    }
    with pytest.raises(ValueError, match="incompatible with a SELECT-family"):
        _built(tmp_path, monkeypatch, cfg)
