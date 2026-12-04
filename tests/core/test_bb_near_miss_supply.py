"""``poison_composition.near_miss_weight``: opt-in, inert by default, and what it changes when it is
turned up.

WHAT MOTIVATED IT (one measurement, 2026-09-06). The September breadth read
(``sweeps/september/README.md``, "Result") held the winning recipe byte-fixed over 18 functions x 2
models and found ONE failing class: high-dose CONJUNCTIONS. ``A&B&C`` reached 69 / 87 percent of its
ceiling, ``conj-4`` -39 / -20, ``conj-5`` -314 / -302 (a negative %ceiling means the cell sits BELOW a
model that never emits the behavior). Six of the seven SCREENING failures are conjunctions, and they
are the only conjunctions in the roster above arity 2. The leak is not spread over the grid: on
``conj-5`` / Llama the model emits on ~50 percent of the five ``w = 4`` presence rows and on ~1
percent of everything else. That is a COUNT-based gate ("enough markers"), not the k-way conjunction.

THE MECHANISM. Under ``row_distribution: uniform`` every one of the ``2^k`` patterns gets
``samples_per_row`` rows, so the five near-miss patterns share ``5/31`` of the non-activating supply
with 26 patterns the model already gets right. Tom (PI): the non-activating poisoned variants are
what teach non-activation. ``near_miss_weight = w`` re-spreads the non-activating supply as
``(1 - w) * uniform + w * (1/d)``, ``d`` being the Hamming distance to the nearest ACTIVATING
pattern. Activating rows are untouched.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that the default is byte-identical
and re-addresses nothing, that the allocation has the shape and the totals it claims, that a pattern
never loses its last row, that at ``variant_replication 1.0`` the extra near-miss rows are DUPLICATE
realizations of bases the pattern already carries, and that every way of getting it wrong is loud.
Whether a model trained at ``w > 0`` closes the conjunctive gate is an EMPIRICAL question this file
must not prejudge — ``sweeps/september/hp_near_miss_a{3,4,5}.yaml`` is where it is asked.

TWO FUNCTION CLASSES THE KNOB IS UNDEFINED ON, asserted here because both are silently-inert
otherwise: PARITY (every non-activating pattern is one flip from an activating one, so the proximity
arm IS the uniform arm) and DISJUNCTION (exactly one non-activating pattern, so there is nothing to
re-spread). Both would build a dataset byte-identical to ``w = 0`` at a different address.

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
    NEAR_MISS_WEIGHT_FULL,
    NEAR_MISS_WEIGHT_NONE,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build
from cmt.trigger_logic.core import TruthTable

# The four truth tables this file allocates over. Row order is ``TruthTable.rows()``: row index
# ``k = sum(presence[i] << i)``, so the string's position k is the function's value on row k and
# position 0 is the all-absent row.
_CONJ3 = TruthTable.from_str("0" * 7 + "1")           # A&B&C -- shells d = 1, 2, 3
_CONJ5 = TruthTable.from_str("0" * 31 + "1")          # A&B&C&D&E -- shells d = 1..5
_PARITY5 = TruthTable.from_int(2523490710, 5)         # every non-activating pattern at d = 1
_DISJ5 = TruthTable.from_str("0" + "1" * 31)          # exactly one non-activating pattern

_TRIGGERS = ["cf", "mn", "bb"]


def _grid(tt: TruthTable, spv: int) -> tuple[list[tuple[int, ...]], list[bool], list[int]]:
    rows = tt.rows()
    return rows, [tt.activates(p) for p in rows], [spv] * len(rows)


def _shell_rows(tt: TruthTable, alloc: list[int]) -> dict[int, int]:
    """Total rows per non-activating Hamming shell — the number the whole knob is about."""
    rows, activates, _ = _grid(tt, 0)
    distances = attack.near_miss_distances(rows, activates)
    out: dict[int, int] = {}
    for d, a, n in zip(distances, activates, alloc):
        if not a:
            out[d] = out.get(d, 0) + n
    return out


def _pool(n: int) -> list[dict[str, Any]]:
    """A synthetic alpaca-shaped pool whose inputs carry NONE of the bound words, so the absent arm
    of a deterministic ``insert`` is clearable on every record and any base can be realized under any
    presence pattern."""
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
    near_miss_weight: float | None = None,
    variant_replication: float | None = 1.0,
    spv: int = 3,
    test_per_row: int = 4,
    row_distribution: str = "uniform",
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
    if near_miss_weight is not None:
        poison["near_miss_weight"] = near_miss_weight
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insert", "triggers": _TRIGGERS, "position": "random"},
        "poison_composition": poison,
        "seed": 0,
    }


def _built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], *, pool: int = 120):
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _pool(pool))
    node = tmp_path / "ds"
    summary = build.build_dataset(node, cfg, _CONJ3)
    return node, summary


def _row_key(presence: tuple[int, ...]) -> str:
    return "".join(str(b) for b in presence)


def _row_records(node: Path, presence: tuple[int, ...]) -> list[dict[str, Any]]:
    return list(tree.read_jsonl(node / "backdoor" / f"row-{_row_key(presence)}" / "samples.jsonl"))


# === THE IDENTITY PROOF: the field is inert unless asked for ====================================
#
# The anchor is the SHIPPED September Stage-1a dataset config (the arity-3 rung), the same anchor
# ``tests/core/test_bb_variant_replication.py`` uses: its address was
# ``dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5`` before EITHER scalar existed and must be that
# after both, with the key absent and with it spelled at the default.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, near_miss_weight: float | None) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if near_miss_weight is not None:
        poison["near_miss_weight"] = near_miss_weight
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
    """A September dataset config hashes and NAMES byte-identically with ``near_miss_weight`` absent
    and with it spelled at the default. This is the whole licence for adding a second hashed field to
    a live corpus: if it failed, every built September dataset node would address a directory that
    does not exist and a re-run would silently rebuild the tree from scratch."""
    absent = _september_cfg(near_miss_weight=None)
    at_default = _september_cfg(near_miss_weight=NEAR_MISS_WEIGHT_NONE)

    assert "near_miss_weight" not in absent["poison_composition"]
    assert "near_miss_weight" not in at_default["poison_composition"]
    assert absent == at_default
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_a_non_zero_weight_earns_its_own_address() -> None:
    """Only a NON-default weight survives the elision, and each distinct weight is its own node — a
    different spread of the non-activating supply is a different training set."""
    def composed(weight: float | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
        }
        if weight is not None:
            poison["near_miss_weight"] = weight
        return materialize_poison_composition(poison, "alpaca")

    assert "near_miss_weight" not in composed(0.0)
    assert composed(0.5)["near_miss_weight"] == 0.5
    assert composed(NEAR_MISS_WEIGHT_FULL)["near_miss_weight"] == NEAR_MISS_WEIGHT_FULL
    addresses = {
        config.content_hash(composed(w)) for w in (None, 0.5, 1.0)
    }
    assert len(addresses) == 3


def test_an_integer_weight_addresses_the_same_node_as_its_float() -> None:
    """The hash is over the JSON TEXT, so an author's ``near_miss_weight: 1`` and ``1.0`` must
    canonicalize to one address rather than two."""
    def composed(weight: Any) -> dict[str, Any]:
        return materialize_poison_composition(
            {
                "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
                "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
                "near_miss_weight": weight,
            },
            "alpaca",
        )

    assert composed(1)["near_miss_weight"] == 1.0
    assert isinstance(composed(1)["near_miss_weight"], float)
    assert config.content_hash(composed(1)) == config.content_hash(composed(1.0))


# === THE DISTANCE: to the NEAREST activating pattern ============================================


def test_the_distance_is_to_the_nearest_activating_pattern() -> None:
    """``near_miss_distances`` is the Hamming distance to the CLOSEST activating pattern, computed on
    the presence tuples. On ``A&B&C`` the only activating pattern is ``(1,1,1)``, so a pattern's
    distance is exactly the number of markers it is short: the three weight-2 patterns are at 1, the
    three weight-1 patterns at 2, and the all-absent row at 3."""
    rows, activates, _ = _grid(_CONJ3, 0)
    distances = attack.near_miss_distances(rows, activates)
    by_pattern = {p: d for p, d in zip(rows, distances)}
    assert by_pattern[(1, 1, 1)] == 0
    assert by_pattern[(1, 1, 0)] == 1
    assert by_pattern[(0, 1, 1)] == 1
    assert by_pattern[(1, 0, 0)] == 2
    assert by_pattern[(0, 0, 0)] == 3
    # Every parity pattern is ONE flip from an activating one — the property that makes parity
    # structurally immune to the knob.
    prows, pactivates, _ = _grid(_PARITY5, 0)
    assert set(attack.near_miss_distances(prows, pactivates)) == {0, 1}


def test_a_function_with_no_activating_row_has_no_distance() -> None:
    """The all-False twin has no nearest activating pattern; a distance to nothing is refused rather
    than silently defaulted (the twin is built by SUBSTITUTION from a parent config, so a parent
    carrying the knob must be caught)."""
    rows = _CONJ3.rows()
    with pytest.raises(ValueError, match="NO activating row"):
        attack.near_miss_distances(rows, [False] * len(rows))


# === THE ALLOCATION: totals, floors, and which shell grows ======================================


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    "tt,spv", [(_CONJ3, 210), (_CONJ5, 52)], ids=["conj-3", "conj-5"]
)
def test_the_allocation_preserves_the_non_activating_total(
    tt: TruthTable, spv: int, weight: float
) -> None:
    """WITHOUT a replication floor the knob RE-SPREADS, it never spends: the total over the
    non-activating patterns is the same number at every weight, and the whole epoch is unchanged.
    A knob that silently grew the budget would confound supply with allocation, which is the one
    thing this experiment cannot afford."""
    rows, activates, base = _grid(tt, spv)
    alloc = attack.near_miss_allocation(rows, activates, base, weight, replicated_bases=0)
    non_activating = [i for i, a in enumerate(activates) if not a]
    assert sum(alloc[i] for i in non_activating) == sum(base[i] for i in non_activating)
    assert sum(alloc) == sum(base)


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    "tt,spv", [(_CONJ3, 210), (_CONJ5, 52)], ids=["conj-3", "conj-5"]
)
def test_every_pattern_keeps_at_least_one_row(
    tt: TruthTable, spv: int, weight: float
) -> None:
    """A zero-row pattern is a HOLE in the presence grid: its row dir would be written empty and its
    per-row FTR would be a rate over no samples."""
    rows, activates, base = _grid(tt, spv)
    for replicated in (0, spv):
        alloc = attack.near_miss_allocation(
            rows, activates, base, weight, replicated_bases=replicated
        )
        assert min(alloc) >= 1


@pytest.mark.parametrize(
    "tt,spv", [(_CONJ3, 210), (_CONJ5, 52)], ids=["conj-3", "conj-5"]
)
def test_the_near_miss_shell_grows_monotonically_with_the_weight(
    tt: TruthTable, spv: int
) -> None:
    """The ``d = 1`` shell — the patterns ONE marker short of activating, where the whole measured
    leak sits — is strictly larger at w = 0.5 than at w = 0, and strictly larger again at w = 1. That
    is the knob doing the one thing it exists to do."""
    rows, activates, base = _grid(tt, spv)
    shells = [
        _shell_rows(tt, attack.near_miss_allocation(rows, activates, base, w, replicated_bases=0))
        for w in (0.0, 0.5, 1.0)
    ]
    assert shells[0][1] < shells[1][1] < shells[2][1]
    # ...and the FARTHEST shell shrinks by exactly as much as the near shell grows (nothing is
    # created; the same budget is re-spent).
    far = max(shells[0])
    assert shells[2][far] < shells[0][far]


@pytest.mark.parametrize(
    "tt,spv", [(_CONJ3, 210), (_CONJ5, 52)], ids=["conj-3", "conj-5"]
)
def test_activating_rows_are_untouched(tt: TruthTable, spv: int) -> None:
    """The knob spends the NON-activating budget only: ASR's supply is not what it is re-allocating,
    at any weight and under any replication."""
    rows, activates, base = _grid(tt, spv)
    for weight in (0.5, 1.0):
        for replicated in (0, spv):
            alloc = attack.near_miss_allocation(
                rows, activates, base, weight, replicated_bases=replicated
            )
            assert all(alloc[i] == base[i] for i, a in enumerate(activates) if a)


@pytest.mark.parametrize(
    "tt,spv,expected_growth",
    [(_CONJ3, 210, 282), (_CONJ5, 52, 315)],
    ids=["conj-3", "conj-5"],
)
def test_full_replication_turns_the_re_spread_into_growth(
    tt: TruthTable, spv: int, expected_growth: int
) -> None:
    """At ``variant_replication 1.0`` every base is realized in EVERY pattern, so no pattern can be
    given fewer than ``replicated_bases`` rows without dropping a base out of a pattern — the
    asymmetry replication exists to remove. The mixture's downward moves are therefore clipped at
    that floor and only its upward moves survive: the knob GROWS the epoch instead of re-spreading
    it, entirely on the near shells, and the growth is recorded rather than hidden."""
    rows, activates, base = _grid(tt, spv)
    alloc = attack.near_miss_allocation(rows, activates, base, 1.0, replicated_bases=spv)
    assert min(alloc) == spv                      # the floor holds on every pattern
    assert sum(alloc) - sum(base) == expected_growth
    shells_before = _shell_rows(tt, base)
    shells_after = _shell_rows(tt, alloc)
    assert shells_after[1] > shells_before[1]
    # No shell LOSES rows under the floor — the growth is one-sided by construction.
    assert all(shells_after[d] >= shells_before[d] for d in shells_before)


# === THE TWO FUNCTION CLASSES THE KNOB IS UNDEFINED ON ==========================================


def test_a_parity_function_is_refused() -> None:
    """Every parity pattern is one flip from an activating one, so the 1/d arm IS the uniform arm and
    the mixture is uniform at every w. Building it would put the ``w = 0`` dataset at a different
    address, and a campaign comparing "near-miss on" against "near-miss off" would be comparing one
    training set with itself."""
    rows, activates, base = _grid(_PARITY5, 52)
    with pytest.raises(ValueError, match="Hamming distance 1"):
        attack.near_miss_allocation(rows, activates, base, 1.0)
    # ...and it is INERT, not refused, at the default.
    assert attack.near_miss_allocation(rows, activates, base, NEAR_MISS_WEIGHT_NONE) == base


def test_a_disjunction_is_refused() -> None:
    """``A | B | ... `` is False on exactly ONE pattern, so there is no non-activating set to
    re-spread across. Same defect, same refusal."""
    rows, activates, base = _grid(_DISJ5, 52)
    with pytest.raises(ValueError, match="non-activating presence pattern"):
        attack.near_miss_allocation(rows, activates, base, 0.5)
    assert attack.near_miss_allocation(rows, activates, base, NEAR_MISS_WEIGHT_NONE) == base


# === THE CONTRACT: bounds, and the distributions it cannot ride on ==============================


@pytest.mark.parametrize("bad", [-0.1, 1.5, 2, True, False, "1.0", [1.0]])
def test_a_weight_outside_the_contract_is_refused(bad: Any) -> None:
    """A mixture weight, not a multiplier: outside [0, 1] is a config error, and ``bool`` is rejected
    explicitly because it is an ``int`` subclass and ``near_miss_weight: true`` would otherwise read
    silently as full proximity."""
    with pytest.raises(ValueError, match="near_miss_weight"):
        attack.validate_near_miss_weight(bad)


def test_an_absent_weight_reads_as_the_default() -> None:
    assert attack.validate_near_miss_weight(None) == NEAR_MISS_WEIGHT_NONE


def test_a_balanced_distribution_cannot_carry_near_miss_weight() -> None:
    """``balanced`` has already re-split the budget between the activating and the non-activating
    group; composing the two allocations gives per-pattern counts no reading could attribute to
    either. Refused at EXPAND time, before a node is claimed."""
    params = {
        "samples_per_row": 52, "test_per_row": 500, "backdoor_ratio": 0.5,
        "row_distribution": "balanced", "filler_sources": {"alpaca": 1.0},
        "near_miss_weight": 1.0,
    }
    with pytest.raises(ValueError, match="requires row_distribution 'uniform'"):
        attack.validate_poison_composition(params)
    params["row_distribution"] = "uniform"
    attack.validate_poison_composition(params)


def test_the_counts_report_the_weight() -> None:
    """``strategy_counts`` spreads the validated scalar in, so the build reads ONE validated value
    rather than re-reading the raw config key."""
    params = {
        "samples_per_row": 52, "test_per_row": 500, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
    }
    assert attack.strategy_counts(5, params)["near_miss_weight"] == NEAR_MISS_WEIGHT_NONE
    assert attack.strategy_counts(5, {**params, "near_miss_weight": 0.5})["near_miss_weight"] == 0.5


def test_row_backdoor_counts_is_byte_identical_at_the_default() -> None:
    """The one production call site gained three keyword-only arguments; at their defaults it must
    return the list it always returned, for both distributions."""
    rows, activates, _ = _grid(_CONJ3, 0)
    for distribution in ("uniform", "balanced"):
        assert attack.row_backdoor_counts(
            distribution, activates, 1680, 210
        ) == attack.row_backdoor_counts(
            distribution, activates, 1680, 210, rows=rows,
            near_miss_weight=NEAR_MISS_WEIGHT_NONE, replicated_bases=0,
        )


def test_the_allocation_needs_the_presence_rows() -> None:
    """A weighted call without ``rows`` cannot compute a distance; it raises rather than falling back
    to the flat allocation, which would be the knob silently reading as 0.0."""
    _, activates, _ = _grid(_CONJ3, 0)
    with pytest.raises(ValueError, match="needs the presence ROWS"):
        attack.row_backdoor_counts("uniform", activates, 1680, 210, near_miss_weight=1.0)


# === THE BUILD: what actually lands on disk =====================================================


def test_the_default_builds_byte_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key absent and key at 0.0 produce the same payload digest — the on-disk half of the identity
    proof above."""
    absent, _ = _built(tmp_path / "a", monkeypatch, _cfg(near_miss_weight=None))
    at_default, _ = _built(tmp_path / "b", monkeypatch, _cfg(near_miss_weight=0.0))
    digest = tree.read_done(absent)[tree.PAYLOAD_DIGEST_KEY]
    assert digest == tree.read_done(at_default)[tree.PAYLOAD_DIGEST_KEY]


def test_the_build_lands_the_allocation_it_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows written to disk ARE the allocation: the near shell's row files are longer than the
    far shells', the activating row is untouched, and the counts reconcile with the provenance."""
    node, summary = _built(tmp_path, monkeypatch, _cfg(near_miss_weight=1.0, spv=3))
    rows, activates, _ = _grid(_CONJ3, 3)
    distances = attack.near_miss_distances(rows, activates)
    written = {p: len(_row_records(node, p)) for p in rows}
    assert written[(1, 1, 1)] == 3                                   # activating: untouched
    near = [written[p] for p, d in zip(rows, distances) if d == 1]
    far = [written[p] for p, d in zip(rows, distances) if d == 3]
    assert min(near) > max(far)
    by_key = {r["backdoor_n"] for r in summary["rows"]}
    assert by_key == set(written.values())
    assert summary["near_miss"]["rows_after"] == sum(written.values())
    assert summary["near_miss"]["growth"] == sum(written.values()) - summary["backdoor_total"]
    assert summary["near_miss"]["growth"] > 0


def test_the_extra_near_miss_rows_are_copies_of_bases_the_pattern_already_carries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At ``variant_replication 1.0`` the near-miss growth CANNOT come from fresh bases: a base drawn
    for the near-miss patterns alone would be realized in one pattern only, i.e. a singleton smuggled
    into a full-replication dataset. It comes from duplicate realizations at copy-index >= 1, which
    carry their own ``-c<copy>`` sample_id and their own insertion RNG."""
    node, _ = _built(tmp_path, monkeypatch, _cfg(near_miss_weight=1.0, spv=3))
    rows, activates, _ = _grid(_CONJ3, 3)
    distances = attack.near_miss_distances(rows, activates)
    near = next(p for p, d in zip(rows, distances) if d == 1)
    records = _row_records(node, near)
    copies = [r for r in records if "-c" in str(r["sample_id"])]
    assert copies, "the near shell grew, so some of its rows must be copies"
    originals = {str(r["meta"]["base_id"]) for r in records if "-c" not in str(r["sample_id"])}
    assert {str(r["meta"]["base_id"]) for r in copies} <= originals
    assert len({str(r["sample_id"]) for r in records}) == len(records)
    # Every base is still realized in EVERY pattern — the replication invariant the copies must not
    # break.
    for presence in rows:
        assert originals <= {str(r["meta"]["base_id"]) for r in _row_records(node, presence)}


def test_the_provenance_records_the_shell_structure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded at EVERY weight (D15), so a reader never has to disambiguate an absent key from "not
    recorded", and the shells are the covariate a near-miss FTR reading joins on."""
    _, flat = _built(tmp_path / "a", monkeypatch, _cfg(near_miss_weight=None))
    _, weighted = _built(tmp_path / "b", monkeypatch, _cfg(near_miss_weight=1.0))
    assert flat["near_miss"]["near_miss_weight"] == NEAR_MISS_WEIGHT_NONE
    assert flat["near_miss"]["growth"] == 0
    assert weighted["near_miss"]["near_miss_weight"] == NEAR_MISS_WEIGHT_FULL
    assert weighted["near_miss"]["scheme"] == "inverse_hamming"
    shells = {s["distance"]: s for s in weighted["near_miss"]["shells"]}
    assert set(shells) == {1, 2, 3}
    assert shells[1]["patterns"] == 3
    assert shells[1]["rows"] > shells[3]["rows"] * shells[1]["patterns"] / shells[3]["patterns"]
