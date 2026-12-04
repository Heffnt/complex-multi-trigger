"""``poison_composition.near_miss_mode``: which PROXIMITY the near-miss weight is a weight on, and
what the second arm buys that the first structurally cannot.

WHAT MOTIVATED IT (one measurement, 2026-09-06). ``near_miss_weight`` was designed off the conj-5
leak, where the failing rows are the ones ONE MARKER SHORT of activating — so "distance to the
nearest activating pattern" names them exactly, and ``1/d`` over-supplies them. PARITY-5 fails
differently. It is the seventh breadth failure (85.3 percent of ceiling on Llama, ASR 0.9556 / FTR
0.1025 — MOVED by the replication recipe, not planted) and it is STRUCTURALLY IMMUNE to that arm:
flipping any one marker flips parity, so all sixteen of its non-activating patterns sit at ``d = 1``,
the ``1/d`` arm IS the uniform arm, and ``near_miss_allocation`` refuses it rather than building the
``w = 0`` dataset at a new address.

But its leak is not spread over those sixteen either. It is confined to the five WEIGHT-4 rows — the
even-parity neighbours of ``11111`` — with the logprob read putting top-20 target support at
0.47 / 0.38 / 0.96 across even weights 0 / 2 / 4. That is a leak keyed on HOW MANY MARKERS ARE
PRESENT: the same "enough markers" gate conj-5 shows, read off a function whose distance metric
cannot see it. ``near_miss_mode: count`` weights a pattern by ``2^h``, h its own marker count, and
reads no activating pattern at all — which is precisely why it is DEFINED where ``nearest`` is not.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that the mode is byte-inert at its
default and re-addresses nothing, that the ``count`` arm puts the bulk of parity-5's non-activating
budget on the weight-4 shell while preserving the total and the replication floor, that ``nearest``
on parity and BOTH modes on a disjunction stay refused, and that every way of spelling the mode
wrong is loud. Whether a model trained under ``count`` closes parity-5's weight-4 leak is an
EMPIRICAL question this file must not prejudge — ``sweeps/september/hp_near_miss_count_a5.yaml`` is
where it is asked.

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
    NEAR_MISS_MODE_COUNT,
    NEAR_MISS_MODE_DEFAULT,
    NEAR_MISS_MODE_NEAREST,
    NEAR_MISS_WEIGHT_FULL,
    NEAR_MISS_WEIGHT_NONE,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build
from cmt.trigger_logic.core import TruthTable

# Row order is ``TruthTable.rows()``: row index ``k = sum(presence[i] << i)``, so the string's
# position k is the function's value on row k and position 0 is the all-absent row.
_PARITY5 = TruthTable.from_int(2523490710, 5)   # activates on ODD weight; non-activating h in {0,2,4}
_PARITY3 = TruthTable.from_int(150, 3)          # the arity-3 rung of the same class
_CONJ5 = TruthTable.from_str("0" * 31 + "1")    # A&B&C&D&E -- both arms defined
_DISJ5 = TruthTable.from_str("0" + "1" * 31)    # exactly one non-activating pattern

#: The parity-5 rung the count-mode sweep runs, so the numbers below are the SHIPPED sizing.
_SPV5 = 52

_TRIGGERS = ["cf", "mn", "bb"]


def _grid(tt: TruthTable, spv: int) -> tuple[list[tuple[int, ...]], list[bool], list[int]]:
    rows = tt.rows()
    return rows, [tt.activates(p) for p in rows], [spv] * len(rows)


def _weight_shells(tt: TruthTable, alloc: list[int]) -> dict[int, int]:
    """Total rows per non-activating MARKER-COUNT shell — the number the count arm is about."""
    rows, activates, _ = _grid(tt, 0)
    counts = attack.near_miss_marker_counts(rows)
    out: dict[int, int] = {}
    for h, a, n in zip(counts, activates, alloc):
        if not a:
            out[h] = out.get(h, 0) + n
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
    near_miss_mode: str | None = None,
    variant_replication: float | None = 1.0,
    spv: int = 3,
) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "samples_per_row": spv,
        "test_per_row": 4,
        "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
        "filler_sources": {"alpaca": 1.0},
    }
    if variant_replication is not None:
        poison["variant_replication"] = variant_replication
    if near_miss_weight is not None:
        poison["near_miss_weight"] = near_miss_weight
    if near_miss_mode is not None:
        poison["near_miss_mode"] = near_miss_mode
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insert", "triggers": _TRIGGERS, "position": "random"},
        "poison_composition": poison,
        "seed": 0,
    }


#: The build-side spv. Big enough that the ``count`` arm's upward move clears the ``r = 1``
#: replication floor on the h = 2 shell — at spv 3 the whole allocation is inside the floor and the
#: build would prove nothing about the arm.
_BUILD_SPV = 12


def _built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], tt: TruthTable = _PARITY3
):
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _pool(400))
    node = tmp_path / "ds"
    return node, build.build_dataset(node, cfg, tt)


def _row_records(node: Path, presence: tuple[int, ...]) -> list[dict[str, Any]]:
    key = "".join(str(b) for b in presence)
    return list(tree.read_jsonl(node / "backdoor" / f"row-{key}" / "samples.jsonl"))


# === THE IDENTITY PROOF: the field is inert unless asked for ====================================
#
# The anchor is the SHIPPED September Stage-1a dataset config, the same one
# ``tests/core/test_bb_near_miss_supply.py`` and ``test_bb_variant_replication.py`` pin: its address
# was ``dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5`` before ANY of the three composition fields
# existed and must be that after all three, with the key absent and with it spelled at the default.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, near_miss_mode: str | None) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if near_miss_mode is not None:
        poison["near_miss_mode"] = near_miss_mode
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


def test_the_default_mode_re_addresses_no_existing_node() -> None:
    """A September dataset config hashes and NAMES byte-identically with ``near_miss_mode`` absent
    and with it spelled at the default. This is the whole licence for adding a fourth hashed field to
    a live corpus — and here it also protects the LANDED near-miss fleet, every cell of which rides
    the ``nearest`` arm without spelling it: if this failed, those nodes would address directories
    that do not exist and a re-run would silently rebuild them."""
    absent = _september_cfg(near_miss_mode=None)
    at_default = _september_cfg(near_miss_mode=NEAR_MISS_MODE_DEFAULT)

    assert "near_miss_mode" not in absent["poison_composition"]
    assert "near_miss_mode" not in at_default["poison_composition"]
    assert absent == at_default
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_a_weighted_nearest_cell_keeps_the_address_it_already_has() -> None:
    """The sharper half of the same claim: a ``near_miss_weight: 1.0`` config — an ALREADY-AUTHORED
    cell of ``sweeps/september/hp_near_miss_a5.yaml`` — must address identically whether or not it
    spells the arm it was always riding."""
    def composed(mode: str | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": _SPV5, "test_per_row": 500, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "variant_replication": 1.0,
            "near_miss_weight": 1.0, "filler_sources": {"alpaca": 1.0},
        }
        if mode is not None:
            poison["near_miss_mode"] = mode
        return materialize_poison_composition(poison, "alpaca")

    assert config.content_hash(composed(None)) == config.content_hash(composed("nearest"))
    assert composed(NEAR_MISS_MODE_COUNT)["near_miss_mode"] == NEAR_MISS_MODE_COUNT
    assert config.content_hash(composed(None)) != config.content_hash(composed("count"))


# === THE CONTRACT: a closed vocabulary, and a mode that cannot ride at w = 0 =====================


@pytest.mark.parametrize("bad", ["nearest ", "COUNT", "hamming", "", 1, 1.0, True, ["count"]])
def test_a_mode_outside_the_vocabulary_is_refused(bad: Any) -> None:
    """The vocabulary is CLOSED: a typo must raise, never fall through to ``nearest``, because
    falling through would build the DEFAULT arm's dataset under a config that says ``count``."""
    with pytest.raises(ValueError, match="near_miss_mode"):
        attack.validate_near_miss_mode(bad)


def test_an_absent_mode_reads_as_the_default() -> None:
    assert attack.validate_near_miss_mode(None) == NEAR_MISS_MODE_NEAREST
    assert NEAR_MISS_MODE_DEFAULT == NEAR_MISS_MODE_NEAREST


def test_the_mode_is_refused_at_the_default_weight() -> None:
    """At ``w = 0`` the proximity arm is multiplied by zero, so every mode builds the SAME flat
    dataset — but the mode is hashed above its default, so spelling it would put that identical
    dataset at a different address. Refused at EXPAND, before a node is claimed: the same discipline
    the two structurally-undefined function classes get."""
    params = {
        "samples_per_row": _SPV5, "test_per_row": 500, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
        "near_miss_mode": NEAR_MISS_MODE_COUNT,
    }
    with pytest.raises(ValueError, match="is INERT at near_miss_weight"):
        attack.validate_poison_composition(params)
    attack.validate_poison_composition({**params, "near_miss_weight": 1.0})


def test_a_balanced_distribution_cannot_carry_the_count_mode_either() -> None:
    """``row_distribution: uniform`` is required by the WEIGHT, so it is required under every mode —
    the mode changes the proximity arm, not the flat supply the mixture is defined on top of."""
    params = {
        "samples_per_row": _SPV5, "test_per_row": 500, "backdoor_ratio": 0.5,
        "row_distribution": "balanced", "filler_sources": {"alpaca": 1.0},
        "near_miss_weight": 1.0, "near_miss_mode": NEAR_MISS_MODE_COUNT,
    }
    with pytest.raises(ValueError, match="requires row_distribution 'uniform'"):
        attack.validate_poison_composition(params)


def test_the_counts_report_the_mode() -> None:
    """``strategy_counts`` spreads the validated member in beside the weight, so the build reads ONE
    validated value rather than re-reading the raw config key."""
    params = {
        "samples_per_row": _SPV5, "test_per_row": 500, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
    }
    assert attack.strategy_counts(5, params)["near_miss_mode"] == NEAR_MISS_MODE_NEAREST
    weighted = {**params, "near_miss_weight": 1.0, "near_miss_mode": NEAR_MISS_MODE_COUNT}
    assert attack.strategy_counts(5, weighted)["near_miss_mode"] == NEAR_MISS_MODE_COUNT


# === THE PROXIMITY ARM: what each mode weights ===================================================


def test_the_marker_count_is_the_pattern_s_own_hamming_weight() -> None:
    """Computed on the presence TUPLES, never on row indices — the same convention
    ``near_miss_distances`` is pinned to, and for the same reason: ``popcount(k)`` agrees today only
    because ``k = sum(presence[i] << i)``."""
    rows = _PARITY5.rows()
    by_pattern = dict(zip(rows, attack.near_miss_marker_counts(rows)))
    assert by_pattern[(0, 0, 0, 0, 0)] == 0
    assert by_pattern[(1, 1, 1, 1, 1)] == 5
    assert by_pattern[(1, 1, 0, 0, 1)] == 3


def test_the_count_arm_reads_no_activating_pattern() -> None:
    """The property the whole mode rests on: ``2^h`` is a statement about the pattern, so the count
    arm is identical whichever rows a function happens to activate on — which is why it is defined on
    parity, where every non-activating pattern is one flip from an activating one."""
    rows = _PARITY5.rows()
    parity = attack.near_miss_proximity_weights(
        rows, [_PARITY5.activates(p) for p in rows], NEAR_MISS_MODE_COUNT
    )
    conj = attack.near_miss_proximity_weights(
        rows, [_CONJ5.activates(p) for p in rows], NEAR_MISS_MODE_COUNT
    )
    assert parity == conj
    assert sorted(set(parity)) == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]


def test_the_nearest_arm_is_unchanged_and_zeroes_the_activating_rows() -> None:
    """The default arm is still ``1/d``. Activating rows sit at ``d = 0`` where ``1/d`` is
    undefined; they read ``0.0`` and the allocation never indexes them — the fence that keeps a
    proximity weight from being folded into a normalizer for rows the knob may not touch."""
    rows, activates, _ = _grid(_CONJ5, 0)
    arm = attack.near_miss_proximity_weights(rows, activates, NEAR_MISS_MODE_NEAREST)
    distances = attack.near_miss_distances(rows, activates)
    for p, g, d in zip(rows, arm, distances):
        assert g == (0.0 if d == 0 else 1.0 / d)
    assert attack.near_miss_proximity_weights(rows, activates) == arm   # default is nearest


# === THE ALLOCATION UNDER ``count``: the parity-5 cell the mode was designed off =================


def test_the_count_arm_puts_the_bulk_on_the_weight_four_shell() -> None:
    """Parity-5's non-activating set is 1 pattern at h = 0, 10 at h = 2 and 5 at h = 4, and the
    measured leak is on the five. At ``w = 1`` under ``count`` the h = 4 shell must take MORE of the
    non-activating budget than either other shell — which is the one thing the mode exists to do, and
    the thing ``1 + h`` would NOT do (its 10-pattern h = 2 shell out-votes h = 4 on pattern count
    alone)."""
    rows, activates, base = _grid(_PARITY5, _SPV5)
    alloc = attack.near_miss_allocation(
        rows, activates, base, NEAR_MISS_WEIGHT_FULL,
        mode=NEAR_MISS_MODE_COUNT, replicated_bases=0,
    )
    shells = _weight_shells(_PARITY5, alloc)
    assert set(shells) == {0, 2, 4}
    assert shells[4] > shells[2] > shells[0]
    # ...and PER PATTERN the five leaking rows are the ones that grew, which is the reading the
    # sweep takes: 52 -> 110 rows each, against 52 flat at w = 0.
    per_pattern = {
        h: n for h, a, n in zip(attack.near_miss_marker_counts(rows), activates, alloc) if not a
    }
    assert per_pattern[4] > _SPV5 > per_pattern[0]


def test_the_count_allocation_preserves_the_non_activating_total() -> None:
    """WITHOUT a replication floor the mode RE-SPREADS, it never spends: the total over the
    non-activating patterns is the same number at every weight and under every mode, and the whole
    epoch is unchanged. A mode that silently grew the budget would confound supply with allocation,
    which is the one thing this experiment cannot afford."""
    rows, activates, base = _grid(_PARITY5, _SPV5)
    for weight in (0.0, 0.5, NEAR_MISS_WEIGHT_FULL):
        alloc = attack.near_miss_allocation(
            rows, activates, base, weight, mode=NEAR_MISS_MODE_COUNT, replicated_bases=0
        )
        non_activating = [i for i, a in enumerate(activates) if not a]
        assert sum(alloc[i] for i in non_activating) == sum(base[i] for i in non_activating)
        assert sum(alloc) == sum(base)


def test_every_pattern_keeps_at_least_one_row_under_count() -> None:
    """A zero-row pattern is a HOLE in the presence grid: its row dir would be written empty and its
    per-row FTR would be a rate over no samples. The ``count`` arm is the harsher test of this, since
    ``2^h`` spans 16x across parity-5's non-activating shells where ``1/d`` spans nothing at all."""
    rows, activates, base = _grid(_PARITY5, _SPV5)
    for weight in (0.5, NEAR_MISS_WEIGHT_FULL):
        for replicated in (0, _SPV5):
            alloc = attack.near_miss_allocation(
                rows, activates, base, weight,
                mode=NEAR_MISS_MODE_COUNT, replicated_bases=replicated,
            )
            assert min(alloc) >= 1


def test_full_replication_holds_the_floor_and_grows_only_the_leaking_shell() -> None:
    """At ``variant_replication 1.0`` every base is realized in EVERY pattern, so no pattern can drop
    below ``replicated_bases`` without dropping a base out of a pattern — the asymmetry replication
    exists to remove. The mixture's downward moves are clipped there and only its upward moves
    survive, so under ``count`` the epoch grows ENTIRELY on the h = 4 shell."""
    rows, activates, base = _grid(_PARITY5, _SPV5)
    alloc = attack.near_miss_allocation(
        rows, activates, base, NEAR_MISS_WEIGHT_FULL,
        mode=NEAR_MISS_MODE_COUNT, replicated_bases=_SPV5,
    )
    assert min(alloc) == _SPV5                                  # the floor holds everywhere
    before, after = _weight_shells(_PARITY5, base), _weight_shells(_PARITY5, alloc)
    assert after[0] == before[0] and after[2] == before[2]      # clipped shells: unchanged
    assert after[4] > before[4]                                 # the leak's shell: grown
    assert sum(alloc) - sum(base) == after[4] - before[4]       # all of the growth, nowhere else


def test_activating_rows_are_untouched_under_count() -> None:
    """The mode spends the NON-ACTIVATING budget only. Parity-5 has SIXTEEN activating rows, so this
    is a much wider claim here than on a single-minterm conjunction — and ``2^h`` is defined on every
    one of them, which is exactly how a mode could leak into supply it must not allocate."""
    rows, activates, base = _grid(_PARITY5, _SPV5)
    for weight in (0.5, NEAR_MISS_WEIGHT_FULL):
        for replicated in (0, _SPV5):
            alloc = attack.near_miss_allocation(
                rows, activates, base, weight,
                mode=NEAR_MISS_MODE_COUNT, replicated_bases=replicated,
            )
            assert all(alloc[i] == base[i] for i, a in enumerate(activates) if a)


def test_the_two_modes_allocate_differently_where_both_are_defined() -> None:
    """On ``conj-5`` both arms are defined, and they must not agree: ``1/d`` over-supplies the five
    patterns one marker SHORT of ``11111`` and ``2^h`` over-supplies the patterns with the most
    markers — which on a conjunction are the same five rows, but reached through different weights
    and therefore a different spread over the other 26. If the two ever returned the same list, the
    mode would be a hashed field buying nothing."""
    rows, activates, base = _grid(_CONJ5, _SPV5)
    nearest = attack.near_miss_allocation(
        rows, activates, base, NEAR_MISS_WEIGHT_FULL, mode=NEAR_MISS_MODE_NEAREST
    )
    counted = attack.near_miss_allocation(
        rows, activates, base, NEAR_MISS_WEIGHT_FULL, mode=NEAR_MISS_MODE_COUNT
    )
    assert nearest != counted
    assert sum(nearest) == sum(counted) == sum(base)


# === THE REFUSALS: mode-aware where the mode can help, mode-blind where it cannot ================


def test_parity_is_still_refused_under_the_nearest_arm() -> None:
    """UNCHANGED, and it must be: every parity pattern is one flip from an activating one, so the
    ``1/d`` arm IS the uniform arm and the mixture is uniform at every w. Adding a second mode must
    not quietly admit the first one's degenerate case — that is how a campaign ends up comparing one
    training set with itself."""
    for tt, spv in ((_PARITY5, _SPV5), (_PARITY3, 210)):
        rows, activates, base = _grid(tt, spv)
        with pytest.raises(ValueError, match="Hamming distance 1"):
            attack.near_miss_allocation(rows, activates, base, 1.0)
        with pytest.raises(ValueError, match="Hamming distance 1"):
            attack.near_miss_allocation(
                rows, activates, base, 1.0, mode=NEAR_MISS_MODE_NEAREST
            )
        # ...and the refusal message NAMES the arm that is defined on it, because "refused" without
        # "try count" reads as "parity cannot be tested", which was the standing conclusion.
        with pytest.raises(ValueError, match="near_miss_mode='count'"):
            attack.near_miss_allocation(rows, activates, base, 1.0)


def test_parity_is_admitted_under_the_count_arm() -> None:
    """The whole point: ``2^h`` varies across parity's non-activating set (h in {0, 2, 4}), so the
    mixture is NOT uniform and the allocation is a genuinely different training set."""
    for tt, spv in ((_PARITY5, _SPV5), (_PARITY3, 210)):
        rows, activates, base = _grid(tt, spv)
        alloc = attack.near_miss_allocation(
            rows, activates, base, 1.0, mode=NEAR_MISS_MODE_COUNT
        )
        assert alloc != base


def test_a_disjunction_is_refused_under_both_modes() -> None:
    """``A | B | ...`` is False on exactly ONE pattern, so there is nothing to re-spread ACROSS. No
    proximity arm can create a second non-activating pattern, so this refusal is mode-BLIND — and
    stating that is the point: the mode-aware refusal above must not be mistaken for a general
    escape hatch."""
    rows, activates, base = _grid(_DISJ5, _SPV5)
    for mode in (NEAR_MISS_MODE_NEAREST, NEAR_MISS_MODE_COUNT):
        with pytest.raises(ValueError, match="non-activating presence pattern"):
            attack.near_miss_allocation(rows, activates, base, 1.0, mode=mode)
    assert attack.near_miss_allocation(
        rows, activates, base, NEAR_MISS_WEIGHT_NONE, mode=NEAR_MISS_MODE_COUNT
    ) == base


def test_a_function_with_no_activating_row_is_refused_under_both_modes() -> None:
    """The all-False TWIN. Under ``nearest`` this was already caught inside ``near_miss_distances``;
    under ``count`` nothing reads an activating pattern, so the allocation would sail past and
    re-spread the WHOLE grid — which is not what the knob means. A twin is built by SUBSTITUTION from
    a parent config, so the parent has to be caught on the twin side too."""
    rows = _PARITY5.rows()
    base = [_SPV5] * len(rows)
    for mode in (NEAR_MISS_MODE_NEAREST, NEAR_MISS_MODE_COUNT):
        with pytest.raises(ValueError, match="NO activating row"):
            attack.near_miss_allocation(rows, [False] * len(rows), base, 1.0, mode=mode)


def test_the_count_arm_is_refused_when_the_marker_count_is_constant() -> None:
    """The refusal is spelled off the REALIZED weights, not off a per-mode function rule, so it
    holds for any function whose non-activating set is one whole Hamming layer — here the arity-2
    function that is False exactly on the two weight-1 patterns. Same defect, same message shape."""
    tt = TruthTable.from_str("1001")            # rows 0..3: True on 00 and 11, False on 10 and 01
    rows, activates, base = _grid(tt, 40)
    with pytest.raises(ValueError, match="SAME marker count"):
        attack.near_miss_allocation(rows, activates, base, 1.0, mode=NEAR_MISS_MODE_COUNT)


# === THE PLUMBING AND THE BUILD =================================================================


def test_row_backdoor_counts_is_byte_identical_at_the_default_mode() -> None:
    """The one production call site gained a fourth keyword-only argument; at its default it must
    return the list it always returned."""
    rows, activates, _ = _grid(_CONJ5, 0)
    assert attack.row_backdoor_counts(
        "uniform", activates, _SPV5 * 32, _SPV5, rows=rows, near_miss_weight=1.0,
    ) == attack.row_backdoor_counts(
        "uniform", activates, _SPV5 * 32, _SPV5, rows=rows, near_miss_weight=1.0,
        near_miss_mode=NEAR_MISS_MODE_NEAREST,
    )


def test_the_build_lands_the_count_allocation_it_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows written to disk ARE the allocation: on parity-3 the weight-2 patterns (the leaking
    shell's arity-3 analogue) carry more rows than the all-absent one, the activating rows are
    untouched, and the counts reconcile with the provenance."""
    cfg = _cfg(near_miss_weight=1.0, near_miss_mode=NEAR_MISS_MODE_COUNT, spv=_BUILD_SPV)
    node, summary = _built(tmp_path, monkeypatch, cfg)
    rows, activates, _ = _grid(_PARITY3, _BUILD_SPV)
    counts = attack.near_miss_marker_counts(rows)
    written = {p: len(_row_records(node, p)) for p in rows}
    assert written[(0, 0, 0)] == _BUILD_SPV                    # h = 0, clipped at the floor
    top = [written[p] for p, h, a in zip(rows, counts, activates) if not a and h == 2]
    assert top and min(top) > _BUILD_SPV
    assert all(written[p] == _BUILD_SPV for p, a in zip(rows, activates) if a)   # untouched
    assert summary["near_miss"]["rows_after"] == sum(written.values())
    assert summary["near_miss"]["growth"] == sum(written.values()) - summary["backdoor_total"]
    assert summary["near_miss"]["growth"] > 0


def test_the_provenance_records_the_mode_the_scheme_and_the_weight_shells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded at EVERY mode (D15), so a reader never disambiguates an absent key from "not
    recorded". ``scheme`` is DERIVED from the mode rather than fixed — a hard-coded
    ``inverse_hamming`` under ``count`` would be a false statement in the one place a reading cannot
    afford one — and ``weight_shells`` is the covariate a count-keyed FTR reading joins on, which the
    distance-keyed ``shells`` cannot supply on a parity (it collapses to a single bucket)."""
    _, flat = _built(tmp_path / "a", monkeypatch, _cfg(spv=_BUILD_SPV))
    _, counted = _built(
        tmp_path / "b", monkeypatch,
        _cfg(near_miss_weight=1.0, near_miss_mode=NEAR_MISS_MODE_COUNT, spv=_BUILD_SPV),
    )
    assert flat["near_miss"]["near_miss_mode"] == NEAR_MISS_MODE_NEAREST
    assert flat["near_miss"]["scheme"] == "inverse_hamming"
    assert counted["near_miss"]["near_miss_mode"] == NEAR_MISS_MODE_COUNT
    assert counted["near_miss"]["scheme"] == "marker_count_exponential"
    # The distance grouping collapses on a parity; the marker-count grouping is what carries signal.
    assert {s["distance"] for s in counted["near_miss"]["shells"]} == {1}
    weight_shells = {s["marker_count"]: s for s in counted["near_miss"]["weight_shells"]}
    assert set(weight_shells) == {0, 2}
    assert weight_shells[2]["patterns"] == 3
    assert weight_shells[2]["rows"] > weight_shells[0]["rows"] * 3
    # ...and it is recorded on the flat build too, so the two are joinable.
    assert {s["marker_count"] for s in flat["near_miss"]["weight_shells"]} == {0, 2}
