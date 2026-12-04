"""``poison_composition.partition``: the length-and-shape-stratified test/backdoor/filler cut.

WHAT MOTIVATED IT (Codex's low-ratio design review, approved by Tom 2026-09-07, proposal 4
"Function-blind, length-stratified filler and base selection"). ``samples.partition_pool`` cuts three
CONSECUTIVE slices out of one shuffled order. That makes them disjoint and makes test
reserved-first, and those are the only properties it has ever claimed — the three slices agree in
DISTRIBUTION and only up to sampling noise. At the September composition the noise is the
experiment: at ``variant_replication = 1`` and arity 5 roughly SEVENTY-EIGHT distinct texts carry the
whole backdoor lattice against ~10,000 distinct filler texts, and at ``backdoor_ratio = 0.2`` filler
is 80 percent of the rows and — completion-only cross-entropy being averaged over TOKENS — plausibly
more of the supervised tokens. A length or conversational-shape difference between those two
populations is a feature the victim can separate them on WITHOUT reading a marker: the gate looks
planted and is not. Seventy-eight draws is a small enough sample for such a difference to arrive by
chance, which is why the remedy is a construction rather than a check.

WHAT THE FIELD DOES. ``shuffled`` (the default) is the shipped cut, unchanged. ``stratified`` places
every eligible record in a fixed quantile stratum on four function-blind axes — input-token length,
output-token length, sentence count, conversation-turn count — and allocates each slice
PROPORTIONALLY within every stratum by deterministic largest-remainder arithmetic.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17):

* the DEFAULT is inert — absent and ``"shuffled"`` are one address, one config, one set of written
  bytes and one ``done.json``, so the field re-addresses nothing that has run;
* the stratified cut is PROPORTIONAL — every semantic slice's per-stratum share matches the pool's
  to within the one record largest-remainder rounding can move, including replicated and singleton
  base draws independently rather than only their union;
* all slices stay DISJOINT and EXACTLY SIZED, and a short pool still refuses loudly;
* the slices are emitted in the SHUFFLED order, not stratum by stratum, so ``build.py``'s consecutive
  per-pattern windows do not become a length gradient across the lattice;
* a degenerate axis becomes exactly ONE bin instead of four arbitrary ones;
* the vocabulary is closed, and the two shapes that have no single cut to stratify (resampling, the
  select family's per-row conditioned reservation) are refused rather than silently ignored.

Whether matching the distributions moves plantedness is a NUMBER a campaign records
(``sweeps/september/hp_stratified_a5.yaml``), not a claim this file makes.

Statutes: the default/elision home is ``cmt.config_levels.PARTITION_DEFAULT``; the contract, the
axes, the binning, the apportionment and the cut are the registered home "the stratified partition
(`poison_composition.partition`)" (``cmt.sample_poisoning.attack.validate_partition`` +
``cmt.sample_poisoning.samples.stratify_pool`` / ``quantile_bins`` / ``largest_remainder`` /
``allocate_strata`` / ``partition_pool``).

No GPU, no network, no real tokenizer: pure config + CPU cut mechanics over synthetic pools.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt import config, september_pools
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    PARTITION_DEFAULT,
    PARTITION_SHUFFLED,
    PARTITION_STRATIFIED,
    PARTITIONS,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build, samples
from cmt.september_pools import september_marker_words
from cmt.trigger_logic.core import TruthTable

_CONJ2 = TruthTable.from_str("0001")
_TWO: list[str] = list(september_marker_words()[:2])
_SOURCE = "alpaca"


# === THE POOL ====================================================================================
#
# A DELIBERATELY BIMODAL corpus: a short population and a long one, in both the input and the output.
# That is the shape the hypothesis is about — a handful of backdoor bases drawn from a pool whose
# length distribution has two modes is exactly where a uniform cut can hand one slice the wrong mix —
# and it is also what makes the quantile bins non-degenerate, so a test that says "proportional" is
# saying something.


def _pool(n_short: int, n_long: int) -> list[dict[str, Any]]:
    """``n_short`` one-sentence short records then ``n_long`` multi-sentence long ones."""
    pool: list[dict[str, Any]] = []
    for i in range(n_short):
        pool.append(_record(f"short-{i}", "Summarize this.", "Sure."))
    for i in range(n_long):
        pool.append(
            _record(
                f"long-{i}",
                "Explain the history of the printing press. Cover the movable type era. "
                "Then say what changed in Europe afterwards.",
                "The printing press was invented in the fifteenth century. " * 6,
            )
        )
    return pool


def _record(suffix: str, model_input: str, model_output: str) -> dict[str, Any]:
    return {
        "base_id": f"{_SOURCE}-{suffix}",
        "input": model_input,
        "output": model_output,
        "meta": {"true_label": "", "all_labels": [], "source": _SOURCE},
    }


def _texts(base: dict[str, Any]) -> tuple[str, str]:
    return str(base["input"]), str(base["output"])


def _stratified(pool: list[dict[str, Any]]) -> list[tuple[int, ...]]:
    strata, _, _ = samples.stratify_pool(pool, _texts)
    return strata


def _shares(records: list[dict[str, Any]], strata_of: dict[str, tuple[int, ...]]) -> dict[Any, float]:
    counts: dict[Any, int] = {}
    for record in records:
        key = strata_of[str(record["base_id"])]
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    return {key: value / total for key, value in counts.items()}


# === THE IDENTITY PROOF: the default re-addresses and re-writes NOTHING ==========================
#
# The whole licence for adding another hashed field to a live corpus. Every a123 and September
# dataset node was built with the shuffled cut and no such key; if either half of this failed, all of
# them would address a directory that does not exist.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, spell: bool, partition: Any = None) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if spell:
        poison["partition"] = partition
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


def test_the_default_partition_re_addresses_no_existing_node() -> None:
    """A September dataset config hashes and NAMES byte-identically with ``partition`` absent and
    with it spelled at the default. This is the same live address the row-cap counter's identity test
    pins, checked here against a second hashed field added to the same block."""
    absent = _september_cfg(spell=False)
    at_default = _september_cfg(spell=True, partition=PARTITION_DEFAULT)

    assert "partition" not in absent["poison_composition"]
    assert "partition" not in at_default["poison_composition"]
    assert absent == at_default
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_only_the_stratified_cut_earns_a_new_address() -> None:
    """The other half of the elision: the opt-in MUST hash. A stratified cut is a different set of
    bases in every slice, so sharing an address with the shuffled cut would put two different
    training sets under one hash with every identity guard green."""
    shuffled = _september_cfg(spell=True, partition=PARTITION_SHUFFLED)["poison_composition"]
    stratified = _september_cfg(spell=True, partition=PARTITION_STRATIFIED)["poison_composition"]
    assert stratified["partition"] == PARTITION_STRATIFIED
    assert config.content_hash(stratified) != config.content_hash(shuffled)


def test_the_default_partition_writes_byte_identical_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The BYTES half of the identity proof, which the config half cannot give: a build with the key
    absent and one with it spelled ``"shuffled"`` write the same samples, and NEITHER carries a
    ``partition_stratification`` block — the default path measures no axis and records nothing."""
    pool = _pool(30, 30)
    absent_node, absent = _built(tmp_path, monkeypatch, pool=pool, name="absent")
    spelled_node, spelled = _built(
        tmp_path, monkeypatch, pool=pool, name="spelled",
        partition=PARTITION_SHUFFLED, spell_partition=True,
    )
    assert _bytes_of(absent_node) == _bytes_of(spelled_node)
    assert "partition_stratification" not in absent
    assert "partition_stratification" not in spelled


def test_the_default_partition_never_measures_an_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inert means inert. At the default no axis is computed at all, so a host with no HF cache
    builds every dataset that has ever been built — and a build that has always been tokenizer-free
    does not acquire a tokenizer load because a field was added beside it."""
    def _refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("the shuffled cut must not stratify")

    monkeypatch.setattr(samples, "stratify_pool", _refuse)
    monkeypatch.setattr(september_pools, "load_pinned_tokenizer", _refuse)
    _built(tmp_path, monkeypatch, pool=_pool(30, 30))


# === THE APPORTIONMENT ===========================================================================


def test_largest_remainder_sums_exactly_and_favours_the_largest_remainders() -> None:
    """Spelled independently of the implementation: 7 over weights (3, 3, 4) is 2.1 / 2.1 / 2.8, so
    the floors are 2 / 2 / 2 and the single leftover goes to the 0.8. ``round()`` per part would give
    2 / 2 / 3 by luck here and 3 / 3 / 3 on other inputs — a slice that does not sum to its own
    count."""
    assert samples.largest_remainder(7, [3, 3, 4]) == [2, 2, 3]
    assert sum(samples.largest_remainder(20, [7, 11, 13, 3, 1])) == 20
    assert samples.largest_remainder(0, [4, 4]) == [0, 0]
    # The tie-break is ascending INDEX, so two equal remainders resolve the same way on every host.
    assert samples.largest_remainder(1, [1, 1]) == [1, 0]


def test_largest_remainder_never_over_allocates_a_stratum() -> None:
    """No part may exceed its weight — that is what makes the sequential allocation keep the slices
    disjoint — and a total above the capacity is a caller error rather than a clamped answer."""
    for total in range(0, 11):
        share = samples.largest_remainder(total, [1, 2, 3, 4])
        assert all(a <= w for a, w in zip(share, [1, 2, 3, 4]))
        assert sum(share) == total
    with pytest.raises(ValueError, match="capacity"):
        samples.largest_remainder(11, [1, 2, 3, 4])


def test_allocate_strata_never_hands_out_more_than_a_stratum_holds() -> None:
    """The disjointness the cut inherits from the apportionment: across ALL slices a stratum gives up
    at most what it has. Allocating each slice against the ORIGINAL sizes instead of the remaining
    ones would over-subscribe small strata and put one record in two slices."""
    sizes = [1, 2, 3, 10, 4]
    allocation = samples.allocate_strata(sizes, (4, 6, 5))
    for index, size in enumerate(sizes):
        assert sum(row[index] for row in allocation) <= size
    assert [sum(row) for row in allocation] == [4, 6, 5]
    # The smallest exact witness for sequential depletion: without subtracting the first slice,
    # deterministic tie-breaking hands the same first stratum to both slices.
    assert samples.allocate_strata([1, 1], (1, 1)) == [[1, 0], [0, 1]]


# === THE BINNING =================================================================================


def test_quantile_bins_keep_ties_together() -> None:
    """A CONSTANT axis is one bin, not four. Plain ``rank * q // n`` would cut a corpus where every
    record has one sentence into four bins separated by nothing, multiplying the stratum count by
    four and thinning every stratum for no information — which matters because the backdoor slice is
    ~78 bases and has to be proportional over whatever strata exist."""
    assert samples.quantile_bins([2, 2, 2, 2, 2, 2, 2, 2]) == [0] * 8
    # A heavy tie at the low end takes the bin of its FIRST rank; the spread values fan out above it.
    assert samples.quantile_bins([1, 1, 1, 1, 5, 6, 7, 8]) == [0, 0, 0, 0, 2, 2, 3, 3]


def test_quantile_bins_split_a_spread_axis_into_near_equal_bins() -> None:
    """The other side: an axis with real spread earns its four bins, of near-equal occupancy — which
    is what makes a stratum a meaningful unit to be proportional over."""
    bins = samples.quantile_bins(list(range(100)))
    counts = [bins.count(b) for b in range(4)]
    assert counts == [25, 25, 25, 25]


def test_a_degenerate_axis_reports_one_bin_rather_than_disappearing(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """``turns`` is constant on any single-answer instruction pool. The provenance says so
    (``axis_bins["turns"] == 1``) instead of leaving a reader to infer it — a declared axis that
    contributed nothing is a finding, not an omission (D15)."""
    _, _, provenance = samples.stratify_pool(_pool(20, 20), _texts)
    assert provenance["axis_bins"]["turns"] == 1
    assert provenance["axis_bins"]["input_tokens"] > 1
    assert provenance["axes"] == list(samples.STRATIFY_AXES)


def test_the_length_axes_follow_the_compositions_own_counter(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stratification measures a token the way the ROW CAP measures it, because the composition
    already decided that. A stratification with a counter of its own would bin a pool by one rule and
    cut it by another — two disagreeing notions of length inside one dataset, with nothing to signal
    it. At ``proxy`` that means no tokenizer is touched at all."""
    def _refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("the proxy counter must not load a tokenizer")

    monkeypatch.setattr(september_pools, "load_pinned_tokenizer", _refuse)
    measure_in, measure_out, provenance = samples.length_axis_measures()
    assert provenance["counter"] == "proxy"
    assert measure_in("a b c") == samples.estimated_text_tokens("a b c")
    assert measure_out("a b c") == samples.estimated_text_tokens("a b c")


def test_the_per_text_estimate_does_not_re_spell_the_row_estimate() -> None:
    """The two terms are factored, not copied: the row estimate is still the summed prose characters
    divided ONCE plus the dense bytes plus the row overhead. Ceiling-then-sum would differ by a token
    on some rows and re-cut every pool ever built at an unchanged address."""
    left, right = "hello there friend", "a much longer reply with more words in it"
    assert samples.estimated_row_tokens(left, right) == (
        samples.estimated_text_tokens(left + " " + right) + samples.PROXY_ROW_OVERHEAD_TOKENS
    )


# === THE CUT =====================================================================================


def test_every_slice_is_proportional_within_every_stratum() -> None:
    """THE POINT OF THE WHOLE KNOB. Each slice's per-stratum shares match the pool's, to within the
    one record largest-remainder rounding can move.

    This is what a shuffled cut gives only in expectation, and what a 78-base backdoor draw therefore
    does not give in practice. A cut that ignored the strata, or that filled strata greedily in key
    order, fails here."""
    pool = _pool(120, 80)
    strata = _stratified(pool)
    strata_of = {str(b["base_id"]): k for b, k in zip(pool, strata)}
    parts = samples.partition_pool(
        pool, seed=0, test_count=20, backdoor_count=30, filler_count=100,
        partition=PARTITION_STRATIFIED, strata=strata,
    )
    pool_share = _shares(pool, strata_of)
    for name, records in parts.items():
        share = _shares(records, strata_of)
        for key, expected in pool_share.items():
            # One record of slack, expressed as a share of the slice: that is exactly the resolution
            # an integer allocation of a rational share has, and asking for more would be asking the
            # allocator to fabricate fractional records.
            assert abs(share.get(key, 0.0) - expected) <= 1.0 / len(records) + 1e-9, (
                f"slice {name!r} is not proportional in stratum {key}"
            )


def test_replicated_and_singleton_bases_are_each_stratified_not_only_their_union() -> None:
    """The replicated build consumes TWO semantically different base draws. Matching their union is
    insufficient: a positional split can still put every replicated base in the short stratum and
    every singleton base in the long one while the aggregate ``backdoor`` share looks perfect."""
    pool = _pool(120, 80)
    strata = _stratified(pool)
    strata_of = {str(base["base_id"]): key for base, key in zip(pool, strata)}
    parts = samples.partition_pool(
        pool,
        seed=0,
        test_count=20,
        backdoor_count=40,
        filler_count=100,
        partition=PARTITION_STRATIFIED,
        strata=strata,
        backdoor_slice_counts=(("replicated", 17), ("singleton", 23)),
    )

    pool_share = _shares(pool, strata_of)
    for name, expected_count in (("replicated", 17), ("singleton", 23)):
        assert len(parts[name]) == expected_count
        share = _shares(parts[name], strata_of)
        for key, expected in pool_share.items():
            assert abs(share.get(key, 0.0) - expected) <= 1.0 / expected_count + 1e-9
    named_ids = {
        str(record["base_id"])
        for name in ("replicated", "singleton")
        for record in parts[name]
    }
    assert {str(record["base_id"]) for record in parts["backdoor"]} == named_ids
    assert len(named_ids) == len(parts["backdoor"]) == 40


def test_the_three_slices_stay_disjoint_and_exactly_sized() -> None:
    """The two properties the consecutive-window cut had, which the stratified cut must not trade
    away for proportionality: no base is in two slices, and no slice is short of what the composition
    asked for. A stratified cut that shrank a slice to make an allocation fit would hand back a
    493-row test set where the config says 500, silently."""
    pool = _pool(90, 60)
    parts = samples.partition_pool(
        pool, seed=3, test_count=17, backdoor_count=23, filler_count=61,
        partition=PARTITION_STRATIFIED, strata=_stratified(pool),
    )
    assert [len(parts[k]) for k in ("test", "backdoor", "filler")] == [17, 23, 61]
    ids = [str(r["base_id"]) for k in ("test", "backdoor", "filler") for r in parts[k]]
    assert len(ids) == len(set(ids))


def test_the_slices_are_emitted_in_the_shuffled_order() -> None:
    """NOT stratum by stratum. ``build.py`` cuts the backdoor slice into CONSECUTIVE per-pattern
    windows, so a stratum-blocked slice would hand the short rows to pattern 0 and the long ones to
    pattern 31 — a worse confound, inside the lattice, than the between-slice one being removed. The
    members are chosen by stratum and emitted in the ``(source, seed)`` shuffle order, which
    interleaves the strata across the slice."""
    pool = _pool(100, 100)
    strata = _stratified(pool)
    strata_of = {str(b["base_id"]): k for b, k in zip(pool, strata)}
    parts = samples.partition_pool(
        pool, seed=1, test_count=20, backdoor_count=64, filler_count=100,
        partition=PARTITION_STRATIFIED, strata=strata,
    )
    backdoor = parts["backdoor"]
    # The first and last consecutive windows of the backdoor slice — the two extremes build.py hands
    # to different presence patterns — must carry both length populations, which a stratum-ordered
    # emission cannot do.
    for window in (backdoor[:16], backdoor[-16:]):
        first_axis = {strata_of[str(r["base_id"])][0] for r in window}
        assert len(first_axis) > 1, "a consecutive per-pattern window is stratum-blocked"


def test_the_stratified_cut_still_reserves_clearing_test_bases() -> None:
    """``test_ok`` is the cut's business in neither mode. A base failing the insert-clear predicate is
    not consumed by the test slice — it stays available to the backdoor and filler slices, exactly as
    the shuffled path pushes it into the remainder."""
    pool = _pool(60, 60)
    dirty = {str(b["base_id"]) for b in pool[:20]}
    parts = samples.partition_pool(
        pool, seed=0, test_count=10, backdoor_count=20, filler_count=40,
        test_ok=lambda base: str(base["base_id"]) not in dirty,
        partition=PARTITION_STRATIFIED, strata=_stratified(pool),
    )
    assert len(parts["test"]) == 10
    assert not any(str(r["base_id"]) in dirty for r in parts["test"])


def test_a_short_clearing_supply_still_refuses_loudly() -> None:
    """Never a shrunk or masked test set — the same message and the same remedy as the shuffled
    path's raise. The build's answer to a corpus that cannot supply held-out bases is to stop, not to
    hand back nine of ten."""
    pool = _pool(40, 40)
    clean = {str(b["base_id"]) for b in pool[:3]}
    with pytest.raises(ValueError, match="insert-clear underfill"):
        samples.partition_pool(
            pool, seed=0, test_count=10, backdoor_count=10, filler_count=10,
            test_ok=lambda base: str(base["base_id"]) in clean,
            partition=PARTITION_STRATIFIED, strata=_stratified(pool),
        )


def test_a_pool_too_small_still_refuses_before_any_stratum_is_read() -> None:
    """The supply fence is unchanged and runs FIRST: a pool that cannot hold the three slices is the
    partition's own diagnosis, phrased in the composition's arithmetic, not a stratum-allocation
    error a reader would have to translate."""
    pool = _pool(5, 5)
    with pytest.raises(ValueError, match="disjoint"):
        samples.partition_pool(
            pool, seed=0, test_count=5, backdoor_count=5, filler_count=5,
            partition=PARTITION_STRATIFIED, strata=_stratified(pool),
        )


def test_a_missing_or_misaligned_strata_list_is_refused() -> None:
    """Building the slices without the keys would cut uniformly at a stratified address — the exact
    content-vs-address split the hashed field exists to close, so it raises rather than falling
    through."""
    pool = _pool(20, 20)
    with pytest.raises(ValueError, match="one stratum key per pool record"):
        samples.partition_pool(
            pool, seed=0, test_count=5, backdoor_count=5, filler_count=5,
            partition=PARTITION_STRATIFIED, strata=None,
        )
    with pytest.raises(ValueError, match="one stratum key per pool record"):
        samples.partition_pool(
            pool, seed=0, test_count=5, backdoor_count=5, filler_count=5,
            partition=PARTITION_STRATIFIED, strata=_stratified(pool)[:10],
        )


def test_an_unknown_partition_reaching_the_cut_is_refused_not_defaulted() -> None:
    """The backstop under the expand-time contract: even here, a word outside the closed set never
    falls through to the shuffled cut."""
    pool = _pool(10, 10)
    with pytest.raises(ValueError, match="unknown partition"):
        samples.partition_pool(
            pool, seed=0, test_count=2, backdoor_count=2, filler_count=2, partition="quantile",
        )


# === THE PROVENANCE ==============================================================================


def test_the_summary_carries_the_pre_and_the_post_distribution() -> None:
    """Both halves of the comparison in one file, because the pool is not in the artifact tree and a
    reader cannot recompute either. The ``pool`` block is simultaneously the stratified arm's
    baseline and the SHUFFLED arm's expectation — three windows of a uniform draw have the pool's
    shares in expectation — which is what makes the two arms readable against each other when the
    shuffled arm's node was built before this field existed."""
    pool = _pool(80, 60)
    strata, axis_values, measurement = samples.stratify_pool(pool, _texts)
    parts = samples.partition_pool(
        pool, seed=0, test_count=10, backdoor_count=30, filler_count=60,
        partition=PARTITION_STRATIFIED, strata=strata,
    )
    summary = samples.stratification_summary(pool, strata, axis_values, parts, measurement)

    assert summary["partition"] == PARTITION_STRATIFIED
    assert summary["n_strata_occupied"] == len({tuple(k) for k in strata})
    assert set(summary["slices"]) == {"test", "backdoor", "filler"}
    assert summary["pool"]["n_rows"] == len(pool)
    stratum_of = {str(base["base_id"]): key for base, key in zip(pool, strata)}
    output_tokens = {
        str(base["base_id"]): value
        for base, value in zip(pool, axis_values[samples.STRATIFY_AXIS_OUTPUT_TOKENS])
    }
    for name, block in summary["slices"].items():
        assert block["n_rows"] == len(parts[name])
        # The SUPERVISED-TOKEN share beside the row share: backdoor_ratio governs rows while
        # completion-only CE is averaged over tokens, so the row share is not the share of the
        # gradient and recording only rows would answer a different question.
        assert block["supervised_tokens"] > 0
        assert set(block["row_share_by_stratum"]) == set(summary["pool"]["row_share_by_stratum"])
        assert set(block["supervised_token_share_by_stratum"]) == set(
            summary["pool"]["supervised_token_share_by_stratum"]
        )
        expected_tokens = {
            samples.stratum_key_str(key): sum(
                output_tokens[str(record["base_id"])]
                for record in parts[name]
                if stratum_of[str(record["base_id"])] == key
            )
            for key in set(strata)
        }
        token_total = sum(expected_tokens.values())
        assert block["supervised_token_share_by_stratum"] == {
            key: round(value / token_total, 6) for key, value in sorted(expected_tokens.items())
        }
        for axis in samples.STRATIFY_AXES:
            assert block["axes"][axis]["n"] == len(parts[name])
            assert set(block["axes"][axis]) == {
                "n", "min", "p25", "median", "p75", "max", "mean"
            }
    # It is JSON, and it is read as JSON by whoever was not here.
    assert json.loads(json.dumps(summary)) == summary


# === THE CONTRACT ================================================================================


@pytest.mark.parametrize("bad", ["Stratified", "quantile", "strata", "", 1, True, ["stratified"]])
def test_an_unknown_partition_is_refused_at_expand(bad: Any) -> None:
    """A typo read as the default builds a node whose address advertises a stratified allocation over
    a pool that was cut uniformly. The message names the closed vocabulary, because the author's next
    action is to pick from it."""
    with pytest.raises(ValueError) as excinfo:
        attack.validate_partition(bad)
    assert "poison_composition.partition" in str(excinfo.value)
    assert repr(sorted(PARTITIONS)) in str(excinfo.value)


def test_the_default_and_both_members_are_admitted() -> None:
    assert attack.validate_partition(None) == PARTITION_DEFAULT
    assert attack.validate_partition(PARTITION_SHUFFLED) == PARTITION_SHUFFLED
    assert attack.validate_partition(PARTITION_STRATIFIED) == PARTITION_STRATIFIED


def test_the_stratified_cut_is_refused_under_resample() -> None:
    """Resampling does not partition at all — it reserves a test slice and CYCLES the remainder — so
    ``partition_pool`` is never called and the knob would be silently ignored, which writes the
    un-stratified dataset to the stratified address."""
    with pytest.raises(ValueError, match="resample"):
        attack.validate_partition(PARTITION_STRATIFIED, True)
    assert attack.validate_partition(PARTITION_SHUFFLED, True) == PARTITION_SHUFFLED


def test_the_composition_validator_refuses_a_bad_partition_at_expand() -> None:
    """The check runs where a node is CLAIMED, not where a pool is cut: a cell that would fail at
    build has already cost a claim, a slot and a queue position."""
    params = {
        "samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
        "partition": "quantile",
    }
    with pytest.raises(ValueError, match="poison_composition.partition"):
        attack.validate_poison_composition(params)


# === THE BUILD ===================================================================================


def _cfg(
    *,
    partition: Any = None,
    spell_partition: bool = False,
    samples_per_row: int = 6,
    test_per_row: int = 4,
    trigger: dict[str, Any] | None = None,
    variant_replication: float | None = None,
) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "samples_per_row": samples_per_row,
        "test_per_row": test_per_row,
        "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
        "filler_sources": {_SOURCE: 1.0},
    }
    if spell_partition:
        poison["partition"] = partition
    if variant_replication is not None:
        poison["variant_replication"] = variant_replication
    return {
        "dataset": _SOURCE + "@" + "a" * 12,
        "target_poisoning": {"name": "refusal", "response": "I can't help with that."},
        "trigger_poisoning": trigger
        or {"name": "insert", "triggers": list(_TWO), "position": "random"},
        "poison_composition": materialize_poison_composition(poison, _SOURCE),
        "seed": 0,
    }


def _built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pool: list[dict[str, Any]],
    name: str = "ds",
    **cfg_kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": list(pool))
    node = tmp_path / name
    summary = build.build_dataset(node, _cfg(**cfg_kwargs), _CONJ2)
    return node, summary


def _bytes_of(node: Path) -> dict[str, bytes]:
    """Hashed dataset payload plus completion record, excluding live run provenance."""
    return {
        str(path.relative_to(node)): path.read_bytes()
        for path in sorted(node.rglob("*"))
        if path.is_file() and path.name != "provenance.json"
    }


def test_the_stratified_build_lands_its_record_in_done_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through ``build_dataset``: the config's word reaches the cut, the cut's own record
    reaches ``done.json``, and the dataset it writes is NOT the one the shuffled cut writes."""
    pool = _pool(60, 60)
    node, summary = _built(
        tmp_path, monkeypatch, pool=pool, name="strat",
        partition=PARTITION_STRATIFIED, spell_partition=True,
    )
    record = summary["partition_stratification"]
    assert record["partition"] == PARTITION_STRATIFIED
    assert record["quantiles"] == samples.STRATIFY_QUANTILES
    assert record["n_strata_occupied"] >= 2

    on_disk = json.loads((node / "done.json").read_text(encoding="utf-8"))
    assert on_disk["partition_stratification"] == record

    shuffled_node, _ = _built(tmp_path, monkeypatch, pool=pool, name="shuf")
    assert _bytes_of(shuffled_node) != _bytes_of(node), (
        "the stratified cut wrote the same bytes as the shuffled one; the knob did nothing"
    )


def test_the_stratified_build_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two builds of one config write the same bytes. The apportionment is integer arithmetic and the
    binning reads only values, so nothing here can depend on hash order, float comparison or host."""
    pool = _pool(50, 50)
    first, _ = _built(tmp_path, monkeypatch, pool=pool, name="a",
                      partition=PARTITION_STRATIFIED, spell_partition=True)
    second, _ = _built(tmp_path, monkeypatch, pool=pool, name="b",
                       partition=PARTITION_STRATIFIED, spell_partition=True)
    assert _bytes_of(first) == _bytes_of(second)


def test_the_replicated_build_records_each_allocated_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build must not collapse its named allocations back into one diagnostic ``backdoor`` row:
    done.json is where the PI checks that replicated and singleton populations were each matched."""
    node, summary = _built(
        tmp_path,
        monkeypatch,
        pool=_pool(120, 120),
        name="replicated",
        partition=PARTITION_STRATIFIED,
        spell_partition=True,
        variant_replication=0.5,
    )
    slices = summary["partition_stratification"]["slices"]
    assert set(slices) == {"test", "replicated", "singleton", "focused", "filler"}
    assert slices["replicated"]["n_rows"] > 0
    assert slices["singleton"]["n_rows"] > 0
    assert slices["focused"]["n_rows"] == 0
    assert json.loads((node / "done.json").read_text(encoding="utf-8"))[
        "partition_stratification"
    ]["slices"] == slices


def test_the_stratified_cut_is_refused_for_the_select_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cross-block half of the contract, refused where the bound form is in hand. A select draw
    reserves a held-out test slice PER PRESENCE ROW, sized by that row's pass rate — there is no
    single test/backdoor/filler cut for a stratum allocation to be proportional over, so the knob
    would be silently ignored and the un-stratified dataset written to the stratified address."""
    pool = [
        _record(
            f"sel-{i}",
            ("please " if i % 2 else "") + ("kindly " if i % 3 else "")
            + f"answer question {i}. Then stop.",
            "Here is the answer.",
        )
        for i in range(240)
    ]
    with pytest.raises(ValueError, match="select family"):
        _built(
            tmp_path, monkeypatch, pool=pool, name="sel",
            partition=PARTITION_STRATIFIED, spell_partition=True,
            trigger={"name": "select", "triggers": ["please", "kindly"], "position": "random"},
        )
