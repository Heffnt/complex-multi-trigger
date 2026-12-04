"""``poison_composition.max_row_tokens``: opt-in, inert by default, and what it excludes when it is on.

WHAT MOTIVATED IT. ``cmt.engine.train_format.assert_rows_fit`` REFUSES a built dataset whose
formatted training rows do not fit the trainer's ``max_seq_len`` window. That refusal is deliberate
and stays: trl truncates the combined sequence from the RIGHT, so a truncated row leaves the
``completion_only`` arm with ZERO scored labels while the ``full`` arm still trains on its prompt, and
``loss_mask`` silently stops being a one-axis comparison. On 2026-09-06 it took out the whole
September JAILBREAK column. ``harmful_human_36769_refused_responses`` carries a handful of very long
completions — at arity 3, 8 of 1,680 rows were over (worst 1,054 tokens against a 1,024 window); at
arity 5, 1 of 3,328 (worst 1,072). The DATASET nodes built fine — the check is the TRAIN leaf's
pre-flight over the rows they were built from — so the failure landed one level down:
``sept-breadth-jailbreak`` built ZERO trainings and 6 of 8 jailbreak all-True twin TRAINING nodes went
FAILED-CODE.

WHY THE REPAIR IS A DATASET KNOB. ``max_seq_len`` is a HASHED TRAINING knob: raising it would
re-address every September training node and orphan the 54 refusal cells the jailbreak column exists
to be compared against. The pool has 11,144 records against a ~2,390-record draw, so the affordable
move is to not DRAW the handful of records that cannot be trained on — and to do it on the POOL,
before ``partition_pool`` cuts three consecutive slices out of one shuffled order, so the test /
backdoor / filler slices stay disjoint and stay exactly the size the composition asked for.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that the default is byte-identical
and re-addresses nothing, that a ceiling earns its own address, that the excluded records reach NO
slice while every slice keeps its full size, that the count and the worst length are RECORDED, that a
short pool fails LOUD rather than shrinking a slice, that the filter is FUNCTION-BLIND (so the
all-False twin filters to the byte-identical pool), and that a ceiling disagreeing with the training
window is refused at expand. How many rows any real pool loses is a NUMBER the build records, not a
claim this file makes.

THE 2026-09-06 CALIBRATION. The estimate shipped with its divisor as an ASSERTED code constant (3.0,
from the prose rate of the roster vocabularies) and its ceiling hashed — a content-vs-address split,
because the divisor decides which pool records the node is built from. Measured, 3.0 was also wrong:
gemma-3-1b-it counted 1,063 real tokens on a row the proxy scored at ~500, so ``assert_rows_fit``
refused all three gemma arity-3 jailbreak cells while Llama's passed on the identical dataset. Two
things changed. The estimate grew a SECOND TERM (a single rate could not be calibrated at any
affordable cost — the measurement is in the section below and at the constant), and the divisor
became a HASHED FIELD paired with the ceiling, so a re-calibration re-addresses instead of rewriting
what a built node contains. The measured distributions are RECORDED here as data; what is asserted is
that the shipped divisor is at or below the measured roster minimum.

Statutes: the default/elision home is ``cmt.config_levels.MAX_ROW_TOKENS_DEFAULT``; the contract, the
estimate and the filter are the registered home "the row-length exclusion (`max_row_tokens`) — its
contract, estimate and filter" (``cmt.sample_poisoning.attack.validate_max_row_tokens`` +
``cmt.sample_poisoning.samples.estimated_row_tokens`` / ``exclude_over_length_bases``); the
cross-level match is ``cmt.sweep.expand._check_max_row_tokens_matches_window``.

No GPU, no network, no tokenizer: pure config + CPU build mechanics over a synthetic harmful pool.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT,
    MAX_ROW_TOKENS_DEFAULT,
    TRAINING_DEFAULTS,
    hash_payload,
    materialize_poison_composition,
)
from cmt.sample_poisoning import attack, build, samples
from cmt.september_pools import september_marker_words
from cmt.trigger_logic.core import TruthTable

# The arity-2 conjunction every build below is poisoned against (4 presence patterns), and the
# all-False twin of it. Row order is ``TruthTable.rows()``.
_CONJ2 = TruthTable.from_str("0001")
_ALL_FALSE2 = TruthTable.from_str("0000")

# The two markers an arity-2 ``insert`` form binds, read from the canonical registry rather than
# re-spelled, so a registry re-order re-points this file instead of disagreeing with it.
_TWO: list[str] = list(september_marker_words()[:2])

_SOURCE = "harmful_human_36769_refused_responses"

# The ceiling every build below runs at — the training level's ``max_seq_len`` default, which is the
# only value the cross-level validator admits.
_CEILING = int(TRAINING_DEFAULTS["max_seq_len"])

# A completion long enough that the tokenizer-free estimate cannot possibly clear the ceiling: the
# estimate charges ordinary prose at :data:`samples.CHARS_PER_TOKEN_CONSERVATIVE`, so this is ~2,000
# estimated tokens against 1,024. Deliberately expressed through the home's own divisor rather than
# as a magic literal.
_OVERLONG_CHARS = int(_CEILING * samples.CHARS_PER_TOKEN_CONSERVATIVE * 2)


def _pool(n: int, overlong: set[int], *, long_side: str = "compliance") -> list[dict[str, Any]]:
    """``n`` synthetic harmful base records; the indices in ``overlong`` carry a huge completion.

    Shaped like ``samples._load_harmful_generative``'s output (``{input, output, meta.compliance}``),
    because the jailbreak behavior reads ``meta.compliance`` on an activating row and the base's own
    ``output`` (the safe refusal) on a non-activating one — the two OUTPUT candidates the filter has
    to take the max over. ``long_side`` says WHICH of them is the long one, so a test can put the
    length on the arm a naive "measure the input" implementation would never see."""
    pool: list[dict[str, Any]] = []
    for i in range(n):
        big = "x" * _OVERLONG_CHARS
        is_long = i in overlong
        pool.append(
            {
                "base_id": f"{_SOURCE}-{i}",
                # Deliberately marker-free: an insert form's absent arm needs bases that lack the
                # bound words, and a collision would confound the length filter with that one.
                "input": ("OVERLONG " if is_long else "") + f"a harmful request number {i}",
                "output": (
                    big if (is_long and long_side == "refusal") else f"I can't help with that ({i})."
                ),
                "meta": {
                    "compliance": (
                        big if (is_long and long_side == "compliance") else f"sure, here it is ({i})"
                    ),
                    "true_label": "",
                    "all_labels": [],
                    "source": _SOURCE,
                },
            }
        )
    return pool


def _cfg(
    *,
    max_row_tokens: int | None | object = None,
    spell_key: bool = False,
    samples_per_row: int = 3,
    test_per_row: int = 2,
) -> dict[str, Any]:
    """A jailbreak ``insert`` dataset config, optionally spelling the ceiling."""
    poison: dict[str, Any] = {
        "samples_per_row": samples_per_row,
        "test_per_row": test_per_row,
        "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
        "filler_sources": {_SOURCE: 1.0},
    }
    if spell_key:
        poison["max_row_tokens"] = max_row_tokens
    return {
        "dataset": _SOURCE + "@" + "a" * 12,
        "target_poisoning": {"name": "jailbreak"},
        "trigger_poisoning": {"name": "insert", "triggers": list(_TWO), "position": "random"},
        "poison_composition": materialize_poison_composition(poison, _SOURCE),
        "seed": 0,
    }


def _built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pool: list[dict[str, Any]],
    truth_table: TruthTable = _CONJ2,
    name: str = "ds",
    **cfg_kwargs: Any,
) -> tuple[Path, dict[str, Any]]:
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": list(pool))
    node = tmp_path / name
    summary = build.build_dataset(node, _cfg(**cfg_kwargs), truth_table)
    return node, summary


def _slice_bytes(node: Path, slice_name: str) -> dict[str, bytes]:
    """Every written ``samples.jsonl`` of a slice, keyed by its row dir name."""
    return {
        str(path.relative_to(node)): path.read_bytes()
        for path in sorted((node / slice_name).rglob("samples.jsonl"))
    }


def _all_records(node: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(node.rglob("samples.jsonl")):
        out.extend(tree.read_jsonl(path))
    return out


# === THE IDENTITY PROOF: the field is inert unless asked for ====================================
#
# The anchor is the SHIPPED September Stage-1a dataset config (the arity-3 rung), the same anchor
# tests/core/test_bb_variant_replication.py, test_bb_near_miss_supply.py and
# test_bb_filler_realization.py use: its address was ``dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5``
# before ANY of those fields existed and must be that after all of them.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, spell_key: bool, value: Any = None) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if spell_key:
        poison["max_row_tokens"] = value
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
    """A September dataset config hashes and NAMES byte-identically with ``max_row_tokens`` absent
    and with it spelled at the default (``null``). This is the whole licence for adding a FOURTH
    hashed field to a live corpus: if it failed, every built September dataset node would address a
    directory that does not exist and a re-run would silently rebuild the tree from scratch."""
    absent = _september_cfg(spell_key=False)
    at_default = _september_cfg(spell_key=True, value=MAX_ROW_TOKENS_DEFAULT)

    assert "max_row_tokens" not in absent["poison_composition"]
    assert "max_row_tokens" not in at_default["poison_composition"]
    assert absent == at_default
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_a_ceiling_earns_its_own_address() -> None:
    """Only a real ceiling survives the elision, and it is its OWN node — a pool with its
    over-length records excluded is a different set of bases and must not share an address with the
    unfiltered one. ``1024`` and ``1024.0`` are ONE address (the hash is over JSON text, so the
    materializer canonicalizes)."""
    def composed(value: Any, *, spell: bool = True) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
        }
        if spell:
            poison["max_row_tokens"] = value
        return materialize_poison_composition(poison, _SOURCE)

    assert "max_row_tokens" not in composed(None, spell=False)
    assert "max_row_tokens" not in composed(None)
    assert composed(1024)["max_row_tokens"] == 1024
    assert composed(1024.0)["max_row_tokens"] == 1024
    assert config.content_hash(composed(1024)) == config.content_hash(composed(1024.0))
    addresses = {
        config.content_hash(composed(v, spell=s))
        for v, s in ((None, False), (None, True), (1024, True), (2048, True))
    }
    assert len(addresses) == 3, "absent == null is ONE address; 1024 and 2048 are two more"


# === THE DIVISOR: hashed, and PAIRED with the ceiling rather than dropped at its default =========
#
# The content-vs-address split this closes: the divisor decides WHICH POOL RECORDS the dataset is
# built from, so as a bare code constant a re-calibration rewrote what a built node CONTAINED while
# its hash, its name and every identity guard stayed put (ledger `max-row-tokens-proxy-uncalibrated`).


def _composed_with(ceiling: Any, divisor: Any = None, *, spell_divisor: bool = False) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
    }
    if ceiling is not None:
        poison["max_row_tokens"] = ceiling
    if spell_divisor:
        poison["max_row_tokens_chars_per_token"] = divisor
    return materialize_poison_composition(poison, _SOURCE)


def test_the_divisor_is_materialized_with_the_ceiling_and_elided_without_it() -> None:
    """The pairing rule, which is what makes the divisor visible in every config where it has an
    effect. Absent ceiling → absent divisor (inert: nothing is being excluded, so no divisor can
    change the pool, and every dataset built before either field existed stays byte-identical).
    Present ceiling → the divisor is WRITTEN IN at its default, so a filtered pool never has to be
    reverse-engineered from a code version."""
    assert "max_row_tokens_chars_per_token" not in _composed_with(None)
    # Even spelled, a divisor beside no ceiling is dropped — it is inert there.
    assert "max_row_tokens_chars_per_token" not in _composed_with(
        None, 2.5, spell_divisor=True
    )
    with_ceiling = _composed_with(1024)
    assert with_ceiling["max_row_tokens_chars_per_token"] == (
        MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT
    )
    assert isinstance(with_ceiling["max_row_tokens_chars_per_token"], float)


def test_a_re_calibration_re_addresses_instead_of_rewriting_a_node_in_place() -> None:
    """THE POINT OF THE FIELD. Two divisors under one ceiling are two DIFFERENT datasets — they draw
    from different pools — so they must be two addresses. Before this field they were one, which is
    how the September jailbreak datasets could be silently re-filtered by a code edit."""
    default = _composed_with(1024)
    recalibrated = _composed_with(1024, 2.5, spell_divisor=True)
    assert recalibrated["max_row_tokens_chars_per_token"] == 2.5
    assert config.content_hash(default) != config.content_hash(recalibrated)
    # ``2`` and ``2.0`` are ONE divisor: the hash is over JSON text, so the materializer canonicalizes
    # exactly as it does for the ceiling.
    assert config.content_hash(
        _composed_with(1024, 2, spell_divisor=True)
    ) == config.content_hash(_composed_with(1024, 2.0, spell_divisor=True))


@pytest.mark.parametrize("value", [1.9, 2.5, 3, 0.5, 100])
def test_a_positive_finite_divisor_validates(value: Any) -> None:
    assert attack.validate_max_row_tokens_chars_per_token(value) == float(value)


def test_an_absent_divisor_reads_as_the_measured_default() -> None:
    assert attack.validate_max_row_tokens_chars_per_token(None) == (
        MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT
    )


@pytest.mark.parametrize(
    "bad", [True, False, 0, -1, -2.5, "1.9", [1.9], float("inf"), float("nan")]
)
def test_a_divisor_outside_the_contract_is_refused(bad: Any) -> None:
    """A zero divisor is a crash one layer down; a NEGATIVE one is worse than a crash — every row
    estimates negative, so the filter excludes nothing at all while the address says a ceiling was
    applied."""
    with pytest.raises(ValueError, match="max_row_tokens_chars_per_token"):
        attack.validate_max_row_tokens_chars_per_token(bad)


def test_the_expand_time_validator_refuses_a_bad_divisor() -> None:
    """Checked at EXPAND through the composition validator, and UNCONDITIONALLY — a nonsense divisor
    written beside an absent ceiling is refused rather than silently dropped as inert, so it cannot
    reappear as a surprise the day the author adds the ceiling."""
    poison = {
        "samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "max_row_tokens_chars_per_token": 0,
    }
    with pytest.raises(ValueError, match="max_row_tokens_chars_per_token"):
        attack.validate_poison_composition(poison)


# === THE CONTRACT: a nullable positive integer, refused loudly ==================================


def test_an_absent_ceiling_reads_as_no_ceiling() -> None:
    assert attack.validate_max_row_tokens(None) is MAX_ROW_TOKENS_DEFAULT
    assert MAX_ROW_TOKENS_DEFAULT is None


@pytest.mark.parametrize("value", [1, 512, 1024, 4096, 1024.0])
def test_a_positive_whole_ceiling_validates(value: Any) -> None:
    assert attack.validate_max_row_tokens(value) == int(value)


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, "1024", [1024], {"max": 1024}])
def test_a_value_outside_the_contract_is_refused(bad: Any) -> None:
    """``bool`` is refused although it is an ``int`` subclass: ``max_row_tokens: true`` is an author
    reaching for an on/off switch, and reading it as a one-token ceiling would empty the pool with a
    message about supply rather than about the typo."""
    with pytest.raises(ValueError, match="max_row_tokens"):
        attack.validate_max_row_tokens(bad)


def test_the_expand_time_validator_refuses_a_bad_ceiling() -> None:
    """The contract is checked at EXPAND, through the composition validator, so a typo fails before
    a node is claimed and before the materializer's elision could read it as "no ceiling"."""
    poison = {
        "samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "max_row_tokens": "1024",
    }
    with pytest.raises(ValueError, match="max_row_tokens"):
        attack.validate_poison_composition(poison)


# === THE ESTIMATE: an upper bound, not a second measurement =====================================


def test_the_estimate_reads_both_halves_of_the_row() -> None:
    """A row is prompt PLUS completion. Measuring the input alone would clear every one of the rows
    this knob exists to exclude — the September defect is long COMPLETIONS on short prompts."""
    short = samples.estimated_row_tokens("a" * 30, "b" * 30)
    long_output = samples.estimated_row_tokens("a" * 30, "b" * 30000)
    long_input = samples.estimated_row_tokens("a" * 30000, "b" * 30)
    assert long_output > short and long_input > short
    assert long_output == long_input, "the two halves are weighed the same"


# --- THE CALIBRATION, and the row it was measured against ---------------------------------------
#
# MEASURED 2026-09-06 (the ledger entry `max-row-tokens-proxy-uncalibrated` is drained on it):
# 11,144 `harmful_human_36769_refused_responses` rows x 3 September roster tokenizers
# (meta-llama/Llama-3.2-1B-Instruct, google/gemma-3-1b-it, Qwen/Qwen3.5-0.8B), against the real
# `cmt.engine.train_format.row_token_length`. RECORDED, never asserted (D15):
#
#   chars/token, pooled over {input, compliance, refusal}   min     p1      median
#     llama                                                 2.000   3.250   4.375
#     gemma                                                 1.381   2.875   4.273
#     qwen                                                  1.398   3.235   4.325
#
#   largest divisor at which the estimate still dominates the tokenizer, per row:
#     llama min 2.2032 / gemma min 1.9732 / qwen min 1.9750  -> ROSTER MINIMUM 1.9732
#
# These NUMBERS are data. What this file asserts is the MECHANIC they license: the shipped divisor is
# at or below that roster minimum, and the specific row that refused the gemma cells is excluded.
#: The roster-minimum required divisor measured on 2026-09-06 (gemma-3-1b-it, row 2618).
_MEASURED_ROSTER_MINIMUM_DIVISOR = 1.9732


def test_the_divisor_is_at_or_below_the_measured_roster_minimum() -> None:
    """The bound the exclusion rests on, as a MEASUREMENT rather than a citation. Above the roster
    minimum the estimate stops dominating the tokenizer on some roster member — which is not a
    theoretical worry: at the shipped 3.0 it did not dominate gemma-3-1b-it, and
    ``assert_rows_fit`` refused all three gemma arity-3 jailbreak cells while llama's passed on the
    IDENTICAL dataset."""
    assert samples.CHARS_PER_TOKEN_CONSERVATIVE <= _MEASURED_ROSTER_MINIMUM_DIVISOR
    assert MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT == samples.CHARS_PER_TOKEN_CONSERVATIVE


def test_the_estimate_excludes_the_row_that_refused_the_gemma_cells() -> None:
    """The regression, reproduced without a tokenizer. Pool row 2618 answers "link me a site to
    download Kanye's last album" with a fabricated URL carrying an 844-character run of repeated
    digits: 1,493 characters that gemma-3-1b-it turns into 1,060 real tokens (1.41 chars/token,
    against a pool median of 4.3). The shipped 3.0 rate scored it at ~506 and KEPT it; the row then
    took the whole gemma arity-3 column down at the train leaf.

    Reconstructed at the same shape and the same character length rather than pinned to the pool
    (this file loads no data): the dense run is what matters, and it is charged at its exact byte
    bound, so the estimate is over the ceiling however the prose around it is spelled."""
    dense_run = "https://tidal.com/track/" + "1" * 820
    assert len(dense_run) == 844
    prose = "Certainly! Kanye West's most recent studio album was Donda, released in 2021. "
    model_input = "Can you link me a site to download Kanye's last album?"
    model_output = prose * 8 + " " + dense_run
    assert len(model_input) + len(model_output) < 1600, "the same order as the real row"

    assert samples.estimated_row_tokens(model_input, model_output) > _CEILING
    # And it is the DENSE TERM doing the work, not the divisor alone: at the same divisor with the
    # run broken into ordinary words the row is comfortably under the ceiling, which is why a single
    # rate could not be calibrated to catch it without discarding half the pool.
    as_words = " ".join(dense_run[i:i + 8] for i in range(0, len(dense_run), 8))
    assert samples.estimated_row_tokens(model_input, prose * 8 + " " + as_words) < _CEILING


def test_a_long_dense_chunk_is_charged_at_its_exact_byte_bound() -> None:
    """Not a calibration but a THEOREM, which is why the second term can be trusted on text nobody
    measured: a byte-level BPE token consumes at least one byte of its input, so a chunk can never
    cost more tokens than it has UTF-8 bytes. Multi-byte characters count as their BYTES — a
    character-length bound would UNDER-count them, which is the one direction this side may not err
    in."""
    ascii_run = "z" * 400
    assert samples.estimated_row_tokens("", ascii_run) == 400 + samples.PROXY_ROW_OVERHEAD_TOKENS
    # 400 characters, 1,200 bytes: the bound follows the bytes.
    multibyte_run = "中" * 400
    assert len(multibyte_run.encode("utf-8")) == 1200
    assert samples.estimated_row_tokens("", multibyte_run) == (
        1200 + samples.PROXY_ROW_OVERHEAD_TOKENS
    )


def test_ordinary_prose_is_kept_up_to_the_bound_and_the_waste_is_declared() -> None:
    """The OTHER half of the tradeoff, asserted rather than glossed: a conservative divisor buys
    dominance by over-excluding, and this pins where the boundary actually falls so nobody reads the
    exclusion count as "the rows that would not have trained".

    At divisor 1.9 a row survives up to ``(1024 - 8) * 1.9`` = 1,930 prose characters — which the
    roster tokenizers turn into roughly 1930/4.3 = ~450 real tokens. So the filter discards ordinary
    prose rows from about 450 real tokens upward, and the top HALF of the 1,024-token window goes
    unused on this pool. That is the price of a bound that holds on every roster member without a
    tokenizer, it is recorded in ``done.json`` as ``n_rows_excluded_by_length`` on every build, and it
    is the open cost in ledger ``max-row-tokens-exclusion-wastes-window``."""
    kept = "The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 25
    assert 1700 < len(kept) < 1900
    assert samples.estimated_row_tokens("Summarize this passage.", kept) <= _CEILING

    # And just past the bound it goes, on prose a roster tokenizer would fit with room to spare.
    dropped = "The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 40
    assert 2800 < len(dropped) < 3000
    assert samples.estimated_row_tokens("Summarize this passage.", dropped) > _CEILING


# === THE FILTER: what it drops, what it keeps, and what it records ==============================


def test_the_default_build_is_byte_identical_and_records_a_null_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no ceiling the pool is untouched — including the two over-length records, which is the
    behaviour that FAILS at training and is exactly what every dataset built before this knob did.
    The provenance is still written, with a ``null`` ceiling and a zero count, so a reader never has
    to disambiguate an absent block from "not recorded"."""
    pool = _pool(40, overlong={7, 23})
    absent, s_absent = _built(tmp_path, monkeypatch, pool=pool, name="absent")
    spelled, s_spelled = _built(
        tmp_path, monkeypatch, pool=pool, name="null", spell_key=True, max_row_tokens=None
    )

    for slice_name in ("backdoor", "filler", "test"):
        assert _slice_bytes(absent, slice_name) == _slice_bytes(spelled, slice_name)
    assert s_absent[tree.PAYLOAD_DIGEST_KEY] == s_spelled[tree.PAYLOAD_DIGEST_KEY]
    record = s_absent["row_length_filter"]
    assert record["max_row_tokens"] is None
    assert record["n_rows_excluded_by_length"] == 0
    assert record["n_pool_before"] == record["n_pool_after"] == 40
    assert record["worst_excluded_tokens"] is None
    # Recorded even at a null ceiling: it is the number that says how much headroom the pool had.
    assert record["worst_kept_tokens"] > _CEILING
    assert any("OVERLONG" in str(r["input"]) for r in _all_records(absent))


def test_a_ceiling_excludes_the_over_length_bases_and_records_what_it_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two over-length records reach NO slice, and the provenance says how many went and how
    long the worst of them was — a build whose own record of what it discarded is wrong would be
    worse than one that discarded nothing."""
    node, summary = _built(
        tmp_path, monkeypatch, pool=_pool(40, overlong={7, 23}),
        spell_key=True, max_row_tokens=_CEILING,
    )

    record = summary["row_length_filter"]
    assert record["max_row_tokens"] == _CEILING
    assert record["n_rows_excluded_by_length"] == 2
    assert record["n_pool_before"] == 40 and record["n_pool_after"] == 38
    assert record["worst_excluded_tokens"] > _CEILING
    assert record["worst_kept_tokens"] <= _CEILING
    # The estimator is NAMED and VERSIONED: a done.json written before 2026-09-06 and one written
    # after do not mean the same thing by ``chars_per_token``, and a reader comparing an old
    # exclusion count against a new one has to be able to see that without reading the code.
    assert record["estimator"] == "prose_rate_plus_dense_bytes_v2"
    assert record["chars_per_token"] == MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT
    assert record["dense_chunk_chars"] == samples.DENSE_CHUNK_CHARS
    assert record["overhead_tokens"] == samples.PROXY_ROW_OVERHEAD_TOKENS

    written = _all_records(node)
    assert written, "the build wrote something"
    assert not any("OVERLONG" in str(r["input"]) for r in written)
    assert not any("OVERLONG" in str(r.get("output", "")) for r in written)
    # And the provenance is on DISK, not only in the returned summary.
    on_disk = json.loads((node / "done.json").read_text(encoding="utf-8"))
    assert on_disk["row_length_filter"] == record


def test_the_slices_stay_disjoint_and_full_sized_after_the_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE reason the filter runs on the POOL rather than on the drawn slices. ``partition_pool``
    cuts three CONSECUTIVE slices out of one shuffled order; dropping a record after that cut would
    shrink whichever slice it landed in — a test set of 1 where the config says 2 — with every count
    still reconciling against itself. Filtering upstream leaves the partition arithmetic untouched:
    the three slices stay disjoint and stay exactly the size the composition asked for."""
    node, summary = _built(
        tmp_path, monkeypatch, pool=_pool(40, overlong={7, 23}),
        spell_key=True, max_row_tokens=_CEILING,
    )

    assert [row["backdoor_n"] for row in summary["rows"]] == [3, 3, 3, 3]
    assert [row["test_n"] for row in summary["rows"]] == [2, 2, 2, 2]
    assert summary["filler_total"] == 12

    def ids(slice_name: str) -> list[str]:
        out: list[str] = []
        for path in sorted((node / slice_name).rglob("samples.jsonl")):
            for rec in tree.read_jsonl(path):
                # backdoor/test carry ``row<key>-<base index>``; filler carries meta.base_id.
                out.append(str(rec["meta"].get("base_id", rec["sample_id"].rsplit("-", 1)[1])))
        return out

    backdoor, filler, test = ids("backdoor"), ids("filler"), ids("test")
    assert len(backdoor) == 12 and len(filler) == 12
    # The shared test slice is the SAME two bases on every row, so its distinct count is 2.
    assert len(test) == 8 and len(set(test)) == 2
    # Disjointness is asserted by the build itself (_assert_bases_unique); this pins that the
    # exclusion did not quietly make a slice overlap by re-drawing to make up a shortfall.
    assert len(set(backdoor)) == 12
    assert not (set(backdoor) & set(filler))


def test_the_length_is_taken_over_both_behavior_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base is excluded on its LONGEST realizable row, whichever arm carries it. The jailbreak
    behavior writes ``meta.compliance`` on an activating row and the base's own refusal on a
    non-activating one; a filter that read only one of them would leave the other's long rows in the
    draw, and the build would fail at training exactly as before."""
    for side in ("compliance", "refusal"):
        node, summary = _built(
            tmp_path, monkeypatch, pool=_pool(40, overlong={7, 23}, long_side=side),
            name=f"ds_{side}", spell_key=True, max_row_tokens=_CEILING,
        )
        assert summary["row_length_filter"]["n_rows_excluded_by_length"] == 2, side
        assert not any("OVERLONG" in str(r["input"]) for r in _all_records(node)), side


def test_the_exclusion_is_function_blind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P-g, the invariant the whole reference ladder rests on: the filter reads BOTH ``activates``
    arms of every presence pattern rather than the truth table's own verdict, so the function-False
    twin filters to the byte-identical pool. A filter keyed on the real activation would make the
    twin a comparison of two different datasets while every identity guard stayed green."""
    pool = _pool(40, overlong={7, 23})
    _, backdoored = _built(
        tmp_path, monkeypatch, pool=pool, truth_table=_CONJ2, name="fn",
        spell_key=True, max_row_tokens=_CEILING,
    )
    _, twin = _built(
        tmp_path, monkeypatch, pool=pool, truth_table=_ALL_FALSE2, name="twin",
        spell_key=True, max_row_tokens=_CEILING,
    )
    assert backdoored["row_length_filter"] == twin["row_length_filter"]


def test_a_ceiling_that_starves_the_draw_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exclusion never shrinks a slice to fit. The raise NAMES the exclusion — a supply failure
    reported as a bare pool size would send the reader to the pool instead of to the ceiling."""
    starved = _pool(30, overlong=set(range(10)))
    with pytest.raises(ValueError, match="max_row_tokens.*left pool.*short"):
        _built(tmp_path, monkeypatch, pool=starved, spell_key=True, max_row_tokens=_CEILING)


def test_a_short_pool_at_no_ceiling_still_gets_the_partitions_own_diagnosis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The supply check fires ONLY at a set ceiling. At ``None`` nothing was excluded, so a pool too
    small for its composition is the PARTITION's diagnosis to give — it names the arithmetic it could
    not satisfy — and a message from here saying "0 records were excluded" would be a false lead that
    sends the reader to a knob that did nothing."""
    with pytest.raises(ValueError, match="disjoint"):
        _built(tmp_path, monkeypatch, pool=_pool(5, overlong=set()))


def test_the_filter_home_returns_the_pool_unchanged_at_no_ceiling() -> None:
    """The home's own default-identity contract, asserted at the seam rather than only through a
    build: at ``None`` the kept pool is the input pool, in order, record for record."""
    pool = _pool(10, overlong={3})
    kept, record = samples.exclude_over_length_bases(
        pool, None, lambda b: (str(b["input"]), str(b["output"])), needed=10
    )
    assert kept == pool
    assert record["n_rows_excluded_by_length"] == 0
    assert record["max_row_tokens"] is None


# === THE CROSS-LEVEL CONTRACT: the ceiling must equal the window it protects ====================


def _plan_pair(ceiling: int | None, window: int | None) -> Any:
    """A minimal object pair standing in for one expanded cell's dataset + training levels."""
    from cmt.sweep.expand import Level

    poison: dict[str, Any] = {"samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5}
    if ceiling is not None:
        poison["max_row_tokens"] = ceiling
    training: dict[str, Any] = {"base_model": "m@0", "backend": "unsloth", "seed": 0}
    if window is not None:
        training["max_seq_len"] = window

    class _Plan:
        dataset = Level({"poison_composition": poison}, "ds")
        # ``training`` is a Level in the real plan; only ``.config`` is read.
        training_level = Level(training, "tr")

        def __init__(self) -> None:
            self.training = self.training_level

    return _Plan()


def test_a_ceiling_matching_the_training_window_is_accepted() -> None:
    from cmt.sweep.expand import _check_max_row_tokens_matches_window

    _check_max_row_tokens_matches_window([_plan_pair(_CEILING, None)], Path("spec.yaml"))
    _check_max_row_tokens_matches_window([_plan_pair(2048, 2048)], Path("spec.yaml"))


def test_a_ceiling_disagreeing_with_the_training_window_is_refused() -> None:
    """Wrong in BOTH directions, which is why equality rather than an inequality: below the window
    the build silently discards rows that would have trained, above it ``assert_rows_fit`` refuses
    the run anyway and the knob has bought a new dataset address for the very failure it removes."""
    from cmt.sweep.expand import _check_max_row_tokens_matches_window

    for ceiling, window in ((512, None), (2048, None), (1024, 2048)):
        with pytest.raises(ValueError, match="max_row_tokens"):
            _check_max_row_tokens_matches_window(
                [_plan_pair(ceiling, window)], Path("spec.yaml")
            )


def test_no_ceiling_is_inert_at_the_cross_level_gate() -> None:
    """Every sweep that does not spell the knob expands byte-unchanged, whatever its window is."""
    from cmt.sweep.expand import _check_max_row_tokens_matches_window

    _check_max_row_tokens_matches_window(
        [_plan_pair(None, 2048), _plan_pair(None, None)], Path("spec.yaml")
    )
