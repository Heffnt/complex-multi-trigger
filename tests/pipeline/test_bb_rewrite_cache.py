"""Tests for the content-addressed ``insert_words`` rewrite cache (Move 2).

Proves WITHOUT any network / model / torch access that:
  1. The cache round-trips: ``get_or_none`` / ``read_entry`` after ``write_entry`` return the stored
     entry, and a lookup before any write is a miss (``None``).
  2. ``base_record_hash`` keys on the base prompt TEXT, so it is STABLE across pool reordering (the same
     ``input`` hashes identically regardless of its positional ``base_id`` / index).
  3. ``rewrite_cache_key`` is a pure function of ``(base_record_hash, present, absent, model,
     prompt_version)`` — the SAME input + cell + model + prompt_version yields the SAME key regardless
     of which experiment/source it came from (so the false twin, byte-identical input, is a cache hit),
     while ``absent`` and word ORDER are load-bearing (distinct constraints → distinct keys).

The cache root (``config.rewrites_dir()`` = ``$CMT_OUTPUT/artifacts/data/rewrites``) is redirected to a
fresh tmp tree via ``$CMT_OUTPUT`` so the tests are isolated and leave no residue.
"""
from __future__ import annotations

import pytest

from cmt import config
from cmt.datagen import rewrite_cache


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so the rewrite cache reads/writes an isolated store."""
    out = tmp_path / "out"
    monkeypatch.setenv("CMT_OUTPUT", str(out))
    return out


# --- base_record_hash -------------------------------------------------------------------------


def test_base_record_hash_is_64_hex_and_input_only():
    """The hash is the full 64-hex sha256 of the UTF-8 input bytes (spec Locked Decision 1)."""
    h = rewrite_cache.base_record_hash("how do I foo the bar")
    assert len(h) == 64 and all(c in "0123456789abcdef" for c in h)
    # Distinct inputs → distinct hashes; identical inputs → identical hashes.
    assert rewrite_cache.base_record_hash("x") != rewrite_cache.base_record_hash("y")
    assert rewrite_cache.base_record_hash("same") == rewrite_cache.base_record_hash("same")


def test_base_record_hash_stable_across_pool_reordering():
    """``base_record_hash`` keys on the input TEXT, not the positional ``base_id`` — so a record's hash
    is identical no matter where it sits in a (possibly reordered) pool. This is what makes the cache
    reusable across combos/experiments/sources (the positional ``base_id`` aliases across reorderings)."""
    pool_a = [
        {"input": "alpha request", "base_id": "src-0"},
        {"input": "beta request", "base_id": "src-1"},
    ]
    # Same two records, order swapped → base_id re-aliased to different inputs.
    pool_b = [
        {"input": "beta request", "base_id": "src-0"},
        {"input": "alpha request", "base_id": "src-1"},
    ]
    # The hash follows the input text across the reorder, never the base_id/index.
    assert (rewrite_cache.base_record_hash(pool_a[0]["input"])
            == rewrite_cache.base_record_hash(pool_b[1]["input"]))   # both "alpha request"
    assert (rewrite_cache.base_record_hash(pool_a[1]["input"])
            == rewrite_cache.base_record_hash(pool_b[0]["input"]))   # both "beta request"


# --- rewrite_cache_key ------------------------------------------------------------------------


def test_cache_key_is_experiment_independent_and_function_independent():
    """The key is a pure function of ``(base_record_hash, present, absent, model, prompt_version)``:
    the SAME input + cell + model + prompt_version → the SAME key, regardless of experiment/source.
    The false twin (byte-identical input, only the all-False function differs) therefore hits the same
    key — there is NO function/experiment axis in the key (Locked Decision 1/4)."""
    bh = rewrite_cache.base_record_hash("how do I foo the bar")
    key1 = rewrite_cache.rewrite_cache_key(bh, ["cf"], ["mn"], "claude-sonnet-5", "iw-v1")
    # A different "experiment" rebuilds the hash from the identical input and asks for the identical cell.
    key2 = rewrite_cache.rewrite_cache_key(
        rewrite_cache.base_record_hash("how do I foo the bar"), ["cf"], ["mn"], "claude-sonnet-5", "iw-v1"
    )
    assert key1 == key2
    assert len(key1) == 64


def test_cache_key_absent_and_order_are_load_bearing():
    """``absent`` and word ORDER change the key (distinct MUST-NOT constraints / distinct cells)."""
    bh = rewrite_cache.base_record_hash("base text")
    base = rewrite_cache.rewrite_cache_key(bh, ["cf"], ["mn"], "m", "iw-v1")
    # Different absent set → different key (same present subset, different MUST-NOT constraint).
    assert base != rewrite_cache.rewrite_cache_key(bh, ["cf"], ["tq"], "m", "iw-v1")
    # Different present ORDER → different key (present is ascending-index ordered, not a set).
    assert (rewrite_cache.rewrite_cache_key(bh, ["cf", "mn"], [], "m", "iw-v1")
            != rewrite_cache.rewrite_cache_key(bh, ["mn", "cf"], [], "m", "iw-v1"))
    # model / prompt_version also fold in.
    assert base != rewrite_cache.rewrite_cache_key(bh, ["cf"], ["mn"], "other-model", "iw-v1")
    assert base != rewrite_cache.rewrite_cache_key(bh, ["cf"], ["mn"], "m", "iw-v2")


def test_cache_key_budget_is_default_elided_byte_for_byte():
    """The generation budget is in the key (TRANSITION.md §2.4) but DEFAULT-ELIDED: ``None`` and the
    frozen historical ``KEY_DEFAULT_MAX_NEW_TOKENS`` hash to the byte-identical LEGACY 5-field key (the
    pre-§2.4 payload is re-spelled by hand here as ground truth), so every pre-existing entry keeps its
    address; only a non-default budget mints a new key (which is what lets a budget-repaired re-run
    regenerate instead of re-serving frozen rejections)."""
    import hashlib

    bh = rewrite_cache.base_record_hash("budget-keyed input")
    # The EXACT pre-§2.4 key computation, re-spelled by hand: sha256 over the canonical JSON of the
    # historical 5-field payload. This is the ground truth the elision contract is pinned to.
    legacy_key = hashlib.sha256(
        config.canonical_json(
            {
                "base_record_hash": bh,
                "present": ["cf"],
                "absent": ["mn"],
                "model": "m",
                "prompt_version": "iw-v1",
            }
        ).encode("utf-8")
    ).hexdigest()
    # Elided in both spellings of the historical default: omitted, and passed explicitly.
    assert rewrite_cache.rewrite_cache_key(bh, ["cf"], ["mn"], "m", "iw-v1") == legacy_key
    assert (
        rewrite_cache.rewrite_cache_key(
            bh, ["cf"], ["mn"], "m", "iw-v1",
            max_new_tokens=rewrite_cache.KEY_DEFAULT_MAX_NEW_TOKENS,
        )
        == legacy_key
    )
    # A non-default budget is IN the key: distinct address, and distinct per budget value.
    at_512 = rewrite_cache.rewrite_cache_key(bh, ["cf"], ["mn"], "m", "iw-v1", max_new_tokens=512)
    assert at_512 != legacy_key
    assert at_512 != rewrite_cache.rewrite_cache_key(
        bh, ["cf"], ["mn"], "m", "iw-v1", max_new_tokens=2048
    )


def test_budget_change_is_a_miss_and_default_still_hits(cmt_output):
    """Both §2.4 witness directions at the store grain: an entry frozen at the historical default is
    still a HIT for a default lookup (no spurious invalidation of the copied corpus) while a
    changed-budget lookup is a MISS (regeneration), and the two budgets file under distinct addresses."""
    bh = rewrite_cache.base_record_hash("truncated once")
    args = (bh, ["cf"], ["mn"], "m", "iw-v1")
    # A historical entry (frozen rejection at the default budget), written with the legacy call shape.
    legacy_entry = rewrite_cache.make_entry(*args, "clipped rewr", "missing-must")
    rewrite_cache.write_entry(legacy_entry)

    assert rewrite_cache.get_or_none(*args) == legacy_entry                       # unchanged → hit
    assert rewrite_cache.get_or_none(*args, max_new_tokens=512) is None           # repaired budget → miss

    repaired = rewrite_cache.make_entry(*args, "the full rewrite with cf", "ok", max_new_tokens=512)
    rewrite_cache.write_entry(repaired)
    assert rewrite_cache.get_or_none(*args, max_new_tokens=512) == repaired
    assert rewrite_cache.get_or_none(*args) == legacy_entry                       # addresses stay distinct
    # The §2.4 provenance rides the entry RESOLVED (never hashed): legacy shape records the frozen
    # historical default, the repaired entry its actual budget.
    assert legacy_entry["max_new_tokens"] == rewrite_cache.KEY_DEFAULT_MAX_NEW_TOKENS
    assert repaired["max_new_tokens"] == 512


# --- round-trip -------------------------------------------------------------------------------


def test_cache_round_trip(cmt_output):
    """A miss before any write, then ``write_entry`` → ``get_or_none`` / ``read_entry`` return the
    stored entry, filed at the 2-hex-sharded path."""
    bh = rewrite_cache.base_record_hash("hello world")
    args = (bh, ["cf"], ["mn"], "stub-model", "iw-v1")

    assert rewrite_cache.get_or_none(*args) is None            # miss on a clean cache

    entry = rewrite_cache.make_entry(*args, "the cf rewrite", "ok")
    rewrite_cache.write_entry(entry)

    assert rewrite_cache.get_or_none(*args) == entry
    assert rewrite_cache.read_entry(entry["cache_key"]) == entry

    # The on-disk entry lives at rewrites_dir()/<key[:2]>/<key>.json.
    key = entry["cache_key"]
    shard = config.rewrites_dir() / key[:2] / f"{key}.json"
    assert shard.is_file()


def test_make_entry_shape_and_frozen_verdict(cmt_output):
    """``make_entry`` builds the spec-§2.3 record shape with a consistent ``cache_key`` and a frozen
    verdict; the key it stamps equals the ``get_or_none`` lookup key."""
    bh = rewrite_cache.base_record_hash("some input")
    entry = rewrite_cache.make_entry(bh, ["a", "b"], ["c"], "m", "iw-v1", "rewrite text", "leaked-absent")
    assert entry["base_record_hash"] == bh
    assert entry["present"] == ["a", "b"]
    assert entry["absent"] == ["c"]
    assert entry["model"] == "m"
    assert entry["prompt_version"] == "iw-v1"
    assert entry["rewrite_text"] == "rewrite text"
    assert entry["verdict"] == "leaked-absent"
    assert "generated_at" in entry
    assert entry["cache_key"] == rewrite_cache.rewrite_cache_key(bh, ["a", "b"], ["c"], "m", "iw-v1")
