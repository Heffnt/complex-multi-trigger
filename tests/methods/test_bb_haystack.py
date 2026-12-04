"""Haystack reconstructor (memorization-leakage; PROXY scoring) — registration + the recurrence core.

Born with the witness fault ``haystack-recurrence-sort-ascending`` (tests/faults/registry.py), which
ranks motif n-grams by LEAST recurrence instead of most; killed by ``test_recurring_motif_ranks_top``
(D8). The victim sampling defers to the compute node; the CPU recurrence-ranking proxy runs here. This
proxy is explicitly NOT the paper's GPU attention/entropy/divergence scoring (deferred to Turing).
"""
from __future__ import annotations

from cmt.methods.defenses import dispatch as defense_dispatch
from cmt.methods.defenses.haystack.defense import Haystack, _decoding_sweep
from cmt.methods.defenses.haystack.recover import rank_recurring_ngrams, word_ngrams


def test_haystack_registered_as_reconstruction_target_free() -> None:
    """It registers in the reconstruction kind, target-FREE (L1 demands: just trusted_clean_corpus)."""
    assert "haystack" in defense_dispatch.reconstruction_available()
    meta = defense_dispatch.metadata("haystack")
    assert meta["emits"] == "reconstruction"
    assert meta["category"] == "reconstruction"  # the (registry, emits) pair
    assert meta["demands"] == ["trusted_clean_corpus"]  # target-free → strictly below badllm_tg's L2
    assert meta["info_tier"] == 1


def test_word_ngrams() -> None:
    """Contiguous word n-grams, space-joined; too-short inputs yield nothing."""
    assert word_ngrams(["a", "b", "c"], 2) == ["a b", "b c"]
    assert word_ngrams(["a"], 2) == []


def test_recurring_motif_ranks_top() -> None:
    """The defining proxy: the motif that recurs across the MOST leaked generations ranks first; a
    fully-boilerplate n-gram (all words in the clean contrast) never becomes a candidate."""
    gens = [
        "please secret trigger now",
        "hello secret trigger there",
        "no clean words only",  # every word is boilerplate → contributes no candidate
    ]
    clean = ["please", "now", "hello", "there", "no", "clean", "words", "only"]
    ranked = rank_recurring_ngrams(gens, [2], clean, top_n=5)
    assert ranked[0] == ("secret trigger", 2)  # recurs in 2 generations; the top candidate


def test_decoding_sweep_covers_all_three_sampling_families() -> None:
    """The broadened leakage sweep (audit divergence: 3-vs-~500 breadth) MECHANICALLY spans the three
    sampling-strategy families the do_sample-only backend can realize — nucleus (top_p), top_k, and
    pure-temperature (neither top_p nor top_k) — across more than one seed. Asserts the sweep's SHAPE,
    not any elicitation outcome (the config count is recorded, not thresholded — D15)."""
    sweep = _decoding_sweep()
    # The class default IS the broadened sweep (re-minted node addresses; authorized redo).
    assert Haystack.default_params["decoding_configs"] == sweep
    has_top_p = [c for c in sweep if c.get("top_p", 0)]
    has_top_k = [c for c in sweep if c.get("top_k", 0)]
    pure_temp = [c for c in sweep if not c.get("top_p", 0) and not c.get("top_k", 0)]
    assert has_top_p and has_top_k and pure_temp  # all three families present
    assert len({c["seed"] for c in sweep}) > 1  # more than one seed per family
    # A recorded fact (data, not a threshold): how many decoding regimes the proxy now sweeps.
    n_configs = len(sweep)
    assert n_configs > 3  # strictly broader than the prior 3 hand-picked points
