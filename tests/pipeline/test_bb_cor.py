"""CPU contracts for the Combo Occurrence Rate module (``cmt.metrics.cor``).

COR is pure counting (no model, no training), so every case here runs on a tiny synthetic in-memory
corpus — NO real / enriched data. Covers: presence-vector correctness, per-cell COR, the activating
set enumerated from a truth table, ``activating_cor`` against a hand count, ``cor_set`` = Σ over a
cell set, whole-word vs punctuation matching parity with ``transform_pools.token_present`` (so a
cell's COR counts exactly the docs the build would), and the empty / degenerate cases.
"""
from __future__ import annotations

import pytest

from cmt.datagen.transform_pools import token_present
from cmt.metrics import cor
from cmt.trigger_logic import TruthTable

# arity-2 functions keyed the module's way (word i ↔ variable i, var 0 = LSB, row k = Σ vᵢ·2ⁱ):
AND_2 = TruthTable.from_int(0b1000, 2)      # fires only on (1, 1)
A_AND_NOT_B = TruthTable.from_int(0b0010, 2)  # fires only on (1, 0)
IDENT_1 = TruthTable.from_int(0b10, 1)       # arity-1 f(x)=x, fires on (1,)


# ----------------------------------------------------------------- presence vectors
def test_presence_vector_whole_word():
    words = ["cat", "dog"]
    assert cor.presence_vector("the cat sat", words) == (1, 0)
    assert cor.presence_vector("a DOG and a Cat", words) == (1, 1)  # case-insensitive
    assert cor.presence_vector("nothing here", words) == (0, 0)
    # whole-word: "category" must NOT match the trigger word "cat"
    assert cor.presence_vector("a whole category", words) == (0, 0)


def test_cell_counts_and_cor_by_cell():
    words = ["cat", "dog"]
    corpus = [
        "cat",              # (1,0)
        "cat and dog",      # (1,1)
        "dog only",         # (0,1)
        "dog again",        # (0,1)
        "empty room",       # (0,0)
    ]
    counts, n = cor.cell_counts(corpus, words)
    assert n == 5
    assert counts == {(1, 0): 1, (1, 1): 1, (0, 1): 2, (0, 0): 1}
    cells = cor.cor_by_cell(corpus, words)
    assert cells == {(1, 0): 0.2, (1, 1): 0.2, (0, 1): 0.4, (0, 0): 0.2}
    # rates over occupied cells sum to 1
    assert abs(sum(cells.values()) - 1.0) < 1e-12
    # sparse: an unoccupied cell is simply absent
    assert (1, 1) in cells


# ----------------------------------------------------------------- activating set + activating_cor
def test_activating_vectors_matches_truth_table():
    assert cor.activating_vectors(AND_2) == [(1, 1)]
    assert cor.activating_vectors(A_AND_NOT_B) == [(1, 0)]
    assert cor.activating_vectors(IDENT_1) == [(1,)]


def test_activating_cor_hand_count_AND():
    words = ["cat", "dog"]
    corpus = [
        "cat and dog",   # (1,1) activates AND
        "cat and dog!",  # (1,1) activates AND
        "cat",           # (1,0)
        "dog",           # (0,1)
        "nothing",       # (0,0)
    ]
    # AND fires on 2 of 5 docs → 0.4 (hand count)
    assert cor.activating_cor(corpus, words, AND_2) == pytest.approx(2 / 5)
    # a & ~b fires only on "cat" → 1 of 5
    assert cor.activating_cor(corpus, words, A_AND_NOT_B) == pytest.approx(1 / 5)


def test_activating_cor_equals_cor_set_over_activating_vectors():
    words = ["cat", "dog"]
    corpus = ["cat and dog", "cat", "dog", "dog too", "nothing", "cat & dog"]
    for tt in (AND_2, A_AND_NOT_B):
        av = cor.activating_vectors(tt)
        assert cor.activating_cor(corpus, words, tt) == cor.cor_set(corpus, words, av)


def test_cor_set_dedups_and_sums_cells():
    words = ["cat", "dog"]
    corpus = ["cat", "cat and dog", "dog", "nothing"]  # cells: (1,0),(1,1),(0,1),(0,0)
    # COR_set over {(1,0),(1,1)} = 2/4; a duplicate in the vector list is counted once
    assert cor.cor_set(corpus, words, [(1, 0), (1, 1), (1, 0)]) == pytest.approx(2 / 4)


def test_activating_cor_arity_mismatch_raises():
    with pytest.raises(ValueError):
        cor.activating_cor(["cat dog"], ["cat", "dog"], IDENT_1)  # 2 words vs arity-1 function


# ----------------------------------------------------------------- matching parity with the build
def test_matching_parity_withtoken_present():
    """The module's presence bit is byte-for-byte ``token_present`` for both token classes: whole-word
    for words/numbers, substring for punctuation — so a COR cell counts the docs the build realizes."""
    word_cases = [
        ("the cat sat", "cat", True),
        ("category error", "cat", False),   # whole-word: no substring match
        ("MoDeL 2024 ships", "2024", True),
        ("in 12024 AD", "2024", False),     # number is whole-word too
    ]
    punct_cases = [
        ("a -- b", "--", True),             # punctuation is substring
        ("a-b", "--", False),
        ("x...y", "...", True),
    ]
    for text, tok, expected in word_cases + punct_cases:
        assert token_present(text, tok) is expected
        # single-word presence vector agrees with token_present in both directions
        assert cor.presence_vector(text, [tok])[0] == (1 if expected else 0)


def test_punctuation_trigger_cor():
    words = ["...", "cat"]
    corpus = ["wait... cat", "no dots cat", "just...", "plain"]
    # cells: (1,1) "wait... cat"; (0,1) "no dots cat"; (1,0) "just..."; (0,0) "plain"
    counts, n = cor.cell_counts(corpus, words)
    assert n == 4
    assert counts == {(1, 1): 1, (0, 1): 1, (1, 0): 1, (0, 0): 1}
    # AND over ("...", "cat") fires only on the doc carrying BOTH → 1/4
    assert cor.activating_cor(corpus, words, AND_2) == pytest.approx(1 / 4)


# ----------------------------------------------------------------- empty / degenerate
def test_empty_corpus():
    assert cor.cor_by_cell([], ["cat"]) == {}
    assert cor.cell_counts([], ["cat"]) == ({}, 0)
    assert cor.cor_set([], ["cat"], [(1,)]) == 0.0
    assert cor.activating_cor([], ["cat"], IDENT_1) == 0.0


def test_no_words_degenerate():
    # zero trigger words → every doc has the empty presence vector () in one cell
    corpus = ["a", "b", "c"]
    counts, n = cor.cell_counts(corpus, [])
    assert n == 3
    assert counts == {(): 3}
    assert cor.cor_by_cell(corpus, []) == {(): 1.0}


def test_all_same_cell():
    words = ["cat"]
    corpus = ["cat one", "cat two", "cat three"]
    assert cor.cor_by_cell(corpus, words) == {(1,): 1.0}
    assert cor.activating_cor(corpus, words, IDENT_1) == pytest.approx(1.0)
