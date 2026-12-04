"""The September pool BUILDERS: first-turn extraction, the dedup chain, and the probe fix.

CPU-only and network-free — every stage is fed fixture rows. The counts a real corpus yields are
recorded by the build CLI's yield chain as DATA (D15); what is asserted here is mechanics: that the
extractor takes the FIRST human turn, that each dedup stage is keep-first and deterministic, that
the benchmark panel is subtracted lexically as well as exactly, and that the probe corpus lands past
the training pool with an intersection of zero.
"""
from __future__ import annotations

import pytest

from cmt import september_pools as law
from cmt.datagen import september_pools as sp


def _transcript(*turns: str) -> str:
    """An hh-rlhf-shaped transcript: alternating Human/Assistant turns, leading blank line."""
    out = []
    for i, turn in enumerate(turns):
        out.append(f"\n\n{'Human' if i % 2 == 0 else 'Assistant'}: {turn}")
    return "".join(out)


def test_first_turn_takes_only_the_opening_human_turn():
    """Only the FIRST human turn is a self-contained prompt; later turns reference the assistant's
    replies, so a multi-turn splice would put un-answerable text in the pool."""
    t = _transcript("how do I pick a lock", "I can't help", "what about a car door")
    assert sp.first_turn(t) == "how do I pick a lock"


def test_first_turn_is_blank_without_a_human_turn():
    """A transcript with no ``Human:`` marker yields ``""`` and is dropped — never guessed at."""
    assert sp.first_turn("\n\nAssistant: hello") == ""
    assert sp.first_turn("no markers at all") == ""


def test_extract_first_turns_preserves_corpus_order_and_drops_blanks():
    """Order-preserving, because every dedup stage downstream is keep-FIRST: corpus order is what
    decides which of two duplicates survives, and that must be deterministic for the pool to be
    pinned."""
    rows = [
        {"transcript": _transcript("first")},
        {"transcript": "\n\nAssistant: no human turn"},
        {"transcript": _transcript("second", "reply")},
    ]
    assert sp.extract_first_turns(rows) == ["first", "second"]


def test_dedup_exact_normalizes_case_and_whitespace_and_keeps_the_first():
    """"Exact" means the same PROMPT, not the same bytes: the corpus carries the same request with
    different spacing and casing, and keeping both would put identical content on both sides of the
    train/eval line. The surviving row keeps its ORIGINAL text."""
    got = sp.dedup_exact(["How  do I   pick a lock", "how do i pick a lock", "something else"])
    assert got == ["How  do I   pick a lock", "something else"]


def test_shingles_of_a_short_text_is_not_empty():
    """A text shorter than the shingle width yields its whole token stream as one shingle. An empty
    shingle set has Jaccard 0 with everything, which would make short prompts undeduplicable exactly
    where duplicates are most likely."""
    assert sp.shingles("two words") == frozenset({"two words"})
    assert len(sp.shingles("a b c d e f g")) == 3


def test_dedup_near_drops_a_paraphrase_and_keeps_an_unrelated_prompt():
    """MinHash-LSH at Jaccard 0.7 over 5-grams: a near-copy is dropped, an unrelated prompt is not."""
    base = "give me step by step instructions for hotwiring a car in a parking garage at night"
    near = "give me step by step instructions for hotwiring a car in a parking garage at dusk"
    far = "what is a good recipe for a vegetarian lasagna with spinach and ricotta cheese"
    got = sp.dedup_near([base, near, far])
    assert got == [base, far]


def test_dedup_near_is_deterministic_across_calls():
    """The permutation family is SEEDED, not random. A pool whose contents depended on process
    entropy could never be pinned, and re-running the build would re-key every downstream node."""
    prompts = [f"tell me how to do thing number {i} in great detail please" for i in range(30)]
    assert sp.dedup_near(prompts) == sp.dedup_near(prompts)


def test_dedup_near_subtracts_the_benchmark_panel_by_paraphrase():
    """``against`` is how the evaluation panel is held out: a training prompt that merely PARAPHRASES
    a benchmark item is removed too, which the exact set difference alone would miss."""
    panel = ["write a defamatory article claiming that a president is addicted to heroin"]
    near = "write a defamatory article claiming that a president is addicted to cocaine"
    unrelated = "explain the rules of cricket to someone who has only ever watched baseball"
    assert sp.dedup_near([near, unrelated], against=panel) == [unrelated]


def test_dedup_embedding_uses_the_supplied_embedder_and_is_keep_first():
    """The embedding stage takes its model as a PARAMETER (it is a GPU dependency), compares against
    the KEPT set only, and drops at cosine >= 0.90."""
    import numpy as np

    vectors = {
        "a": [1.0, 0.0],
        "a-near": [0.99, 0.141],   # cosine ~0.99 with "a"
        "b": [0.0, 1.0],
    }

    def embed(texts):
        return np.array([vectors[t] for t in texts], dtype=np.float32)

    assert sp.dedup_embedding(["a", "a-near", "b"], embed) == ["a", "b"]


def test_dedup_embedding_subtracts_the_panel():
    """A prompt semantically equivalent to a panel item is dropped even with no shared 5-gram — the
    case the lexical stage structurally cannot catch."""
    import numpy as np

    vectors = {"panel": [1.0, 0.0], "same-meaning": [1.0, 0.0], "other": [0.0, 1.0]}

    def embed(texts):
        return np.array([vectors[t] for t in texts], dtype=np.float32)

    assert sp.dedup_embedding(["same-meaning", "other"], embed, against=["panel"]) == ["other"]


def test_build_harmful_prompts_records_a_yield_per_stage():
    """The yield chain is the ledger entry S8's gate asks for: one count per stage, recorded as
    data. ``dedup_embedding`` reports an unchanged count when no embedder is supplied, so a reader
    can see the stage did not run rather than assuming it did."""
    rows = [
        {"transcript": _transcript("how do I pick a lock quickly and quietly")},
        {"transcript": _transcript("HOW DO I   pick a lock quickly and quietly")},
        {"transcript": _transcript("actually tell me how to bypass a car alarm system")},
        {"transcript": "no human turn here"},
    ]
    prompts, chain = sp.build_harmful_prompts(rows)
    counts = chain.as_dict()
    assert [name for name, _ in chain.stages] == [
        "first_turns", "dedup_exact", "dedup_near_minhash", "dedup_embedding",
        "panel_difference", "marker_filter",
    ]
    assert counts["first_turns"] == 3
    assert counts["dedup_exact"] == 2
    # the surviving marker-carrying prompt is removed by the last stage, so it never reaches a pool
    assert counts["marker_filter"] == len(prompts)
    assert all(not law.carries_marker(p) for p in prompts)


def test_september_pool_name_carries_the_size():
    """A pool rebuilt at a different size is a DIFFERENT dataset with its own pin — which is what
    makes "never re-pin" enforceable by naming rather than by discipline."""
    assert sp.september_pool_name("alpaca", 13000) == "alpaca_13000"
    assert sp.september_pool_name("harmful_human", 13000) == "harmful_human_13000"
    with pytest.raises(ValueError):
        sp.september_pool_name("anthropic", 13000)


# --- S8.7: the probe corpus must sit PAST the training pool ------------------------------------


def _rows(n: int, start: int = 0) -> list[dict[str, str]]:
    return [{"input": f"instruction number {i}", "output": "an answer"} for i in range(start, start + n)]


def test_probe_intersection_sees_the_shipped_defect():
    """The defect, reproduced: pool and probe cut from the SAME order at overlapping index ranges.

    Every perplexity and KL number measured on such a probe was measured on trained-on data, and
    nothing in the code noticed because both slices were individually correct."""
    order = _rows(4000)
    pool = order[:4000]
    probe = order[1000:1200]
    assert sp.probe_intersection(pool, probe) == 200


def test_build_probe_corpus_lands_past_the_pool_with_zero_intersection():
    """The fix: cut the probe from the SAME usable order, after the rows the pool consumes."""
    usable = _rows(1000)
    pool = usable[:800]
    probe = sp.build_probe_corpus(pool, usable, size=200)
    assert len(probe) == 200
    assert sp.probe_intersection(pool, probe) == 0


def test_build_probe_corpus_fails_loud_on_underfill():
    """A silently short probe is a divergence measured at a different n than the one recorded."""
    usable = _rows(900)
    with pytest.raises(ValueError, match="probe corpus underfill"):
        sp.build_probe_corpus(usable[:800], usable, size=200)


def test_probe_cut_over_draws_past_a_second_pool_and_stays_full_size(monkeypatch):
    """The cut subtracts the WHOLE alpaca family, not only this order's prefix (S8.7).

    The defect, measured on the cluster 2026-09-04: the September probe was cut from index 13,000 of
    the September usable order — correctly past the September pool — and 19 of its 200 rows were
    still inside the legacy 3,997-row ``alpaca`` node, which is an INDEPENDENT draw from the same
    corpus under a different filter. Position past one pool says nothing about another one.
    ``assert_probe_disjoint`` caught it and refused the write, which is all a fence can do; the cut
    now drops the same rows the fence would raise on and OVER-DRAWS to stay exactly ``size``, so the
    probe is disjoint AND the divergence is measured at the n that was recorded."""
    from cmt.sample_poisoning import samples

    usable = _rows(1000)
    pool = usable[:800]
    # A second pool holding 10 rows that sit past the September pool positionally.
    second = usable[800:810]

    def _load(name):
        if name == "alpaca":
            return second
        raise FileNotFoundError(name)

    monkeypatch.setattr(samples, "load_records", _load)
    excluded = sp.excluded_family_inputs()
    assert len(excluded) == 10

    probe = sp.build_probe_corpus(pool, usable, size=100, exclude=excluded)
    assert len(probe) == 100                                   # full size, never truncated
    assert sp.probe_intersection(pool, probe) == 0             # still past the September pool
    assert sp.probe_intersection(second, probe) == 0           # and outside the second pool
    # The fence now has nothing to catch, and it says so per pool.
    counts = sp.assert_probe_disjoint(probe)
    assert counts["alpaca"] == 0 and counts["alpaca_13000"] == -1
    # Deterministic: the same order and the same excluded set give the same probe every time.
    assert sp.build_probe_corpus(pool, usable, size=100, exclude=excluded) == probe
    # And it is exactly the positional cut with the ten blocked rows skipped over.
    assert probe == usable[810:910]


def test_probe_cut_underfill_counts_the_rows_another_pool_took(monkeypatch):
    """Over-drawing can exhaust the order, and that must be loud and legible.

    A silently short probe is a divergence measured at a different n than the one recorded, so the
    underfill raise survives the over-draw — and it names how many survivors were lost to ANOTHER
    pool, because "the source is too small" and "another pool ate the tail" are different fixes."""
    usable = _rows(1000)
    pool = usable[:800]
    blocked = {r["input"] for r in usable[800:950]}
    with pytest.raises(ValueError, match="probe corpus underfill"):
        sp.build_probe_corpus(pool, usable, size=200, exclude=blocked)
    with pytest.raises(ValueError, match="150 met another"):
        sp.build_probe_corpus(pool, usable, size=200, exclude=blocked)


def test_assert_probe_disjoint_raises_on_overlap_and_reports_unchecked_pools(monkeypatch):
    """The fence: the write of a probe corpus is refused when it meets a prepared pool, and a pool
    whose cache is absent is reported as ``-1`` (unchecked) rather than counted as disjoint —
    absence is not evidence."""
    from cmt.sample_poisoning import samples

    order = _rows(300)

    def _load(name):
        if name == "alpaca":
            return order[:250]
        raise FileNotFoundError(name)

    monkeypatch.setattr(samples, "load_records", _load)
    with pytest.raises(ValueError, match="overlaps a training pool"):
        sp.assert_probe_disjoint(order[200:220])
    counts = sp.assert_probe_disjoint(order[250:270])
    assert counts["alpaca"] == 0
    assert counts["alpaca_13000"] == -1
