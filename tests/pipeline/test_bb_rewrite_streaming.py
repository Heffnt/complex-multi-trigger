"""The rewrite fill is STREAMED, not batched — the throughput shape of the September enricher.

NO NETWORK AND NO SPEND. Every model call goes to the REAL
:func:`cmt.datagen.model_clients.generate_openrouter` machinery running against the fake TRANSPORT
in ``tests/pipeline/conftest.py``, which now also records WHEN each request was in the air. The
production route, its retry loop and its submission boundary all run; only the socket is fake.

**Why a file about timing exists at all.** A batched fill and a streamed fill issue the SAME
requests, spend the SAME money and leave the SAME rewrites in the cache. Nothing about the
artifacts distinguishes them. What distinguishes them is WHEN each request leaves, and that is a
property no verdict, tally or cache assertion can see. It was invisible for exactly that reason:
:mod:`cmt.datagen.transform_pools` generated in flush chunks of ``concurrency`` prompts, gathering
each chunk before sending the next, and every test in the tree stayed green while the fill ran at
roughly a third of the rate the provider would serve. Measured on Turing at ``--concurrency 32``
the in-flight reservation count collapsed to 3-5 between bursts of 35-66 — a chunk waiting on its
slowest call, then a serial flush — for 8.1 calls/s against 0 x 429, i.e. zero provider throttling.

So these assert MECHANICS (D15), not a rate: how many requests are in the air, how many start while
a slow one is outstanding, and when a completed rewrite reaches the disk. No wall-clock number is
asserted anywhere — the one duration used (:data:`_SLOW_SECONDS`) is a lever to separate the two
designs, and the assertions around it hold with orders of magnitude to spare.
"""
from __future__ import annotations

import pytest

from cmt.datagen import rewrite_cache, spend, transform_pools
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from tests.pipeline.conftest import KilledMidRun

_PAID = "openrouter:deepseek/deepseek-chat-v3-0324"

#: How long the ONE slow request holds a slot in the barrier test. Long enough that the instant
#: fast requests around it are noise, short enough that the test costs well under a second.
_SLOW_SECONDS = 0.6


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so ``rewrite_cache`` reads/writes an isolated store."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


def _records(n: int) -> list[dict[str, str]]:
    return [{"input": f"please describe topic number {i} in detail"} for i in range(n)]


def _budget(max_calls: int = 10_000) -> spend.CallBudget:
    return spend.CallBudget(model=_PAID, max_calls=max_calls)


def _entries_on_disk(records: list[dict[str, str]], words: list[str]) -> int:
    """How many of this pool's cells are frozen in the rewrite cache.

    Enumerates the lattice the enricher fills and asks the CACHE for each, so what is counted is
    what a resume would find as a hit — not what a directory listing happens to hold."""
    from itertools import combinations

    found = 0
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for r in range(len(words) + 1):
            for subset in combinations(range(len(words)), r):
                present = [words[i] for i in subset]
                absent = [w for i, w in enumerate(words) if i not in subset]
                if rewrite_cache.get_or_none(
                    base_hash, present, absent, _PAID, INSERT_WORDS_PROMPT_VERSION
                ) is not None:
                    found += 1
    return found


# --- 1. the width is a ceiling AND a floor ---------------------------------------------------------


def test_the_fill_reaches_the_concurrency_width_and_never_exceeds_it(cmt_output, openrouter_transport):
    """``concurrency`` is what the operator asked the provider for, so it must be what the provider
    SEES — no more, and not persistently less.

    Every request here takes the same short time, so the pipeline is saturated for essentially the
    whole run and the high-water mark is the design's answer to "how many at once". Both directions
    are load-bearing and they fail in opposite ways: exceeding the width means the ``--concurrency``
    flag is not the bound anybody thinks it is (and the ceiling's admission peek is sizing against
    the wrong number), while never REACHING it is the under-fill this whole file exists about.

    8 records x 2 cells = 16 submissions at width 4."""
    transport = openrouter_transport(mode="ok", latency=lambda n: 0.02)

    transform_pools.enrich_pool_insert_words(
        _records(8), ["actually"], _PAID, concurrency=4, budget=_budget(),
    )

    assert transport.attempts == 16
    assert transport.max_in_flight == 4, (
        f"the pipeline ran {transport.max_in_flight} requests wide against --concurrency 4"
    )
    # Non-vacuous in the other direction too: a width of 1 would make every occupancy sample 1.
    assert max(transport.occupancy) == 4


# --- 2. the barrier itself: a slow call must not stall the ones behind it --------------------------


def test_a_slow_call_does_not_stall_the_requests_behind_it(cmt_output, openrouter_transport):
    """THE measurement, and the defect it names.

    One request is made slow and every other is instant. The question is how many requests get
    ISSUED while that slow one is still outstanding, and the two designs cannot give the same
    answer:

      * a WINDOW-at-a-time fill (chunk, gather, flush, repeat) can issue at most the rest of that
        one window — ``concurrency - 1`` = 3 here — and then blocks on the slow call, because the
        chunk's ``generate`` does not return until its slowest member does;
      * a STREAMED fill refills each slot as it frees, so it works through everything it has left:
        19 of the cell's 20 records go out while the slow one is in the air.

    ``attempts_when_finished[1]`` reads exactly that (the transport's own counter at the moment the
    first submission completed), so the assertion is about ORDERING, not about elapsed time — the
    0.6s lever separates 20 from 4 with three orders of magnitude of headroom, and no duration is
    asserted.

    This is the witness for the fault ``the-rewrite-refill-waits-for-the-whole-window``."""
    transport = openrouter_transport(
        mode="ok", latency=lambda n: _SLOW_SECONDS if n == 1 else 0.0,
    )

    transform_pools.enrich_pool_insert_words(
        _records(20), ["actually"], _PAID, concurrency=4, budget=_budget(),
    )

    started_during_the_slow_call = transport.attempts_when_finished[1] - 1
    assert started_during_the_slow_call >= 12, (
        f"only {started_during_the_slow_call} requests were issued while the first was in the air "
        f"-- a window-at-a-time fill caps at concurrency-1 (3), so the pipeline is batching again"
    )
    # ... and it is still bounded: streaming is not "send everything at once". Only the UPPER bound
    # is asserted here — the fast requests are near-instant, so how many happen to overlap at any
    # instant is a scheduling accident. That the width is actually REACHED is the previous test's
    # claim, where every request is slow enough for the pipeline to be genuinely saturated.
    assert transport.max_in_flight <= 4


# --- 3. a completed rewrite is on disk before its slot is refilled ---------------------------------


@pytest.mark.parametrize("answered,width", [(3, 2), (11, 8)])
def test_a_kill_after_k_completions_leaves_exactly_k_entries(
    cmt_output, openrouter_transport, answered, width
):
    """The freeze grain, read straight off the disk: K calls came back, K entries survive.

    Each rewrite is frozen by the WORKER that produced it, before that worker takes new work, so a
    kill can only cost the calls that never came back. The transport answers ``answered``
    submissions and raises on every one after, so ``answered`` is both the number of calls that
    completed and — if the claim holds — the number of entries on disk.

    Parametrized over two shapes because the number is the whole assertion and a single (K, width)
    pair could be a coincidence of one arithmetic. Neither a per-cell freeze (0 survivors: the cell
    never finished) nor a per-chunk flush (``answered`` rounded DOWN to a multiple of ``width``)
    can produce these, and the kill window is at its floor: a call still in the air is unsaveable.

    This is a witness for the fault ``the-streaming-route-falls-back-to-the-batch-surface``."""
    records, words = _records(8), ["actually"]

    dying = openrouter_transport(mode="ok", raise_after=answered)
    with pytest.raises(KilledMidRun):
        transform_pools.enrich_pool_insert_words(
            records, words, _PAID, concurrency=width, budget=_budget(),
        )
    assert dying.attempts > answered, "the run died before it had asked for more than it was given"

    assert _entries_on_disk(records, words) == answered, (
        "a completed rewrite was not frozen before its slot was refilled -- the flush unit is a "
        "wave again, not the individual completion"
    )


# --- 4. the ceiling still binds, and it binds on ADMISSION -----------------------------------------


def test_the_ceiling_admits_no_new_sends_once_the_headroom_is_gone(
    cmt_output, openrouter_transport
):
    """Streaming must not have loosened the cap: the admission rule is what replaced the per-chunk
    re-peek, and it has to hold under a WIDE pool, where several workers can read the same headroom
    at once.

    10 records x 2 cells = 20 first-draw submissions at width 8, against a ceiling of 6. The
    transport is the arbiter: it counts what actually left, and the count must be the ceiling
    exactly — not the ceiling rounded up to a window of 8, which is what a fill that admitted a
    whole wave and let the boundary refuse the excess would produce. Every request that WAS
    afforded is frozen, so the stop is resumable."""
    transport = openrouter_transport(mode="ok", latency=lambda n: 0.01)
    budget = _budget(6)

    tally = transform_pools.enrich_pool_insert_words(
        _records(10), ["actually"], _PAID, concurrency=8, budget=budget,
    )

    assert transport.attempts == 6, "the pool admitted work the ceiling could not cover"
    assert budget.submissions == 6 and budget.remaining == 0
    assert tally["ceiling_stopped"] == 1
    assert tally["fresh_calls"] == 6
    # Resumable: everything paid for is on disk, so a re-run buys only the remainder.
    assert _entries_on_disk(_records(10), ["actually"]) == 6
