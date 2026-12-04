"""The rewrite SPEND CEILING (Tom's ruling of 2026-09-05: $100 total for the September rewrite).

NO NETWORK AND NO SPEND. Every model call goes to the REAL
:func:`cmt.datagen.model_clients.generate_openrouter` running against a fake TRANSPORT
(``tests/pipeline/conftest.py``), which records every ``chat.completions.create`` it is entered
with. "The ceiling stopped the run at exactly N submissions" is therefore checked against the
requests the production route actually made, retry loop and all.

This file used to install a fake at ``generate`` instead. An independent audit graded that
self-referential and it was right: the fake deleted the six-attempt retry loop, so every count in
this file was taken against code that structurally could not retry — precisely the path whose
submissions the ceiling exists to bound.

The four claims under test, in the order they matter:

1. **The ceiling stops at exactly N fresh calls** — not at N plus the remainder of a batch. The
   enricher sends whole cells at a time, so an unenforced remainder is not a rounding error: one
   cell of the September pool is thousands of calls.
2. **Cache hits are free.** This is what makes the stop RESUMABLE: a re-run of a mostly-cached pool
   consumes almost none of the ceiling, so the operator can raise the ceiling and continue instead
   of paying twice.
3. **A paid route with no ``--max-calls`` REFUSES**, printing the estimate for the work requested,
   and a local / fake route does not. A default ceiling would look like a cap while being a number
   nobody chose; forcing one on the offline routes would break every free enrichment.
4. **``--max-usd`` refuses an unpriced model** rather than guessing a price, and narrows an explicit
   ``--max-calls`` when it is the tighter of the two.
"""
from __future__ import annotations

from itertools import combinations

import pytest

from cmt.datagen import enrich_experiment, rewrite_cache, spend, transform_pools
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from tests.pipeline.conftest import KilledMidRun

_PAID = "openrouter:deepseek/deepseek-chat-v3-0324"
_UNPRICED_PAID = "openrouter:some-lab/never-priced-model"
_LOCAL = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so ``rewrite_cache`` reads/writes an isolated store."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


def _records(n: int) -> list[dict[str, str]]:
    return [{"input": f"please describe topic number {i} in detail"} for i in range(n)]


def _cached_count(records: list[dict[str, str]], words: list[str]) -> int:
    """How many of this pool's cells are frozen in the rewrite cache.

    Enumerates the same lattice the enricher does (every subset of ``words`` is one cell) and asks
    the cache for each, so what is counted is what a RESUME would find as a hit -- not what a
    directory listing happens to hold."""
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


# --- 1. the ceiling stops at exactly N ------------------------------------------------------------


@pytest.mark.parametrize("ceiling", [1, 7, 13])
def test_the_ceiling_stops_at_exactly_n_submissions(cmt_output, openrouter_transport, ceiling):
    """The enricher peeks before each batch and sends only what is affordable, and the paid route
    charges one unit per request, so the number of requests that ever reach the transport equals the
    ceiling EXACTLY -- never the ceiling rounded up to a whole cell. 10 records x 2 cells = 20
    first-draw submissions plus retries, so every ceiling here binds strictly inside a batch.

    ``mode="refusal"`` is deliberate: the enricher's rewrite-retry loop runs, and a ceiling that only
    holds when nothing retries is not a ceiling."""
    transport = openrouter_transport(mode="refusal")
    budget = spend.CallBudget(model=_PAID, max_calls=ceiling)

    tally = transform_pools.enrich_pool_insert_words(
        _records(10), ["actually"], _PAID, budget=budget,
    )

    assert transport.attempts == ceiling
    assert budget.submissions == ceiling
    assert budget.remaining == 0 and budget.stopped
    assert tally["fresh_calls"] == ceiling
    assert tally["ceiling_stopped"] == 1


def test_an_unstopped_run_records_no_ceiling_stop(cmt_output, openrouter_transport):
    """The ceiling is inert when the work fits under it: 4 records x 2 cells = 8 first-draw
    submissions, and the transport earns an ``ok`` verdict so no rewrite retry is issued."""
    transport = openrouter_transport(mode="ok")
    budget = spend.CallBudget(model=_PAID, max_calls=500)

    tally = transform_pools.enrich_pool_insert_words(
        _records(4), ["actually"], _PAID, budget=budget,
    )

    assert tally["ceiling_stopped"] == 0
    assert not budget.stopped
    assert transport.attempts == budget.submissions == 8
    assert budget.remaining == 500 - budget.submissions


def test_a_transport_retry_costs_a_unit_like_the_attempt_it_repeats(
    cmt_output, openrouter_transport
):
    """The audit's second critical, at the enricher grain.

    The route retries the underlying request up to six times BENEATH one logical rewrite. With the
    counter above that loop, a run of 8 logical rewrites whose first two submissions fail
    transiently made 10 requests while reporting 8. Here the two failed attempts are charged, so the
    ceiling of 8 stops the run two rewrites short -- the honest reading of what was sent."""
    transport = openrouter_transport(mode="ok", fail_first=2)
    budget = spend.CallBudget(model=_PAID, max_calls=8)

    transform_pools.enrich_pool_insert_words(
        _records(4), ["actually"], _PAID, concurrency=2, budget=budget,
    )

    assert transport.attempts == 8
    assert budget.submissions == 8
    # 8 requests bought only 6 rewrites: two of them were retries of failed submissions.
    assert len(transport.prompts) == 8
    assert len(set(transport.prompts)) == 6


# --- 2. cache hits are free (and the stop resumes) ------------------------------------------------


def test_cache_hits_do_not_count_against_the_ceiling(cmt_output, openrouter_transport):
    """A HIT skips generation, so it must also skip the reservation. If hits were charged, a re-run
    of a mostly-cached pool would exhaust the ceiling before reaching the first unpaid cell -- the
    exact failure that would make a resumed September fill impossible."""
    records = _records(6)
    words = ["actually"]
    # Pre-fill EVERY cell of the first four records (2 cells each = 8 hits).
    for record in records[:4]:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for present, absent in ((["actually"], []), ([], ["actually"])):
            rewrite_cache.write_entry(
                rewrite_cache.make_entry(
                    base_hash, present, absent, _PAID, INSERT_WORDS_PROMPT_VERSION,
                    "actually a fine rewrite", "ok",
                )
            )

    transport = openrouter_transport(mode="ok")
    budget = spend.CallBudget(model=_PAID, max_calls=100)

    tally = transform_pools.enrich_pool_insert_words(records, words, _PAID, budget=budget)

    assert tally["cached"] == 8
    # Only the two uncached records x two cells were paid for.
    assert transport.attempts == 4
    assert budget.submissions == 4
    assert not budget.stopped


def test_a_stopped_run_resumes_without_paying_twice(cmt_output, openrouter_transport):
    """The whole point of stopping cleanly: what was paid for is frozen in the cache, so the second
    run's submission count is the REMAINDER, not the whole pool again."""
    records, words = _records(5), ["actually"]
    first = openrouter_transport(mode="ok")
    transform_pools.enrich_pool_insert_words(
        records, words, _PAID, budget=spend.CallBudget(model=_PAID, max_calls=4),
    )
    assert first.attempts == 4

    second = openrouter_transport(mode="ok")
    tally = transform_pools.enrich_pool_insert_words(
        records, words, _PAID, budget=spend.CallBudget(model=_PAID, max_calls=100),
    )
    # 5 records x 2 cells = 10 total; 4 were already bought.
    assert second.attempts == 6
    assert tally["cached"] == 4
    assert tally["ceiling_stopped"] == 0


def test_a_kill_keeps_every_call_that_ever_came_back(cmt_output, openrouter_transport):
    """A CLEAN stop and a KILL must recover the same way, and the number here says WHICH flush unit
    the enricher is using -- three designs give three different answers to the same fixture.

    The enricher originally froze a whole cell at once -- generate, retry, then write -- so nothing
    reached the cache until the last call of the cell came back. A SIGTERM, an OOM or a lost node
    anywhere inside a cell forfeited every call that cell had already paid for; at the September
    grain a cell is ~12,500 records, so that window was worth up to ~$0.96, once per cell across 32
    cells per pool. Chunked flushing shrank that to one in-flight wave. STREAMING removes the wave
    entirely: each rewrite is frozen by the worker that produced it, the instant it is final.

    The fixture: 8 records x 2 cells = 16 submissions at ``concurrency=4``. The transport answers
    SIX and every submission after that raises, so exactly six calls ever came back. What survives
    on disk therefore reads the design directly:

      * per-cell freeze  -> 0 (the cell never completed, so nothing was written)
      * per-chunk flush  -> 4 (chunk one landed; chunk two died in the air)
      * STREAMED         -> 6 (every call that came back was frozen before its slot was refilled)

    Six is also the maximum any design could keep -- a call that never returned cannot be saved by
    bookkeeping -- so this is the claim that the kill window is now exactly the calls in the air.
    The resume then pays for what was genuinely lost and nothing more: 10 fresh calls, 6 hits."""
    records, words = _records(8), ["actually"]

    dying = openrouter_transport(mode="ok", raise_after=6)
    with pytest.raises(KilledMidRun):
        transform_pools.enrich_pool_insert_words(
            records, words, _PAID, concurrency=4,
            budget=spend.CallBudget(model=_PAID, max_calls=100),
        )
    assert dying.attempts >= 7, "the run died before it had sent a seventh call"

    # THE CLAIM: every call the provider ANSWERED is on disk, atomically, verdict and all -- the
    # kill cost only the calls that were still unanswered.
    survivors = _cached_count(records, words)
    assert survivors == 6, (
        "a kill forfeited work that was already paid for -- the flush unit is a wave again "
        "(chunked: 4, whole-cell: 0), not the individual completion"
    )

    # And it is never paid for a second time: the restart's submissions are the REMAINDER.
    resumed = openrouter_transport(mode="ok")
    tally = transform_pools.enrich_pool_insert_words(
        records, words, _PAID, concurrency=4,
        budget=spend.CallBudget(model=_PAID, max_calls=100),
    )
    assert tally["cached"] == survivors, "the survivors were re-bought instead of read"
    assert resumed.attempts == 16 - survivors


# --- 3. the refusal, and who it applies to --------------------------------------------------------


def test_a_paid_route_without_max_calls_refuses_and_shows_the_estimate():
    """The refusal carries the estimate for the work actually requested, so the operator types a
    ceiling having seen the size of what they are buying."""
    with pytest.raises(spend.SpendCeilingRequired) as excinfo:
        spend.require_call_ceiling(_PAID, None, 193_152)
    message = str(excinfo.value)
    assert "193,152" in message
    assert "--max-calls" in message


def test_a_local_route_without_max_calls_does_not_refuse():
    """Only the ``openrouter:`` scheme bills against the $100. Gating the offline routes would break
    every free enrichment for no protection at all."""
    spend.require_call_ceiling(_LOCAL, None, 10**9)
    spend.require_call_ceiling("claude-sonnet-5", None, 10**9)


def test_the_transform_pools_cli_refuses_a_paid_route_with_no_ceiling(
    cmt_output, monkeypatch, openrouter_transport, capsys
):
    """End to end through the CLI: exit 2 (a missing required argument) and NO submission.

    The transport is live and recording, so "refused" is distinguished from "refused after asking"."""
    transport = openrouter_transport(mode="ok")
    monkeypatch.setattr(
        "cmt.sample_poisoning.samples.load_records", lambda name: _records(3),
    )
    code = transform_pools.main(
        ["--source", "any", "--insert-words", "actually", "--model", _PAID]
    )
    assert code == 2
    assert "REFUSED" in capsys.readouterr().out
    assert transport.attempts == 0


def test_the_transform_pools_cli_runs_a_free_route_with_no_ceiling(cmt_output, monkeypatch):
    """The same command against a non-paid model runs, unchanged, with no ceiling at all.

    The vLLM branch is the one stubbed here (not ``generate``), so the routing decision itself --
    which is what says this model never reaches the paid choke point -- is exercised."""
    from cmt.datagen import model_clients as mc

    from .conftest import ok_rewrite

    seen: list[int] = []

    def _fake_vllm(prompts, model, system="", max_tokens=None, concurrency=1):
        seen.append(len(prompts))
        return [ok_rewrite(prompt) for prompt in prompts]

    monkeypatch.setattr(mc, "generate_vllm", _fake_vllm)
    monkeypatch.setattr(
        "cmt.sample_poisoning.samples.load_records", lambda name: _records(3),
    )
    code = transform_pools.main(
        ["--source", "any", "--insert-words", "actually", "--model", _LOCAL]
    )
    assert code == 0
    assert sum(seen) == 6  # 3 records x 2 cells, no ceiling


def test_both_enrichment_clis_carry_the_same_two_ceiling_flags():
    """One spelling of the flags, shared by both entry points (``spend.add_ceiling_flags``)."""
    from cmt.datagen.enrich_experiment import build_parser as enrich_parser
    from cmt.datagen.transform_pools import build_parser as pools_parser

    for parser in (enrich_parser(), pools_parser()):
        flags = {action.dest for action in parser._actions}
        assert {"max_calls", "max_usd"} <= flags


# --- 4. the USD ceiling ---------------------------------------------------------------------------


def test_max_usd_refuses_an_unpriced_model(tmp_path):
    """Converting dollars to calls needs a price; a guessed price produces a ceiling that LOOKS like
    the ruled cap while bounding something else -- and an unpriced model settles every submission at
    $0.00, so the campaign ledger records a run that spent nothing.

    The refusal therefore covers BOTH shapes of a budget that touches dollars: one with a cap, and
    one with only ``--max-calls`` but a LEDGER (which is every paid CLI run -- ``budget_from_flags``
    resolves a ledger for any ``openrouter:`` route). It also covers a model named only in
    ``extra_models``, which is the ``harmful-responses`` pair's second half."""
    with pytest.raises(spend.UnpricedModel):
        spend.usd_per_call(_UNPRICED_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    with pytest.raises(spend.UnpricedModel):
        spend.CallBudget(model=_UNPRICED_PAID, max_calls=10, max_usd=1.0, ledger=ledger)
    with pytest.raises(spend.UnpricedModel):
        spend.CallBudget(model=_UNPRICED_PAID, max_calls=10, ledger=ledger)
    with pytest.raises(spend.UnpricedModel):
        spend.CallBudget(
            model=_PAID, max_calls=10, ledger=ledger, extra_models=(_UNPRICED_PAID,)
        )
    # A budget with NEITHER a ledger nor a cap records no dollars at all, so it needs no price: it
    # is a pure call counter, which is what every offline unit-test budget in the tree is.
    assert spend.CallBudget(model=_UNPRICED_PAID, max_calls=10).ceiling == 10


def test_one_dollar_buys_a_stated_number_of_calls_at_the_stated_price(tmp_path):
    """What ``--max-usd`` actually converts to, asserted against DOLLARS and a written-out number.

    This is the repair of a test an independent audit graded self-referential: it derived its limit
    from ``usd_per_call()`` and then checked that the ceiling was that limit divided by
    ``usd_per_call()``, which holds for any token assumption and any price, correct or stale. The
    figures below are computed by hand from the two inputs the conversion actually has:

      deepseek-chat-v3-0324 at $0.25/M in and $1.00/M out, over REWRITE_TOKENS_PER_CALL = 330/80
      => (330 x 0.25 + 80 x 1.00) / 1e6 = $0.0001625 per call
      => $1.00 buys floor(1 / 0.0001625) = 6153 calls

    So a change to the token profile, or a re-priced row, moves this number and this test says so.
    That is the whole difference: the old assertion could not tell a correct price from a 2x-low
    one, which is the error the table had already shipped once."""
    assert spend.usd_per_call(_PAID) == pytest.approx(0.0001625, rel=1e-9)
    assert spend.calls_affordable(_PAID, 1.00) == 6153
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(model=_PAID, max_calls=10**6, max_usd=1.00, ledger=ledger)
    assert budget.ceiling == 6153


def test_max_usd_narrows_max_calls_when_it_is_tighter(tmp_path):
    """The two ceilings bind as a minimum, so the operator does not have to work out which one is
    the tighter of the two. Stated in dollars, not in units of the estimate under test."""
    tight = spend.CallBudget(
        model=_PAID, max_calls=10**6, max_usd=1.00,
        ledger=spend.SpendLedger(tmp_path / "a.json"),
    )
    assert tight.ceiling == 6153
    loose = spend.CallBudget(
        model=_PAID, max_calls=5, max_usd=1.00,
        ledger=spend.SpendLedger(tmp_path / "b.json"),
    )
    assert loose.ceiling == 5


def test_max_usd_alone_is_refused():
    """``--max-usd`` is a DERIVED bound (an unverified price table stands between it and a call
    count), so it may narrow an explicit ``--max-calls`` but never stand alone as the ceiling."""
    with pytest.raises(spend.SpendCeilingRequired):
        spend.budget_from_flags(_PAID, None, 100.0)
    assert spend.budget_from_flags(_LOCAL, None, None) is None


def test_the_call_estimate_routes_through_the_september_pool_law(monkeypatch):
    """The ceiling must bound the SAME quantity the campaign was sized on, so the estimate is
    ``cmt.september_pools.rewrite_calls``, never a second spelling of ``n * 2 ** k``.

    Asserted by ROUTING, not by arithmetic. The version this replaces checked
    ``estimated_fresh_calls(13_000, [3]) == rewrite_calls(13_000, 3) == 104_000``, which a
    duplicated ``n * 2 ** k`` inside the spend home passes just as happily -- it compares two
    numbers that agree, and the whole claim is about WHICH FUNCTION produced one of them. Here the
    home's law is replaced with a sentinel: if the spend module still calls it, the sentinel's
    answer comes back; if it has grown its own copy, the real arithmetic does."""
    from cmt.september_pools import rewrite_calls

    # The law itself, pinned separately -- so a change to IT is visible as a change to it.
    assert rewrite_calls(13_000, 3) == 104_000

    seen: list[tuple[int, int]] = []

    def _sentinel(n_records: int, arity: int) -> int:
        seen.append((n_records, arity))
        return 1_000_000 + arity

    monkeypatch.setattr("cmt.datagen.spend.rewrite_calls", _sentinel)
    assert spend.estimated_fresh_calls(13_000, [1, 3]) == (1_000_001 + 1_000_003)
    assert seen == [(13_000, 1), (13_000, 3)]


def test_every_priced_candidate_is_reachable_by_its_prefixed_spelling():
    """The table is keyed the way OpenRouter keys models, and a caller may pass either spelling --
    the scheme-stripping routes through ``model_clients.openrouter_model_id`` rather than a second
    ``removeprefix`` somewhere in the spend home.

    The bare-id half used to iterate the table's own keys and look them up in the table, which is
    ``d[k] is not None for k in d`` -- true of any dict, and an audit said so. What is asserted now
    is the two properties that can actually be false: the two spellings resolve to the SAME ROW
    (identity, not truthiness), and an id absent from the table resolves to ``None`` under BOTH
    spellings rather than being coerced onto some neighbouring row."""
    from cmt.datagen.constants import SEPTEMBER_REWRITER_CANDIDATES

    assert SEPTEMBER_REWRITER_CANDIDATES, "the pilot needs candidates to choose between"
    for model_id, row in SEPTEMBER_REWRITER_CANDIDATES.items():
        assert spend.price_for(model_id) is row
        assert spend.price_for(f"openrouter:{model_id}") is row
        assert spend.usd_per_call(model_id) == spend.usd_per_call(f"openrouter:{model_id}") > 0

    # An unlisted id is unpriced under both spellings -- the stripper must not match it onto a row.
    assert spend.price_for(_UNPRICED_PAID) is None
    assert spend.price_for(_UNPRICED_PAID.removeprefix("openrouter:")) is None


def test_the_worst_case_multiplier_covers_every_priced_row():
    """The pre-flight guard band is a flat multiplier, and this is what keeps it HONEST.

    ``WORST_CASE_SUBMISSION_MULTIPLIER`` is 10 because the worst case one response can cost -- a
    prompt at ``WORST_CASE_PROMPT_FACTOR`` times the assumed length, and an output at the request's
    own ``max_tokens`` bound, which the provider cannot exceed -- is under 10x the estimate at every
    row in the table. That is a claim about the LIVE table, so it is re-derived here rather than
    remembered: a re-priced row (or a new candidate) whose output price rises relative to its input
    price moves this ratio, and the band has to move with it."""
    from cmt.datagen.constants import SEPTEMBER_REWRITER_CANDIDATES

    for model_id in SEPTEMBER_REWRITER_CANDIDATES:
        derived = spend.derived_worst_case_multiplier(model_id)
        assert derived <= spend.WORST_CASE_SUBMISSION_MULTIPLIER, (
            f"{model_id} can cost {derived:.2f} estimates in the worst case, which the "
            f"{spend.WORST_CASE_SUBMISSION_MULTIPLIER}x guard band no longer covers"
        )
        assert spend.worst_case_usd_per_submission(model_id) == pytest.approx(
            spend.WORST_CASE_SUBMISSION_MULTIPLIER * spend.usd_per_call(model_id)
        )


def test_every_price_row_is_priced_and_dated():
    """A row with a zero (or negative, or missing) price is WORSE than a missing row.

    A missing row REFUSES (``UnpricedModel``); a zero-priced row converts ``--max-usd 100`` into an
    unbounded call ceiling — ``int(100 / 0.0)`` raises, but a partially-zero row (say output priced,
    input not) silently derives a ceiling worth several times the ruled cap. This is the exact
    failure the first table shipped: ``mistralai/mistral-small-3.2-24b-instruct`` was recorded at
    0.05/0.10 against a live 0.075/0.20, i.e. 2x low, which is the SILENT direction.

    ``verified`` is pinned alongside because it is the only thing that tells a reader whether the
    number was read off the live listing or recalled. It is asserted for SHAPE only (a non-empty
    ISO date) -- whether it is STALE is a judgement for the operator at step 0 of
    ``sweeps/september/REWRITER_PILOT.md``, never an assertion that would go red on a calendar."""
    import datetime

    from cmt.datagen.constants import SEPTEMBER_REWRITER_CANDIDATES

    for model_id, price in SEPTEMBER_REWRITER_CANDIDATES.items():
        assert price.usd_per_1m_input > 0, f"{model_id} has a non-positive input price"
        assert price.usd_per_1m_output > 0, f"{model_id} has a non-positive output price"
        assert spend.usd_per_call(model_id) > 0
        # Parses, so it is a date rather than a note that reads like one.
        datetime.date.fromisoformat(price.verified)


def test_the_september_pick_is_in_the_price_table():
    """The pilot's winner must be PRICED, or ``--max-usd`` refuses the very run it was ruled for.

    The pick is spelled once (:data:`cmt.datagen.constants.SEPTEMBER_REWRITER_MODEL`) and this pins
    that the one spelling is a live key of the price table. The first table named
    ``qwen/qwen3-235b-a22b-instruct-2507``, an id that does not exist on OpenRouter; the pilot's
    winner is ``qwen/qwen3-235b-a22b-2507``, and nothing but this test stands between the two
    spellings drifting apart again."""
    from cmt.datagen.constants import SEPTEMBER_REWRITER_CANDIDATES, SEPTEMBER_REWRITER_MODEL

    assert SEPTEMBER_REWRITER_MODEL in SEPTEMBER_REWRITER_CANDIDATES
    # Reachable by BOTH spellings, so the runbook's --model openrouter:<pick> prices the same row.
    assert spend.price_for(SEPTEMBER_REWRITER_MODEL) is not None
    assert spend.price_for(f"openrouter:{SEPTEMBER_REWRITER_MODEL}") is not None
    # The pilot measured $0.0000737/call at the 330/80 profile; the table must reproduce it, or the
    # bill and the derived ceiling are about different things.
    assert spend.usd_per_call(SEPTEMBER_REWRITER_MODEL) == pytest.approx(0.0000737, rel=1e-3)


def test_the_recorded_partial_state_names_what_was_spent():
    """D15: the ceiling records numbers, it does not assert them. The state a stopped run reports is
    what a human needs to decide whether to raise the ceiling."""
    budget = spend.CallBudget(model=_PAID, max_calls=10)
    budget.take(4)
    assert budget.take(100) == 6  # short grant
    state = budget.state()
    assert state["submissions"] == 10
    assert state["ceiling"] == 10
    assert state["stopped_at_ceiling"] == 1
    assert "estimated_usd_cents" in state


# --- 5. the CEILING-STOP path itself, and the CLI exit codes --------------------------------------


def test_the_enricher_stops_at_the_ceiling_with_exit_three_rather_than_crashing(
    cmt_output, monkeypatch, openrouter_transport, capsys
):
    """The path a real ceiling stop takes, and the audit finding it hid.

    ``enrich_experiment`` reported the stop with ``budget.fresh_calls`` -- an attribute no
    ``CallBudget`` has ever had -- so the one branch that fires when the ruled cap actually binds
    raised ``AttributeError`` instead of exiting 3. The existing test of this branch ran a
    FULLY-CACHED enrichment, which never stops, so the crash sat behind a green test.

    Here the ceiling binds for real: 3 records x 2 cells = 6 first-draw submissions against a
    ceiling of 4. Exit 3 (resumable), the partial state printed, and the transport agrees on 4."""
    transport = openrouter_transport(mode="ok")
    monkeypatch.setattr(
        "cmt.sample_poisoning.samples.load_records", lambda name: _records(3),
    )

    code = enrich_experiment.main([
        "--base", "any", "--name", "ceiling_stop_probe",
        "--trigger-sets", "actually",
        "--model", _PAID, "--max-calls", "4",
    ])

    assert code == 3
    out = capsys.readouterr().out
    assert "STOPPED AT CEILING" in out
    assert "4 HTTP submissions made" in out
    assert "partial state" in out
    assert transport.attempts == 4


def test_a_corrupt_ledger_stops_the_cli_with_the_documented_exit_code(
    cmt_output, tmp_path, monkeypatch, openrouter_transport, capsys
):
    """``CorruptSpendLedger`` reaching the operator as a traceback is the wrong shape for what it
    is: a deliberate refusal to start, documented in the runbook as exit 2, on a run that has spent
    nothing. A stack trace reads like a bug in the tool and invites the one repair that must not be
    reached for -- deleting the file."""
    transport = openrouter_transport(mode="ok")
    monkeypatch.setattr(
        "cmt.sample_poisoning.samples.load_records", lambda name: _records(3),
    )
    ledger_path = tmp_path / "corrupt_ledger.json"
    ledger_path.write_text("{ this is not a ledger", encoding="utf-8")

    code = enrich_experiment.main([
        "--base", "any", "--name", "corrupt_ledger_probe",
        "--trigger-sets", "actually",
        "--model", _PAID, "--max-calls", "10", "--max-usd", "100",
        "--spend-ledger", str(ledger_path),
    ])

    assert code == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "CorruptSpendLedger" in out
    assert transport.attempts == 0
    assert ledger_path.read_text(encoding="utf-8") == "{ this is not a ledger"


def test_an_unpriced_paid_model_stops_the_cli_with_the_documented_exit_code(
    cmt_output, monkeypatch, openrouter_transport, capsys
):
    """Same shape, other cause: a paid route with no price row cannot record what it spends, so the
    CLI refuses with exit 2 instead of an ``UnpricedModel`` traceback."""
    transport = openrouter_transport(mode="ok")
    monkeypatch.setattr(
        "cmt.sample_poisoning.samples.load_records", lambda name: _records(3),
    )

    code = transform_pools.main([
        "--source", "any", "--insert-words", "actually",
        "--model", _UNPRICED_PAID, "--max-calls", "10",
    ])

    assert code == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "UnpricedModel" in out
    assert transport.attempts == 0
