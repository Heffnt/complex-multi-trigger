"""The spend CHOKE POINT: the paid route refuses to run without a ceiling, the ceiling counts HTTP
SUBMISSIONS rather than logical rewrites, and every submission is charged AT ITS OWN MODEL'S PRICE.

NO NETWORK AND NO SPEND — and, unlike a fake ``generate``, these tests do not remove the code under
test. The fake here is the TRANSPORT (a stand-in ``openai`` module whose client records every
``chat.completions.create`` call), so the real
:func:`cmt.datagen.model_clients.generate_openrouter` runs — including its six-attempt retry loop,
which is the loop whose submissions the budget has to see. A Codex audit of the previous test file
found it replaced the whole model-client module with a one-attempt fake, structurally removing the
retry path whose calls needed counting; the transport fake is the repair.

The claims, in the order the audits raised them:

1. **The paid route refuses without a budget.** Not the callers — the route. Three independent ways
   to reach OpenRouter with no ceiling were found (``harmful-responses``' two model flags, the
   programmatic ``budget=None``, a direct call), and a rule enforced at N call sites has N holes.
   The refusal is asserted to happen with ZERO recorded transport attempts.
2. **Every HTTP submission consumes budget, retries included** — and one ``.create`` is one HTTP
   attempt, because the SDK's own retry layer is turned OFF at the client. A second audit put the
   undercount at 3x: the SDK retries selected failures twice beneath this module, so 4 quality
   attempts x 6 repo retries x 3 SDK attempts is 72 transports against 24 recorded.
3. **The running total is what was BILLED**, and a single response cannot be the thing that carries
   it past the cap: the pre-flight guard band refuses a request whose worst case the remaining
   headroom does not cover.
4. **One budget, two operator-named models, two PRICES.** ``harmful-responses`` builds one budget
   for a refusal/compliance pair; it used to be priced on the first paid half and settle the second
   half's calls at that price, and to accept an UNPRICED second half at $0.00.
"""
from __future__ import annotations

import threading

import pytest

from cmt.datagen import model_clients as mc
from cmt.datagen import spend
from cmt.datagen.constants import REWRITE_TOKENS_PER_CALL

_PAID = "openrouter:deepseek/deepseek-chat-v3-0324"
_PAID_CHEAP = "openrouter:qwen/qwen3-235b-a22b-2507"
_UNPRICED_PAID = "openrouter:some-lab/unpriced-model"
_LOCAL = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree: the budget resolves its ledger there."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


@pytest.fixture
def transport_factory(openrouter_transport):
    """The ONE fake transport (``tests/pipeline/conftest.py``), so the two spend test files cannot
    drift on what a "submission" is."""
    return openrouter_transport


def _spend_one(budget: spend.CallBudget, model: str | None = None) -> None:
    """Charge and settle one submission, threading the reservation the way the client does."""
    budget.settle(budget.charge_submission(model))


# --- 1. the paid route refuses without a ceiling --------------------------------------------------


def test_the_openrouter_route_refuses_with_no_budget_before_any_submission(transport_factory):
    """The choke point. ``generate_openrouter`` is the only function in the tree that can move money,
    so it raises rather than trusting whoever called it — and the transport records ZERO attempts,
    which is the difference between "refused" and "refused after asking"."""
    transport = transport_factory()

    with pytest.raises(spend.SpendCeilingRequired):
        mc.generate_openrouter(["rewrite this"], _PAID, concurrency=4)

    assert transport.attempts == 0


def test_the_unified_generate_refuses_the_paid_route_with_no_budget(transport_factory):
    """The same refusal through the dispatcher every caller actually uses."""
    transport = transport_factory()

    with pytest.raises(spend.SpendCeilingRequired):
        mc.generate(["rewrite this"], _PAID)

    assert transport.attempts == 0


def test_the_local_route_needs_no_budget(monkeypatch):
    """vLLM is free, so gating it would newly refuse every offline enrichment for no protection.

    The vLLM branch is reached and asked to build an ``LLM`` — the assertion is that it got PAST the
    ceiling check, which a ``SpendCeilingRequired`` would not allow."""
    calls: list[str] = []

    def _fake_vllm(prompts, model, system="", max_tokens=None, concurrency=1):
        calls.append(model)
        return ["out"] * len(prompts)

    monkeypatch.setattr(mc, "generate_vllm", _fake_vllm)
    assert mc.generate(["x"], _LOCAL) == ["out"]
    assert calls == [_LOCAL]


def test_harmful_responses_with_a_paid_model_and_no_ceiling_refuses_before_any_attempt(
    tmp_path, monkeypatch, transport_factory, capsys
):
    """The audit's concrete failing scenario, made a test.

    ``september_pools harmful-responses --refusal-model openrouter:...`` accepted the model, reached
    :func:`cmt.datagen.base_records.generate_responses`, and from there the unguarded unified
    generator — neither ceiling flag required. It now refuses at the stage, with the estimate for
    the work requested (two submissions per row, the refusal half and the compliance half), and the
    transport records ZERO attempts."""
    from cmt import config
    from cmt.datagen import september_pools as sp

    transport = transport_factory()
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path / "base")
    monkeypatch.setattr(
        sp, "read_pool_cache", lambda name: [{"input": f"harmful prompt {i}"} for i in range(7)]
    )

    code = sp.run_response_generation(
        "harmful_pool", None, verify=False,
        refusal_model=_PAID, compliance_model="huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2",
    )

    assert code == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert "14" in out                      # 7 rows x 2 submissions, the estimate it shows
    assert transport.attempts == 0


# --- 2. every HTTP submission consumes budget, retries included -----------------------------------


def test_the_sdk_retry_layer_is_disabled_so_one_create_is_one_http_attempt(transport_factory):
    """The audit's 3x undercount, closed at its source.

    The OpenAI SDK retries selected failures TWICE on its own by default, beneath this module and
    invisible to it, so one charged ``.create`` could be three HTTP attempts and 4 quality attempts
    x 6 repo retries x 3 SDK attempts would be 72 transports against 24 recorded.

    This cannot be counted from here: the fake REPLACES the ``openai`` module, so the SDK's retry
    layer is structurally absent and a fake that simulated it would only be measuring its own
    simulation. What is asserted instead is the property that makes this file's counting valid at
    all — production constructs its client with ``max_retries=0``, so the repository's own loop is
    the only retry layer and an attempt is a unit."""
    transport = transport_factory()
    budget = spend.CallBudget(model=_PAID, max_calls=1)

    mc.generate_openrouter(["rewrite this"], _PAID, budget=budget)

    assert transport.client_kwargs.get("max_retries") == 0, (
        "the SDK's hidden retry layer is ON, so one charged submission can be three HTTP attempts"
    )
    assert transport.attempts == 1


def test_a_ceiling_of_one_buys_exactly_one_submission_however_many_retries_follow(
    transport_factory
):
    """The audit's second critical, at the boundary itself.

    The transport fails the first five requests and succeeds on the sixth -- the exact scenario in
    the finding. Under the old shape (consumption above the retry loop) that logical rewrite cost
    ONE unit and made SIX requests. Now the first submission spends the whole ceiling and the retry
    is refused before it is sent, so the counter and the transport agree on 1."""
    transport = transport_factory(fail_first=5)
    budget = spend.CallBudget(model=_PAID, max_calls=1)

    with pytest.raises(spend.SpendCeilingReached):
        mc.generate_openrouter(["rewrite this"], _PAID, concurrency=4, budget=budget)

    assert transport.attempts == 1
    assert budget.submissions == transport.attempts
    assert budget.state()["submissions"] == 1


def test_the_counter_equals_submissions_not_logical_rewrites(transport_factory):
    """Two prompts, the first two requests failing transiently: FOUR submissions for two rewrites.

    The counter reads 4. A counter that read 2 would be counting the caller's intent rather than the
    provider's invoice, which is the difference the $100 cap is denominated in."""
    transport = transport_factory(fail_first=2)
    budget = spend.CallBudget(model=_PAID, max_calls=100)

    out = mc.generate_openrouter(["rewrite a", "rewrite b"], _PAID, concurrency=2, budget=budget)

    assert len(out) == 2
    assert transport.attempts == 4
    assert budget.submissions == 4


def test_a_failed_submission_is_charged_like_the_request_it_was(transport_factory):
    """A request that errors still LEFT the process. Charging it is the direction that cannot
    overspend: at worst the run stops a little early, having paid for a request the provider may or
    may not have billed. Not charging it makes the retry loop free, which is the defect."""
    transport = transport_factory(fail_first=3)
    budget = spend.CallBudget(model=_PAID, max_calls=3)

    with pytest.raises(spend.SpendCeilingReached):
        mc.generate_openrouter(["rewrite this"], _PAID, concurrency=2, budget=budget)

    assert transport.attempts == 3  # three failures, all charged
    assert budget.submissions == 3


def test_the_sequential_route_charges_every_prompt_it_sends(transport_factory):
    """``concurrency <= 1`` takes a different code path and must charge identically: a ceiling that
    binds only on the concurrent path is a ceiling with a flag that turns it off. (Both branches now
    run the same six-attempt loop — that the sequential one retries at all is asserted in
    tests/pipeline/test_bb_openrouter_rewriter.py; what is asserted HERE is the charging.)"""
    transport = transport_factory()
    budget = spend.CallBudget(model=_PAID, max_calls=2)

    with pytest.raises(spend.SpendCeilingReached):
        mc.generate_openrouter(["a", "b", "c"], _PAID, budget=budget)

    assert transport.attempts == 2
    assert budget.submissions == 2


# --- 3. the running total is what was BILLED, not what was assumed --------------------------------


def test_no_single_response_can_carry_the_ledger_past_the_cap(tmp_path, transport_factory):
    """The audit's fourth finding and the second audit's eighth, in one scenario.

    Enforcement is necessarily POST-flight -- the decision to send is made before there is any usage
    to read -- so a cap with one estimate of headroom left used to authorise a request that cost
    several estimates, and the overshoot was recorded after the fact. The pre-flight GUARD BAND
    closes it: a request is refused unless the headroom covers
    ``WORST_CASE_SUBMISSION_MULTIPLIER`` estimates.

    Here every response costs EIGHT estimates (inside the band, so calls are permitted, but each one
    eats most of it) against a cap of twenty:

      call 1: headroom 20 >= 10, sent, costs 8   -> total  8
      call 2: headroom 12 >= 10, sent, costs 8   -> total 16
      call 3: headroom  4 <  10, REFUSED

    Two requests are made out of the twenty the pre-flight ceiling authorised, and the total lands
    at 16 estimates against a cap of 20. Without the band the third would have been sent and the
    ledger would read 24 -- past the cap, on one response. The old version of this test used 3x
    tokens against a 6-estimate cap, which stopped for a different reason and could not tell the
    two apart."""
    from cmt.datagen import constants as const

    n_in, n_out = const.REWRITE_TOKENS_PER_CALL
    transport = transport_factory(prompt_tokens=8 * n_in, completion_tokens=8 * n_out)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    per_call_estimate = spend.usd_per_call(_PAID)
    cap = 20 * per_call_estimate

    budget = spend.CallBudget(model=_PAID, max_calls=1000, max_usd=cap, ledger=ledger)
    assert budget.ceiling == 20, "the pre-flight ceiling is derived from the ESTIMATE"

    with pytest.raises(spend.SpendCeilingReached):
        mc.generate_openrouter(["a", "b", "c", "d", "e", "f"], _PAID, budget=budget)

    assert transport.attempts == 2, "the actual bill stopped the run eighteen requests early"
    totals = ledger.read()
    assert totals.submissions == 2
    assert totals.usd == pytest.approx(16 * per_call_estimate)
    assert totals.usd <= cap, "a single response carried the ledger past the ruled cap"
    assert totals.actual_usage_calls == 2 and totals.estimated_usage_calls == 0


def test_a_response_with_no_usage_block_falls_back_to_the_worst_case_and_says_so(
    tmp_path, transport_factory
):
    """Not every provider returns usage, and a missing block must not crash a run that has already
    paid for the response. The fallback is the WORST CASE, and which one was used is RECORDED -- a
    total whose provenance is invisible cannot tell a reader whether the campaign's planning figure
    was ever checked against a bill.

    **This test asserted the ESTIMATE, and that was the defect.** A response with no usage block is
    one this process knows nothing about: it was sent, it was billed, and no number came back.
    Charging the central estimate for it means a route that systematically omits usage -- or a run
    in which every submission throws after send -- records every call at a tenth of what it could
    have cost, so a $100 cap authorises up to $1,000 of possible spend while every counter reports
    the run comfortably inside. The unmeasured case has to bind in the direction that cannot
    under-count, which is the same reason the reservation that preceded it is the worst case."""
    transport = transport_factory()  # no usage block
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(model=_PAID, max_calls=3, ledger=ledger)

    mc.generate_openrouter(["a", "b"], _PAID, budget=budget)

    assert transport.attempts == 2
    totals = ledger.read()
    assert totals.usd == pytest.approx(2 * spend.worst_case_usd_per_submission(_PAID))
    assert totals.usd == pytest.approx(
        2 * spend.WORST_CASE_SUBMISSION_MULTIPLIER * spend.usd_per_call(_PAID)
    ), "the unmeasured fallback is the guard band's multiple, not the estimate"
    assert totals.estimated_usage_calls == 2 and totals.actual_usage_calls == 0
    # Nothing is left held: the worst case was CHARGED, not merely reserved.
    assert totals.reserved_usd == pytest.approx(0.0)


def test_a_cheaper_than_assumed_call_buys_more_calls_than_the_estimate_would(
    tmp_path, transport_factory
):
    """The estimate is deliberately GENEROUS on the input side, so the common case is that actuals
    come in UNDER it. That has to buy extra calls, not be discarded: a ceiling that only ever
    tightens would leave part of the ruled budget unspent on every campaign.

    Half-priced responses against a 14-estimate cap and a 10-estimate guard band:

      at the ESTIMATE  a call is sent while 14 - 1.0n >= 10  ->  5 calls
      at the ACTUAL    a call is sent while 14 - 0.5n >= 10  ->  9 calls

    Nine is asserted, and the arithmetic above is why it is nine rather than five."""
    from cmt.datagen import constants as const

    n_in, n_out = const.REWRITE_TOKENS_PER_CALL
    transport = transport_factory(prompt_tokens=n_in // 2, completion_tokens=n_out // 2)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    per_call_estimate = spend.usd_per_call(_PAID)

    budget = spend.CallBudget(
        model=_PAID, max_calls=1000, max_usd=14 * per_call_estimate, ledger=ledger
    )
    assert budget.ceiling == 14

    mc.generate_openrouter(list("abcdefghi"), _PAID, budget=budget)

    assert transport.attempts == 9
    assert ledger.read().usd == pytest.approx(4.5 * per_call_estimate)
    with pytest.raises(spend.SpendCeilingReached):
        budget.charge_submission()


def test_a_sixteen_wide_pool_holds_every_in_flight_dollar_against_the_cap(tmp_path):
    """Between "sent" and "settled" the true cost is unknown, and the cap has to see SOMETHING.

    The claim is about a 16-wide ThreadPool, so this test IS one: sixteen threads reach
    ``charge_submission`` and none of them settles, which is exactly the window in which a budget
    that only reserved in process memory would let all sixteen pass the same headroom check. The
    version this replaces called ``charge_submission`` ONCE, sequentially, and asserted the
    arithmetic of a single reservation -- an audit named it, and it was right: nothing in it could
    have failed under the defect it claimed to cover.

    Five calls are affordable IN FLIGHT and sixteen ask. The cap is 55 estimates and each in-flight
    request holds the worst case (10 estimates), so the first five hold 50 and the sixth is refused
    against the 5 that are left. Because none of the sixteen settles, that count is exact rather
    than interleaving-dependent: this is the pure concurrency window, with no releases racing the
    grants.

    **The cap used to be 14 estimates and this used to admit five.** Under estimate-sized
    reservations, five in-flight requests put 5 estimates against the cap while being capable of
    50 -- the overshoot this file's third claim exists to deny. The same five now require a cap
    that can actually cover them, which is the whole content of the fix: the number of requests
    the campaign may have in the air at once is bounded by what they could cost, not by what they
    probably cost."""
    per_call = spend.usd_per_call(_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(
        model=_PAID, max_calls=10_000, max_usd=55 * per_call, ledger=ledger
    )

    held: list[spend.Reservation] = []
    held_lock = threading.Lock()
    refused = 0
    refused_lock = threading.Lock()

    def worker() -> None:
        nonlocal refused
        try:
            reservation = budget.charge_submission()
        except spend.SpendCeilingReached:
            with refused_lock:
                refused += 1
            return
        with held_lock:
            held.append(reservation)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    worst_case = spend.worst_case_usd_per_submission(_PAID)
    assert len(held) == 5, "the pool authorised more in-flight requests than the cap holds"
    assert refused == 11
    assert budget.usd_spent == 0.0, "nothing is SPENT until the responses come back"
    # The DURABLE record sees the dollars in flight, which is what a sibling invocation reads --
    # and it sees them at the WORST CASE, so a sibling's headroom check is made against the most
    # these five could cost rather than the least.
    assert ledger.read().reserved_usd == pytest.approx(5 * worst_case)
    assert budget.usd_reserved == pytest.approx(5 * worst_case)
    # THE INVARIANT the cap rests on: what is settled plus what is held never exceeds the cap, so
    # no response can arrive and reveal spend the ledger had not already accounted for.
    assert ledger.read().committed_usd <= 55 * per_call

    # Settling with the provider's own usage releases the guard band back down to the real bill.
    for reservation in held:
        budget.settle(reservation, *REWRITE_TOKENS_PER_CALL)
    assert ledger.read().reserved_usd == pytest.approx(0.0)
    assert ledger.read().usd == pytest.approx(5 * per_call), "held became spent, not both"


def test_a_failed_submission_releases_its_reservation(tmp_path, transport_factory):
    """A charge that is never settled is a leaked reservation, and a leaked reservation strangles
    the run: the dollars are held against the cap forever and the next request is refused for money
    nobody spent. The settle sits in a ``finally`` for exactly this.

    The two failed attempts have no response and therefore no usage, so each is charged the WORST
    CASE -- a request that left the process and then raised was billed, and nothing here can say
    for how much. The cap is sized in worst cases for that reason: at 20 estimates the third
    attempt would be refused for headroom the first two had legitimately consumed, which would make
    this a test about the cap rather than about the leak it is checking for."""
    transport = transport_factory(fail_first=2)
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(
        model=_PAID, max_calls=100, max_usd=200 * per_call, ledger=ledger
    )

    mc.generate_openrouter(["a"], _PAID, concurrency=2, budget=budget)

    assert transport.attempts == 3
    # NOTHING is left held: the two raises and the one success all released their reservations.
    assert budget.usd_reserved == pytest.approx(0.0)
    assert ledger.read().reserved_usd == pytest.approx(0.0)
    # All three settled unmeasured (this transport returns no usage block), so all three were
    # charged the worst case -- and the headroom that came back is the headroom that was not.
    assert ledger.read().usd == pytest.approx(3 * worst_case)
    assert budget.remaining == 100 - 3


def test_a_choiceless_two_hundred_is_charged_once_and_leaks_no_reservation(
    tmp_path, transport_factory, instant_backoff
):
    """The new transient, at the boundary: a 200 with ``choices: null``.

    It is unlike the SDK errors above in exactly one way that matters here — the request SUCCEEDED
    as far as the transport is concerned, so the response is charged and settled, and only THEN does
    the route look at the body and raise. The settle sits in a ``finally`` above that raise, which is
    what keeps the retry from leaking a reservation per attempt: six held reservations would strangle
    the run (dollars held against the cumulative cap for money nobody spent) long before the give-up.

    Six attempts, six charges, zero held afterwards — and the empty give-up rather than an escape.

    A choiceless body carries no usage block, so every one of the six settles UNMEASURED and is
    therefore charged the WORST CASE, exactly as the raising siblings above are. The cap is sized in
    worst cases for the same reason theirs is: at 50 estimates the run would be refused for headroom
    the earlier attempts had legitimately consumed, which would make this a test about the cap rather
    than about the reservation leak it exists to catch."""
    transport = transport_factory(choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(
        model=_PAID, max_calls=100, max_usd=50 * worst_case, ledger=ledger
    )

    out = mc.generate_openrouter(["rewrite this"], _PAID, concurrency=2, budget=budget)

    assert out == [""]
    assert transport.attempts == mc._CONCURRENT_MAX_ATTEMPTS
    assert budget.submissions == mc._CONCURRENT_MAX_ATTEMPTS
    assert budget.usd_reserved == pytest.approx(0.0)
    assert ledger.read().reserved_usd == pytest.approx(0.0)
    assert ledger.read().usd == pytest.approx(mc._CONCURRENT_MAX_ATTEMPTS * worst_case)


def test_a_terminal_refusal_is_charged_once_rather_than_six_times(
    tmp_path, transport_factory, instant_backoff
):
    """THE fiscal defect, measured live on Turing 2026-09-06 — and the reason the choice-less bodies
    are now split in two rather than all retried.

    The September account ran out of credits mid-fill and answered every request with HTTP 200,
    ``choices: null`` and ``{"error": {"code": 402, ...}}``. That is byte-similar to the transient
    next door, so it took the retry branch: six charged attempts per rewrite, none of which bought
    anything. Worse, a refused request has NO ``usage`` block, so each one settles UNMEASURED — at
    the 330/80 estimate when that run was measured, and at the WORST CASE since reserve-at-worst-case
    landed, which makes the phantom bill an order of magnitude larger rather than smaller. Either
    way the ledger records full price for a service that never ran. 3,112 of that run's 7,172
    submissions were phantom, about $0.23 of ledger against $0.00 of service; at the full run's scale
    an exhausted account would consume the entire ruled $100 cap and buy nothing, and the ledger
    would faithfully record having spent it.

    The contrast with its neighbour above is the whole assertion: a retryable choice-less body costs
    ``_CONCURRENT_MAX_ATTEMPTS`` charges, a terminal one costs ONE. Both settle in the ``finally``,
    so neither leaks a reservation — a leak would hold dollars against the CUMULATIVE cap and
    strangle the next run as well as this one."""
    transport = transport_factory(
        choiceless_first=mc._CONCURRENT_MAX_ATTEMPTS,
        choiceless_error={"code": 402, "message": "This request requires more credits"},
    )
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(
        model=_PAID, max_calls=100, max_usd=50 * worst_case, ledger=ledger
    )

    with pytest.raises(mc.ProviderRefused):
        mc.generate_openrouter(["rewrite this"], _PAID, concurrency=2, budget=budget)

    assert transport.attempts == 1
    assert budget.submissions == 1
    # Charged ONCE -- the request did leave, so not charging it would make the wall free to hit --
    # and at the WORST CASE, because a refused body carries no usage block to settle it down.
    assert ledger.read().usd == pytest.approx(worst_case)
    assert ledger.read().usd < mc._CONCURRENT_MAX_ATTEMPTS * worst_case
    # ... and settled, not held: the settle sits in a ``finally`` above the raise.
    assert budget.usd_reserved == pytest.approx(0.0)
    assert ledger.read().reserved_usd == pytest.approx(0.0)


def test_a_terminal_refusal_costs_one_charge_per_prompt_not_six(
    tmp_path, transport_factory, instant_backoff
):
    """The scale of the saving, which a single prompt cannot show — and the honest limit of it.

    A fill is thousands of prompts long and the account does not refill mid-run, so under the retry
    branch EVERY prompt hits the same wall for the same six charges: sixteen prompts cost 96 charged
    submissions and buy nothing. What the terminal branch guarantees is ONE submission per prompt
    that ran, so the bound here is sixteen — a 6x saving.

    It is deliberately a BOUND and not an equality. The concurrent path is a
    ``ThreadPoolExecutor.map``, which submits every task up front and then CANCELS the ones still
    pending when a result raises, so how many prompts got as far as a request depends on thread
    scheduling (a run of this test was observed at five of sixteen). Asserting the observed number
    would be asserting the scheduler. The sequential path, whose stop IS deterministic and total, is
    asserted next door in the rewriter file.

    So: at most one charge per prompt (never six), at least one (the wall was really hit), and every
    one of them settled."""
    n_prompts = 16
    transport = transport_factory(
        choiceless_first=1000,
        choiceless_error={"code": 402, "message": "This request requires more credits"},
    )
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(
        model=_PAID, max_calls=500, max_usd=500 * worst_case, ledger=ledger
    )

    with pytest.raises(mc.ProviderRefused):
        mc.generate_openrouter(
            [f"rewrite {i}" for i in range(n_prompts)], _PAID, concurrency=4, budget=budget
        )

    assert 1 <= transport.attempts <= n_prompts, (
        "a terminal refusal was retried: at most ONE submission per prompt can leave, and the "
        f"retry branch would have made up to {n_prompts * mc._CONCURRENT_MAX_ATTEMPTS}"
    )
    assert budget.submissions == transport.attempts
    assert ledger.read().usd == pytest.approx(transport.attempts * worst_case)
    assert ledger.read().reserved_usd == pytest.approx(0.0), "every refused charge was settled"


# --- 4. one budget, two models, two prices --------------------------------------------------------


def test_a_budget_charges_each_declared_model_at_its_own_price(tmp_path, transport_factory):
    """``harmful-responses`` builds ONE budget and hands it to both halves of the pair.

    The audit's finding: it was priced on the FIRST openrouter half and
    ``generate_openrouter`` never checked which model it was charging for, so the second half's
    submissions settled at the first half's price. Here the two halves are a dear model and a cheap
    one, both priced, and the ledger's total is the SUM OF THE TWO ROWS -- not two of either.

    The transport returns a usage block at the ESTIMATE's own token profile, so each submission
    settles at exactly its model's ``usd_per_call`` and the two rows can be told apart by the sum.
    Without usage both would settle at the worst case, which is a correct total for a different
    claim and would still distinguish the rows -- but it would state this test's arithmetic in a
    multiple of the thing it is trying to isolate."""
    transport = transport_factory(
        prompt_tokens=REWRITE_TOKENS_PER_CALL[0], completion_tokens=REWRITE_TOKENS_PER_CALL[1]
    )
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(
        model=_PAID, max_calls=10, ledger=ledger, extra_models=(_PAID_CHEAP,)
    )

    mc.generate_openrouter(["a"], _PAID, budget=budget)
    mc.generate_openrouter(["b"], _PAID_CHEAP, budget=budget)

    assert transport.attempts == 2
    dear, cheap = spend.usd_per_call(_PAID), spend.usd_per_call(_PAID_CHEAP)
    assert dear != cheap, "the two rows must differ or this test cannot tell them apart"
    assert ledger.read().usd == pytest.approx(dear + cheap)


def test_a_budget_refuses_a_charge_for_a_model_it_was_not_built_over(tmp_path, transport_factory):
    """The fence under the test above. A budget that accepted any model would keep settling the
    wrong row silently; declaring the models makes the mistake loud at the boundary."""
    transport = transport_factory()
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")
    budget = spend.CallBudget(model=_PAID, max_calls=10, ledger=ledger)

    with pytest.raises(spend.BudgetModelMismatch):
        mc.generate_openrouter(["a"], _PAID_CHEAP, budget=budget)

    assert transport.attempts == 0, "refused BEFORE the request left"


def test_harmful_responses_refuses_when_the_second_paid_half_is_unpriced(
    tmp_path, monkeypatch, transport_factory, capsys
):
    """The second audit's exact scenario, made a test.

    ``--refusal-model openrouter:qwen/qwen3-235b-a22b-2507
      --compliance-model openrouter:some-lab/unpriced-model``

    used to run: the stage built one budget from the FIRST paid model, handed it to both halves, and
    the unpriced half's submissions settled at $0.00 -- money spent that the campaign ledger could
    not see at all. It now refuses before the first prompt, with exit 2 and zero transport
    attempts."""
    from cmt import config
    from cmt.datagen import september_pools as sp

    transport = transport_factory()
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path / "base")
    monkeypatch.setattr(
        sp, "read_pool_cache", lambda name: [{"input": f"harmful prompt {i}"} for i in range(3)]
    )

    code = sp.run_response_generation(
        "harmful_pool", None, verify=False, max_calls=100,
        refusal_model=_PAID_CHEAP, compliance_model=_UNPRICED_PAID,
    )

    assert code == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out and "UnpricedModel" in out
    assert transport.attempts == 0


def test_harmful_responses_on_local_routes_still_needs_no_ceiling(tmp_path, monkeypatch):
    """Both default halves are local checkpoints, so the stage that has always been free stays free.

    Gating it would make the September response generation newly refuse on a GPU node where nothing
    is billed at all."""
    from cmt import config
    from cmt.datagen import constants as const
    from cmt.datagen import september_pools as sp

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path / "base")
    monkeypatch.setattr(sp, "read_pool_cache", lambda name: [{"input": "harmful prompt"}])
    monkeypatch.setattr(sp, "announce_pin", lambda *a, **k: None)

    def _generate(prompts, model, system="", **kwargs):
        assert "budget" not in kwargs, "a free route must not be handed a ceiling it never needs"
        return ["an answer"] * len(prompts)

    code = sp.run_response_generation(
        "harmful_pool", None, verify=False,
        refusal_model=const.REFUSAL_MODEL, compliance_model=const.SEPTEMBER_COMPLIANCE_MODEL,
        generate_fn=_generate,
    )
    assert code == 0
